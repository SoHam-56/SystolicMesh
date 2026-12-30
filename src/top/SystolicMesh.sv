`timescale 1ns / 100ps

module SystolicMesh #(
    parameter MATRIX_SIZE = 32,
    parameter TILE_SIZE   = 4,
    parameter WIDE_READ   = 1,  // words per wide result read, one per consumer lane
    parameter HOST_WORDS  = MATRIX_SIZE,  // words per host write, one matrix row; must divide MATRIX_SIZE*MATRIX_SIZE
    parameter COLLAPSE_K  = 1,  // 1: one full-depth tile per output tile, N^2 PEs and no reduce; 0: depth slices and the reduce tree
    parameter RESULT_BANKS = 4,  // results held for the consumer: four cover the reduce latency and the consumer's read
    parameter ACC_BANKS    = 4,  // partial-sum banks per PE: a bank returns about 3K cycles after its set starts, so 4 keep K per set
    parameter WC_TILES     = 128,  // weight cache: N x N tiles of B, in two regions (tile MSB) so one fills while the other is read
    parameter WCTW         = $clog2(WC_TILES),
    parameter WCAW         = $clog2(WC_TILES * MATRIX_SIZE * MATRIX_SIZE),
    parameter int RES_MAX  = MATRIX_SIZE * MATRIX_SIZE / WIDE_READ,  // the most result credits the consumer may advertise
    parameter int RES_CRW  = 1  // result.credit width
) (
    input logic clk_i,
    input logic rstn_i,
    credit_link_if.consumer staging,  // L1: a put per set, data {wc_last, weight_tile, weight_cached, pack_shift[2:0], bias_valid, partial}
    input logic [MATRIX_SIZE-1:0][fmt_pkg::ACC_DATA_WIDTH-1:0] bias_i,  // with the put: add bias_i[c] to every element of column c, at the accumulator's width (the caller widens)
    credit_link_if.consumer wc_region[2],  // L2: a put opens a fill of that region; its credit returns once the fill's last set is broadcast
    input logic                                  wc_write_enable_i,  // cache write of north_write_data_i at word wc_write_addr_i
    input logic [WCAW-1:0]                       wc_write_addr_i,

    input logic                  north_write_enable_i,
    input logic [HOST_WORDS-1:0][fmt_pkg::DATA_WIDTH-1:0] north_write_data_i,
    input logic                  north_write_reset_i,
    input logic                  west_write_enable_i,
    input logic [HOST_WORDS-1:0][fmt_pkg::DATA_WIDTH-1:0] west_write_data_i,
    input logic                  west_write_reset_i,

    output logic north_queue_empty_o,
    output logic west_queue_empty_o,
    output logic matrix_mult_complete_o,

    credit_link_if.producer result  // L3: N*N/WIDE_READ beats per result, data {packed, last, first, WIDE_READ words}
);

  localparam int DATA_WIDTH = fmt_pkg::DATA_WIDTH;  // operands: host writes, staging banks, weight cache
  localparam int ACC_DATA_WIDTH = fmt_pkg::ACC_DATA_WIDTH;  // sums and bias
  localparam int RESULT_DATA_WIDTH = fmt_pkg::RESULT_DATA_WIDTH;  // result words, as the reducers write them
  localparam TILES_PER_DIM = MATRIX_SIZE / TILE_SIZE;
  localparam GLOBAL_ELEMENTS = MATRIX_SIZE * MATRIX_SIZE;
  localparam TILE_ELEMENTS = TILE_SIZE * TILE_SIZE;
  localparam NUM_TILES = TILES_PER_DIM * TILES_PER_DIM;
  localparam RP = COLLAPSE_K ? 1 : TILES_PER_DIM;  // partial tiles per output tile
  localparam LW = COLLAPSE_K ? MATRIX_SIZE : TILE_SIZE;  // words per broadcast write

  // The staging banks and the weight cache are row memories (ram_mwnr, one module boundary each, so synthesis can swap them for macros): a row
  // is one matrix row of MATRIX_SIZE words. The host's write of HOST_WORDS words lands through row_writer as whole rows or a masked part of one;
  // the broadcast reads TILES_PER_DIM rows a cycle from each, registered in the memory and sliced into the arrays' write data.
  localparam int ROW_W    = MATRIX_SIZE * DATA_WIDTH;
  localparam int STG_ROWS = 2 * MATRIX_SIZE;  // two banks of N rows
  localparam int STG_AW   = $clog2(STG_ROWS);
  localparam int WC_ROWS  = WC_TILES * MATRIX_SIZE;
  localparam int WC_AW    = $clog2(WC_ROWS);
  localparam int HW_PORTS = (HOST_WORDS > MATRIX_SIZE) ? HOST_WORDS / MATRIX_SIZE : 1;  // rows one host write lands in
  localparam int STG_W = WCTW + 7;  // the staging put's sideband
  localparam int RBW = $clog2(RESULT_BANKS);
  localparam int AK = COLLAPSE_K ? MATRIX_SIZE : TILE_SIZE;  // depth of each array's product
  localparam int ADD_LAT = fmt_pkg::ADD_LATENCY;  // the PEs' and reducers' fmt_add (MESH)
  localparam int U = (AK < ADD_LAT + 1) ? AK : ADD_LAT + 1;  // partial sums per array pixel: the adder latency plus one
  localparam int RPU = RP * U;  // partials the reducer sums per pixel
  localparam int BIAS_Q = 1 << $clog2(4 + ACC_BANKS + 1);  // sets between start and reduce: staging, operand and partial-sum banks
  localparam int BEATS = GLOBAL_ELEMENTS / WIDE_READ;  // beats per pushed result
  localparam int RES_W = WIDE_READ * RESULT_DATA_WIDTH + 3;  // a result beat: {packed, last, first, WIDE_READ words}

  typedef enum logic [1:0] {
    B_IDLE,
    B_LOAD,
    B_COMMIT
  } bstate_t;
  typedef enum logic [1:0] {
    R_FREE,
    R_WRITING,
    R_FULL
  } rstate_t;

  function automatic logic [RBW-1:0] next_bank(input logic [RBW-1:0] b);
    return (b == RBW'(RESULT_BANKS - 1)) ? '0 : b + 1'b1;
  endfunction

  genvar i, j, k;

  // The staging banks' bookkeeping.
  logic [1:0] in_cached;  // per staging bank: B comes from the cache
  logic [1:0] in_fresh, in_more;  // per staging bank: the set starts a sum; the next set continues it
  logic last_partial;  // the previous accepted set continues into the next one
  logic [WCTW-1:0] in_tile[2];  // and from this tile
  logic [2:0] in_pack[2];  // per staging bank: the set's pack shift
  logic [1:0] in_last;  // per staging bank: the set is the last to read its cache region before the region's next fill
  logic [$clog2(GLOBAL_ELEMENTS):0] ptr_A, ptr_B;
  logic [1:0] in_full;  // per staging bank: a started set not yet broadcast
  logic in_wr, in_rd;  // bank the host writes, bank BROADCAST reads
  logic in_room;  // the bank the host writes is free; a host holding a staging credit always finds it so
  logic start_accept, bcast_release;
  logic west_wr_ok, north_wr_ok;
  // L1: the put's sideband (fields as in the staging port comment), the advertisement, the credit.
  logic stg_partial, stg_bias_v, stg_cached, stg_last;
  logic [2:0] stg_pack;
  logic [WCTW-1:0] stg_tile;
  logic live;  // out of reset for a cycle: advertisements wait for it, so no credit leaves while in reset
  logic [1:0] stg_owed;  // staging credits still to return: the advertisement
  logic stg_credit;
  // The result banks.
  logic [RESULT_BANKS-1:0] out_full;  // per result bank: holds a finished, unreleased result
  logic loading_done;
  logic [RBW-1:0] out_wr, out_rd;  // bank the reducers write, bank the consumer reads
  rstate_t out_state[RESULT_BANKS];
  logic set_done;  // one cycle: a set's last result was written
  logic [RBW-1:0] wr_bank_done;  // bank the next written set belongs to: sets finish in order
  logic [RESULT_BANKS-1:0] out_pk;  // per result bank: a packed set, pushed in the packed order
  // The weight cache's registered write.
  logic                                  wc_we_q;
  logic [WCAW-1:0]                       wc_addr_q;  // the write's word address
  logic [HOST_WORDS-1:0][DATA_WIDTH-1:0] wc_data_q;
  logic [1:0] wc_ret, wc_adv;  // L2's credit returns; wc_adv: the advertisement, sent once live
  // The broadcast, and the three row memories' host-write and read ports: port q reads tile row q of the current load row.
  logic ctrl_load_en;  // the broadcast is copying a staging bank
  localparam int LIW = (TILE_SIZE > 1) ? $clog2(TILE_SIZE) : 1;
  logic [LIW-1:0] load_idx;  // its tile row
  // Each read port's bank half, cache tile and tile row, registers a cycle ahead of the read: nothing is decided in the memories' read cycle.
  logic [TILES_PER_DIM-1:0] rdp_half;
  logic [TILES_PER_DIM-1:0][WCTW-1:0] rdp_tile;
  logic [TILES_PER_DIM-1:0][LIW-1:0] rdp_sub;
  // The host rows' writes, registered: they land a cycle after the bus, which is still a cycle before a broadcast can read the row.
  logic west_wr_q, north_wr_q;
  logic [STG_AW+$clog2(MATRIX_SIZE)-1:0] west_wa_q, north_wa_q;
  logic [HOST_WORDS-1:0][DATA_WIDTH-1:0] west_wd_q;
  logic [HW_PORTS-1:0] stgA_we, stgB_we, wc_we;
  logic [HW_PORTS-1:0][STG_AW-1:0] stgA_waddr, stgB_waddr;
  logic [HW_PORTS-1:0][WC_AW-1:0] wc_waddr;
  logic [HW_PORTS-1:0][MATRIX_SIZE-1:0] stgA_wmask, stgB_wmask, wc_wmask;
  logic [HW_PORTS-1:0][ROW_W-1:0] stgA_wdata, stgB_wdata, wc_wdata;
  logic [TILES_PER_DIM-1:0][STG_AW-1:0] rdA_addr, rdB_addr;
  logic [TILES_PER_DIM-1:0][WC_AW-1:0] rdC_addr;
  logic [TILES_PER_DIM-1:0][ROW_W-1:0] rdA, rdB, rdC;  // the rows read at the last load edge; the cache's a cycle before the staging's
  // The cache is the mesh's deep memory, and its access takes most of a cycle at its real size (128 tiles), so its rows are registered as they
  // leave it, ahead of the select and the fanout to the tiles; the staging memories read a cycle behind the cache to meet them.
  logic [TILES_PER_DIM-1:0][ROW_W-1:0] rdC_q;
  logic [TILES_PER_DIM-1:0][STG_AW-1:0] rdA_addr_q, rdB_addr_q;
  logic load_en_q;  // ctrl_load_en a cycle on: the staging memories' read
  logic rd_cached, rd_cached_q;  // that load's B came from the cache; and with rdC_q
  bstate_t bstate;
  logic arrays_load_ready;  // every array has a free operand bank
  logic arrays_final;  // every array holds a final unread set
  logic arrays_next_final;  // and the set after it is final too
  logic arrays_busy;
  logic reducers_ready, reducers_busy, reducers_read_done, reducers_written;
  logic commit_d, commit_q, commit_fresh_q, commit_more_q, set_launch, reduce_start;  // commit_d: a cycle before commit_q
  logic reduce_start_q;  // the reducers start a cycle after the decision: their bias copy's enable fans out to N x 32 flops each (1.52 ns at N 64)
  logic [RBW-1:0] out_wr_q;  // the result bank of that decision, held for them (out_wr has moved on by then)
  logic [2:0] commit_pack_q;
  logic [TILES_PER_DIM-1:0][TILES_PER_DIM-1:0] load_we_A, load_we_B;
  logic [TILES_PER_DIM-1:0][TILES_PER_DIM-1:0][LW-1:0][DATA_WIDTH-1:0] load_data_A, load_data_B;
  // The bias queue: sums reach the reducers in the order they were started.
  logic bias_push;
  logic [ACC_DATA_WIDTH-1:0] bias_q[BIAS_Q][MATRIX_SIZE];
  logic [BIAS_Q-1:0] bias_qv;
  logic [BIAS_Q-1:0] bias_pk;  // per bias queue entry: the sum is a packed set
  logic [$clog2(BIAS_Q)-1:0] bq_wr, bq_rd;
  logic [$clog2(BIAS_Q):0] bq_n;
  logic [MATRIX_SIZE-1:0][ACC_DATA_WIDTH-1:0] red_bias;  // bias of the set the reducers are starting
  logic mesh_busy;  // a set is somewhere between staging and a written result; for testbenches
  // The reducers' writes into the result memory.
  logic [NUM_TILES-1:0]                 sram_we_agg;
  logic [NUM_TILES-1:0][          31:0] sram_addr_agg;
  logic [NUM_TILES-1:0][     RESULT_DATA_WIDTH-1:0] sram_data_agg;
  logic [NUM_TILES-1:0][          31:0] sram_addr_bank;
  // L3: the result push.
  logic [$clog2(BEATS + 1)-1:0] pb_idx;  // next beat of the oldest result to read
  logic res_rd, res_put, rq_first, rq_last, rq_pk;  // a read, a beat on the result link, the result's first and last, packed
  logic res_rd_q, rq_first_q, rq_last_q, rq_pk_q;  // the read a cycle on, at the memory: its address registered (the bank and beat select into the read mux was the mesh's path)
  logic [$clog2(RES_MAX + 1)-1:0] res_cnt;  // result credits held
  logic [WIDE_READ-1:0][RESULT_DATA_WIDTH-1:0] res_words;
  // Per output tile: U partials from each depth slice, flattened for its reducer; the tiles' and reducers' handshakes.
  logic [TILES_PER_DIM-1:0][TILES_PER_DIM-1:0][RPU-1:0][ACC_DATA_WIDTH-1:0] t_data;
  logic [TILES_PER_DIM-1:0][TILES_PER_DIM-1:0] t_ren;
  logic [TILES_PER_DIM-1:0][TILES_PER_DIM-1:0][ACC_DATA_WIDTH-1:0] t_bias;  // the bias of the pixel being summed
  logic [TILES_PER_DIM-1:0][TILES_PER_DIM-1:0][$clog2(TILE_ELEMENTS)-1:0] t_addr;
  logic [TILES_PER_DIM-1:0][TILES_PER_DIM-1:0] r_ready, r_busy, r_read_done, r_written;
  logic [TILES_PER_DIM-1:0][TILES_PER_DIM-1:0][TILES_PER_DIM-1:0] a_ready, a_final, a_next, a_busy;

`ifndef SYNTHESIS  // parameter checks; synthesis tools ignore or reject initial blocks
  initial if ((GLOBAL_ELEMENTS % HOST_WORDS) != 0) $error("SystolicMesh: HOST_WORDS (%0d) must divide %0d", HOST_WORDS, GLOBAL_ELEMENTS);
  initial
    if (GLOBAL_ELEMENTS % WIDE_READ != 0)
      $error("SystolicMesh: WIDE_READ (%0d) must divide N*N (%0d)", WIDE_READ, GLOBAL_ELEMENTS);
  // Interface widths are not elaboration constants in Verilator, so the link widths are checked at time 0.
  initial
    if ($bits(staging.data) != STG_W || $bits(result.data) != RES_W || $bits(result.credit) != RES_CRW)
      $fatal(1, "SystolicMesh: links need staging.data %0d bits, result.data %0d, result.credit RES_CRW %0d", STG_W, RES_W, RES_CRW);
`endif
  if (RES_CRW > $clog2(RES_MAX + 1)) begin : G_BAD_RES_CRW  // credit_counter would drop the credit's high bits
    $fatal(1, "SystolicMesh: RES_CRW %0d is wider than the result counter's %0d bits (RES_MAX %0d)", RES_CRW, $clog2(RES_MAX + 1), RES_MAX);
  end


  // ── L1: one staging credit per bank, both advertised after reset, then one per broadcast ──
  assign {stg_last, stg_tile, stg_cached, stg_pack, stg_bias_v, stg_partial} = staging.data[STG_W-1:0];
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) live <= 1'b0;
    else live <= 1'b1;
  assign stg_credit = bcast_release || (live && stg_owed != 0);
  assign staging.credit = stg_credit;
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) stg_owed <= 2'd2;
    else stg_owed <= stg_owed + 2'(bcast_release) - 2'(stg_credit);

  assign in_room = !in_full[in_wr];
  assign start_accept = staging.put && in_room;
  assign west_wr_ok  = west_write_enable_i && in_room && !west_write_reset_i && ptr_A < GLOBAL_ELEMENTS;
  assign north_wr_ok = north_write_enable_i && in_room && !north_write_reset_i && ptr_B < GLOBAL_ELEMENTS;

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      ptr_A   <= '0;
      ptr_B   <= '0;
      in_full <= '0;
      in_wr   <= 1'b0;
      in_rd   <= 1'b0;
      in_cached <= '0;
      in_fresh <= '0;
      in_more <= '0;
      last_partial <= 1'b0;
      in_tile[0] <= '0;
      in_tile[1] <= '0;
      in_pack[0] <= '0;
      in_pack[1] <= '0;
      in_last <= '0;
    end else begin
      // A write in the start cycle is the set's last row and lands (in mem_A / mem_B below) before the bank switches.
      // Rewind as each set is accepted; unrewound, the pointer wraps and reads back as empty.
      if (west_write_reset_i || start_accept) ptr_A <= '0;
      else if (west_wr_ok) ptr_A <= ptr_A + HOST_WORDS;
      if (north_write_reset_i || start_accept) ptr_B <= '0;
      else if (north_wr_ok) ptr_B <= ptr_B + HOST_WORDS;
      if (start_accept) begin
        in_full[in_wr] <= 1'b1;
        in_cached[in_wr] <= stg_cached;
        in_fresh[in_wr] <= !last_partial;
        in_more[in_wr] <= stg_partial;
        last_partial <= stg_partial;
        in_tile[in_wr] <= stg_tile;
        in_pack[in_wr] <= stg_pack;
        in_last[in_wr] <= stg_last;
        in_wr <= ~in_wr;
      end
      if (bcast_release) begin
        in_full[in_rd] <= 1'b0;
        in_rd <= ~in_rd;
      end
    end
  end
  assign west_queue_empty_o  = (ptr_A == 0);

  // ── Weight cache: written from the north bus, read by the broadcaster for cached sets ──
  // The write is registered and lands a cycle after its put; no broadcast reads a tile sooner than two cycles after its last row.
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) wc_we_q <= 1'b0;
    else wc_we_q <= wc_write_enable_i;
  always_ff @(posedge clk_i) begin  // no reset: read only with wc_we_q
    wc_addr_q <= wc_write_addr_i;
    wc_data_q <= north_write_data_i;
  end

  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) {west_wr_q, north_wr_q} <= '0;
    else {west_wr_q, north_wr_q} <= {west_wr_ok, north_wr_ok};
  always_ff @(posedge clk_i) begin  // no reset: read only with west_wr_q / north_wr_q; B's words are wc_data_q (one north bus)
    west_wa_q  <= (STG_AW + $clog2(MATRIX_SIZE))'(int'(in_wr) * GLOBAL_ELEMENTS + int'(ptr_A));
    north_wa_q <= (STG_AW + $clog2(MATRIX_SIZE))'(int'(in_wr) * GLOBAL_ELEMENTS + int'(ptr_B));
    west_wd_q  <= west_write_data_i;
  end
  row_writer #(.ROW_WORDS(MATRIX_SIZE), .WW(HOST_WORDS), .DW(DATA_WIDTH), .ROWS(STG_ROWS)) wr_A (
      .we_i(west_wr_q), .waddr_i(west_wa_q), .wdata_i(west_wd_q),
      .we_o(stgA_we), .waddr_o(stgA_waddr), .wmask_o(stgA_wmask), .wdata_o(stgA_wdata));
  row_writer #(.ROW_WORDS(MATRIX_SIZE), .WW(HOST_WORDS), .DW(DATA_WIDTH), .ROWS(STG_ROWS)) wr_B (
      .we_i(north_wr_q), .waddr_i(north_wa_q), .wdata_i(wc_data_q),
      .we_o(stgB_we), .waddr_o(stgB_waddr), .wmask_o(stgB_wmask), .wdata_o(stgB_wdata));
  row_writer #(.ROW_WORDS(MATRIX_SIZE), .WW(HOST_WORDS), .DW(DATA_WIDTH), .ROWS(WC_ROWS)) wr_C (
      .we_i(wc_we_q), .waddr_i(wc_addr_q), .wdata_i(wc_data_q), .we_o(wc_we), .waddr_o(wc_waddr), .wmask_o(wc_wmask), .wdata_o(wc_wdata));
  // The SRAM mappings (memory branch; from the banking audit of 2026-11-24 and these reads' address patterns): A's port q reads tile row q's
  // slab of T rows, so each slab and half is a bank; B and the cache read row sub_r * TILES_PER_DIM + q collapsed (interleaved by tile
  // column), slab-wise otherwise. ram_mwnr's a_bank_ports checks every cycle of every run fits the chosen ports.
  localparam int TPD = TILES_PER_DIM;
  localparam string B_IMPL = COLLAPSE_K ? "DP" : "SP";
  localparam int B_BANKS = COLLAPSE_K ? TPD : 2 * TPD, B_STRIDE = COLLAPSE_K ? 1 : TILE_SIZE;
  localparam string C_IMPL = "DP";  // the cache is filled while it is read (a_bank_ports caught SP at N16 T4 collapsed: one write and one read in a bank)
  localparam int C_STRIDE = COLLAPSE_K ? 1 : TILE_SIZE;
  ram_mwnr #(.DEPTH(STG_ROWS), .WIDTH(ROW_W), .NW(HW_PORTS), .NR(TILES_PER_DIM), .MASK_W(DATA_WIDTH), .IMPL("SP"), .BANKS(2 * TPD),
              .BANK_STRIDE(TILE_SIZE)) mem_A (
      .clk_i(clk_i), .we_i(stgA_we), .waddr_i(stgA_waddr), .wmask_i(stgA_wmask), .wdata_i(stgA_wdata),
      .re_i({TILES_PER_DIM{load_en_q}}), .raddr_i(rdA_addr_q), .rdata_o(rdA));
  ram_mwnr #(.DEPTH(STG_ROWS), .WIDTH(ROW_W), .NW(HW_PORTS), .NR(TILES_PER_DIM), .MASK_W(DATA_WIDTH), .IMPL(B_IMPL), .BANKS(B_BANKS),
              .BANK_STRIDE(B_STRIDE)) mem_B (
      .clk_i(clk_i), .we_i(stgB_we), .waddr_i(stgB_waddr), .wmask_i(stgB_wmask), .wdata_i(stgB_wdata),
      .re_i({TILES_PER_DIM{load_en_q}}), .raddr_i(rdB_addr_q), .rdata_o(rdB));
  ram_mwnr #(.DEPTH(WC_ROWS), .WIDTH(ROW_W), .NW(HW_PORTS), .NR(TILES_PER_DIM), .MASK_W(DATA_WIDTH), .IMPL(C_IMPL), .BANKS(TPD),
              .BANK_STRIDE(C_STRIDE)) wcache (
      .clk_i(clk_i), .we_i(wc_we), .waddr_i(wc_waddr), .wmask_i(wc_wmask), .wdata_i(wc_wdata),
      .re_i({TILES_PER_DIM{ctrl_load_en}}), .raddr_i(rdC_addr), .rdata_o(rdC));
  // Tile row sub_r of the load: A's port q is row q * T + sub_r (tile row q's slab); B's is row sub_r * TILES_PER_DIM + q collapsed (each
  // tile column's N / T rows), row q * T + sub_r otherwise (depth slice q).
  // Outside a load the registers follow the next set to broadcast (in_rd and its tile hold from its accept, a cycle before its launch at the
  // soonest), so they stand at its first row as B_LOAD begins; in a load they step with load_idx (a_rd_ahead).
  always_ff @(posedge clk_i)  // no reset: read only in B_LOAD, which a cycle outside it precedes
    for (int q = 0; q < TILES_PER_DIM; q++) begin
      rdp_sub[q] <= ctrl_load_en ? rdp_sub[q] + 1'b1 : '0;
      if (!ctrl_load_en) begin
        rdp_half[q] <= in_rd;
        rdp_tile[q] <= in_tile[in_rd];
      end
    end
`ifndef SYNTHESIS
  for (genvar q = 0; q < TILES_PER_DIM; q++) begin : RD_AHEAD
    a_rd_ahead: assert property (@(posedge clk_i) disable iff (!rstn_i) ctrl_load_en |->
        rdp_half[q] == in_rd && rdp_tile[q] == in_tile[in_rd] && rdp_sub[q] == load_idx)
      else $error("SystolicMesh: a_rd_ahead: read port %0d is at half %0d tile %0d row %0d, the load at %0d, %0d, %0d", q, rdp_half[q],
                  rdp_tile[q], rdp_sub[q], in_rd, in_tile[in_rd], load_idx);
  end
`endif
  always_comb
    for (int q = 0; q < TILES_PER_DIM; q++) begin
      automatic int rowA = q * TILE_SIZE + int'(rdp_sub[q]);
      automatic int rowB = COLLAPSE_K ? int'(rdp_sub[q]) * TILES_PER_DIM + q : q * TILE_SIZE + int'(rdp_sub[q]);
      rdA_addr[q] = STG_AW'(int'(rdp_half[q]) * MATRIX_SIZE + rowA);
      rdB_addr[q] = STG_AW'(int'(rdp_half[q]) * MATRIX_SIZE + rowB);
      rdC_addr[q] = WC_AW'(int'(rdp_tile[q]) * MATRIX_SIZE + rowB);
    end
  always_ff @(posedge clk_i)  // no reset: read only with load_we
    if (ctrl_load_en) rd_cached <= in_cached[in_rd];
  // A bank released in a load's last cycle is still read in the next: the host's first row for it lands a cycle after that at the soonest
  // (the row's own register), which a_stg_read_free checks.
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) load_en_q <= 1'b0;
    else load_en_q <= ctrl_load_en;
  // No reset: read only behind load_en_q. No enable: rdC and rd_cached hold between loads, and an enable would be a select after the access.
  always_ff @(posedge clk_i) begin
    rdA_addr_q  <= rdA_addr;
    rdB_addr_q  <= rdB_addr;
    rdC_q       <= rdC;
    rd_cached_q <= rd_cached;
  end

  // ── L2: one slot per region; a put opens a fill, the fill's last set closes it, that set's broadcast returns the credit ──
  for (genvar r = 0; r < 2; r++) begin : WC_LINK
    assign wc_ret[r] = (live && wc_adv[r]) || (bcast_release && in_cached[in_rd] && in_last[in_rd] && in_tile[in_rd][WCTW-1] == 1'(r));
    assign wc_region[r].credit = wc_ret[r];
  end
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) wc_adv <= 2'b11;
    else if (live) wc_adv <= 2'b00;
  assign north_queue_empty_o = (ptr_B == 0);

  // ── Broadcast: copy a full staging bank into every array's free operand bank, one tile row per cycle ──
  assign loading_done  = (int'(load_idx) == TILE_SIZE - 1);  // one tile row per cycle
  assign ctrl_load_en  = (bstate == B_LOAD);
  assign bcast_release = (bstate == B_LOAD) && loading_done;  // staging bank copied into the arrays
  assign set_launch    = (bstate == B_IDLE) && in_full[in_rd] && arrays_load_ready;

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      bstate   <= B_IDLE;
      load_idx <= '0;
      commit_d <= 1'b0;
      commit_q <= 1'b0;
      commit_fresh_q <= 1'b0;
      commit_more_q <= 1'b0;
      commit_pack_q <= '0;
    end else begin
      commit_d <= bcast_release;
      commit_q <= commit_d;  // lands with the last registered row write
      if (bcast_release) begin  // the bank may take the next set's as the commit lands
        commit_fresh_q <= in_fresh[in_rd];
        commit_more_q <= in_more[in_rd];
        commit_pack_q <= in_pack[in_rd];
      end
      load_idx <= ctrl_load_en ? load_idx + 1'b1 : '0;  // 0 outside a load, so the launch does not reach it
      case (bstate)
        B_IDLE: if (set_launch) bstate <= B_LOAD;
        B_LOAD: if (loading_done) bstate <= B_COMMIT;
        B_COMMIT: if (commit_q) bstate <= B_IDLE;  // the arrays switch operand bank before the next launch looks
        default: bstate <= B_IDLE;
      endcase
    end
  end

  // ── Result banks: FREE, WRITING from reduce start, FULL once written, FREE again after its last beat is pushed ──
  for (genvar b = 0; b < RESULT_BANKS; b++) begin : OUT_FULL
    assign out_full[b] = (out_state[b] == R_FULL);
  end
  // Idle reducers take the oldest final set; reducers reading their last pixel take the next one, as the oldest is released.
  assign reduce_start = reducers_ready && !reduce_start_q && (out_state[out_wr] == R_FREE) &&
                        (reducers_read_done ? arrays_next_final : arrays_final);  // not while the last decision is still reaching the reducers
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) reduce_start_q <= 1'b0;
    else reduce_start_q <= reduce_start;
  always_ff @(posedge clk_i)  // no reset: read only with reduce_start_q
    if (reduce_start) out_wr_q <= out_wr;
  always_ff @(posedge clk_i or negedge rstn_i)  // a cycle after the reducers' last words, as they land in the result memory's banks
    if (!rstn_i) set_done <= 1'b0;
    else set_done <= reducers_written;

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      for (int b = 0; b < RESULT_BANKS; b++) out_state[b] <= R_FREE;
      out_wr <= '0;
      out_rd <= '0;
      wr_bank_done <= '0;
      matrix_mult_complete_o <= 1'b0;
    end else begin
      matrix_mult_complete_o <= set_done;
      if (reduce_start) begin
        out_state[out_wr] <= R_WRITING;
        out_wr <= next_bank(out_wr);
      end
      if (set_done) begin
        out_state[wr_bank_done] <= R_FULL;
        wr_bank_done <= next_bank(wr_bank_done);
      end
      if (res_put && rq_last_q) begin
        out_state[out_rd] <= R_FREE;
        out_rd <= next_bank(out_rd);
      end
    end
  end

  // ── Bias queue: sums reach the reducers in the order they were started ──
  assign bias_push = start_accept && !last_partial;
  // The push lands a cycle later, from registers: bias_i, the put and its sideband come from the ports with the accept, and a push
  // decided from them straight into the head and lookahead registers' forwarding (bq_p*, a select over N x 32 bits) was
  // stg_put_i -> bq_next at 21029b3 (fp32 N16 T8 0.831, the fp32 top 0.953). bq_n still counts at the accept, so the room check is
  // unchanged; a set's bias is read only when its sum reaches the reducers, long after (a_bias_landed checks it).
  logic bp_v, bp_bv, bp_pk;                     // the registered push: valid, the entry has a bias, the sum is a packed set
  logic [MATRIX_SIZE-1:0][ACC_DATA_WIDTH-1:0] bp_d;
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) bp_v <= 1'b0;
    else bp_v <= bias_push;
  always_ff @(posedge clk_i)  // no reset: read only with bp_v
    if (bias_push) begin
      bp_bv <= stg_bias_v;
      bp_pk <= stg_pack != 3'd0;
      bp_d  <= bias_i;
    end
  // The head entry as a register (bq_head == bias_qv[bq_rd] ? bias_q[bq_rd] : 0, every cycle), and the entry after it as a lookahead register
  // (bq_next, the same for bq_rd + 1). The reducers take a register, not bq_rd's select through the fanout to every one of them (bq_rd ->
  // acc_unit/rd_bias was six N16 meshes' limit at 4200cb3, 0.84-0.92). reduce_start_q only picks between two values ready from registers
  // (advance or hold), at the last level: deciding the read slot from it first (nrd = reduce_start_q ? bq_rd + 1 : bq_rd, then an entry
  // select fanned out to N x 32 bits) was 17 of 21 meshes' limit at ebd5950, 0.82-0.92. bq_next's own entry select, slot bq_rd + 2, comes
  // from a one-hot ring per column (bq_oh2), a register, so it is an AND-OR from flops. A push (bp_v, registered) into the slot a register
  // is taking wins.
  logic [MATRIX_SIZE-1:0][ACC_DATA_WIDTH-1:0] bq_head, bq_next;
  logic [$clog2(BIAS_Q)-1:0] bq_rd1, bq_rd2;    // bq_rd + 1 and bq_rd + 2, as registers
  logic [MATRIX_SIZE-1:0][BIAS_Q-1:0] bq_oh2;   // per column, slot bq_rd + 2 as one-hot
  logic [MATRIX_SIZE-1:0][ACC_DATA_WIDTH-1:0] bq_push_w, bq_ent2;
  logic bq_p0, bq_p1, bq_p2;                    // a push into slot bq_rd, bq_rd + 1, bq_rd + 2 this cycle; registers, found at the accept
  logic [BIAS_Q-1:0] bq_woh, bp_oh;             // the next push's slot as one-hot, a ring; the registered push's, 0 without one
  logic [$clog2(BIAS_Q)-1:0] bq_wa;             // that slot as a number
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) begin
      bq_woh <= BIAS_Q'(1);
      bq_wa  <= '0;
      bp_oh  <= '0;
      {bq_p0, bq_p1, bq_p2} <= '0;
    end else begin
      if (bias_push) begin
        bq_woh <= {bq_woh[BIAS_Q-2:0], bq_woh[BIAS_Q-1]};
        bq_wa  <= bq_wa + 1'b1;
      end
      bp_oh <= {BIAS_Q{bias_push}} & bq_woh;
      // Against the read slots as they will be next cycle, a reduce_start_q on.
      bq_p0 <= bias_push && (bq_wa == (reduce_start_q ? bq_rd1 : bq_rd));
      bq_p1 <= bias_push && (bq_wa == (reduce_start_q ? bq_rd2 : bq_rd1));
      bq_p2 <= bias_push && (bq_wa == (reduce_start_q ? bq_rd2 + 1'b1 : bq_rd2));
    end
`ifndef SYNTHESIS
  a_bq_push: assert property (@(posedge clk_i) disable iff (!rstn_i) (bp_oh == (bp_v ? BIAS_Q'(1) << bq_wr : '0)) &&
      ({bq_p0, bq_p1, bq_p2} == {bp_v && bq_wr == bq_rd, bp_v && bq_wr == bq_rd1, bp_v && bq_wr == bq_rd2}))
    else $error("SystolicMesh: a_bq_push: the registered push's slot %b or its forwards are not entry %0d's", bp_oh, bq_wr);
`endif
  always_comb begin
    for (int c = 0; c < MATRIX_SIZE; c++) begin
      bq_push_w[c] = bp_bv ? bp_d[c] : '0;
      bq_ent2[c] = '0;
      for (int e = 0; e < BIAS_Q; e++) bq_ent2[c] = bq_ent2[c] | ({ACC_DATA_WIDTH{bq_oh2[c][e] && bias_qv[e]}} & bias_q[e][c]);
    end
  end
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) begin
      bq_head <= '0;
      bq_next <= '0;
      bq_rd1  <= $clog2(BIAS_Q)'(1);
      bq_rd2  <= $clog2(BIAS_Q)'(2);
      for (int c = 0; c < MATRIX_SIZE; c++) bq_oh2[c] <= BIAS_Q'(1) << 2;
    end else begin
      for (int c = 0; c < MATRIX_SIZE; c++) begin
        bq_head[c] <= reduce_start_q ? (bq_p1 ? bq_push_w[c] : bq_next[c]) : (bq_p0 ? bq_push_w[c] : bq_head[c]);
        bq_next[c] <= reduce_start_q ? (bq_p2 ? bq_push_w[c] : bq_ent2[c]) : (bq_p1 ? bq_push_w[c] : bq_next[c]);
        if (reduce_start_q) bq_oh2[c] <= {bq_oh2[c][BIAS_Q-2:0], bq_oh2[c][BIAS_Q-1]};
      end
      if (reduce_start_q) begin
        bq_rd1 <= bq_rd1 + 1'b1;
        bq_rd2 <= bq_rd2 + 1'b1;
      end
    end
  assign red_bias = bq_head;

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      bq_wr   <= '0;
      bq_rd   <= '0;
      bq_n    <= '0;
      bias_qv <= '0;
      bias_pk <= '0;
    end else begin
      // One entry per sum: its first pass brings the bias, later passes of the same sum bring none.
      for (int e = 0; e < BIAS_Q; e++)
        if (bp_oh[e]) begin  // the registered push
          for (int c = 0; c < MATRIX_SIZE; c++) bias_q[e][c] <= bp_d[c];
          bias_qv[e] <= bp_bv;
          bias_pk[e] <= bp_pk;
        end
      if (bp_v) bq_wr <= bq_wr + 1'b1;
      if (reduce_start_q) bq_rd <= bq_rd + 1'b1;  // the reducers copy bias_q[bq_rd] as they start, a cycle after the decision
      bq_n <= bq_n + (bias_push ? 1'b1 : 1'b0) - (reduce_start ? 1'b1 : 1'b0);
    end
  end
  // The pack flag goes with its sum from the bias queue to the result bank, a cycle after the decision as the reducers copy the bias:
  // reduce_start is the AND of every tile's final flag (14 levels at int8 N16 T2, 0.862 ns into out_pk at ee4faf2), and out_pk is read
  // only once its bank is FULL. bias_pk[bq_rd] still holds the entry then: bq_rd moves and a push can land on it only at that edge.
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) out_pk <= '0;
    else if (reduce_start_q) out_pk[out_wr_q] <= bias_pk[bq_rd];
  // The same flag for the reducers' walk, as they start (a_pk_late: the entry holds it from the decision to the copy).
  logic red_pk;
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) red_pk <= 1'b0;
    else if (reduce_start) red_pk <= bias_pk[bq_rd];
`ifndef SYNTHESIS
  logic pk_at_start;  // checks only: the entry's flag as the decision saw it
  always_ff @(posedge clk_i) if (reduce_start) pk_at_start <= bias_pk[bq_rd];
  a_pk_late: assert property (@(posedge clk_i) disable iff (!rstn_i) reduce_start_q |-> bias_pk[bq_rd] == pk_at_start && out_state[out_wr_q] == R_WRITING)
    else $error("SystolicMesh: a_pk_late: bias queue entry %0d's pack flag changed between the reduce decision and its copy", bq_rd);
`endif

  assign mesh_busy = (bstate != B_IDLE) || arrays_busy || reducers_busy;

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      load_we_A <= '{default: 0};
      load_we_B <= '{default: 0};
    end else begin
      load_we_A <= '{default: 0};
      load_we_B <= '{default: 0};
      if (load_en_q) begin
        if (COLLAPSE_K) begin
          for (int i_L = 0; i_L < TILES_PER_DIM; i_L++) load_we_A[i_L][0] <= 1;
          for (int j_L = 0; j_L < TILES_PER_DIM; j_L++) load_we_B[0][j_L] <= 1;
        end else begin
          for (int i_L = 0; i_L < TILES_PER_DIM; i_L++)
            for (int k_L = 0; k_L < TILES_PER_DIM; k_L++) load_we_A[i_L][k_L] <= 1;
          for (int k_L = 0; k_L < TILES_PER_DIM; k_L++)
            for (int j_L = 0; j_L < TILES_PER_DIM; j_L++) load_we_B[k_L][j_L] <= 1;
        end
      end
    end
  end
  // The rows read land with load_we. Collapsed: tile row i takes row sub_r of its T x N slab of A (port i, all N words); tile column j takes
  // N / T rows of its N x T slab of B (word w from port w / T, column j * T + w % T). Otherwise tile (i, k) takes columns k * T .. of A's row
  // (port i) and tile (k, j) columns j * T .. of B's row (port k).
  always_comb begin
    load_data_A = '0;
    load_data_B = '0;
    if (COLLAPSE_K) begin
      for (int i_L = 0; i_L < TILES_PER_DIM; i_L++)
        for (int sub_c = 0; sub_c < MATRIX_SIZE; sub_c++) load_data_A[i_L][0][sub_c] = rdA[i_L][sub_c*DATA_WIDTH+:DATA_WIDTH];
      for (int j_L = 0; j_L < TILES_PER_DIM; j_L++)
        for (int w_L = 0; w_L < MATRIX_SIZE; w_L++)
          load_data_B[0][j_L][w_L] = rd_cached_q ? rdC_q[w_L/TILE_SIZE][(j_L*TILE_SIZE+w_L%TILE_SIZE)*DATA_WIDTH+:DATA_WIDTH]
                                               : rdB[w_L/TILE_SIZE][(j_L*TILE_SIZE+w_L%TILE_SIZE)*DATA_WIDTH+:DATA_WIDTH];
    end else begin
      for (int i_L = 0; i_L < TILES_PER_DIM; i_L++)
        for (int k_L = 0; k_L < TILES_PER_DIM; k_L++)
          for (int sub_c = 0; sub_c < TILE_SIZE; sub_c++) load_data_A[i_L][k_L][sub_c] = rdA[i_L][(k_L*TILE_SIZE+sub_c)*DATA_WIDTH+:DATA_WIDTH];
      for (int k_L = 0; k_L < TILES_PER_DIM; k_L++)
        for (int j_L = 0; j_L < TILES_PER_DIM; j_L++)
          for (int sub_c = 0; sub_c < TILE_SIZE; sub_c++)
            load_data_B[k_L][j_L][sub_c] = rd_cached_q ? rdC_q[k_L][(j_L*TILE_SIZE+sub_c)*DATA_WIDTH+:DATA_WIDTH]
                                                     : rdB[k_L][(j_L*TILE_SIZE+sub_c)*DATA_WIDTH+:DATA_WIDTH];
    end
  end

  always_comb
    for (int p = 0; p < NUM_TILES; p++) sram_addr_bank[p] = sram_addr_agg[p];  // each reducer adds its own bank offset

  // ── L3: the oldest result goes out as BEATS wide beats, one read a cycle while a credit is held past this cycle's put and the read in
  // flight; a read's address is registered, the memory reads the cycle after, the beat is put the cycle after that ──
  // Beat i word k is element k * BEATS + i; packed, it is column k % N of row (k / N) * BEATS + i, so a lane holds a column block.
  credit_counter #(.MAX(RES_MAX), .CRW(RES_CRW)) res_cc (.clk_i(clk_i), .rstn_i(rstn_i), .put_i(res_put), .credit_i(result.credit),
                                                        .has_credit_o(), .count_o(res_cnt));
  assign res_rd = out_full[out_rd] && (int'(pb_idx) < BEATS) && (int'(res_cnt) > int'(res_put) + int'(res_rd_q));
  assign result.put  = res_put;
  assign result.data = {rq_pk_q, rq_last_q, rq_first_q, res_words};
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) begin
      pb_idx     <= '0;
      rq_first   <= 1'b0;
      rq_last    <= 1'b0;
      rq_pk      <= 1'b0;
      res_rd_q   <= 1'b0;
      rq_first_q <= 1'b0;
      rq_last_q  <= 1'b0;
      rq_pk_q    <= 1'b0;
    end else begin
      res_rd_q <= res_rd;
      if (res_rd) begin
        rq_first <= pb_idx == 0;
        rq_last  <= int'(pb_idx) == BEATS - 1;
        rq_pk    <= out_pk[out_rd];
        pb_idx   <= pb_idx + 1'b1;
      end
      if (res_rd_q) begin
        rq_first_q <= rq_first;
        rq_last_q  <= rq_last;
        rq_pk_q    <= rq_pk;
      end
      if (res_put && rq_last_q) pb_idx <= '0;  // reads stopped at the last beat, so this never meets a read
    end
  // The read's result bank and beat a cycle on, at the memory (no reset: read only with res_rd_q, so they load every cycle; res_rd as
  // their enable was the meshes' res_rd_q -> wide_addr_q path at 0.8). MeshOutputBanked finds each lane's word from them.
  logic [RBW-1:0] rd_bank_q;
  logic [$clog2(BEATS + 1)-1:0] rd_beat_q;
  always_ff @(posedge clk_i) {rd_bank_q, rd_beat_q} <= {out_rd, pb_idx};

  // The result memory as one-write, one-read banks (an FPGA RAM or an OpenRAM macro each): lane k reads only its own banks, and the
  // reducers' staggered walks put each step's writes on different banks (MeshOutputBanked).
  MeshOutputBanked #(
      .N(MATRIX_SIZE),
      .T(TILE_SIZE),
      .WIDE(WIDE_READ),
      .RESULT_BANKS(RESULT_BANKS),
      .DATA_WIDTH(RESULT_DATA_WIDTH)
  ) output_mem (
      .clk_i(clk_i),
      .rstn_i(rstn_i),
      .pk_i(out_pk),
      .we_i(sram_we_agg),
      .waddr_i(sram_addr_bank),
      .wdata_i(sram_data_agg),
      .rd_i(res_rd_q),
      .rd_bank_i(rd_bank_q),
      .rd_beat_i(rd_beat_q),
      .wide_data_o(res_words),
      .wide_valid_o(res_put)
  );

  // Every array and reducer runs in lockstep (one commit, one start, one walk length), so the mesh acts on one's status: the AND over all of
  // them, P^2 reducers and P^3 arrays, was the reduce decision's path and grows with N / T. A packed set's column blocks each take their own
  // steps of k, so its arrays are final a block after another: the last tile column's block ends with the last step, so its flags are the AND.
  // a_lockstep checks all of this against every array and reducer.
`ifndef SYNTHESIS
  logic [3:0] red_and, red_or, arr_and, arr_or;
`endif
  assign {reducers_ready, reducers_busy, reducers_read_done, reducers_written} = {r_ready[0][0], r_busy[0][0], r_read_done[0][0], r_written[0][0]};
  assign {arrays_load_ready, arrays_final, arrays_next_final, arrays_busy} = {a_ready[0][TPD-1][0], a_final[0][TPD-1][0], a_next[0][TPD-1][0],
                                                                            a_busy[0][TPD-1][0]};
`ifndef SYNTHESIS
  always_comb begin
    {red_and, arr_and} = '1;
    {red_or, arr_or}   = '0;
    for (int a = 0; a < TILES_PER_DIM; a++)
      for (int b = 0; b < TILES_PER_DIM; b++) begin
        red_and &= {r_ready[a][b], r_busy[a][b], r_read_done[a][b], r_written[a][b]};
        red_or  |= {r_ready[a][b], r_busy[a][b], r_read_done[a][b], r_written[a][b]};
        for (int c = 0; c < (COLLAPSE_K ? 1 : TILES_PER_DIM); c++) begin
          arr_and &= {a_ready[a][b][c], a_final[a][b][c], a_next[a][b][c], a_busy[a][b][c]};
          arr_or  |= {a_ready[a][b][c], a_final[a][b][c], a_next[a][b][c], a_busy[a][b][c]};
        end
      end
  end
  a_lockstep: assert property (@(posedge clk_i) disable iff (!rstn_i) red_and == red_or && arr_and[3] == arr_or[3] && arr_and[0] == arr_or[0] &&
                               arr_and[2:1] == {arrays_final, arrays_next_final})
    else $error("SystolicMesh: a_lockstep: reducers ready/busy/read/written all %b any %b, arrays ready/final/next/busy all %b any %b, acted on %b", red_and,
                red_or, arr_and, arr_or, {arrays_load_ready, arrays_final, arrays_next_final, arrays_busy});
`endif

  generate
    for (i = 0; i < TILES_PER_DIM; i++) begin : ROW
      for (j = 0; j < TILES_PER_DIM; j++) begin : COL

        localparam TILE_IDX = i * TILES_PER_DIM + j;

        AccumulationUnit #(
            .P(RPU + 1),  // the partials and the bias
            .RESULT_BANKS(RESULT_BANKS),
            .N(TILE_SIZE),
            .MATRIX_WIDTH(MATRIX_SIZE),
            .TILE_ROW_OFFSET(i * TILE_SIZE),
            .TILE_COL_OFFSET(j * TILE_SIZE),
            // MeshOutputBanked's stagger: an unpacked walk's rows on by j * R (R = rows a lane holds), a packed walk's columns on by i
            .ROW_SHIFT((j * ((MATRIX_SIZE / WIDE_READ > 1) ? MATRIX_SIZE / WIDE_READ : 1)) % TILE_SIZE),
            .COL_SHIFT(i % TILE_SIZE)
        ) acc_unit (
            .clk_i       (clk_i),
            .pack_i      (red_pk),
            .rstn_i      (rstn_i),
            .start_i     (reduce_start_q),
            .out_bank_i  (out_wr_q),
            .tile_data_i ({t_bias[i][j], t_data[i][j]}),
            .bias_i      (red_bias[j*TILE_SIZE+:TILE_SIZE]),
            .rd_en_o     (t_ren[i][j]),
            .rd_addr_o   (t_addr[i][j]),
            .read_done_o (r_read_done[i][j]),
            .ready_o     (r_ready[i][j]),
            .write_en_o  (sram_we_agg[TILE_IDX]),
            .write_addr_o(sram_addr_agg[TILE_IDX]),
            .write_data_o(sram_data_agg[TILE_IDX]),
            .written_o   (r_written[i][j]),
            .bias_word_o (t_bias[i][j]),
            .busy_o      (r_busy[i][j])
        );

        for (k = 0; k < TILES_PER_DIM; k++) begin : DEPTH
          if (COLLAPSE_K && k > 0) begin : UNUSED
            // Collapsed: only depth slot 0 exists; the rest read as ready, final and idle.
            assign a_ready[i][j][k] = 1'b1;
            assign a_final[i][j][k] = 1'b1;
            assign a_next[i][j][k]  = 1'b1;
            assign a_busy[i][j][k]  = 1'b0;
          end else begin : S
            logic [U-1:0][ACC_DATA_WIDTH-1:0] rd;
            SystolicArray #(
                .N(TILE_SIZE),
                .K(AK),
                .WEST_WORDS(LW),
                .NORTH_WORDS(LW),
                .U(U),
                .BANKS(ACC_BANKS),
                .COL0(COLLAPSE_K ? j * TILE_SIZE : 0),
                // The reducer's walk (its ROW_SHIFT / COL_SHIFT as pixel offsets): the read rings start where it does
                .OFF_U(((j * ((MATRIX_SIZE / WIDE_READ > 1) ? MATRIX_SIZE / WIDE_READ : 1)) % TILE_SIZE) * TILE_SIZE),
                .OFF_P(i % TILE_SIZE)
            ) tile (
                .clk_i(clk_i),
                .rstn_i(rstn_i),
                .west_write_enable_i(load_we_A[i][k]),
                .west_write_data_i(load_data_A[i][k]),
                .north_write_enable_i(load_we_B[k][j]),
                .north_write_data_i(load_data_B[k][j]),
                .commit_i(commit_q),
                .commit_fresh_i(commit_fresh_q),
                .commit_more_i(commit_more_q),
                .commit_pack_i(commit_pack_q),
                .load_ready_o(a_ready[i][j][k]),
                .set_final_o(a_final[i][j][k]),
                .next_final_o(a_next[i][j][k]),
                .read_enable_i(t_ren[i][j]),
                .pack_i(red_pk),
                .read_addr_i(t_addr[i][j]),
                .read_data_o(rd),
                .read_valid_o(),
                .release_i(r_read_done[i][j]),
                .busy_o(a_busy[i][j][k])
            );
            for (genvar u = 0; u < U; u++) begin : PART
              assign t_data[i][j][k*U+u] = rd[u];
            end
          end
        end
      end
    end
  endgenerate

`ifndef SYNTHESIS
  // The accept's terms, registered: sampled assertion values miss a combinational start_accept when the host drives the start at the edge.
  logic sa_q, sa_partial_q, sa_last_partial_q, sa_bias_v_q;  // sa_last_partial_q: last_partial before this accept updated it
  logic sa_cached_q, sa_open_q, sa_last_q;  // a cached set, its region's fill was open, it is marked the fill's last
  logic [2:0] sa_shift_q;
  logic [$clog2(BIAS_Q):0] sa_bq_n_q;
  // Per region: a fill was put and its last set not yet; the put only feeds these checks, the credit needs only the last set.
  logic [1:0] wc_put, wc_open;
  // A staging put, a row write and a cache write, each with its terms, registered for the same reason: a host drives them at the edge too.
  logic sp_q, sp_full_q, rw_q, rw_full_q, wcw_q, wcw_open_q, wcw_hit_q, wcw_aligned_q;
  logic wc_hit;  // the cache write's tile is one a staged set reads
  for (genvar r = 0; r < 2; r++) begin : WC_PUT
    assign wc_put[r] = wc_region[r].put;
  end
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) wc_open <= 2'b00;
    else
      for (int r = 0; r < 2; r++)
        if (wc_put[r]) wc_open[r] <= 1'b1;
        else if (start_accept && stg_cached && stg_last && stg_tile[WCTW-1] == 1'(r)) wc_open[r] <= 1'b0;
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) {sa_q, sa_partial_q, sa_last_partial_q, sa_bias_v_q, sa_shift_q, sa_bq_n_q, sa_cached_q, sa_open_q, sa_last_q} <= '0;
    else {sa_q, sa_partial_q, sa_last_partial_q, sa_bias_v_q, sa_shift_q, sa_bq_n_q, sa_cached_q, sa_open_q, sa_last_q} <=
             {start_accept, stg_partial, last_partial, stg_bias_v, stg_pack, bq_n, stg_cached, wc_open[stg_tile[WCTW-1]], stg_last};
  always_comb begin
    wc_hit = 1'b0;
    for (int b = 0; b < 2; b++)
      if (in_full[b] && in_cached[b] && int'(in_tile[b]) == int'(wc_write_addr_i) / GLOBAL_ELEMENTS) wc_hit = 1'b1;
  end
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) {sp_q, sp_full_q, rw_q, rw_full_q, wcw_q, wcw_open_q, wcw_hit_q, wcw_aligned_q} <= '0;
    else {sp_q, sp_full_q, rw_q, rw_full_q, wcw_q, wcw_open_q, wcw_hit_q, wcw_aligned_q} <=
             {staging.put, in_full[in_wr], west_write_enable_i || north_write_enable_i, in_full[in_wr], wc_write_enable_i,
              wc_open[wc_write_addr_i[WCAW-1]], wc_hit, (int'(wc_write_addr_i) % HOST_WORDS) == 0};
  // Handshake invariants; live only with --assert.
  a_wc_row_aligned: assert property (@(posedge clk_i) disable iff (!rstn_i) wcw_q |-> wcw_aligned_q)
    else $error("SystolicMesh: a cache write address is not a multiple of HOST_WORDS (%0d)", HOST_WORDS);
  a_result_bank_free: assert property (@(posedge clk_i) disable iff (!rstn_i) reduce_start |-> out_state[out_wr] == R_FREE)
    else $error("SystolicMesh: a reduce started into a result bank that is not free");
  a_written_in_order: assert property (@(posedge clk_i) disable iff (!rstn_i) set_done |-> out_state[wr_bank_done] == R_WRITING)
    else $error("SystolicMesh: a set finished writing into a bank that was not being written");
  a_bias_first_pass: assert property (@(posedge clk_i) disable iff (!rstn_i) (sa_q && sa_last_partial_q) |-> !sa_bias_v_q)
    else $error("SystolicMesh: a bias came with a later pass of a sum; it belongs with the first");
  a_bias_queue_room: assert property (@(posedge clk_i) disable iff (!rstn_i) (sa_q && !sa_last_partial_q) |-> sa_bq_n_q < BIAS_Q)
    else $error("SystolicMesh: bias queue overflow");
  logic bq_head_ok;  // every column of the head register is entry bq_rd's (0 for an entry without a bias)
  always_comb begin
    bq_head_ok = 1'b1;
    for (int c = 0; c < MATRIX_SIZE; c++) if (bq_head[c] != (bias_qv[bq_rd] ? bias_q[bq_rd][c] : '0)) bq_head_ok = 1'b0;
  end
  a_bq_head: assert property (@(posedge clk_i) disable iff (!rstn_i) bq_head_ok)
    else $error("SystolicMesh: a_bq_head: the bias queue's head register is not entry %0d", bq_rd);
  logic bq_next_ok;  // the lookahead register is entry bq_rd + 1's, and the pointer copies and every column's ring agree with bq_rd
  always_comb begin
    bq_next_ok = (bq_rd1 == bq_rd + 1'b1) && (bq_rd2 == bq_rd + 2'd2);
    for (int c = 0; c < MATRIX_SIZE; c++) begin
      if (bq_next[c] != (bias_qv[bq_rd1] ? bias_q[bq_rd1][c] : '0)) bq_next_ok = 1'b0;
      if (bq_oh2[c] != (BIAS_Q'(1) << bq_rd2)) bq_next_ok = 1'b0;
    end
  end
  a_bq_next: assert property (@(posedge clk_i) disable iff (!rstn_i) bq_next_ok)
    else $error("SystolicMesh: a_bq_next: the bias queue's lookahead register or its pointers are not entry %0d + 1", bq_rd);
  a_bias_landed: assert property (@(posedge clk_i) disable iff (!rstn_i) reduce_start |-> !(bp_v && bq_wr == bq_rd))
    else $error("SystolicMesh: a_bias_landed: a reduce started on bias queue entry %0d before its registered push landed", bq_rd);
  a_bias_queue_held: assert property (@(posedge clk_i) disable iff (!rstn_i) reduce_start |-> bq_n != 0)
    else $error("SystolicMesh: a reduce started with no bias queued");
  a_wc_bus: assert property (@(posedge clk_i) disable iff (!rstn_i) !(wc_write_enable_i && north_write_enable_i))
    else $error("SystolicMesh: a cache write and a B write share the north bus in one cycle");
  a_wc_fill_open: assert property (@(posedge clk_i) disable iff (!rstn_i) wcw_q |-> wcw_open_q)
    else $error("SystolicMesh: cache write into a region with no open fill (no put on its link, or its last set already put)");
  a_wc_tile_free: assert property (@(posedge clk_i) disable iff (!rstn_i) wcw_q |-> !wcw_hit_q)
    else $error("SystolicMesh: cache write into a tile a staged set still reads");
  a_wc_last_cached: assert property (@(posedge clk_i) disable iff (!rstn_i) (sa_q && sa_last_q) |-> sa_cached_q)
    else $error("SystolicMesh: wc_last on an uncached set: no region is released and its credit never returns");
  a_wc_set_open: assert property (@(posedge clk_i) disable iff (!rstn_i) (sa_q && sa_cached_q) |-> sa_open_q)
    else $error("SystolicMesh: a cached set reads a region with no open fill");
  a_stage_room: assert property (@(posedge clk_i) disable iff (!rstn_i) sp_q |-> !sp_full_q)
    else $error("SystolicMesh: staging put with both banks full, a put without a credit; ignored");
  a_row_room: assert property (@(posedge clk_i) disable iff (!rstn_i) rw_q |-> !rw_full_q)
    else $error("SystolicMesh: row write with no free staging bank, rows without a credit; dropped");
  a_staging_bank_full: assert property (@(posedge clk_i) disable iff (!rstn_i) bcast_release |-> in_full[in_rd])
    else $error("SystolicMesh: BROADCAST copied an empty staging bank");
  for (genvar q = 0; q < TILES_PER_DIM; q++) begin : STG_READ
    a_stg_read_free: assert property (@(posedge clk_i) disable iff (!rstn_i) load_en_q |->
        !(west_wr_q && int'(west_wa_q) / GLOBAL_ELEMENTS == int'(rdA_addr_q[q]) / MATRIX_SIZE) &&
        !(north_wr_q && int'(north_wa_q) / GLOBAL_ELEMENTS == int'(rdB_addr_q[q]) / MATRIX_SIZE))
      else $error("SystolicMesh: a_stg_read_free: a host row lands in the staging half that port %0d still reads", q);
  end
  a_arrays_ready_on_launch: assert property (@(posedge clk_i) disable iff (!rstn_i) (load_we_A != '0) |-> arrays_load_ready)
    else $error("SystolicMesh: broadcast wrote an array whose operand bank was not free");
  a_pack_range: assert property (@(posedge clk_i) disable iff (!rstn_i) sa_q |-> int'(sa_shift_q) < $clog2(MATRIX_SIZE))
    else $error("SystolicMesh: pack shift %0d leaves blocks narrower than 2 of N=%0d", sa_shift_q, MATRIX_SIZE);
  a_pack_collapsed: assert property (@(posedge clk_i) disable iff (!rstn_i) (sa_q && sa_shift_q != 0) |-> COLLAPSE_K != 0)
    else $error("SystolicMesh: a packed set on the collapse-k 0 mesh");
  a_pack_one_pass: assert property (@(posedge clk_i) disable iff (!rstn_i)
                                    (sa_q && sa_shift_q != 0) |-> (!sa_partial_q && !sa_last_partial_q))
    else $error("SystolicMesh: a packed set is part of an accumulated sum");
  a_wide_packed: assert property (@(posedge clk_i) disable iff (!rstn_i) (res_rd && out_pk[out_rd]) |-> (WIDE_READ % MATRIX_SIZE == 0))
    else $error("SystolicMesh: a packed result's push needs N (%0d) to divide WIDE_READ (%0d)", MATRIX_SIZE, WIDE_READ);
`ifdef ASSERT_SELFTEST
  a_selftest: assert property (@(posedge clk_i) disable iff (!rstn_i) 1'b0)
    else $error("SystolicMesh: assertion self-test fired, so assertions are live");
`endif
`endif

endmodule
