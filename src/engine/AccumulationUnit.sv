`timescale 1ns / 100ps

// Reduces the P partial sums of every pixel of one output tile and writes the tile to the mesh SRAM.
// Every cycle it reads one pixel's P partials (U per array, from every depth slice) and sums them in a log2(P) adder tree.
// A new set may start as soon as the last pixel of the previous one has been read; each write carries its own result bank.
module AccumulationUnit #(
    parameter P = 8,
    parameter N = 4,
    parameter MATRIX_WIDTH = 32,
    parameter TILE_ROW_OFFSET = 0,
    parameter TILE_COL_OFFSET = 0,
    parameter RESULT_BANKS = 2,
    // The staggered walk (MeshOutputBanked): the plain row-major order rotated to start at pixel ROW_SHIFT * N (an unpacked set) or
    // COL_SHIFT (a packed set), so the reducers' writes of one step land in different result-memory banks; a rotation, so the arrays'
    // one-hot read rings (SystolicArray) still step a place per read. 0, 0: the plain walk.
    parameter int ROW_SHIFT = 0,
    parameter int COL_SHIFT = 0,
    parameter RBW = (RESULT_BANKS > 1) ? $clog2(RESULT_BANKS) : 1
) (
    input logic clk_i,
    input logic rstn_i,
    input logic start_i,  // read the arrays' oldest final set now
    input logic [RBW-1:0] out_bank_i,  // result bank this set is written to
    input logic pack_i,  // at start: the set is packed (its walk shifts columns, not rows)
    input logic [P-1:0][sienna_fmt_pkg::ACC_DATA_WIDTH-1:0] tile_data_i,  // partials, bias and the tree: the accumulator's width
    input logic [N-1:0][sienna_fmt_pkg::ACC_DATA_WIDTH-1:0] bias_i,  // at start: the set's bias for this tile's N columns, zero for none
    output logic [sienna_fmt_pkg::ACC_DATA_WIDTH-1:0] bias_word_o,  // bias of the pixel read last cycle, one of the P inputs
    output logic rd_en_o,
    output logic [$clog2(N*N)-1:0] rd_addr_o,
    output logic read_done_o,  // one cycle: the last pixel was read, the arrays may release the set
    output logic ready_o,  // not reading; a start is taken
    output logic write_en_o,
    output logic [31:0] write_addr_o,  // includes the result bank offset
    output logic [sienna_fmt_pkg::RESULT_DATA_WIDTH-1:0] write_data_o,  // the result word: narrowed where it is narrower than the sum
    output logic written_o,  // one cycle: the last pixel of a set was written
    output logic busy_o  // reading, or pixels still in the tree
);
  localparam int PIXELS = N * N;
  localparam int PW = (PIXELS > 1) ? $clog2(PIXELS) : 1;
  localparam int ACC_DATA_WIDTH = sienna_fmt_pkg::ACC_DATA_WIDTH;
  localparam int RESULT_DATA_WIDTH = sienna_fmt_pkg::RESULT_DATA_WIDTH;
  localparam int ADD_LAT = sienna_fmt_pkg::ADD_LATENCY;  // fmt_add MESH: valid_i at t, done_o at t+ADD_LAT
  localparam int LEVELS = $clog2(P);  // adder levels; 0 when there is one partial
  localparam int RD_LAT = (PW <= 6) ? 1 : (PW + 5) / 6;  // the arrays' read: one cycle per 64:1 select stage (SystolicArray's RD_LAT, the same rule)
  localparam int BD = (RD_LAT > 1) ? RD_LAT - 1 : 1;  // the bias word's extra delay stages
  localparam int LAT = RD_LAT + LEVELS * ADD_LAT;  // read issue to tree output
  localparam int BANK_OFFSET = MATRIX_WIDTH * MATRIX_WIDTH;

  // Entries at tree level l: level 0 holds the P partials.
  function automatic int width_at(input int l);
    return (P + (1 << l) - 1) >> l;
  endfunction

  logic reading;
  logic [PW-1:0] rd_idx;  // the walk's step
  logic rd_pk;  // the set's packing, for its walk
  logic [PW-1:0] rd_pix;  // the pixel the step reads: row-major index in the tile
  logic [RBW-1:0] rd_bank;
  logic [N-1:0][ACC_DATA_WIDTH-1:0] rd_bias;  // the set's biases, rotated a word per read: rd_bias[0] is the pixel's (rd_bias[rd_idx % N] was
                                             // an N:1 word select on a stepping counter, the int8 N16 T2 mesh's 0.869 ns at 0.8)
  // Pixel index and result bank travel beside the data, LAT cycles from read to write.
  logic          tag_v   [LAT];
  logic          tag_last[LAT];  // the walk's last step (its pixel is not PIXELS - 1 under a staggered walk)
  logic [PW-1:0] tag_idx [LAT];
  logic [RBW-1:0] tag_bank[LAT];
  // The tree: level 0 holds the P partials, one cycle behind the read.
  logic [ACC_DATA_WIDTH-1:0] lvl_d[LEVELS+1][P];
  logic                  lvl_v[LEVELS+1];
  // The pixel and bank the tree's output belongs to.
  logic [PW-1:0] w_idx;
  logic [RBW-1:0] w_bank;
  logic in_tree;
  logic [ACC_DATA_WIDTH-1:0] bias_word_d[BD];  // RD_LAT > 1: the bias word delayed RD_LAT - 1 cycles, so it meets its pixel's partials

  assign ready_o   = !reading || read_done_o;  // the next set may start as the last pixel is read
  assign rd_en_o   = reading;
  // Step s -> pixel (s + OFF) mod N*N, OFF = ROW_SHIFT * N unpacked, COL_SHIFT packed (N here is the tile's side). The column still steps
  // by one each read, so the bias rotation below holds for both, started at OFF's column.
  localparam int OFF_U = (ROW_SHIFT % N) * N, OFF_P = COL_SHIFT % N;
  assign rd_pix = PW'((int'(rd_idx) + (rd_pk ? OFF_P : OFF_U)) % PIXELS);
  assign rd_addr_o = rd_pix;
  assign read_done_o = reading && (rd_idx == PW'(PIXELS - 1));

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      reading <= 1'b0;
      rd_idx  <= '0;
      rd_bank <= '0;
      rd_pk   <= 1'b0;
    end else if (start_i && ready_o) begin
      reading <= 1'b1;
      rd_idx  <= '0;
      rd_bank <= out_bank_i;
      rd_pk   <= pack_i;
      // A packed walk starts each row at column COL_SHIFT: the biases rotated that far, so rd_bias[0] is the first pixel's.
      for (int c = 0; c < N; c++) rd_bias[c] <= (pack_i && OFF_P != 0) ? bias_i[(c + OFF_P) % N] : bias_i[c];
    end else if (reading) begin
      if (rd_idx == PW'(PIXELS - 1)) reading <= 1'b0;
      else rd_idx <= rd_idx + 1'b1;
      rd_bias <= {rd_bias[0], rd_bias[N-1:1]};  // the next pixel's bias into slot 0
    end
  end

  // The bias word joins the tree with the pixel's partials, which arrive one cycle after the read.
  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      bias_word_o <= '0;
      for (int s = 0; s < BD; s++) bias_word_d[s] <= '0;
    end else begin
      bias_word_d[0] <= rd_bias[0];
      for (int s = 1; s < BD; s++) bias_word_d[s] <= bias_word_d[s-1];
      bias_word_o <= (RD_LAT > 1) ? bias_word_d[BD-1] : rd_bias[0];
    end
  end
`ifndef SYNTHESIS
  // The rotated word is the select it replaced on every reading cycle (idle cycles' bias words are not read).
  logic [N-1:0][ACC_DATA_WIDTH-1:0] rd_bias_ref;
  always_ff @(posedge clk_i) if (start_i && ready_o) rd_bias_ref <= bias_i;
  a_bias_rot: assert property (@(posedge clk_i) disable iff (!rstn_i) reading |-> rd_bias[0] == rd_bias_ref[int'(rd_pix) % N])
    else $error("AccumulationUnit: a_bias_rot: the rotated bias %h is not the pixel %0d's %h", rd_bias[0], rd_pix, rd_bias_ref[int'(rd_pix) % N]);
`endif

  // Pixel index and result bank travel beside the data, LAT cycles from read to write.
  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      for (int s = 0; s < LAT; s++) begin
        tag_v[s]    <= 1'b0;
        tag_last[s] <= 1'b0;
        tag_idx[s]  <= '0;
        tag_bank[s] <= '0;
      end
    end else begin
      tag_v[0]    <= reading;
      tag_last[0] <= reading && (rd_idx == PW'(PIXELS - 1));
      tag_idx[0]  <= rd_pix;  // the pixel, so the write lands at its own element
      tag_bank[0] <= rd_bank;
      for (int s = 1; s < LAT; s++) begin
        tag_v[s]    <= tag_v[s-1];
        tag_last[s] <= tag_last[s-1];
        tag_idx[s]  <= tag_idx[s-1];
        tag_bank[s] <= tag_bank[s-1];
      end
    end
  end

  // A read issued at cycle t presents its data at t+RD_LAT, so level 0 is valid RD_LAT cycles behind.
  assign lvl_v[0] = tag_v[RD_LAT-1];
  for (genvar k = 0; k < P; k++) begin : L0
    assign lvl_d[0][k] = tile_data_i[k];
  end

  for (genvar l = 0; l < LEVELS; l++) begin : LVL
    localparam int IN_W = width_at(l);
    localparam int NXT_W = width_at(l + 1);
    logic [NXT_W-1:0] done_bits;
    for (genvar m = 0; m < NXT_W; m++) begin : NODE
      if (2 * m + 1 < IN_W) begin : ADD
        fmt_add #(.DATA_WIDTH(ACC_DATA_WIDTH), .MESH(1'b1)) adder (.clk_i(clk_i), .rstn_i(rstn_i), .valid_i(lvl_v[l]), .a_i(lvl_d[l][2*m]),
            .b_i(lvl_d[l][2*m+1]), .sum_o(lvl_d[l+1][m]), .done_o(done_bits[m]));  // the accumulator add: fp32 in floats, int32 in int8
      end else begin : PASS
        // An odd entry out: delay it by the adder latency so it stays aligned with its level.
        logic [ACC_DATA_WIDTH-1:0] dly[ADD_LAT];
        logic                  vdly[ADD_LAT];
        always_ff @(posedge clk_i or negedge rstn_i) begin
          if (!rstn_i) begin
            for (int s = 0; s < ADD_LAT; s++) begin
              dly[s]  <= '0;
              vdly[s] <= 1'b0;
            end
          end else begin
            dly[0]  <= lvl_d[l][2*m];
            vdly[0] <= lvl_v[l];
            for (int s = 1; s < ADD_LAT; s++) begin
              dly[s]  <= dly[s-1];
              vdly[s] <= vdly[s-1];
            end
          end
        end
        assign lvl_d[l+1][m] = dly[ADD_LAT-1];
        assign done_bits[m]  = vdly[ADD_LAT-1];
      end
    end
    for (genvar m = NXT_W; m < P; m++) begin : UNUSED
      assign lvl_d[l+1][m] = '0;
    end
    assign lvl_v[l+1] = done_bits[0];
  end

  assign w_idx  = tag_idx[LAT-1];
  assign w_bank = tag_bank[LAT-1];

  assign write_en_o   = lvl_v[LEVELS];
  if (RESULT_DATA_WIDTH != ACC_DATA_WIDTH) begin : G_NARROW  // a narrower result: each fp32 sum rounded once, to nearest even (bf16)
    fp32ToBf16 NARROW (.fp32_i(lvl_d[LEVELS][0]), .bf16_o(write_data_o));
  end else begin : G_SAME  // the result is the sum itself
    assign write_data_o = lvl_d[LEVELS][0];
  end
  assign write_addr_o = int'(w_bank) * BANK_OFFSET +
                        ((TILE_ROW_OFFSET + int'(w_idx) / N) * MATRIX_WIDTH) + (TILE_COL_OFFSET + int'(w_idx) % N);
  assign written_o    = write_en_o && tag_last[LAT-1];

  always_comb begin
    in_tree = 1'b0;
    for (int s = 0; s < LAT; s++) in_tree |= tag_v[s];
  end
  assign busy_o = reading || in_tree;

`ifndef SYNTHESIS
  a_tag_aligned: assert property (@(posedge clk_i) disable iff (!rstn_i) lvl_v[LEVELS] == tag_v[LAT-1])
    else $error("AccumulationUnit: tree output and its pixel tag are out of step");
`endif

endmodule
