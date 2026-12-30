`timescale 1ns / 100ps

// Pipelined N x N output-stationary tile: C = A * B with A N x K and B K x N, sets back to back.
// Two operand banks let the next set load while one feeds; sets feed with no gap, and each keeps its partials in its own PE bank.
module SystolicArray #(
    parameter int N           = 4,
    parameter int K           = N,  // depth of the product; N for a square tile
    parameter int WEST_WORDS  = K,  // A words per write: one row of A
    parameter int NORTH_WORDS = N,  // B words per write: one row of B
    parameter int BANKS       = 3,  // sets whose partials the PEs hold at once
    parameter int U           = (K < fmt_pkg::ADD_LATENCY + 1) ? K : fmt_pkg::ADD_LATENCY + 1,  // partial sums per pixel, combined by the reader
    parameter int COL0        = 0,  // mesh column of this tile's column 0, for packed blocks
    // The reducer's walk starts at pixel OFF_U (an unpacked set) or OFF_P (a packed one) and steps a pixel per read, wrapping
    // (AccumulationUnit's rotation for MeshOutputBanked): the read rings idle at the next set's start. 0, 0: the plain walk.
    parameter int OFF_U       = 0,
    parameter int OFF_P       = 0
) (
    input logic clk_i,
    input logic rstn_i,

    input logic                                   north_write_enable_i,
    input logic [NORTH_WORDS-1:0][fmt_pkg::DATA_WIDTH-1:0] north_write_data_i,
    input logic                                   west_write_enable_i,
    input logic [ WEST_WORDS-1:0][fmt_pkg::DATA_WIDTH-1:0] west_write_data_i,
    input logic                                   commit_i,      // the operands just written form a pass: queue it
    input logic                                   commit_fresh_i,  // with commit_i: the pass starts a set
    input logic                                   commit_more_i,   // with commit_i: another pass of the same set follows
    input logic [2:0]                             commit_pack_i,   // with commit_i: the pass's pack shift
    output logic                                  load_ready_o,  // an operand bank is free, or will be by LOAD_LEAD cycles on: a load's first write lands then at the soonest

    output logic                               set_final_o,    // the oldest unread set is final in every PE
    output logic                               next_final_o,   // so is the one after it, for a reader about to release
    input  logic                               read_enable_i,
    input  logic                               pack_i,  // the next set the reducer reads is packed (its walk starts at OFF_P)
    input  logic [          $clog2(N*N)-1:0]   read_addr_i,
    output logic [U-1:0][fmt_pkg::ACC_DATA_WIDTH-1:0] read_data_o,    // the pixel's U partial sums, RD_LAT cycles later (one per select stage)
    output logic                               read_valid_o,
    input  logic                               release_i,      // the reader is done with the oldest final set
    output logic                               busy_o          // a set is loaded, feeding or unread
);
  localparam int DATA_WIDTH = fmt_pkg::DATA_WIDTH;  // operands
  localparam int ACC_DATA_WIDTH = fmt_pkg::ACC_DATA_WIDTH;  // partial sums
  localparam int AD = N * K;  // A and B each hold N*K words per bank
  localparam int BW = (BANKS > 1) ? $clog2(BANKS) : 1;
  localparam int RPW = $clog2(N * N);  // a pixel address
  localparam int RSEL = 5;  // address bits a read stage selects on: at most a 32:1 select per register. The first stage also has each PE's own
                            // bank select in front, and 64 pixels behind it in one cycle were int8 N8 T8's 0.851 ns at 0.8 (rd_bank -> read_data_o)
  localparam int RD_LAT = (RPW <= RSEL) ? 1 : (RPW + RSEL - 1) / RSEL;  // the read: one cycle per stage (AccumulationUnit's RD_LAT, the same rule)
  localparam int LS = (RD_LAT > 1) ? RD_LAT - 2 : 0;  // the last tree stage before read_data_o
  localparam int RG = (N * N + (1 << RSEL) - 1) >> RSEL;  // registers in the first stage, one per group of 2^RSEL pixels
  localparam int KW = (K > 1) ? $clog2(K) : 1;
  localparam int BB = NORTH_WORDS / N;  // B's words a column bank takes per write
  localparam int BBW = (BB > 1) ? $clog2(BB) : 1;
  localparam int BD = 2 * K / BB;  // a column bank's rows
  localparam int BAW = (BD > 1) ? $clog2(BD) : 1;
  // A continuing pass reads the slots its set's previous pass wrote: with K < S a PE reuses each slot every pass, so the pass waits S cycles.
  localparam int S = fmt_pkg::ADD_LATENCY + 1;  // a PE slot is ready S cycles after its add issues
  localparam int GW = $clog2(S + 1);

  // Operand buffers (two each, lb written, cmd_ob read): A row-major (A[r][kk]), B row-major (B[kk][c]), loaded WEST_WORDS / NORTH_WORDS
  // words a cycle. Row r's feed reads A's word (r, kk) and B's word (kk, r), so each is banked by the row that reads it: one write and
  // one read port per bank (FPGA RAM or an SRAM macro, for any N, K and load width). A write is one whole row of A (WEST_WORDS = K): bank r
  // holds row r, a K-word row per operand buffer. A write of B is BB = NORTH_WORDS / N of its rows: column bank c takes its BB words, one
  // row of the bank, 2K / BB rows deep. The read takes a bank row; the word in it is picked by the column index registered beside it.
  logic [$clog2(AD):0] wa, wb;
  logic [N-1:0][DATA_WIDTH-1:0] am_rdata, bm_rdata;
  logic lb;  // bank being written
  logic fb;  // oldest queued bank, next to feed
  logic [1:0] ob_full;  // committed, not yet fed out
  logic [1:0] ob_held;  // ob_full for the loader: set with it, cleared as row LEAD_ROW takes the bank's last command, up to LOAD_LEAD cycles sooner
  logic [1:0] ob_fresh, ob_more;  // per operand bank: the pass's flags
  logic [2:0] ob_pack[2];  // per operand bank: the pass's pack shift
  // Feed commands: row 0 and column 0 see the command now; row r and column c see it r and c cycles later.
  logic          cmd_v [N];
  logic [KW-1:0] cmd_kk[N];
  logic          cmd_ob[N];
  logic          cmd_f [N];
  logic          cmd_m [N];
  logic [2:0]    cmd_p [N];
  logic feeding;
  logic [KW-1:0] kk;
  logic ob_cur;
  logic [BW-1:0] ab_next;  // accumulator bank the next set lands in, as the PEs count it
  logic [BANKS-1:0] ab_busy;  // a set was fed into the bank and not yet released
  logic launch;  // a queued set starts feeding this cycle
  logic spaced;  // a continuing pass may launch now
  // Skewed feed registers.
  logic [DATA_WIDTH-1:0] a_feed[N], b_feed[N];
  logic v_feed[N], f_feed[N], m_feed[N];
  logic [2:0] p_feed[N];
  // The PE grid.
  logic [DATA_WIDTH-1:0] a_w[N][N+1];  // a_w[r][c] enters PE(r,c) from the west
  logic [DATA_WIDTH-1:0] b_n[N+1][N];  // b_n[r][c] enters PE(r,c) from the north
  logic v_w[N][N+1], f_w[N][N+1], m_w[N][N+1];  // valid and pass flags travel east with A
  logic [2:0] p_w[N][N+1];  // pack shift travels east with A
  logic [U-1:0][ACC_DATA_WIDTH-1:0] part[N][N];
  logic [N*N-1:0] rd_oh1;  // RD_LAT == 1: the read position, one-hot (G_FLAT_RD)
  // RD_LAT > 1: the read as a tree, each stage a <= 2^RSEL:1 select into registers (one 256:1 select in a cycle was the T16 meshes' 1.054-1.104 ns,
  // acc_unit rd_idx -> tile read_data_o): stage k holds one word per 2^(RSEL*(k+1)) pixels, beside the address and valid a stage on.
  logic [U-1:0][ACC_DATA_WIDTH-1:0] rd_st[LS+1][RG];
  logic [RPW-1:0]                   rd_sa[LS+1];
  logic                             rd_sv[LS+1];
  logic [BANKS-1:0] pe_final[N*N];
  // The reader's bank, and per bank, registered, whether its set is final in every PE.
  logic [BW-1:0] rb;  // oldest unread accumulator bank
  logic [BW-1:0] rb_n;
  logic [BANKS-1:0] bank_final_c, bank_final;

`ifndef SYNTHESIS  // parameter checks; synthesis tools ignore or reject initial blocks
  initial begin
    if ((AD % WEST_WORDS) != 0 || (AD % NORTH_WORDS) != 0)
      $error("SystolicArray: write widths %0d/%0d must divide %0d", WEST_WORDS, NORTH_WORDS, AD);
    if (WEST_WORDS != K || NORTH_WORDS % N != 0 || K % (NORTH_WORDS / N) != 0)
      $error("SystolicArray: the operand banks need WEST_WORDS = K (%0d, %0d) and NORTH_WORDS a multiple of N (%0d, %0d) dividing K*N",
             WEST_WORDS, K, NORTH_WORDS, N);
  end
  // the PEs' slot count: fewer slots reuse one within a pass before its add lands, and the spacing below assumes U = K under S
  initial if (U != ((K < S) ? K : S)) $error("SystolicArray: U=%0d must be min(K=%0d, %0d)", U, K, S);
`endif

  // The loader sees a bank free ahead of its last read, as a load's first write is LOAD_LEAD cycles behind its launch (the mesh: the launch, the
  // cache's read, its register). The last row's last command clears ob_full; row N - 1 - LOAD_LEAD has it LOAD_LEAD cycles before (row 0 in an
  // array too small for that). a_write_free checks no write lands in a bank still held.
  localparam int LOAD_LEAD = 3;
  localparam int LEAD_ROW  = (N - 1 > LOAD_LEAD) ? N - 1 - LOAD_LEAD : 0;
  assign load_ready_o = !ob_held[lb];

  if (K < S) begin : G_SPACE
    logic [GW-1:0] since;  // cycles since the last launch, saturating at S
    always_ff @(posedge clk_i or negedge rstn_i)
      if (!rstn_i) since <= GW'(S);
      else if (launch) since <= GW'(1);
      else if (int'(since) < S) since <= since + 1'b1;
    assign spaced = ob_fresh[fb] || (int'(since) >= S);
  end else begin : G_NO_SPACE  // a pass is at least S cycles long, so back-to-back passes are already S apart
    assign spaced = 1'b1;
  end

  // A pass that starts a set needs a free partial-sum bank; a continuing pass adds into the one its set holds, once it is spaced.
  assign launch = ob_full[fb] && (!ob_fresh[fb] || !ab_busy[ab_next]) && (!feeding || kk == KW'(K - 1)) && spaced;

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      wa      <= '0;
      wb      <= '0;
      lb      <= 1'b0;
      fb      <= 1'b0;
      ob_full <= '0;
      ob_held <= '0;
      ob_fresh <= '0;
      ob_more <= '0;
      ob_pack[0] <= '0;
      ob_pack[1] <= '0;
      feeding <= 1'b0;
      kk      <= '0;
      ob_cur  <= 1'b0;
      ab_next <= '0;
      for (int r = 0; r < N; r++) begin
        cmd_v[r]  <= 1'b0;
        cmd_kk[r] <= '0;
        cmd_ob[r] <= 1'b0;
        cmd_f[r]  <= 1'b0;
        cmd_m[r]  <= 1'b0;
        cmd_p[r]  <= '0;
      end
    end else begin
      if (west_write_enable_i && wa < AD) wa <= wa + WEST_WORDS;  // the words land in a_mem below
      if (north_write_enable_i && wb < AD) wb <= wb + NORTH_WORDS;
      if (commit_i) begin
        ob_full[lb] <= 1'b1;
        ob_held[lb] <= 1'b1;
        ob_fresh[lb] <= commit_fresh_i;
        ob_more[lb] <= commit_more_i;
        ob_pack[lb] <= commit_pack_i;
        lb <= ~lb;
        wa <= '0;
        wb <= '0;
      end

      // Row 0 walks kk through the set; a queued set follows the last kk with no gap.
      if (launch) begin
        feeding <= 1'b1;
        kk      <= '0;
        ob_cur  <= fb;
        fb      <= ~fb;
        if (!ob_more[fb]) ab_next <= (ab_next == BW'(BANKS - 1)) ? '0 : ab_next + 1'b1;  // the set's last pass
      end else if (feeding) begin
        if (kk == KW'(K - 1)) feeding <= 1'b0;
        else kk <= kk + 1'b1;
      end
      cmd_v[0]  <= launch || (feeding && kk != KW'(K - 1));
      cmd_kk[0] <= launch ? '0 : kk + 1'b1;
      cmd_ob[0] <= launch ? fb : ob_cur;
      cmd_f[0]  <= launch ? ob_fresh[fb] : ob_fresh[ob_cur];
      cmd_m[0]  <= launch ? ob_more[fb] : ob_more[ob_cur];
      cmd_p[0]  <= launch ? ob_pack[fb] : ob_pack[ob_cur];
      for (int r = 1; r < N; r++) begin
        cmd_v[r]  <= cmd_v[r-1];
        cmd_kk[r] <= cmd_kk[r-1];
        cmd_ob[r] <= cmd_ob[r-1];
        cmd_f[r]  <= cmd_f[r-1];
        cmd_m[r]  <= cmd_m[r-1];
        cmd_p[r]  <= cmd_p[r-1];
      end
      // The bank is free once the last row and column have taken their last operand.
      if (cmd_v[N-1] && cmd_kk[N-1] == KW'(K - 1)) ob_full[cmd_ob[N-1]] <= 1'b0;
      if (cmd_v[LEAD_ROW] && cmd_kk[LEAD_ROW] == KW'(K - 1)) ob_held[cmd_ob[LEAD_ROW]] <= 1'b0;
    end
  end

  // ── Skewed feed registers ─────────────────────────────────────────────
  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      for (int r = 0; r < N; r++) begin
        v_feed[r] <= 1'b0;
        f_feed[r] <= 1'b0;
        m_feed[r] <= 1'b0;
        p_feed[r] <= '0;
      end
    end else begin
      for (int r = 0; r < N; r++) begin
        v_feed[r] <= cmd_v[r];
        f_feed[r] <= cmd_f[r];
        m_feed[r] <= cmd_m[r];
        p_feed[r] <= cmd_p[r];
      end
    end
  end
  // The feed words: a_mem and b_mem read synchronously on cmd_v (an SRAM's read), so their registered words come with v_feed, the
  // cycle the combinational read's register gave them (step C of the memory plan: no latency change).
  always_comb
    for (int r = 0; r < N; r++) begin
      a_feed[r] = v_feed[r] ? am_rdata[r] : '0;
      b_feed[r] = v_feed[r] ? bm_rdata[r] : '0;  // column r of B
    end
  logic [N-1:0] feed_re;  // row r reads on its command
  always_comb for (int r = 0; r < N; r++) feed_re[r] = cmd_v[r];
  for (genvar r = 0; r < N; r++) begin : G_OPB
    // A: row r's bank, written when the load reaches row r (wa / K), read at the command's operand buffer.
    logic a_we;
    logic [K-1:0][DATA_WIDTH-1:0] a_row;  // the bank row read, all of A's row r
    logic [KW-1:0] a_sel;  // its word: the column index read with it
    assign a_we = west_write_enable_i && wa < AD && int'(wa) / K == r;
    ram_mwnr #(.DEPTH(2), .WIDTH(K * DATA_WIDTH), .NW(1), .NR(1), .SYNC_READ(1'b1)) a_bank (
        .clk_i(clk_i), .we_i(a_we), .waddr_i(lb), .wmask_i('1), .wdata_i(west_write_data_i), .re_i(feed_re[r]), .raddr_i(cmd_ob[r]),
        .rdata_o(a_row));
    // B: column r's bank; a write gives it B's words (kk, r) for the BB rows kk the write holds, at bank row lb * (K / BB) + kk / BB.
    logic [BB-1:0][DATA_WIDTH-1:0] b_wd, b_row;
    logic [BBW-1:0] b_sel;
    for (genvar j = 0; j < BB; j++) begin : G_BW
      assign b_wd[j] = north_write_data_i[j * N + r];
    end
    ram_mwnr #(.DEPTH(BD), .WIDTH(BB * DATA_WIDTH), .NW(1), .NR(1), .SYNC_READ(1'b1)) b_bank (
        .clk_i(clk_i), .we_i(north_write_enable_i && wb < AD), .waddr_i(BAW'(int'(lb) * (K / BB) + int'(wb) / NORTH_WORDS)), .wmask_i('1),
        .wdata_i(b_wd), .re_i(feed_re[r]), .raddr_i(BAW'(int'(cmd_ob[r]) * (K / BB) + int'(cmd_kk[r]) / BB)), .rdata_o(b_row));
    always_ff @(posedge clk_i)  // no reset: read only with the rows, which a feed loads alike
      if (feed_re[r]) begin
        a_sel <= cmd_kk[r];
        b_sel <= BBW'(int'(cmd_kk[r]) % BB);
      end
    assign am_rdata[r] = a_row[a_sel];
    assign bm_rdata[r] = b_row[b_sel];
  end

  // ── PE grid ───────────────────────────────────────────────────────────
  for (genvar r = 0; r < N; r++) begin : FEED
    assign a_w[r][0] = a_feed[r];
    assign v_w[r][0] = v_feed[r];
    assign f_w[r][0] = f_feed[r];
    assign m_w[r][0] = m_feed[r];
    assign p_w[r][0] = p_feed[r];
    assign b_n[0][r] = b_feed[r];
  end

  for (genvar r = 0; r < N; r++) begin : ROW
    for (genvar c = 0; c < N; c++) begin : COL
      ProcessingElement #(
          .K         (K),
          .BANKS     (BANKS),
          .U         (U),
          .BW        (BW),
          .COL       (COL0 + c)
      ) pe (
          .clk_i    (clk_i),
          .rstn_i   (rstn_i),
          .a_i      (a_w[r][c]),
          .b_i      (b_n[r][c]),
          .v_i      (v_w[r][c]),
          .fresh_i  (f_w[r][c]),
          .more_i   (m_w[r][c]),
          .a_o      (a_w[r][c+1]),
          .b_o      (b_n[r+1][c]),
          .v_o      (v_w[r][c+1]),
          .fresh_o  (f_w[r][c+1]),
          .more_o   (m_w[r][c+1]),
          .pack_i   (p_w[r][c]),
          .pack_o   (p_w[r][c+1]),
          .partial_o(part[r][c]),
          .release_i(release_i),
          .final_o  (pe_final[r*N+c])
      );
    end
  end

  // Per bank, registered: the set in it is final in every PE (one cycle after the last PE's final_o; cleared with the release). The AND
  // over N*N PEs then ends in a flop instead of running on into the mesh's reducer start, and the bank select picks a flop, not a tree.
  assign rb_n = (rb == BW'(BANKS - 1)) ? '0 : rb + 1'b1;
  always_comb
    for (int b = 0; b < BANKS; b++) begin
      bank_final_c[b] = ab_busy[b];
      for (int p = 0; p < N * N; p++) bank_final_c[b] &= pe_final[p][b];
    end
  assign set_final_o  = bank_final[rb];
  assign next_final_o = bank_final[rb_n];

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      ab_busy      <= '0;
      bank_final   <= '0;
      rb           <= '0;
      read_data_o  <= '0;
      read_valid_o <= 1'b0;
    end else begin
      if (launch && ob_fresh[fb]) ab_busy[ab_next] <= 1'b1;
      bank_final <= bank_final_c;
      if (release_i) begin
        ab_busy[rb] <= 1'b0;
        bank_final[rb] <= 1'b0;
        rb <= (rb == BW'(BANKS - 1)) ? '0 : rb + 1'b1;
      end
      if (RD_LAT == 1) begin
        read_valid_o <= read_enable_i;
        if (read_enable_i) begin
          automatic logic [U-1:0][ACC_DATA_WIDTH-1:0] w;  // the pixel's word: an AND-OR on the one-hot read position
          w = '0;
          for (int i = 0; i < N * N; i++) w |= {(U * ACC_DATA_WIDTH){rd_oh1[i]}} & part[i/N][i%N];
          read_data_o <= w;
        end
      end else begin
        read_valid_o <= rd_sv[LS];
        if (rd_sv[LS]) read_data_o <= rd_st[LS][int'(rd_sa[LS]) >> (RSEL * (LS + 1))];
      end
    end
  end
  // RD_LAT == 1: the read position held decoded, a one-hot ring over the tile's pixels (the reducer reads them in order from its walk's
  // start, OFF_U or OFF_P, wrapping), so no decode of read_addr_i sits in front of the N*N:1 select (the reducer's rd_idx into a
  // 64:1 select was int8 N16 T8's and N8 T8's 0.87-0.91 at 4200cb3, rd_idx -> tile/read_data_o).
  if (RD_LAT == 1) begin : G_FLAT_RD
    always_ff @(posedge clk_i or negedge rstn_i)
      if (!rstn_i) rd_oh1 <= (N * N)'(1);
      else rd_oh1 <= read_enable_i ? {rd_oh1[N*N-2:0], rd_oh1[N*N-1]} : (N * N)'(1) << (pack_i ? OFF_P : OFF_U);
`ifndef SYNTHESIS
    a_rd_oh1: assert property (@(posedge clk_i) disable iff (!rstn_i) read_enable_i |-> rd_oh1 == ((N * N)'(1) << read_addr_i))
      else $error("SystolicArray: a_rd_oh1: the one-hot read position %h is not pixel %0d", rd_oh1, read_addr_i);
`endif
  end else begin : G_TREE_RD
    assign rd_oh1 = '0;
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_oh1;
    assign unused_oh1 = ^rd_oh1;
    /* verilator lint_on UNUSEDSIGNAL */
  end
  // RD_LAT > 1: stage 0 selects within each group of 2^RSEL pixels on the address' low RSEL bits, each later stage within groups of 2^RSEL
  // of the stage before on the next RSEL, and read_data_o picks among the last stage's words (at 64 pixels: two groups, then the half).
  if (RD_LAT > 1) begin : G_TREE
    // The read address as this tile's own register: the reducer reads 0 .. N*N - 1 in order, back to back or after a pause from 0, so a
    // counter here equals read_addr_i on every read (a_rd_loc) and the stage-0 selects fan out from inside the tile (the reducer's rd_idx
    // into every group register of the tiles it reads was the T16 meshes' 0.99-1.01 ns at 0.8).
    // One copy per group of pixels (rd_loc_g), each driving only its group's select: one counter for the whole tile still fanned out
    // to every group register (tile rd_loc -> rd_st, int8 N16 T16 0.947 at 0.8). The copies are equal by construction; the flow keeps them
    // apart (no register merging on rd_loc_g), else they fold back into one.
    // Each group's stage-0 select held decoded: a one-hot ring of GW (rd_oh_g), rotated a place per read and back to pixel 0 between
    // reads, as the address counts. Each bit picks one word (fanout one word wide) and an OR tree takes the group's word: no RSEL-bit
    // decode into a GW:1 select (each copy's decode and its fanout to every select were fp32 / bf16 N16 T16's 0.94 at 4200cb3,
    // rd_loc_g -> rd_st). The rings are equal by construction; the flow keeps them apart (no register merging on rd_oh_g).
    localparam int GW = 1 << RSEL;  // pixels per group
    logic [RPW-1:0] rd_loc;
    logic [GW-1:0]  rd_oh_g[RG];
    always_ff @(posedge clk_i or negedge rstn_i)
      if (!rstn_i) begin
        rd_loc <= '0;
        for (int j = 0; j < RG; j++) rd_oh_g[j] <= GW'(1);
      end else begin
        // Idle: the next set's start pixel (the reducer reads one cycle after a start at the earliest, so pack_i is the set's by then).
        rd_loc <= read_enable_i ? rd_loc + 1'b1 : RPW'(pack_i ? OFF_P : OFF_U);
        for (int j = 0; j < RG; j++)
          rd_oh_g[j] <= read_enable_i ? {rd_oh_g[j][GW-2:0], rd_oh_g[j][GW-1]} : GW'(1) << ((pack_i ? OFF_P : OFF_U) % GW);
      end
`ifndef SYNTHESIS
    a_rd_loc: assert property (@(posedge clk_i) disable iff (!rstn_i) read_enable_i |-> rd_loc == read_addr_i)
      else $error("SystolicArray: a_rd_loc: the local read address %0d is not read_addr_i %0d", rd_loc, read_addr_i);
    for (genvar j = 0; j < RG; j++) begin : G_LOC_CHK
      a_rd_oh: assert property (@(posedge clk_i) disable iff (!rstn_i) rd_oh_g[j] == (GW'(1) << (int'(rd_loc) % GW)))
        else $error("SystolicArray: a_rd_oh: group %0d's one-hot select %h is not pixel %0d", j, rd_oh_g[j], int'(rd_loc) % GW);
    end
`else
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_addr;
    assign unused_addr = ^read_addr_i;  // the tile counts the address itself; only the check reads the port
    /* verilator lint_on UNUSEDSIGNAL */
`endif
    always_ff @(posedge clk_i or negedge rstn_i)
      if (!rstn_i) for (int k = 0; k <= LS; k++) rd_sv[k] <= 1'b0;
      else begin
        rd_sv[0] <= read_enable_i;
        for (int k = 1; k <= LS; k++) rd_sv[k] <= rd_sv[k-1];
      end
    always_ff @(posedge clk_i) begin  // no reset: used only with its stage's valid
      if (read_enable_i) begin
        rd_sa[0] <= rd_loc;
        for (int j = 0; j < RG; j++) begin
          automatic logic [U-1:0][ACC_DATA_WIDTH-1:0] w;  // the group's word: an AND-OR on the one-hot select
          w = '0;
          for (int i = 0; i < GW; i++)
            if (j * GW + i < N * N) w |= {(U * ACC_DATA_WIDTH){rd_oh_g[j][i]}} & part[(j * GW + i) / N][(j * GW + i) % N];
          rd_st[0][j] <= w;
        end
      end
      for (int k = 1; k <= LS; k++)
        if (rd_sv[k-1]) begin
          rd_sa[k] <= rd_sa[k-1];
          for (int j = 0; j < RG; j++)
            if (j * GW + ((int'(rd_sa[k-1]) >> (RSEL * k)) % GW) < RG) rd_st[k][j] <= rd_st[k-1][j*GW+((int'(rd_sa[k-1])>>(RSEL*k))%GW)];
        end
    end
  end else begin : G_READ1
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_rd;
    assign unused_rd = ^{rd_st[0][0], rd_sa[0], rd_sv[0]};
    /* verilator lint_on UNUSEDSIGNAL */
    assign rd_sv[0] = 1'b0;
    assign rd_sa[0] = '0;
    for (genvar j = 0; j < RG; j++) begin : G_Z
      assign rd_st[0][j] = '0;
    end
  end

  assign busy_o = (|ob_full) || feeding || (|ab_busy);

`ifndef SYNTHESIS
  int gap_q;  // cycles since the last launch, for a_continue_spaced
  int early_passes;  // cover: continuing passes that were ready to launch under S cycles after the previous launch (the spacing holds them)
  logic early_q;  // the queued continuing pass was ready early
  // The last row may be written in the commit cycle itself.
  a_commit_loaded: assert property (@(posedge clk_i) disable iff (!rstn_i)
                                    commit_i |-> (int'(wa) + (west_write_enable_i ? WEST_WORDS : 0) == AD &&
                                                  int'(wb) + (north_write_enable_i ? NORTH_WORDS : 0) == AD))
    else $error("SystolicArray: commit before both operands were fully written");
  a_write_free: assert property (@(posedge clk_i) disable iff (!rstn_i) (west_write_enable_i || north_write_enable_i) |-> !ob_full[lb])
    else $error("SystolicArray: write into an operand bank that is still queued");
  a_commit_free: assert property (@(posedge clk_i) disable iff (!rstn_i) commit_i |-> !ob_full[lb])
    else $error("SystolicArray: commit into an operand bank that is still queued");
  a_continue_held: assert property (@(posedge clk_i) disable iff (!rstn_i) (launch && !ob_fresh[fb]) |-> ab_busy[ab_next])
    else $error("SystolicArray: a continuing pass launched with no set holding its bank");
  a_read_final: assert property (@(posedge clk_i) disable iff (!rstn_i) (read_enable_i || release_i) |-> set_final_o)
    else $error("SystolicArray: read or release with no final set");
  // The PEs' a_slot_ready one level up, on its own counter: a continuing pass launches at least S cycles after the previous launch.
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) gap_q <= S;
    else if (launch) gap_q <= 1;
    else if (gap_q < S) gap_q <= gap_q + 1;
  a_continue_spaced: assert property (@(posedge clk_i) disable iff (!rstn_i) (launch && !ob_fresh[fb]) |-> gap_q >= S)
    else $error("SystolicArray: a continuing pass launched %0d cycles after the previous one, its slots need %0d", gap_q, S);
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) begin
      early_passes <= 0;
      early_q <= 1'b0;
    end else if (launch) begin
      if (early_q || (!ob_fresh[fb] && gap_q < S)) early_passes <= early_passes + 1;
      early_q <= 1'b0;
    end else if (ob_full[fb] && !ob_fresh[fb] && (!feeding || kk == KW'(K - 1)) && gap_q < S) early_q <= 1'b1;
`endif

endmodule
