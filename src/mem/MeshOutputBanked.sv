`timescale 1ns / 100ps

// The mesh's result memory as one-write, one-read banks, so every bank maps to an FPGA block or distributed RAM and to an OpenRAM macro
// for any N, T and lane count (MeshOutputSram's single array had a write port per reducer and a read port per lane).
//
// A result bank (RESULT_BANKS of them) holds one set: N^2 words, read by WIDE lanes, lane k taking BEATS = N^2/WIDE words, one a cycle.
// Physical banks: one per (lane k, sub-bank s), S = ceil(P^2 / WIDE) sub-banks a lane for P = N/T reducers a side, so lane k reads only its
// own S banks and a cycle's P^2 reducer writes land on P^2 different banks. That holds because each reducer walks its tile in a staggered
// order (AccumulationUnit's ROW_SHIFT / COL_SHIFT) and an element's sub-bank follows its tile:
//   unpacked set: lane = e / BEATS, beat b = e % BEATS, sub = (tile col / Q) % S, Q = max(1, T / R), R = max(1, N / WIDE) rows a lane
//   packed set:   lane = (row / BEATS) * N + col, beat b = row % BEATS, sub = (tile row / T) % S (WIDE >= N)
//   row in the bank: rb * DEPTH_B + (b / (S*G)) * G + b % G, G = T*Q unpacked, T*T packed, DEPTH_B = BEATS / S
// (found by search and checked on every legal N 8-128, T, WIDE 8-128 with BEATS <= 512, both packings: sienna_jobs/followup/om_rule.py;
// it holds exactly where a lane's rows fit a tile, R <= T, and has write conflicts elsewhere, e.g. N 32 T 2 WIDE 8).
// A write is placed and registered in its cycle and lands in its bank at the next edge (WR_LAT 1: placing it and writing the bank in one
// cycle was the N8 T2 chip's limit with flip-flop banks, and the place logic grows with N and the lanes); a read gives its words the next
// cycle with wide_valid_o.
module MeshOutputBanked #(
    parameter int N            = 8,  // the matrix
    parameter int T            = 4,  // the tile
    parameter int WIDE         = 8,  // lanes, a word each per read
    parameter int RESULT_BANKS = 2,
    parameter int DATA_WIDTH   = 32,
    parameter string IMPL      = "FLOPS",  // each bank's ram_mwnr mapping: FLOPS (the default), or one DP macro model ("DP", BANKS 1)
    parameter int P   = N / T,
    parameter int NT  = P * P,  // reducers, one write port each
    parameter int RBW = (RESULT_BANKS > 1) ? $clog2(RESULT_BANKS) : 1,
    parameter int BW  = $clog2(N * N / WIDE + 1)  // a beat number
) (
    input logic clk_i,
    input logic rstn_i,
    input logic [RESULT_BANKS-1:0] pk_i,  // per result bank: its set is packed
    // Writes: reducer t's word for element e of result bank rb, as rb*N^2 + e (MeshOutputSram's address).
    input logic [NT-1:0]                 we_i,
    input logic [NT-1:0][          31:0] waddr_i,
    input logic [NT-1:0][DATA_WIDTH-1:0] wdata_i,
    // Reads: every lane's beat b of result bank rb.
    input  logic                            rd_i,
    input  logic [RBW-1:0]                  rd_bank_i,
    input  logic [BW-1:0]                   rd_beat_i,
    output logic [WIDE-1:0][DATA_WIDTH-1:0] wide_data_o,
    output logic                            wide_valid_o
);
  localparam int BEATS = N * N / WIDE;
  localparam int S = (NT + WIDE - 1) / WIDE;
  localparam int R = (N / WIDE > 1) ? N / WIDE : 1;
  localparam int Q = (T / R > 1) ? T / R : 1;
  localparam int GU = T * Q, GP = T * T;  // the row rule's run of beats, unpacked and packed
  localparam int DB = BEATS / S;  // rows a result bank takes in a physical bank
  localparam int DEPTH = RESULT_BANKS * DB;
  localparam int AW = (DEPTH > 1) ? $clog2(DEPTH) : 1;
  localparam int SW = (S > 1) ? $clog2(S) : 1;
  localparam int KW = (WIDE > 1) ? $clog2(WIDE) : 1;
  localparam int EW = $clog2(N * N);

  function automatic bit pow2(input int v);
    return v > 0 && (v & (v - 1)) == 0;
  endfunction
  if (!pow2(N) || !pow2(T) || !pow2(WIDE) || !pow2(RESULT_BANKS) || T > N || (N * N) % WIDE != 0 || R > T) begin : G_BAD
    $fatal(1, "MeshOutputBanked: N %0d, T %0d, WIDE %0d and RESULT_BANKS %0d must be powers of two (T <= N, WIDE | N*N, N / WIDE <= T)", N, T, WIDE,
           RESULT_BANKS);
  end

  // An element's place: lane, sub-bank and row inside the result bank's rows (rb added by the caller), for either packing.
  // Plain shifts and masks: every quantity is a power of two.
  function automatic logic [KW+SW+AW-1:0] place(input int e, input bit pk);
    int row, col, lane, b, sub, g, r;
    row = e / N;
    col = e % N;
    if (!pk) begin
      lane = e / BEATS;
      b    = e % BEATS;
      sub  = ((col / T) / Q) % S;
      g    = GU;
    end else begin
      lane = (row / BEATS) * N + col;
      b    = row % BEATS;
      sub  = ((row / T) / T) % S;
      g    = GP;
    end
    r = (b / (S * g)) * g + b % g;
    return {KW'(lane), SW'(sub), AW'(r)};
  endfunction

  // A packed set needs a lane per column (WIDE >= N); with fewer lanes the packed placement is never used (G_NO_PACK checks it), so it is
  // a constant 0 here and its arithmetic is not built (the WIDE 4, N 8 FPGA build: pk -> place() -> the bank write address, 116 levels).
  logic [RESULT_BANKS-1:0] pk;
  assign pk = (WIDE >= N) ? pk_i : '0;

  // Each reducer's write, placed: target lane, sub-bank, row (with the result bank's offset).
  logic [NT-1:0][KW-1:0] w_lane;
  logic [NT-1:0][SW-1:0] w_sub;
  logic [NT-1:0][AW-1:0] w_row;
  // Plain assignments, no declaration initializers: a simulator may leave an initializer's reads (pk_i) out of the block's sensitivity.
  for (genvar t = 0; t < NT; t++) begin : WPLACE
    logic [RBW-1:0] rb;
    logic [EW-1:0] e;
    logic [KW+SW+AW-1:0] pl;
    assign rb = RBW'(waddr_i[t] / (N * N));
    assign e  = EW'(waddr_i[t] % (N * N));
    assign pl = place(int'(e), pk[rb]);
    assign w_lane[t] = pl[KW+SW+AW-1-:KW];
    assign w_sub[t]  = pl[SW+AW-1-:SW];
    assign w_row[t]  = AW'(int'(rb) * DB) + pl[AW-1:0];
  end

  // The read: every lane's beat, the sub-bank it sits in and its row; the sub-bank select is kept for the word a cycle later.
  logic [WIDE-1:0][SW-1:0] r_sub, r_sub_q;
  logic [AW-1:0] r_row;
  logic r_pk;
  assign r_pk  = pk[rd_bank_i];
  assign r_row = r_pk ? AW'(int'(rd_bank_i) * DB + (int'(rd_beat_i) / (S * GP)) * GP + int'(rd_beat_i) % GP)
                      : AW'(int'(rd_bank_i) * DB + (int'(rd_beat_i) / (S * GU)) * GU + int'(rd_beat_i) % GU);
  for (genvar k = 0; k < WIDE; k++) begin : RPLACE
    logic [KW+SW+AW-1:0] pl;
    assign pl = place(r_pk ? ((k / N) * BEATS + int'(rd_beat_i)) * N + k % N : k * BEATS + int'(rd_beat_i), r_pk);
    assign r_sub[k] = pl[SW+AW-1-:SW];
  end
  always_ff @(posedge clk_i) if (rd_i) r_sub_q <= r_sub;  // no reset: read only with wide_valid_o
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) wide_valid_o <= 1'b0;
    else wide_valid_o <= rd_i;
  if (WIDE < N) begin : G_NO_PACK  // a packed set needs a lane per column
    always @(posedge clk_i) if (rstn_i && (|pk_i)) $error("MeshOutputBanked: a packed set with %0d lanes, fewer than N %0d", WIDE, N);
  end

  // The words and rows a cycle on, beside each bank's registered hits.
  logic [NT-1:0][AW-1:0] w_row_q;
  logic [NT-1:0][DATA_WIDTH-1:0] wdata_q;
  logic [NT-1:0] we_q;
  always_ff @(posedge clk_i) begin  // no reset: read only with a hit
    w_row_q <= w_row;
    wdata_q <= wdata_i;
  end
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) we_q <= '0;
    else we_q <= we_i;

  // Candidate c of bank (k, s) is the first of its reducer there: one registered hit per reducer and bank, not one per beat.
  // Every quantity inline: DC evaluates no function call inside a constant function (ELAB-425).
  function automatic bit first_cand(input int k, input int s, input int c);
    int b, e, tile, sub, tc;
    bit pkd;
    first_cand = 1'b0;
    tc = 0;
    for (int i = 0; i <= c; i++) begin
      pkd = ((c - i) >= BEATS);  // from c down: the last one looked at decides
      b = (c - i) % BEATS;
      e = pkd ? ((k / N) * BEATS + b) * N + k % N : k * BEATS + b;
      tile = ((e / N) / T) * P + (e % N) / T;
      sub = pkd ? (((e / N) / T) / T) % S : (((e % N) / T) / Q) % S;
      if (i == 0) begin
        tc = tile;
        first_cand = (!pkd || WIDE >= N) && sub == s;
      end else if (tile == tc && (!pkd || WIDE >= N) && sub == s) first_cand = 1'b0;
    end
  endfunction

  // The physical banks. Bank (k, s) is wired only to the reducers that can ever write it: for each of lane k's beats, in either packing,
  // the reducer whose tile holds that element, if the element falls in sub-bank s. A reducer appears once per beat it can write here.
  logic [WIDE*S-1:0] bank_we;  // every physical bank's write, for the checks
  for (genvar k = 0; k < WIDE; k++) begin : LANE
    logic [S-1:0][DATA_WIDTH-1:0] rd_words;
    for (genvar s = 0; s < S; s++) begin : SUB
      logic we;
      logic [AW-1:0] wrow;
      logic [DATA_WIDTH-1:0] wdata;
      logic [2*BEATS-1:0] hit;  // per candidate (beat, packing), its reducer's first: it writes here this cycle; a register
      logic [2*BEATS-1:0][AW-1:0] c_row;  // each candidate's row and word, 0 without its hit
      logic [2*BEATS-1:0][DATA_WIDTH-1:0] c_word;
      for (genvar c = 0; c < 2 * BEATS; c++) begin : CAND
        localparam bit PK = c >= BEATS;
        localparam int B = c % BEATS;
        localparam int E = PK ? ((k / N) * BEATS + B) * N + k % N : k * BEATS + B;
        localparam int TI = (E / N) / T, TJ = (E % N) / T;
        localparam int TILE = TI * P + TJ;
        if (first_cand(k, s, c)) begin : C
          always_ff @(posedge clk_i or negedge rstn_i)
            if (!rstn_i) hit[c] <= 1'b0;
            else hit[c] <= we_i[TILE] && w_lane[TILE] == KW'(k) && w_sub[TILE] == SW'(s);
          assign c_row[c]  = {AW{hit[c]}} & w_row_q[TILE];
          assign c_word[c] = {DATA_WIDTH{hit[c]}} & wdata_q[TILE];
        end else begin : NONE
          assign hit[c]    = 1'b0;
          assign c_row[c]  = '0;
          assign c_word[c] = '0;
        end
      end
      // The candidates that hit are one reducer (a_bank_one): OR their words.
      always_comb begin
        we = |hit;
        wrow = '0;
        wdata = '0;
        for (int c = 0; c < 2 * BEATS; c++) begin
          wrow  |= c_row[c];
          wdata |= c_word[c];
        end
      end
      assign bank_we[k*S+s] = we;
      ram_mwnr #(.DEPTH(DEPTH), .WIDTH(DATA_WIDTH), .NW(1), .NR(1), .SYNC_READ(1'b1), .ZERO_INIT(1'b1), .IMPL(IMPL)) mem (
          .clk_i(clk_i), .we_i(we), .waddr_i(wrow), .wmask_i('1), .wdata_i(wdata), .re_i(rd_i && r_sub[k] == SW'(s)), .raddr_i(r_row),
          .rdata_o(rd_words[s]));
    end
    assign wide_data_o[k] = rd_words[r_sub_q[k]];
  end

`ifndef SYNTHESIS
  // Every cycle's writes: no two reducers on one physical bank (the stagger and the sub-bank rule), and as many banks written as reducers
  // writing: a write whose bank its reducer is not wired to (outside the candidates) would be lost.
  always @(posedge clk_i)
    if (rstn_i) begin
      for (int t = 0; t < NT; t++)
        if (we_i[t])
          for (int u = t + 1; u < NT; u++)
            if (we_i[u] && w_lane[u] == w_lane[t] && w_sub[u] == w_sub[t])
              $error("MeshOutputBanked: a_bank_one %m: reducers %0d and %0d both write lane %0d sub-bank %0d", t, u, w_lane[t], w_sub[t]);
      if ($countones(bank_we) != $countones(we_q))
        $error("MeshOutputBanked: a_bank_all: %0d reducers wrote, %0d banks took a word", $countones(we_q), $countones(bank_we));
    end
`endif
endmodule
