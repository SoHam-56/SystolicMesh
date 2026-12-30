`timescale 1ns / 100ps

// Unit test for the pipelined SystolicArray: NSETS random N x K by K x N products streamed back to back.
// The writer loads whenever an operand bank is free and the reader drains whenever a set is final, so sets overlap; each is checked against a real-valued model.
// The format is the build's define: fp32 and bf16 partials are fp32 within 1e-5 of sum|ab|, int8 partials int32 and exact.
module TB_SystolicArray #(
    parameter int N        = 4,
    parameter int K        = 4,
    parameter int NSETS    = 8,
    parameter int READ_GAP = 0  // idle cycles the reader waits before each set, to exercise back-pressure
);
  localparam int DW = fmt_pkg::DATA_WIDTH, ACC_W = fmt_pkg::ACC_DATA_WIDTH;
  localparam bit IS_INT = fmt_pkg::EXPONENT_WIDTH == 0;  // the bench's own encoder and decoder
  localparam int RD_LAT = ($clog2(N * N) <= 5) ? 1 : ($clog2(N * N) + 4) / 5;  // the read's cycles (SystolicArray's rule)
  localparam int U = (K < fmt_pkg::ADD_LATENCY + 1) ? K : fmt_pkg::ADD_LATENCY + 1;

  logic clk = 0, rstn = 0;
  always #5 clk = ~clk;

  logic n_we = 0, w_we = 0, commit = 0, rd_en = 0, rel = 0;
  logic [N-1:0][DW-1:0] n_data = '0;
  logic [K-1:0][DW-1:0] w_data = '0;
  logic [$clog2(N*N)-1:0] rd_addr = '0;
  logic [U-1:0][ACC_W-1:0] rd_data;
  logic rd_valid, load_ready, set_final, busy;

  SystolicArray #(
      .N          (N),
      .K          (K),
      .WEST_WORDS (K),
      .NORTH_WORDS(N),
      .U          (U)
  ) dut (
      .clk_i               (clk),
      .rstn_i              (rstn),
      .north_write_enable_i(n_we),
      .north_write_data_i  (n_data),
      .west_write_enable_i (w_we),
      .west_write_data_i   (w_data),
      .commit_i            (commit),
      .commit_fresh_i      (1'b1),
      .commit_more_i       (1'b0),
      .commit_pack_i       (3'b0),
      .load_ready_o        (load_ready),
      .set_final_o         (set_final),
      .next_final_o        (),
      .read_enable_i       (rd_en),
      .pack_i(1'b0),  // the plain walk (OFF_U = OFF_P = 0)
      .read_addr_i         (rd_addr),
      .read_data_o         (rd_data),
      .read_valid_o        (rd_valid),
      .release_i           (rel),
      .busy_o              (busy)
  );

  function automatic real f32(input logic [31:0] b);
    int e;
    real m, v;
    e = int'(b[30:23]);
    m = real'(longint'(b[22:0])) / 8388608.0;
    if (e == 255) v = 1.0e38;
    else if (e == 0) v = 0.0;
    else v = (1.0 + m) * (2.0 ** (e - 127));
    return b[31] ? -v : v;
  endfunction

  // An operand's value: int8 its signed code; floats the word as the top bits of an fp32.
  function automatic real op(input logic [DW-1:0] b);
    if (IS_INT) return real'(int'($signed(b)));
    return f32(32'(b) << (32 - DW));
  endfunction

  // A partial sum's value: int32 in int8, fp32 in floats.
  function automatic real acc(input logic [ACC_W-1:0] b);
    if (IS_INT) return real'(int'($signed(b)));
    return f32(32'(b));
  endfunction

  // Random operand: floats a magnitude in [2^-7, 2) with varied exponents, random sign and mantissa (fp32 as before, bf16 its top half); int8 any code.
  function automatic logic [DW-1:0] rnd();
    logic [7:0] e;
    if (IS_INT) return DW'($urandom);
    e = 8'(120 + ($urandom % 8));
    return DW'({1'($urandom), e, 23'($urandom)} >> (32 - DW));
  endfunction

  logic [DW-1:0] A[NSETS][N][K], B[NSETS][K][N];
  int failed = 0, checked = 0;
  longint cyc = 0, t_commit[NSETS], t_final[NSETS];
  always @(posedge clk) cyc <= cyc + 1;

  // Writer and reader are separate blocks; Verilator's fork/join runtime aborted on the pair inside one fork.
  bit writer_done = 0;
  initial begin
    wait (rstn);
    @(posedge clk) #1;
    for (int s = 0; s < NSETS; s++) begin
      while (!load_ready) @(posedge clk) #1;
      repeat (3) @(posedge clk) #1;  // ready leads the bank's release by up to LOAD_LEAD cycles: a load's first write is that far behind its launch
      for (int r = 0; r < N; r++) begin
        w_we = 1;
        for (int kk = 0; kk < K; kk++) w_data[kk] = A[s][r][kk];
        if (r < K) begin
          n_we = 1;
          for (int c = 0; c < N; c++) n_data[c] = B[s][r][c];
        end
        @(posedge clk) #1;
      end
      w_we = 0;
      for (int kk = N; kk < K; kk++) begin
        n_we = 1;
        for (int c = 0; c < N; c++) n_data[c] = B[s][kk][c];
        @(posedge clk) #1;
      end
      n_we = 0;
      commit = 1;
      t_commit[s] = cyc;
      @(posedge clk) #1;
      commit = 0;
    end
    writer_done = 1;
  end

  // Each read's pixel travels RD_LAT cycles beside the data; read_valid_o must match it on every cycle.
  int due_s[RD_LAT], due_p[RD_LAT];
  bit due_v[RD_LAT];
  int cur_s = 0;
  always @(posedge clk) begin
    due_v[0] <= rd_en;
    due_s[0] <= cur_s;
    due_p[0] <= int'(rd_addr);
    for (int i = 1; i < RD_LAT; i++) begin
      due_v[i] <= due_v[i-1];
      due_s[i] <= due_s[i-1];
      due_p[i] <= due_p[i-1];
    end
  end
  always @(negedge clk)
    if (rstn) begin
      if (rd_valid !== due_v[RD_LAT-1]) begin
        failed++;
        if (failed < 10) $display("  [FAIL] read_valid_o %b, expected %b, %0d cycles after the read", rd_valid, due_v[RD_LAT-1], RD_LAT);
      end
      if (due_v[RD_LAT-1]) check_pixel(due_s[RD_LAT-1], due_p[RD_LAT-1]);
    end

  task automatic check_pixel(input int s, input int p);
    real gold, mag, got, err, ab;
    gold = 0.0;
    mag = 0.0;
    got = 0.0;
    for (int kk = 0; kk < K; kk++) begin
      ab = op(A[s][p/N][kk]) * op(B[s][kk][p%N]);
      gold += ab;
      mag += (ab < 0) ? -ab : ab;
    end
    for (int u = 0; u < U; u++) got += acc(rd_data[u]);
    err = (got > gold) ? got - gold : gold - got;
    checked++;
    if ($isunknown(rd_data) || (IS_INT ? err != 0.0 : err > 1.0e-5 * mag + 1.0e-12)) begin
      failed++;
      if (failed < 10) $display("  [FAIL] set %0d pixel %0d: got %f expected %f, err %e", s, p, got, gold, err);
    end
  endtask

  initial begin
    for (int s = 0; s < NSETS; s++) begin
      for (int r = 0; r < N; r++) for (int kk = 0; kk < K; kk++) A[s][r][kk] = rnd();
      for (int kk = 0; kk < K; kk++) for (int c = 0; c < N; c++) B[s][kk][c] = rnd();
    end
    repeat (3) @(posedge clk) #1;
    rstn = 1;
    repeat (2) @(posedge clk) #1;
    for (int s = 0; s < NSETS; s++) begin
      automatic int waited = 0;
      repeat (READ_GAP) @(posedge clk) #1;
      while (!set_final && waited < 5000) begin
        @(posedge clk) #1;
        waited++;
      end
      if (!set_final) begin
        $display("  [FAIL] set %0d never became final", s);
        $display("RESULT: FAILED");
        $finish;
      end
      t_final[s] = cyc;
      for (int p = 0; p < N * N; p++) begin
        rd_en = 1;
        cur_s = s;
        rd_addr = p[$clog2(N*N)-1:0];
        rel = (p == N * N - 1);
        @(posedge clk) #1;
        rd_en = 0;
        rel = 0;
      end
    end
    wait (writer_done);
    repeat (5) @(posedge clk) #1;
    if (busy) begin
      failed++;
      $display("  [FAIL] busy_o still high after every set was read");
    end
    $display("SystolicArray N=%0d K=%0d gap=%0d: %0d pixels checked, %0d failed, set 0 commit to final %0d cycles, steady %0d cycles per set",
             N, K, READ_GAP, checked, failed, t_final[0] - t_commit[0],
             (NSETS > 2) ? (t_final[NSETS-1] - t_final[1]) / (NSETS - 2) : 0);
    // A ternary of two strings prints as a number under Verilator, so branch instead.
    if (failed == 0 && checked == NSETS * N * N) $display("RESULT: PASSED");
    else $display("RESULT: FAILED");
    $finish;
  end

  initial begin
    #2000000;
    $display("[FATAL] TB_SystolicArray timeout");
    $display("RESULT: FAILED");
    $finish;
  end
endmodule
