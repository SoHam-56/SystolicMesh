`timescale 1ns / 100ps

// Output-stationary PE for the pipelined SystolicArray: one product per cycle, sets back to back with no gap.
// Every K products form a pass; a set is one or more passes, accumulated into its own bank of U partial sums, which the reader combines.
// A packed set (pack_i != 0) counts only the products in this PE's column block of K >> pack_i, so each block sums as its job alone.
module ProcessingElement #(
    parameter int K          = 4,  // products per set
    parameter int BANKS      = 3,  // sets held at once: one accumulating, the older ones finishing or being read
    parameter int U          = (K < sienna_fmt_pkg::ADD_LATENCY + 1) ? K : sienna_fmt_pkg::ADD_LATENCY + 1,  // partial sums per set: the adder latency plus one
    parameter int BW         = (BANKS > 1) ? $clog2(BANKS) : 1,
    parameter int COL        = 0  // this PE's column in the whole mesh: its packed block is COL / (K >> pack)
) (
    input  logic                         clk_i,
    input  logic                         rstn_i,
    input  logic [sienna_fmt_pkg::DATA_WIDTH-1:0] a_i,
    input  logic [sienna_fmt_pkg::DATA_WIDTH-1:0] b_i,
    input  logic                         v_i,
    input  logic                         fresh_i,     // with v_i: this pass starts a set, its first U counted products add to 0
    input  logic                         more_i,      // with v_i: another pass of the same set follows this one
    input  logic [                  2:0] pack_i,      // with v_i: the set's pack shift; 0 is an unpacked set
    output logic [sienna_fmt_pkg::DATA_WIDTH-1:0] a_o,
    output logic [sienna_fmt_pkg::DATA_WIDTH-1:0] b_o,
    output logic                         v_o,
    output logic                         fresh_o,
    output logic                         more_o,
    output logic [                  2:0] pack_o,
    output logic [U-1:0][sienna_fmt_pkg::ACC_DATA_WIDTH-1:0] partial_o,   // the oldest unreleased bank's partial sums; a slot no product reached reads +0
    input  logic                         release_i,   // the reader is done with that bank
    output logic [            BANKS-1:0] final_o      // per bank: a finished set, all adds written back
);
  localparam int DATA_WIDTH = sienna_fmt_pkg::DATA_WIDTH;  // operands
  localparam int ACC_DATA_WIDTH = sienna_fmt_pkg::ACC_DATA_WIDTH;  // products and sums
  localparam int ADD_LAT = sienna_fmt_pkg::ADD_LATENCY;  // fmt_add MESH: valid_i at t, done_o at t+ADD_LAT
  localparam int MUL_LAT = sienna_fmt_pkg::MUL_LATENCY;  // fmt_mul MESH: valid_i at t, done_o at t+MUL_LAT (the mesh product's latency)
  localparam int S = ADD_LAT + 1;  // a slot is read again S cycles after its add issues, one after the write-back
  localparam int SW = (U > 1) ? $clog2(U) : 1;
  localparam int CW = $clog2(K + 1);
  localparam int LGK = (K > 1) ? $clog2(K) : 1;

  // The input's place in its pass, and whether it lies in this PE's block (always, unpacked).
  logic [CW-1:0] k_in;
  logic in_blk;
  // The pass flags, delayed to meet their product out of the multiplier; v_d ticks for every product, counted or not.
  logic fresh_d[MUL_LAT], more_d[MUL_LAT], v_d[MUL_LAT], inb_d[MUL_LAT];
  logic [2:0] pack_d[MUL_LAT];
  logic prod_fresh, prod_more, prod_tick;
  logic [2:0] prod_pack;
  // The product and the sum; prod_v: a counted product, only those reach the multiplier.
  logic [ACC_DATA_WIDTH-1:0] prod, sum;
  logic [ACC_DATA_WIDTH-1:0] add_cand[2];  // add_a's next value for prod_v 0 and 1
  logic prod_v, sum_v;
  // The banks of partial sums and their bookkeeping.
  // The partial sums: a one-write memory per slot u, BANKS deep (FPGA distributed RAM, an SRAM macro's shape), not a register array with a
  // whole bank read at once (4 banks x U x 32 flops and a U-wide bank multiplexer per PE: half of a bf16 mesh's LUTs). No reset: a set's first
  // product into a slot adds to zero, so a reused bank needs no clear, and partial_o masks the slots a set did not reach (wr_mask). Each slot
  // reads its rd_bank word (the reader) and its cur word (the addend); slot 0 also its cur_inc word (rd_x).
  logic [ACC_DATA_WIDTH-1:0] acc_rb[U];   // acc[rd_bank][u]
  logic [ACC_DATA_WIDTH-1:0] acc_cur[U];  // acc[cur][u]
  logic [ACC_DATA_WIDTH-1:0] acc_x;       // acc[cur_inc][0]
  logic [U-1:0] wr_mask[BANKS];  // per bank: slots a counted product reached this set
  logic [BW-1:0] cur;  // bank the next product joins
  logic [BW-1:0] rd_bank;  // the oldest unreleased bank, the reader's: every PE keeps its own copy, so the array's select fans out nowhere
  logic [SW-1:0] slot;  // partial sum within it
  logic [CW-1:0] n_prod;  // products of the pass seen, counted or not
  logic [CW-1:0] u_cnt;  // counted products of the pass
  // Kept beside the counters, so the addend's select below is muxes only (the compare and increments ahead of the 32:1 slot read were 1.06 ns at 45 nm).
  logic n_last;  // n_prod == K - 1
  logic [SW-1:0] slot_inc;  // slot + 1, wrapped
  logic [BW-1:0] cur_inc;  // cur + 1, wrapped
  logic u_lt, u1_lt;  // u_cnt < U, u_cnt + 1 < U
  logic [BANKS-1:0] taken;  // all K products of the bank issued, not yet released
  // The addend, read a cycle ahead: the registered bank and slot after this edge, the write-back bypass.
  logic [ACC_DATA_WIDTH-1:0] add_a;
  logic          set_end;  // this product ends its set's last pass: the next product starts bank cur_inc at slot 0
  logic [SW-1:0] slot_y;  // the slot after this edge when the set goes on
  logic [ACC_DATA_WIDTH-1:0] rd_x, rd_y;  // the addend read for each case, chosen by set_end last (pass_end into the bank and slot select was 1.09 ns)
  logic          wb_x, wb_y;  // the write-back this cycle lands on that case's slot
  logic          zero_n;  // the next product is a new set's first into its slot: it adds to zero
  logic          pass_end;  // this product ends the pass
  logic          fresh_n;  // prod_fresh next cycle
  // Where each add in flight writes back, and whether a bank has an add issuing or in flight.
  logic [BW-1:0] bank_dly[ADD_LAT];
  logic [SW-1:0] slot_dly[ADD_LAT];
  logic          v_dly   [ADD_LAT];
  logic [BANKS-1:0] pending;

`ifndef SYNTHESIS  // parameter checks; synthesis tools ignore or reject initial blocks
  initial if (U != ((K < S) ? K : S)) $error("ProcessingElement: U=%0d must be min(K=%0d, %0d); fewer slots reuse one before its add lands", U, K, S);
  initial if (COL >= K) $error("ProcessingElement: COL=%0d must be below K=%0d", COL, K);
`endif

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      a_o <= '0;
      b_o <= '0;
      v_o <= 1'b0;
      fresh_o <= 1'b0;
      more_o <= 1'b0;
      pack_o <= '0;
    end else begin
      a_o <= a_i;
      b_o <= b_i;
      v_o <= v_i;
      fresh_o <= fresh_i;
      more_o <= more_i;
      pack_o <= pack_i;
    end
  end

  // The input's place in its pass, and whether it lies in this PE's block (always, unpacked).
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) k_in <= '0;
    else if (v_i) k_in <= (k_in == CW'(K - 1)) ? '0 : k_in + 1'b1;
  assign in_blk = (pack_i == '0) || (((int'(k_in) ^ COL) >> (LGK - int'(pack_i))) == 0);

  // The pass flags, delayed to meet their product out of the multiplier.
  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      for (int i = 0; i < MUL_LAT; i++) begin
        fresh_d[i] <= 1'b0;
        more_d[i] <= 1'b0;
        v_d[i] <= 1'b0;
        inb_d[i] <= 1'b0;
        pack_d[i] <= '0;
      end
    end else begin
      fresh_d[0] <= fresh_i;
      more_d[0] <= more_i;
      v_d[0] <= v_i;
      inb_d[0] <= in_blk;
      pack_d[0] <= pack_i;
      for (int i = 1; i < MUL_LAT; i++) begin
        fresh_d[i] <= fresh_d[i-1];
        more_d[i] <= more_d[i-1];
        v_d[i] <= v_d[i-1];
        inb_d[i] <= inb_d[i-1];
        pack_d[i] <= pack_d[i-1];
      end
    end
  end
  assign prod_fresh = fresh_d[MUL_LAT-1];
  assign prod_more  = more_d[MUL_LAT-1];
  assign prod_tick  = v_d[MUL_LAT-1];
  assign prod_pack  = pack_d[MUL_LAT-1];

  // The first counted product into a slot of a new set is added to zero, so a reused bank needs no clear; later passes add on.
  // The addend is read a cycle ahead into add_a (timing: the bank and slot select stay out of the adder's first stage): from the bank and
  // slot the next product joins, with this cycle's write-back passed through when it lands on that slot, and the zero where the next
  // product is a new set's first into its slot.
  // Both of prod_v's cases are made beside each other and prod_v (the multiplier's done_o) picks last: it chose the slot ahead of the
  // bank/slot read and the write-back compares (MUL done_o -> add_a was 68 of the fp32 meshes' worst paths at 0.8).
  always_comb begin
    pass_end = prod_tick && n_last;
    set_end  = pass_end && !prod_more;
    slot_y   = prod_v ? slot_inc : slot;  // for the checks below only
    rd_x     = acc_x;
    rd_y     = acc_cur[slot_y];
    fresh_n  = (MUL_LAT > 1) ? fresh_d[(MUL_LAT > 1) ? MUL_LAT - 2 : 0] : fresh_i;
    zero_n   = fresh_n && (pass_end || (prod_v ? u1_lt : u_lt));  // the counted products after this edge are below U
    wb_x     = sum_v && (bank_dly[ADD_LAT-1] == cur_inc) && (slot_dly[ADD_LAT-1] == '0);
    wb_y     = sum_v && (bank_dly[ADD_LAT-1] == cur) && (slot_dly[ADD_LAT-1] == slot_y);
    for (int v = 0; v < 2; v++) begin
      automatic logic [SW-1:0] sl;
      automatic logic z, wb;
      sl = v ? slot_inc : slot;
      z  = fresh_n && (pass_end || (v ? u1_lt : u_lt));
      wb = sum_v && (bank_dly[ADD_LAT-1] == cur) && (slot_dly[ADD_LAT-1] == sl);
      add_cand[v] = z ? '0 : (set_end ? (wb_x ? sum : rd_x) : (wb ? sum : acc_cur[sl]));
    end
  end
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) add_a <= '0;
    else add_a <= add_cand[prod_v];
`ifndef SYNTHESIS
  a_add_cand: assert property (@(posedge clk_i) disable iff (!rstn_i) 1'b1 |->
      add_cand[prod_v] == (zero_n ? '0 : (set_end ? (wb_x ? sum : rd_x) : (wb_y ? sum : rd_y))))
    else $error("ProcessingElement: a_add_cand: the late-picked addend %h is not the select's", add_cand[prod_v]);
`endif

  // The product widened to the accumulator (bf16 exactly into fp32, int8 sign-extended into int32), then the accumulator add.
  fmt_mul #(.DATA_WIDTH(DATA_WIDTH), .EXT_DATA_WIDTH(ACC_DATA_WIDTH), .MESH(1'b1)) MUL (.clk_i(clk_i), .rstn_i(rstn_i), .valid_i(v_i && in_blk),
      .a_i(a_i), .b_i(b_i), .product_o(prod), .done_o(prod_v));  // prod is X before its first done_o; read with prod_v
  fmt_add #(.DATA_WIDTH(ACC_DATA_WIDTH), .MESH(1'b1)) ADD (.clk_i(clk_i), .rstn_i(rstn_i), .valid_i(prod_v), .a_i(add_a), .b_i(prod), .sum_o(sum),
      .done_o(sum_v));

  // Where each add in flight writes back, and whether it is still in flight.
  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      for (int i = 0; i < ADD_LAT; i++) begin
        bank_dly[i] <= '0;
        slot_dly[i] <= '0;
        v_dly[i]    <= 1'b0;
      end
    end else begin
      bank_dly[0] <= cur;
      slot_dly[0] <= slot;
      v_dly[0]    <= prod_v;
      for (int i = 1; i < ADD_LAT; i++) begin
        bank_dly[i] <= bank_dly[i-1];
        slot_dly[i] <= slot_dly[i-1];
        v_dly[i]    <= v_dly[i-1];
      end
    end
  end

  always_comb begin
    pending = '0;
    if (prod_v) pending[cur] = 1'b1;
    for (int i = 0; i < ADD_LAT; i++) if (v_dly[i]) pending[bank_dly[i]] = 1'b1;
  end

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      cur     <= '0;
      rd_bank <= '0;
      slot    <= '0;
      n_prod  <= '0;
      u_cnt   <= '0;
      n_last   <= (K == 1);
      slot_inc <= SW'((U > 1) ? 1 : 0);
      cur_inc  <= BW'((BANKS > 1) ? 1 : 0);
      u_lt     <= 1'b1;
      u1_lt    <= (1 < U);
      taken   <= '0;
      final_o <= '0;
      for (int b = 0; b < BANKS; b++) wr_mask[b] <= '0;
    end else begin
      // A set's first product clears its bank's mask; each slot a counted product of its first pass reaches is marked.
      if (prod_tick && n_prod == '0 && prod_fresh) wr_mask[cur] <= prod_v ? (U'(1) << slot) : '0;
      else if (prod_v && prod_fresh && u_cnt < CW'(U)) wr_mask[cur][slot] <= 1'b1;
      if (prod_v) begin
        slot     <= slot_inc;
        slot_inc <= (slot_inc == SW'(U - 1)) ? '0 : slot_inc + 1'b1;
        u_cnt    <= u_cnt + 1'b1;
        u_lt     <= u1_lt;
        u1_lt    <= (int'(u_cnt) + 2 < U);
      end
      if (prod_tick) begin
        if (n_last) begin
          n_prod <= '0;
          n_last <= (K == 1);
          u_cnt  <= '0;
          u_lt   <= 1'b1;
          u1_lt  <= (1 < U);
          if (!prod_more) begin  // the set's last pass; a continuing set keeps its bank and the slot keeps turning
            taken[cur] <= 1'b1;
            cur        <= cur_inc;
            cur_inc    <= (cur_inc == BW'(BANKS - 1)) ? '0 : cur_inc + 1'b1;
            slot       <= '0;
            slot_inc   <= SW'((U > 1) ? 1 : 0);
          end
        end else begin
          n_prod <= n_prod + 1'b1;
          n_last <= (int'(n_prod) + 1 == K - 1);
        end
      end
      for (int b = 0; b < BANKS; b++) if (taken[b] && !pending[b]) final_o[b] <= 1'b1;
      if (release_i) begin
        taken[rd_bank]   <= 1'b0;
        final_o[rd_bank] <= 1'b0;
        rd_bank          <= (rd_bank == BW'(BANKS - 1)) ? '0 : rd_bank + 1'b1;
      end
    end
  end

  localparam int PAW = (BANKS > 1) ? $clog2(BANKS) : 1;  // a slot memory's address
  for (genvar u = 0; u < U; u++) begin : G_PSUM
    localparam int NRP = (u == 0) ? 3 : 2;  // rd_bank, cur, and for slot 0 cur_inc
    logic [NRP-1:0][PAW-1:0] ra;
    logic [NRP-1:0][ACC_DATA_WIDTH-1:0] rd;
    if (u == 0) begin : G_RA0
      assign ra = {PAW'(cur_inc), PAW'(cur), PAW'(rd_bank)};
      assign acc_x = rd[2];
    end else begin : G_RA
      assign ra = {PAW'(cur), PAW'(rd_bank)};
    end
    mem_array #(.DEPTH(BANKS), .WIDTH(ACC_DATA_WIDTH), .NW(1), .NR(NRP), .SYNC_READ(1'b0), .ZERO_INIT(1'b1)) psum (
        .clk_i(clk_i), .we_i(sum_v && slot_dly[ADD_LAT-1] == SW'(u)), .waddr_i(PAW'(bank_dly[ADD_LAT-1])), .wmask_i(1'b1), .wdata_i(sum),
        .re_i('1), .raddr_i(ra), .rdata_o(rd));
    assign acc_rb[u]  = rd[0];
    assign acc_cur[u] = rd[1];
  end
  always_comb for (int u = 0; u < U; u++) partial_o[u] = wr_mask[rd_bank][u] ? acc_rb[u] : '0;

`ifndef SYNTHESIS
  // An add must not read a slot whose earlier add is in flight (the one at ADD_LAT-1 writes back this cycle, after the read).
  logic slot_in_flight;
  a_bank_free: assert property (@(posedge clk_i) disable iff (!rstn_i) (prod_tick && n_prod == '0) |-> !taken[cur])
    else $error("ProcessingElement: a set started in bank %0d before the reader released it", cur);
  a_flags_aligned: assert property (@(posedge clk_i) disable iff (!rstn_i) prod_v == (v_d[MUL_LAT-1] && inb_d[MUL_LAT-1]))
    else $error("ProcessingElement: the pass flags are out of step with the multiplier");
  a_fresh_slot0: assert property (@(posedge clk_i) disable iff (!rstn_i) (prod_v && u_cnt == '0 && prod_fresh) |-> slot == '0)
    else $error("ProcessingElement: a new set started part way through a bank's slots");
  a_release_final: assert property (@(posedge clk_i) disable iff (!rstn_i) release_i |-> final_o[rd_bank])
    else $error("ProcessingElement: bank %0d released before its set was final", rd_bank);
  a_pack_range: assert property (@(posedge clk_i) disable iff (!rstn_i) v_i |-> int'(pack_i) < LGK)
    else $error("ProcessingElement: pack shift %0d leaves blocks narrower than 2 of K=%0d", pack_i, K);
  a_pack_count: assert property (@(posedge clk_i) disable iff (!rstn_i)
                                 (prod_tick && n_prod == CW'(K - 1)) |-> (int'(u_cnt) + int'(prod_v)) == (K >> int'(prod_pack)))
    else $error("ProcessingElement: a pass counted %0d products, its block holds %0d", int'(u_cnt) + int'(prod_v),
                K >> int'(prod_pack));
  always_comb begin
    slot_in_flight = 1'b0;
    for (int i = 0; i < ADD_LAT; i++) if (v_dly[i] && bank_dly[i] == cur && slot_dly[i] == slot) slot_in_flight = 1'b1;
  end
  a_slot_ready: assert property (@(posedge clk_i) disable iff (!rstn_i) prod_v |-> !slot_in_flight)
    else $error("ProcessingElement: add into bank %0d slot %0d issued while an earlier add to it is in flight", cur, slot);
`endif

endmodule
