// Mnara M0 tensor engine: multiply-and-add lanes, a banked weight store that can learn,
// an activation register, and a checker that seals a bank with two signatures, checks
// every learn against them and can undo a learn exactly (see "the checker" below).
//
// RUNNING. The weight store holds BANKS sets of LANES weights. Activations are
// streamed in. A `fire` multiplies every activation by its 4-bit weight from the
// chosen bank and adds the products to a 24-bit running sum.
//
// TRAINING. Each weight is kept as a 12-bit master copy. Fire uses only its top
// 4 bits, so the arithmetic of running is still 4-bit. A `learn` command takes a
// 4-bit error and moves every master copy in the chosen bank by
// (activation x error) / 4^rate. That is one step of the delta rule: the change
// to a weight is its input times the error at its output. The lower 8 bits let
// many small steps add up before the 4-bit weight changes. A `probe` reads one
// master copy back.
//
// TRAINING THROUGH TWO LAYERS. A `back` command multiplies one weight by a 4-bit
// error and adds the product to the running sum. Fire adds along a bank; back,
// given once for each bank, adds across the banks. That is the multiply by the
// transpose that carries an output error back to the layer before, so that layer
// can be taught with `learn` as well.
//
// The work is split into short steps, one a clock, so that every step fits in
// 20 ns (50 MHz) on a 180 nm process:
//   step 1   the pins are stored
//   step 2   the command is decoded
//   step 3   it is carried out. A load lands. A fire takes its bank's 4-bit weights
//            and a copy of the activations. A probe or a back takes its master copy.
//            A learn takes the activations and its error
//   step 4   each lane multiplies, in two halves (the same multipliers serve a fire
//            and a learn)
//   step 5   the halves are joined into products
//   step 6   products are added in pairs. A learn's products are divided by its rate
//   step 7   pairs are added in fours. A learn picks its bank's master copies
//   step 8   the fours are added. A learn adds its changes to the copies
//   step 9   the low 12 bits of the running sum are updated. A learn's copies are
//            written back, stopping at their largest and smallest values
//   step 10  the high 12 bits of the running sum are updated and a fire is counted
// So a fire's, back's or probe's result is complete nine clocks after the command is
// presented, and a learn's new weights are in place eight clocks after. Commands may
// be given on every clock: each one moves through the steps behind the one before.
// A fire uses the weights and activations as they stand on its step 3: a load given
// straight after it does not change its answer. Three rules follow from a learn
// taking several clocks:
//   - a fire, back or probe sees a learn's new weights only if it is presented seven
//     or more clocks after the learn;
//   - a weight loaded into a bank while a learn for that bank is on its way wins,
//     and the learn is lost;
//   - of two learns for the same bank presented one or two clocks apart, only the
//     later takes effect. Three clocks apart, both do.
// In view 0 the byte selector `show` acts at once; in the checker's views 1 to 3 the
// byte shown is the one `show` chose on the clock before.
//
// Two things keep each step short on a slow process. Every add is done in three
// parts at once (module mnara_add), so a carry never has to cross the whole word.
// And a signal that many cells need, such as "bank 2 is loading", is kept in
// several registers that hold the same value, one for each lane, so that no
// register has to drive more than about a dozen cells.
//
// SLEEPING. Only the registers that watch the pins, count the gate's clocks and hold
// the checker's display are clocked all the time. Every
// other register gets its clock through one gate, which opens when a command, a
// clear or a reset has been read from the pins and closes again once the command
// has passed through every step, and stays open while the checker is at work. An idle
// chip clocks 47 of its registers.
// Command 7 with 0 in data[7:4] carries nothing out but keeps the gate open: a host
// that holds it on the pins whenever it has no work has a chip that never sleeps.
// With 1 to 8 in data[7:4] it is a command for the checker; 9 to 15 do nothing, as 0.
// The pins follow the Tiny Tapeout module template.
//
//   ui_in[7:0]   data. load weight: weight in [3:0]. load activation: all 8 bits.
//                learn: error in [3:0], rate in [5:4]. probe: lane in [2:0].
//                back: lane in [2:0], error in [7:4].
//   uio_in[7], uio_in[1:0]   command: 0 idle, 1 load weight, 2 load activation,
//                3 fire, 4 learn, 5 probe, 6 back, 7 with 0 in data[7:4]: stay
//                awake (nothing is carried out, but the clock is kept on); with
//                1 to 8 there: a command for the checker
//   uio_in[2]    clear the sum and the count, and drop every fire, back or probe still
//                on its way (weights and activations are kept; loads and learn still happen)
//   uio_in[4:3]  which byte to show: 0 sum[7:0], 1 sum[15:8], 2 sum[23:16], 3 count
//   uio_in[6:5]  weight bank, for load weight, fire, learn, probe and back, and for
//                the checker's seal, check and flip
//   uo_out[7:0]  the chosen byte
//
// A load pushes the new value into slot 0 and moves the others up one slot. A
// loaded weight becomes a master copy with its lower 8 bits zero.
// Fire pairs activation slot i with weight slot i of the chosen bank.
// A probe replaces the running sum with the chosen master copy, sign-extended.
// A back uses the top 4 bits of the chosen master copy, as a fire does.
`default_nettype none

// a + b + cin, in three parts. The upper two parts are each worked out twice, for a
// carry in of 0 and of 1, and the right answer is picked when the carry is known.
module mnara_add #(
    parameter integer W = 12
) (
    input  wire [W-1:0] a,
    input  wire [W-1:0] b,
    input  wire         cin,
    output wire [W-1:0] sum,
    output wire         cout
);
    localparam integer L0 = W / 3;
    localparam integer L1 = W / 3;
    localparam integer L2 = W - L0 - L1;

    wire [L0:0] s0  = {1'b0, a[L0-1:0]} + {1'b0, b[L0-1:0]} + {{L0{1'b0}}, cin};
    wire [L1:0] s1a = {1'b0, a[L0+L1-1:L0]} + {1'b0, b[L0+L1-1:L0]};
    wire [L1:0] s1b = {1'b0, a[L0+L1-1:L0]} + {1'b0, b[L0+L1-1:L0]} + {{L1{1'b0}}, 1'b1};
    wire [L2:0] s2a = {1'b0, a[W-1:L0+L1]} + {1'b0, b[W-1:L0+L1]};
    wire [L2:0] s2b = {1'b0, a[W-1:L0+L1]} + {1'b0, b[W-1:L0+L1]} + {{L2{1'b0}}, 1'b1};
    wire [L1:0] s1  = s0[L0] ? s1b : s1a;
    wire [L2:0] s2  = s1[L1] ? s2b : s2a;

    assign sum  = {s2[L2-1:0], s1[L1-1:0], s0[L0-1:0]};
    assign cout = s2[L2];
endmodule

// Lets the clock through only while `enable` is 1. `enable` is taken while the clock
// is low, so the gated clock never has a short pulse. On the chip this is the
// library's clock-gating cell; MNARA_SIM swaps in a plain description for simulation.
module mnara_clock_gate (
    input  wire clk,
    input  wire enable,
    output wire gated
);
`ifdef MNARA_SIM
    reg open;
    always @(clk or enable) if (!clk) open = enable;
    assign gated = clk & open;
`else
    gf180mcu_fd_sc_mcu7t5v0__icgtp_4 gate (.CLK(clk), .E(enable), .TE(1'b0), .Q(gated));
`endif
endmodule

module tt_um_mnara_engine #(
    parameter integer LANES = 8,         // must be 8: the adding steps are written for eight lanes
    parameter integer BANKS = 4          // must be 4
) (
    input  wire [7:0] ui_in,
    output wire [7:0] uo_out,
    input  wire [7:0] uio_in,
    output wire [7:0] uio_out,
    output wire [7:0] uio_oe,
    input  wire       ena,
    input  wire       clk,
    input  wire       rst_n
);
    localparam [2:0] LOAD_WEIGHT = 3'd1, LOAD_ACT = 3'd2, FIRE = 3'd3, LEARN = 3'd4, PROBE = 3'd5, BACK = 3'd6;
    localparam integer MW = 12;              // bits in a master copy: 4 the arithmetic uses, 8 below them
    localparam integer BW = MW * LANES;      // bits in one bank
    localparam [1:0] NOTHING = 2'd0, A_FIRE = 2'd1, A_PROBE = 2'd2, A_BACK = 2'd3;

    wire [1:0] show = uio_in[4:3];
    genvar g;

    // ------------------------------------------------------------------ copies
    // Several registers below hold the same value, so that each drives only a few
    // cells. A synthesis tool merges registers it can see are the same. `never` is
    // eight signals that are always 0, written in a way the merging step does not see
    // through (all four of some signals are 1 and none of them is). Each copy is given
    // a different one, which keeps the copies apart; the later logic step works out
    // that they are 0 and drops them.
    wire [10:0] never_from;
    wire [7:0]  never = (never_from[7:0] & never_from[8:1] & never_from[9:2] & never_from[10:3])
                      & ~(never_from[7:0] | never_from[8:1] | never_from[9:2] | never_from[10:3]);

    // ------------------------------------------------------------------ the pins
    // The pins are read on the falling edge of the clock, half a clock before step 1.
    // So a host that changes them on the rising edge, or soon after, is read safely
    // whatever the delay of the clock inside the chip.
    reg [7:0] pin_data;
    reg [2:0] pin_command;
    reg       pin_clear;
    reg [1:0] pin_bank;
    reg       pin_reset;
    reg [1:0] pin_show;
    always @(negedge clk) begin
        pin_show    <= uio_in[4:3];
        pin_data    <= ui_in;
        pin_command <= {uio_in[7], uio_in[1:0]};
        pin_clear   <= uio_in[2];
        pin_bank    <= uio_in[6:5];
        pin_reset   <= !rst_n;
    end

    // ------------------------------------------------------------------ reset
    // The reset pin is stored, then copied to one register for each group of cells it
    // clears. It clears the stores, the sum and everything that says a command is on
    // its way. The registers that only carry numbers from step to step need no reset.
    reg             reset_in;
    reg [BANKS-1:0] reset_bank;
    reg             reset_acts, reset_way, reset_write, reset_sum, reset_ext;
    wire            gclk;                    // the gated clock (see "the clock" below)
    always @(posedge clk) reset_in <= pin_reset;
    always @(posedge gclk) begin : block1
        integer i, b;
        reset_bank  <= {BANKS{reset_in}} ^ never[BANKS-1:0];
        reset_acts  <= reset_in ^ never[4];
        reset_way   <= reset_in ^ never[5];
        reset_write <= reset_in ^ never[6];
        reset_sum   <= reset_in ^ never[7];
        reset_ext   <= reset_in;
    end

    // ------------------------------------------------------------------ step 1: the pins, stored
    reg [7:0] in_data;
    reg [2:0] in_command;
    reg       in_clear;
    reg [1:0] in_bank;
    reg [1:0] in_show;
    reg       in_reads;                      // the command is a probe or a back
    always @(posedge clk) begin : block2
        integer i, b;
        in_reads   <= (pin_command == PROBE || pin_command == BACK) && !pin_clear;
        in_show    <= pin_show;
        in_data    <= pin_data;
        in_command <= pin_command;
        in_clear   <= pin_clear;
        in_bank    <= pin_bank;
    end
    assign never_from = {in_clear, in_bank, in_data};

    // ------------------------------------------------------------------ the clock
    // The registers above watch the pins and are clocked all the time. Every register
    // below gets its clock through one gate. It opens for the clock on which a
    // command, a clear or a reset read from the pins reaches step 2, and stays open
    // for LINGER more clocks. A command needs eight of those LINGER clocks to pass
    // through steps 3 to 10; the rest are spare. Command 7 opens the gate too, and with
    // 0 in data[7:4] does nothing else, so sleeping can be switched off from the pins. While the gate is shut nothing is on its way, so
    // no register below would change anything that matters.
    localparam [3:0] LINGER = 4'd11;
    reg  [3:0] linger;
    wire wake  = reset_in || in_clear || (in_command != 3'd0);
    reg  w_busy;                             // the checker is at work (see "the checker")
    reg  [LANES-1:0] rd_hot;                 // the lane it reads next, a bit for each lane
    reg  [1:0] w_bank;                       // and the bank
    wire awake = wake || (linger != 4'd0) || w_busy;
    always @(posedge clk) linger <= wake ? LINGER : (linger != 4'd0) ? linger - 4'd1 : 4'd0;
    mnara_clock_gate gate (.clk(clk), .enable(awake), .gated(gclk));

    // ------------------------------------------------------------------ step 2: the command, decoded
    reg [7:0] data;
    reg [1:0] bank;
    reg       fire, probe, back, learn, loading;
    reg       load_act, ext;                 // a load activation; command 7, which carries the checker's commands
    reg             clear_way, clear_low, clear_high;
    reg [LANES-1:0] fire_lane;            // fire, once for each lane
    reg [LANES-1:0] load_act_lane;        // load activation, once for each lane
    reg [LANES*BANKS-1:0] load_weight_lane;   // [LANES*b + i]: bank b is loading, for lane i
    reg [LANES*BANKS-1:0] chosen_lane;        // [LANES*b + i]: bank b is chosen, for lane i
    reg [LANES*BANKS-1:0] slot_bank;          // [LANES*b + i]: slot i is asked for, for bank b
    reg [BANKS-1:0] chosen_bank;                         // bank b is chosen, for a probe or a back
    reg [3:0] by_first;                      // what lane 0 multiplies by when it is not a fire
    reg [3:0] by_rest_a, by_rest_b;   // and lanes 1 to 3, and 4 to 7

    wire is_fire  = (in_command == FIRE)  && !in_clear;
    wire is_probe = (in_command == PROBE) && !in_clear;
    wire is_back  = (in_command == BACK)  && !in_clear;
    wire is_learn = (in_command == LEARN);
    // the checker reads master copies through the probe's read path, unless a probe or
    // a back needs it on this clock (and then the checker stops: see "the checker")
    wire       steal    = w_busy && !in_reads;
    wire [1:0] sel_bank = steal ? w_bank  : in_bank;
    always @(posedge gclk) begin : block3
        integer i, b;
        data       <= in_data;
        bank       <= in_bank;
        clear_way  <= in_clear ^ never[0];
        clear_low  <= in_clear ^ never[1];
        clear_high <= in_clear ^ never[2];
        fire       <= is_fire;
        probe      <= is_probe;
        back       <= is_back;
        learn      <= is_learn;
        loading    <= (in_command == LOAD_WEIGHT);
        load_act   <= (in_command == LOAD_ACT);
        ext        <= (in_command == 3'd7);
        fire_lane     <= {LANES{is_fire}} ^ never;
        load_act_lane <= {LANES{in_command == LOAD_ACT}} ^ never;
        for (b = 0; b < BANKS; b = b + 1) begin
            chosen_bank[b] <= sel_bank == b;
            for (i = 0; i < LANES; i = i + 1) begin
                load_weight_lane[LANES*b + i] <= ((in_command == LOAD_WEIGHT) && in_bank == b) ^ never[i];
                chosen_lane[LANES*b + i]      <= (in_bank == b) ^ never[i];
                slot_bank[LANES*b + i]        <= (steal ? rd_hot[i] : (in_data[2:0] == i)) ^ never[b];
            end
        end
        // a learn multiplies every activation by its error. A back multiplies one
        // weight by its error, and borrows lane 0 to do it
        by_first  <= is_learn ? in_data[3:0] : is_back ? in_data[7:4] : 4'd0;
        by_rest_a <= (is_learn ? in_data[3:0] : 4'd0) ^ {4{never[0]}};
        by_rest_b <= (is_learn ? in_data[3:0] : 4'd0) ^ {4{never[1]}};
    end

    // ------------------------------------------------------------------ the stores
    reg [BW*BANKS-1:0] weights;              // bank b, slot i is weights[BW*b + MW*i +: MW]
    reg [8*LANES-1:0]  acts;                 // slot i is acts[8*i +: 8]

    // ------------------------------------------------------------------ what each step holds
    reg [1:0] kind3, kind4, kind5, kind6, kind7, kind8, kind9;   // the fire, probe or back that has done that step
    reg       learn3, learn4, learn5, learn6, learn7;            // the learn that has done that step
    reg [1:0] lbank3, lbank4, lbank5, lbank6, lbank7;            // and its bank
    reg [1:0] rate3, rate4;                                      // and its rate
    reg [4*LANES-1:0]     rate_lane;      // step 5: [4*i + r]: the rate is r, for lane i
    reg [LANES*BANKS-1:0] read_lane;      // step 6: [LANES*b + i]: the learn's bank is b, for lane i
    reg [LANES*BANKS-1:0] write_lane;     // step 8: [LANES*b + i]: write bank b, for lane i

    reg [8*LANES-1:0]  took_acts;            // step 3
    reg [4*LANES-1:0]  took_by;              //         what each lane multiplies by: a weight, or an error
    reg [MW-1:0]       aside_master;         //         a probe's master copy
    reg [10*LANES-1:0] half_low, half_high;  // step 4
    reg [MW-1:0]       carried;              //         a probe's master copy
    reg [12*LANES-1:0] products;             // step 5
    reg [13*4-1:0]     pairs;                // step 6
    reg [12*LANES-1:0] changes6, changes7;   // steps 6 and 7: a learn's changes
    reg [14*2-1:0]     fours;                // step 7
    reg [BW-1:0]       read7;                //         the master copies a learn read
    reg [14:0]         total;                // step 8
    reg [13*LANES-1:0] summed;               //         copies plus changes, one bit wider
    reg [11:0]         low, high;            // the running sum
    reg                carry;                // from step 9 to step 10
    reg [11:0]         upper;
    reg [7:0]          count;

    // ------------------------------------------------------------------ step 3: reads
    // for a fire, the top 4 bits of each weight of the chosen bank
    reg [4*LANES-1:0] fire_weight;
    // for a probe or a back, one master copy: first the slot within each bank, then the bank
    reg [MW*BANKS-1:0] slot_of_bank;
    reg [MW-1:0]       probed;
    always @* begin : block4
        integer i, b;
        fire_weight  = {4*LANES{1'b0}};
        slot_of_bank = {MW*BANKS{1'b0}};
        probed       = {MW{1'b0}};
        for (b = 0; b < BANKS; b = b + 1) begin
            for (i = 0; i < LANES; i = i + 1) begin
                fire_weight[4*i +: 4] = fire_weight[4*i +: 4]
                    | (weights[BW*b + MW*i + MW-4 +: 4] & {4{chosen_lane[LANES*b + i]}});
                slot_of_bank[MW*b +: MW] = slot_of_bank[MW*b +: MW]
                    | (weights[BW*b + MW*i +: MW] & {MW{slot_bank[LANES*b + i]}});
            end
        end
        for (b = 0; b < BANKS; b = b + 1)
            probed = probed | (slot_of_bank[MW*b +: MW] & {MW{chosen_bank[b]}});
    end

    // what a learn will write: its sums, stopped at the largest and smallest values
    reg [BW-1:0] stopped;
    reg  [LANES-1:0] q_en;                   // the checker writes this lane's master copy, on the next clock
    wire [LANES-1:0] q_go;                   // asked for now: q_en's next value
    wire [MW-1:0]    q_val;                  //         and the value to write
    always @* begin : block5
        integer i, b;
        for (i = 0; i < LANES; i = i + 1) begin
            if (summed[13*i + 12] != summed[13*i + 11])
                stopped[MW*i +: MW] = summed[13*i + 12] ? 12'h800 : 12'h7FF;
            else
                stopped[MW*i +: MW] = summed[13*i +: 12];
        end
    end

    // ------------------------------------------------------------------ step 3: the stores
    // A weight being loaded wins over a learn's write to the same bank.
    always @(posedge gclk) begin : block6
        integer i, b;
        for (b = 0; b < BANKS; b = b + 1) begin
            for (i = 0; i < LANES; i = i + 1) begin
                if (reset_bank[b])
                    weights[BW*b + MW*i +: MW] <= {MW{1'b0}};
                else if (load_weight_lane[LANES*b + i])
                    weights[BW*b + MW*i +: MW] <= (i == 0) ? {data[3:0], 8'd0}
                                                           : weights[BW*b + MW*((i == 0) ? 0 : i - 1) +: MW];
                else if (write_lane[LANES*b + i])
                    weights[BW*b + MW*i +: MW] <= stopped[MW*i +: MW];
            end
        end
        for (i = 0; i < LANES; i = i + 1) begin
            if (reset_acts)
                acts[8*i +: 8] <= 8'd0;
            else if (load_act_lane[i])
                acts[8*i +: 8] <= (i == 0) ? data : acts[8*((i == 0) ? 0 : i - 1) +: 8];
        end
    end

    // ------------------------------------------------------------------ step 3: what the command takes with it
    always @(posedge gclk) begin : block7
        integer i, b;
        // a back puts its weight where lane 0's activation would be
        took_acts[7:0] <= back ? {{4{probed[MW-1]}}, probed[MW-1:MW-4]} : acts[7:0];
        took_acts[8*LANES-1:8] <= acts[8*LANES-1:8];
        for (i = 0; i < LANES; i = i + 1)
            took_by[4*i +: 4] <= fire_lane[i] ? fire_weight[4*i +: 4]
                               : (i == 0) ? by_first : (i < 4) ? by_rest_a : by_rest_b;
        aside_master <= probed;
        lbank3 <= bank;
        rate3  <= data[5:4];
    end

    // ------------------------------------------------------------------ step 4: multiply, in two halves
    // weight = 4 * (its top two bits, signed) + (its bottom two bits)
    wire [10*LANES-1:0] half_low_next, half_high_next;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : multiply
            wire [9:0] act10  = {{2{took_acts[8*g + 7]}}, took_acts[8*g +: 8]};
            wire [9:0] twice  = {act10[8:0], 1'b0};
            wire [3:0] by4    = took_by[4*g +: 4];
            mnara_add #(.W(10)) add_low (
                .a(by4[0] ? act10 : 10'd0), .b(by4[1] ? twice : 10'd0), .cin(1'b0),
                .sum(half_low_next[10*g +: 10]), .cout());
            // a - b is a + not(b) + 1
            mnara_add #(.W(10)) add_high (
                .a(by4[2] ? act10 : 10'd0), .b(by4[3] ? ~twice : 10'h3FF), .cin(1'b1),
                .sum(half_high_next[10*g +: 10]), .cout());
        end
    endgenerate

    // ------------------------------------------------------------------ step 5: join the halves
    wire [12*LANES-1:0] joined;
    reg                 probe4;              // the command that has done step 4 is a probe
    generate
        for (g = 0; g < LANES; g = g + 1) begin : joiner
            mnara_add #(.W(12)) add (
                .a({{2{half_low[10*g + 9]}}, half_low[10*g +: 10]}),
                .b({half_high[10*g +: 10], 2'b00}), .cin(1'b0),
                .sum(joined[12*g +: 12]), .cout());
        end
    endgenerate

    // ------------------------------------------------------------------ step 6: pairs, and a learn's rate
    wire [13*4-1:0]     pairs_next;
    reg  [12*LANES-1:0] changes_next;
    generate
        for (g = 0; g < 4; g = g + 1) begin : pair
            mnara_add #(.W(13)) add (
                .a({products[24*g + 11],      products[24*g      +: 12]}),
                .b({products[24*g + 23],      products[24*g + 12 +: 12]}), .cin(1'b0),
                .sum(pairs_next[13*g +: 13]), .cout());
        end
    endgenerate
    reg [11:0] change;
    always @* begin : block8
        integer i, b;
        for (i = 0; i < LANES; i = i + 1) begin
            change = products[12*i +: 12];
            // divide by 1, 4, 16 or 64
            changes_next[12*i +: 12] =
                  (change                           & {12{rate_lane[4*i + 0]}})
                | ({{2{change[11]}}, change[11:2]}  & {12{rate_lane[4*i + 1]}})
                | ({{4{change[11]}}, change[11:4]}  & {12{rate_lane[4*i + 2]}})
                | ({{6{change[11]}}, change[11:6]}  & {12{rate_lane[4*i + 3]}});
        end
    end

    // ------------------------------------------------------------------ step 7: fours, and a learn's read
    wire [14*2-1:0] fours_next;
    generate
        for (g = 0; g < 2; g = g + 1) begin : four
            mnara_add #(.W(14)) add (
                .a({pairs[26*g + 12], pairs[26*g      +: 13]}),
                .b({pairs[26*g + 25], pairs[26*g + 13 +: 13]}), .cin(1'b0),
                .sum(fours_next[14*g +: 14]), .cout());
        end
    endgenerate
    reg [BW-1:0] read_next;
    always @* begin : block9
        integer i, b;
        read_next = {BW{1'b0}};
        for (b = 0; b < BANKS; b = b + 1)
            for (i = 0; i < LANES; i = i + 1)
                read_next[MW*i +: MW] = read_next[MW*i +: MW]
                    | (weights[BW*b + MW*i +: MW] & {MW{read_lane[LANES*b + i]}});
    end

    // ------------------------------------------------------------------ step 8: the total, and a learn's add
    wire [14:0] total_next;
    mnara_add #(.W(15)) add_total (
        .a({fours[13], fours[13:0]}), .b({fours[27], fours[27:14]}), .cin(1'b0),
        .sum(total_next), .cout());
    wire [13*LANES-1:0] summed_next;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : move
            mnara_add #(.W(13)) add (
                .a({read7[MW*g + 11], read7[MW*g +: MW]}),
                .b({changes7[12*g + 11], changes7[12*g +: 12]}), .cin(1'b0),
                .sum(summed_next[13*g +: 13]), .cout());
        end
    endgenerate

    // ------------------------------------------------------------------ steps 9 and 10: the running sum
    wire [11:0] low_sum;
    wire        low_carry;
    mnara_add #(.W(12)) sum_low (
        .a(low), .b(total[11:0]), .cin(1'b0), .sum(low_sum), .cout(low_carry));
    wire [11:0] total_up = {{9{total[14]}}, total[14:12]};
    wire [11:0] high_sum;
    mnara_add #(.W(12)) sum_high (
        .a(high), .b(upper), .cin(carry), .sum(high_sum), .cout());

    // a load into a bank drops a learn for that bank that is still on its way
    wire lost3 = loading && lbank3 == bank;
    wire lost4 = loading && lbank4 == bank;
    wire lost5 = loading && lbank5 == bank;
    wire lost6 = loading && lbank6 == bank;
    wire lost7 = loading && lbank7 == bank;

    // steps 4 to 8: numbers only, so no reset
    always @(posedge gclk) begin : block10
        integer i, b;
        half_low  <= half_low_next;
        half_high <= half_high_next;
        carried   <= aside_master;
        probe4    <= kind3 == A_PROBE;
        products  <= joined;
        if (probe4) products[11:0] <= carried;
        pairs     <= pairs_next;
        changes6  <= changes_next;
        fours     <= fours_next;
        // the checker writes a master copy the way a learn does: its value goes through
        // step 8's add in place of the copy read, plus nothing, so no choice follows the add
        for (i = 0; i < LANES; i = i + 1) begin
            read7[MW*i +: MW]    <= q_go[i] ? q_val : read_next[MW*i +: MW];
            changes7[12*i +: 12] <= q_go[i] ? 12'd0 : changes6[12*i +: 12];
        end
        total     <= total_next;
        summed    <= summed_next;
        lbank4 <= lbank3;  rate4 <= rate3;
        lbank5 <= lbank4;
        lbank6 <= lbank5;
        lbank7 <= lbank6;
        for (i = 0; i < LANES; i = i + 1) begin
            rate_lane[4*i + 0] <= (rate4 == 2'd0) ^ never[i];
            rate_lane[4*i + 1] <= (rate4 == 2'd1) ^ never[i];
            rate_lane[4*i + 2] <= (rate4 == 2'd2) ^ never[i];
            rate_lane[4*i + 3] <= (rate4 == 2'd3) ^ never[i];
            for (b = 0; b < BANKS; b = b + 1)
                read_lane[LANES*b + i] <= (lbank5 == b) ^ never[i];
        end
    end

    // the learn on its way
    reg write_any;                           // a learn writes on the next clock
    always @(posedge gclk) begin : block11
        integer i, b;
        write_any <= !reset_write && learn7 && !lost7;
        if (reset_way) begin
            learn3 <= 1'b0;  learn4 <= 1'b0;  learn5 <= 1'b0;  learn6 <= 1'b0;  learn7 <= 1'b0;
        end else begin
            learn3 <= learn;
            learn4 <= learn3 && !lost3;
            learn5 <= learn4 && !lost4;
            learn6 <= learn5 && !lost5;
            learn7 <= learn6 && !lost6;
        end
        for (b = 0; b < BANKS; b = b + 1)
            for (i = 0; i < LANES; i = i + 1)
                write_lane[LANES*b + i] <= (!reset_write && ((learn7 && !lost7 && lbank7 == b)
                                                             || (q_en[i] && w_bank == b))) ^ never[i];
    end

    // the fire, probe or back on its way. A clear drops every one of them
    always @(posedge gclk) begin : block12
        integer i, b;
        if (reset_way || clear_way) begin
            kind3 <= NOTHING;  kind4 <= NOTHING;  kind5 <= NOTHING;  kind6 <= NOTHING;
            kind7 <= NOTHING;  kind8 <= NOTHING;  kind9 <= NOTHING;
        end else begin
            kind3 <= fire ? A_FIRE : probe ? A_PROBE : back ? A_BACK : NOTHING;
            kind4 <= kind3;  kind5 <= kind4;  kind6 <= kind5;
            kind7 <= kind6;  kind8 <= kind7;  kind9 <= kind8;
        end
    end

    // step 9: the low half
    always @(posedge gclk) begin : block13
        integer i, b;
        if (reset_sum || clear_low) begin
            low <= 12'd0;  carry <= 1'b0;  upper <= 12'd0;
        end else if (kind8 == A_FIRE || kind8 == A_BACK) begin
            low   <= low_sum;
            carry <= low_carry;
            upper <= total_up;
        end else if (kind8 == A_PROBE) begin
            low   <= total[11:0];
            carry <= 1'b0;
            upper <= total_up;
        end
    end

    // step 10: the high half
    always @(posedge gclk) begin : block14
        integer i, b;
        if (reset_sum || clear_high) begin
            high <= 12'd0;  count <= 8'd0;
        end else begin
            if (kind9 == A_FIRE || kind9 == A_BACK) high <= high_sum;
            else if (kind9 == A_PROBE)              high <= upper;
            if (kind9 == A_FIRE)                    count <= count + 8'd1;
        end
    end


    // ------------------------------------------------------------------ the checker
    // One bank at a time can be SEALED: the chip adds up its eight master copies two
    // ways and keeps the two totals as the bank's signatures:
    //     sig0 = W0 + W1 + ... + W7          sig1 = 8*W0 + 7*W1 + ... + 1*W7
    // From then on every learn for that bank is checked. The checker walks the eight
    // lanes one a clock, reading each copy through the probe's read path, works the
    // learn's change d out again with a multiplier of its own, and takes W - d (what
    // each copy was before the learn, unless the copy stopped at its largest or
    // smallest value and something was thrown away) from the signatures:
    //     T0 = sig0 - sum(W - d)             T1 = sig1 - weighted sum(W - d)
    // Both must come to 0. If exactly one copy sits at a stop, T0 is what that stop
    // threw away (so its sign must point past the stop), and T1 must be T0 times that
    // lane's weight in sig1 (8 for lane 0 down to 1 for lane 7): so the signatures both check the learn and give back
    // what it lost. Two or more copies at a stop cannot be told apart with two
    // signatures: the learn is marked as not checked. A second walk then adds up the
    // copies as they stand, for the new signatures. A learn found wrong removes the
    // seal and leaves T0 and T1 to be read.
    //
    // A checked learn can be UNDONE exactly: a walk writes W - d back, the lost amount
    // is added to the lane that stopped, and a last walk takes the signatures again.
    //
    // CHECK compares the sealed bank with its signatures (any fault in one or two copies
    // changes at least one of them). FLIP turns over one bit of one copy without
    // telling the signatures, and ARM does the same to the result of the next checked
    // learn, so that the checks can be measured on the chip itself.
    //
    // The checker's commands are command 7 with a code in the top half of the data:
    //   1 seal the bank            2 check the bank        3 undo the last learn
    //   4 flip bit data[3:0] of the target lane of the bank
    //   5 target lane = data[2:0]  6 view = data[1:0]      7 arm bit data[3:0]
    //   8 clear the flags          0 and the rest: nothing (stay awake)
    // A load, a learn, a probe or a back given while the checker is at work stops it,
    // and a bank it was sealing, checking a learn of, or undoing loses its seal. A
    // weight loaded into the sealed bank removes its seal. Fires do not disturb it.
    //
    // View 0 shows the sum and count as before. Views 1 to 3 show the checker:
    //   view 1: flags; {0, lane at a stop, seal of each bank}; 0; {4'hA, 00, sig1[17:16]}
    //   view 2: sig0 low, sig0 high, sig1 low, sig1 middle
    //   view 3: T0 low, T0 high, T1 low, T1 high (after a check that found a fault)
    // flags = {at work, can undo, refused, stopped, not checked, 0, learn wrong, bank wrong}
    localparam [2:0] W_IDLE = 3'd0, W_SEAL = 3'd1, W_CHECK = 3'd2, W_VERIFY = 3'd3, W_UNDO = 3'd4,
                     W_FLIP = 3'd5;
    reg [2:0]  w_mode;
    reg        w_pre;                     // waiting for the learn's write
    reg [1:0]  w_ph;                      // 0 the walk that works the learn back, 1 the lane at a stop, 2 new signatures
    reg [3:0]  w_t;
    reg [1:0]  w_rate;
    reg [3:0]  w_e, w_bit;
    reg [2:0]  w_lane;                    // for a flip
    reg        w_arm;
    reg [1:0]  w_k;                       // copies found at a stop: 0, 1, or 2 for more
    reg [2:0]  w_j;                       // the lane at a stop
    reg        w_top;                     // and the stop: its largest value, or its smallest
    reg        w_bad;                     // a copy sat at a stop that its change pointed away from
    reg [11:0] w_c;                       // what the stop threw away
    reg        w_ok;                      // the learn passed its check

    reg        sealed;
    reg [1:0]  seal_bank;
    reg [15:0] sig0;
    reg [17:0] sig1;
    reg        jr_valid, jr_k1;           // the last checked learn can be undone; it had a copy at a stop
    reg        f_store, f_learn, f_unver, f_refused, f_inter;
    reg [1:0]  view;
    reg        view_on;
    reg [2:0]  target;
    reg        armed;
    reg [3:0]  arm_bit;

    // the walk. Every signal that steers the numbers is first stored in a register of
    // its own, so each step is: state, then steering register, then numbers.
    // With t the walk's clock and lane L:  t = L    the lane is put in rd_hot
    //   t = L+1  its slot is chosen, and its activation is multiplied
    //   t = L+2  its copy is in aside_master, beside its change
    //   t = L+3  W - d is in u               t = L+4  u is in x0
    //   t = L+5  added into acc0             t = L+6  acc0 is in y
    //   t = L+7  added into acc1.            The verdict is on t = 15.
    // The two sums add on every clock: when nothing is passing, they add 0.
    reg [9:0]  h_lo, h_hi;
    reg [11:0] prod, u;
    reg [11:0] x0;                        // what acc0 takes in next, and its carry in
    reg        cx0;
    reg [16:0] acc0;                      // T0, or a sum of copies
    reg [18:0] y;                         // what acc1 takes in next, and its carry in
    reg        cy;
    reg [18:0] acc1;                      // T1, or a weighted sum of copies
    reg [11:0] pb;                        // a copy with a bit turned over
    reg [3:0]  by_r;                      // steering: what the multiplier multiplies by
    reg        s_fix;                     //   u takes aside_master + w_c, for the lane that stopped
    reg        s_x0, s_take;              //   x0 takes u, or its inverse
    reg        s_y, s_ny;                 //   y takes acc0, or its inverse
    reg        s_save0, s_save1;          //   the signatures take the sums
    reg        s_clear, s_start;          //   the sums start from 0, or from the signatures

    wire       two_part = (w_mode == W_VERIFY) || (w_mode == W_UNDO);
    wire       in_walk  = (w_mode == W_SEAL) || (w_mode == W_CHECK) || (two_part && !w_pre && w_ph != 2'd1);
    wire       fix_v    = (w_mode == W_VERIFY) && !w_pre && (w_ph == 2'd1);
    wire       fix_u    = (w_mode == W_UNDO) && (w_ph == 2'd1);
    wire       back_u   = (w_mode == W_UNDO) && (w_ph == 2'd0);
    wire [2:0] rd_lane  = fix_u ? w_j : (w_mode == W_FLIP || w_pre) ? w_lane : w_t[2:0];
    wire       taking   = (w_mode == W_CHECK) || (w_mode == W_VERIFY && w_ph == 2'd0);   // acc0 goes down
    wire       v_u      = in_walk && (w_t >= 4'd3) && (w_t <= 4'd10);
    wire       v_wr     = back_u && (w_t >= 4'd4) && (w_t <= 4'd11);
    wire       v_y      = in_walk && (w_t >= 4'd5) && (w_t <= 4'd12);
    wire       saving   = (w_mode == W_SEAL) || (two_part && !w_pre && w_ph == 2'd2);
    wire [2:0] lane_u   = w_t[2:0] - 3'd3;
    wire [2:0] lane_wr  = w_t[2:0] - 3'd4;

    reg [7:0]  rd_act;
    always @* begin : block15
        integer i, b;
        rd_act = 8'd0;
        for (i = 0; i < LANES; i = i + 1)
            rd_act = rd_act | (acts[8*i +: 8] & {8{rd_hot[i]}});
    end

    // its own multiplier, built like a lane's
    wire [9:0] w_act10 = {{2{rd_act[7]}}, rd_act};
    wire [9:0] w_twice = {w_act10[8:0], 1'b0};
    wire [9:0] h_lo_next, h_hi_next;
    mnara_add #(.W(10)) w_add_low (
        .a(by_r[0] ? w_act10 : 10'd0), .b(by_r[1] ? w_twice : 10'd0), .cin(1'b0), .sum(h_lo_next), .cout());
    mnara_add #(.W(10)) w_add_high (
        .a(by_r[2] ? w_act10 : 10'd0), .b(by_r[3] ? ~w_twice : 10'h3FF), .cin(1'b1), .sum(h_hi_next), .cout());
    wire [11:0] prod_next;
    mnara_add #(.W(12)) w_join (
        .a({{2{h_lo[9]}}, h_lo}), .b({h_hi, 2'b00}), .cin(1'b0), .sum(prod_next), .cout());
    wire [11:0] d_now = (w_rate == 2'd0) ? prod :
                        (w_rate == 2'd1) ? {{2{prod[11]}}, prod[11:2]} :
                        (w_rate == 2'd2) ? {{4{prod[11]}}, prod[11:4]} : {{6{prod[11]}}, prod[11:6]};
    // W - d; or, for the lane that stopped in a learn being undone, W + what the stop threw away
    wire [11:0] u_next;
    mnara_add #(.W(12)) w_sub (.a(aside_master), .b(s_fix ? w_c : ~d_now), .cin(!s_fix), .sum(u_next), .cout());
    wire [16:0] acc0_next;
    mnara_add #(.W(17)) w_acc0 (.a(acc0), .b({{5{x0[11]}}, x0}), .cin(cx0), .sum(acc0_next), .cout());
    wire [18:0] acc0_19 = {{2{acc0[16]}}, acc0};
    wire [18:0] acc1_next;
    mnara_add #(.W(19)) w_acc1 (.a(acc1), .b(y), .cin(cy), .sum(acc1_next), .cout());
    // a walk that takes from the signatures starts from sig0, and from sig1 - 8*sig0
    // because acc0 is added into acc1 eight times
    wire [16:0] start0 = {sig0[15], sig0};
    wire [18:0] start1;
    mnara_add #(.W(19)) w_start (.a({sig1[17], sig1}), .b(~{sig0, 3'b000}), .cin(1'b1), .sum(start1), .cout());

    wire [11:0] flip_mask = (w_bit < 4'd12) ? (12'd1 << w_bit) : 12'd0;
    // what the checker writes: asked for here, in q_en a clock later, written a clock after that
    wire       ask      = (w_mode == W_FLIP && w_t == 4'd4) || (w_pre && w_t == 4'd9 && w_arm)
                          || v_wr || (fix_u && w_t == 4'd4);
    wire [2:0] ask_lane = back_u ? lane_wr : fix_u ? w_j : w_lane;
    assign q_go  = {LANES{ask && !reset_ext}} & ({{(LANES-1){1'b0}}, 1'b1} << ask_lane);
    assign q_val = (back_u || fix_u) ? u : pb;

    wire       changing     = learn || loading || load_act;     // a command that changes a store
    wire       disturb      = changing || probe || back;        // or needs the read path
    wire       learn_on_way = learn3 || learn4 || learn5 || learn6 || learn7 || write_any;
    wire [3:0] op           = data[7:4];
    wire       on_seal      = sealed && (bank == seal_bank);
    wire       at_stop      = (aside_master == 12'h7FF) || (aside_master == 12'h800);
    wire       z0           = (acc0 == 17'd0);
    wire       z1           = (acc1 == 19'd0);

    always @(posedge gclk) begin : block16
        integer i, b;
        // the steering registers, each from the state as it stands
        for (i = 0; i < LANES; i = i + 1) rd_hot[i] <= (rd_lane == i);
        by_r   <= (two_part && w_ph == 2'd0) ? w_e : 4'd0;
        s_fix  <= fix_u;
        s_take <= taking;
        // the walk's numbers move on every clock
        h_lo <= h_lo_next;  h_hi <= h_hi_next;
        prod <= prod_next;
        u    <= u_next;
        x0   <= !s_x0 ? 12'd0 : s_take ? ~u : u;
        cx0  <= s_x0 && s_take;
        acc0 <= s_clear ? 17'd0 : s_start ? start0 : acc0_next;
        // after a walk with one copy at a stop, T0 is taken from T1 once for each lane
        // from the stopped one to the last
        y    <= s_y ? acc0_19 : s_ny ? ~acc0_19 : 19'd0;
        cy   <= !s_y && s_ny;
        acc1 <= s_clear ? 19'd0 : s_start ? start1 : acc1_next;
        pb   <= aside_master ^ flip_mask;

        if (reset_ext) begin
            w_mode <= W_IDLE;  w_busy <= 1'b0;  w_pre <= 1'b0;  w_ph <= 2'd0;  w_t <= 4'd0;
            w_k <= 2'd0;  w_j <= 3'd0;  w_top <= 1'b0;  w_bad <= 1'b0;  w_ok <= 1'b0;
            w_bank <= 2'd0;  w_rate <= 2'd0;  w_e <= 4'd0;  w_bit <= 4'd0;  w_lane <= 3'd0;  w_arm <= 1'b0;
            w_c <= 12'd0;  jr_k1 <= 1'b0;
            sealed <= 1'b0;  seal_bank <= 2'd0;  sig0 <= 16'd0;  sig1 <= 18'd0;
            jr_valid <= 1'b0;
            f_store <= 1'b0;  f_learn <= 1'b0;  f_unver <= 1'b0;  f_refused <= 1'b0;  f_inter <= 1'b0;
            view <= 2'd0;  view_on <= 1'b0;  target <= 3'd0;  armed <= 1'b0;  arm_bit <= 4'd0;
            q_en <= {LANES{1'b0}};
            s_x0 <= 1'b0;  s_y <= 1'b0;  s_ny <= 1'b0;  s_save0 <= 1'b0;  s_save1 <= 1'b0;
            s_clear <= 1'b1;  s_start <= 1'b0;
        end else begin
            q_en <= q_go;
            s_x0    <= v_u;
            s_y     <= v_y;
            s_ny    <= fix_v && !w_t[3];
            s_save0 <= saving && (w_t == 4'd14) && !disturb;
            s_save1 <= saving && (w_t == 4'd14) && !disturb;
            s_clear <= 1'b0;
            s_start <= 1'b0;
            if (s_save0) sig0 <= acc0[15:0];
            if (s_save1) sig1 <= acc1[17:0];

            if (ext && op == 4'd5) target <= data[2:0];
            if (ext && op == 4'd6) begin view <= data[1:0]; view_on <= |data[1:0]; end
            if (ext && op == 4'd7) begin armed <= 1'b1; arm_bit <= data[3:0]; end
            if (ext && op == 4'd8) begin
                f_store <= 1'b0;  f_learn <= 1'b0;  f_unver <= 1'b0;  f_refused <= 1'b0;  f_inter <= 1'b0;
            end
            if (loading && on_seal) sealed <= 1'b0;
            if (changing) jr_valid <= 1'b0;

            if (w_mode != W_IDLE) begin
                w_t <= w_t + 4'd1;
                if (v_u && w_mode == W_VERIFY && w_ph == 2'd0 && at_stop) begin
                    w_k <= w_k[1] ? 2'd2 : w_k + 2'd1;
                    w_j <= lane_u;
                    w_top <= !aside_master[11];
                    // no learn leaves a copy at a stop that it moved away from
                    if (aside_master[11] ? (!d_now[11] && d_now != 12'd0) : d_now[11]) w_bad <= 1'b1;
                end
                if (disturb) begin
                    // stopped by a load, a learn, a probe or a back
                    w_mode <= W_IDLE;  w_busy <= 1'b0;  w_pre <= 1'b0;
                    f_inter <= 1'b1;
                    if (w_mode == W_SEAL || w_mode == W_VERIFY || w_mode == W_UNDO) sealed <= 1'b0;
                    if ((learn || loading) && on_seal) sealed <= 1'b0;
                end else begin
                    if (ext && op >= 4'd1 && op <= 4'd4) f_refused <= 1'b1;
                    if (w_mode == W_FLIP) begin
                        if (w_t == 4'd4) begin w_mode <= W_IDLE; w_busy <= 1'b0; end
                    end else if (w_pre) begin
                        if (w_t == 4'd9) begin
                            w_pre <= 1'b0;  w_t <= 4'd0;  s_start <= 1'b1;
                        end
                    end else if (fix_v) begin
                        // T1 less T0 once for each lane from the stopped one to the last must be 0.
                        // And a stop only ever throws away an amount that pointed past it: T0 must
                        // not be negative at the largest value, nor positive at the smallest
                        if (w_t == 4'd10) begin
                            if (z1 && (w_top ? !acc0[16] : (acc0[16] || z0))) begin
                                w_ok <= 1'b1;  jr_k1 <= 1'b1;  w_c <= acc0[11:0];
                                w_ph <= 2'd2;  w_t <= 4'd0;  s_clear <= 1'b1;
                            end else begin
                                f_learn <= 1'b1;  sealed <= 1'b0;
                                w_mode <= W_IDLE;  w_busy <= 1'b0;
                            end
                        end
                    end else if (fix_u) begin
                        if (w_t == 4'd4) begin w_ph <= 2'd2;  w_t <= 4'd0;  s_clear <= 1'b1; end
                    end else if (w_t == 4'd15) begin
                        w_mode <= W_IDLE;  w_busy <= 1'b0;
                        case (w_mode)
                            W_SEAL: begin
                                sealed <= 1'b1;  seal_bank <= w_bank;
                            end
                            W_CHECK: if (!(z0 && z1)) f_store <= 1'b1;
                            W_UNDO: begin
                                if (w_ph == 2'd0) begin
                                    w_mode <= W_UNDO;  w_busy <= 1'b1;  w_t <= 4'd0;
                                    w_ph <= jr_k1 ? 2'd1 : 2'd2;
                                    s_clear <= 1'b1;
                                end
                            end
                            default: begin                            // W_VERIFY
                                if (w_ph == 2'd2) begin
                                    if (w_ok) jr_valid <= 1'b1;
                                end else if (w_bad) begin
                                    f_learn <= 1'b1;  sealed <= 1'b0;
                                end else if (w_k == 2'd1) begin
                                    w_mode <= W_VERIFY;  w_busy <= 1'b1;  w_ph <= 2'd1;  w_t <= {1'b0, w_j};
                                end else if (w_k == 2'd0 && !(z0 && z1)) begin
                                    f_learn <= 1'b1;  sealed <= 1'b0;
                                end else begin
                                    if (w_k[1]) f_unver <= 1'b1;
                                    else begin w_ok <= 1'b1; jr_k1 <= 1'b0; end
                                    w_mode <= W_VERIFY;  w_busy <= 1'b1;  w_ph <= 2'd2;  w_t <= 4'd0;
                                    s_clear <= 1'b1;
                                end
                            end
                        endcase
                    end
                end
            end else begin
                w_t <= 4'd0;
                if (learn && on_seal) begin
                    // a learn for the sealed bank: wait for its write, then check it
                    w_mode <= W_VERIFY;  w_busy <= 1'b1;  w_pre <= 1'b1;  w_ph <= 2'd0;
                    w_k <= 2'd0;  w_bad <= 1'b0;  w_ok <= 1'b0;
                    w_bank <= bank;  w_e <= data[3:0];  w_rate <= data[5:4];
                    w_arm <= armed;  w_bit <= arm_bit;  w_lane <= target;  armed <= 1'b0;
                end else if (ext && (op == 4'd1 || (op == 4'd2 && on_seal))) begin
                    w_mode <= (op == 4'd1) ? W_SEAL : W_CHECK;  w_busy <= 1'b1;  w_pre <= 1'b0;  w_ph <= 2'd0;
                    w_bank <= bank;
                    s_clear <= (op == 4'd1);  s_start <= (op != 4'd1);
                    if (op == 4'd1) begin sealed <= 1'b0; jr_valid <= 1'b0; end
                end else if (ext && op == 4'd3 && jr_valid) begin
                    w_mode <= W_UNDO;  w_busy <= 1'b1;  w_pre <= 1'b0;  w_ph <= 2'd0;
                    w_bank <= seal_bank;
                    jr_valid <= 1'b0;
                end else if (ext && op == 4'd4 && !learn_on_way) begin
                    w_mode <= W_FLIP;  w_busy <= 1'b1;  w_pre <= 1'b0;
                    w_bank <= bank;  w_lane <= target;  w_bit <= data[3:0];
                    jr_valid <= 1'b0;
                end else if (ext && op >= 4'd2 && op <= 4'd4)
                    f_refused <= 1'b1;
            end
        end
    end

    // what the checker shows. This register is clocked all the time, so it can be read
    // while the rest of the chip sleeps.
    wire [3:0] seals = sealed ? (4'd1 << seal_bank) : 4'd0;
    reg [7:0] ext_next;
    always @* begin
        case ({view, in_show})
            4'b0100: ext_next = {w_busy, jr_valid, f_refused, f_inter, f_unver, 1'b0, f_learn, f_store};
            4'b0101: ext_next = {1'b0, w_j, seals};
            4'b0111: ext_next = {4'hA, 2'b00, sig1[17:16]};
            4'b1000: ext_next = sig0[7:0];
            4'b1001: ext_next = sig0[15:8];
            4'b1010: ext_next = sig1[7:0];
            4'b1011: ext_next = sig1[15:8];
            4'b1100: ext_next = acc0[7:0];
            4'b1101: ext_next = acc0[15:8];
            4'b1110: ext_next = acc1[7:0];
            4'b1111: ext_next = acc1[15:8];
            default: ext_next = 8'd0;
        endcase
    end
    reg [7:0] ext_byte;
    always @(posedge clk) ext_byte <= ext_next;

    // the view is chosen on the registers' side, so the path from the pins that pick
    // the byte is as short as it was
    wire [23:0] sum = {high, low};
    wire [7:0] byte0 = view_on ? ext_byte : sum[7:0];
    wire [7:0] byte1 = view_on ? ext_byte : sum[15:8];
    wire [7:0] byte2 = view_on ? ext_byte : sum[23:16];
    wire [7:0] byte3 = view_on ? ext_byte : count;
    assign uo_out = (show == 2'd0) ? byte0 :
                    (show == 2'd1) ? byte1 :
                    (show == 2'd2) ? byte2 : byte3;

    assign uio_out = 8'd0;
    assign uio_oe  = 8'd0;

    wire _unused = &{ena, 1'b0};
endmodule
