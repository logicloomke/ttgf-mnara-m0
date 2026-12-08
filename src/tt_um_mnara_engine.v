// Mnara M0 tensor engine: multiply-and-add lanes, a banked weight store that can learn,
// and an activation register.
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
// Only the byte selector `show` acts at once.
//
// Two things keep each step short on a slow process. Every add is done in three
// parts at once (module mnara_add), so a carry never has to cross the whole word.
// And a signal that many cells need, such as "bank 2 is loading", is kept in
// several registers that hold the same value, one for each lane, so that no
// register has to drive more than about a dozen cells.
//
// SLEEPING. Only the registers that watch the pins are clocked all the time. Every
// other register gets its clock through one gate, which opens when a command, a
// clear or a reset has been read from the pins and closes again once the command
// has passed through every step. An idle chip clocks 34 of its registers.
// Command 7 carries nothing out but keeps the gate open: a host that holds it
// on the pins whenever it has no work has a chip that never sleeps.
// The pins follow the Tiny Tapeout module template.
//
//   ui_in[7:0]   data. load weight: weight in [3:0]. load activation: all 8 bits.
//                learn: error in [3:0], rate in [5:4]. probe: lane in [2:0].
//                back: lane in [2:0], error in [7:4].
//   uio_in[7], uio_in[1:0]   command: 0 idle, 1 load weight, 2 load activation,
//                3 fire, 4 learn, 5 probe, 6 back, 7 stay awake (nothing is
//                carried out, but the clock is kept on)
//   uio_in[2]    clear the sum and the count, and drop every fire, back or probe still
//                on its way (weights and activations are kept; loads and learn still happen)
//   uio_in[4:3]  which byte to show: 0 sum[7:0], 1 sum[15:8], 2 sum[23:16], 3 count
//   uio_in[6:5]  weight bank, for load weight, fire, learn, probe and back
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
    always @(negedge clk) begin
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
    reg             reset_acts, reset_way, reset_write, reset_sum;
    wire            gclk;                    // the gated clock (see "the clock" below)
    always @(posedge clk) reset_in <= pin_reset;
    always @(posedge gclk) begin : block1
        integer i, b;
        reset_bank  <= {BANKS{reset_in}} ^ never[3:0];
        reset_acts  <= reset_in ^ never[4];
        reset_way   <= reset_in ^ never[5];
        reset_write <= reset_in ^ never[6];
        reset_sum   <= reset_in ^ never[7];
    end

    // ------------------------------------------------------------------ step 1: the pins, stored
    reg [7:0] in_data;
    reg [2:0] in_command;
    reg       in_clear;
    reg [1:0] in_bank;
    always @(posedge clk) begin : block2
        integer i, b;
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
    // for LINGER more clocks. Command 7 opens it too and does nothing else, so sleeping
    // can be switched off from the pins. A command needs eight of those to pass through steps 3
    // to 10; the rest are spare. While the gate is shut nothing is on its way, so
    // no register below would change anything that matters.
    localparam [3:0] LINGER = 4'd11;
    reg  [3:0] linger;
    wire wake  = reset_in || in_clear || (in_command != 3'd0);
    wire awake = wake || (linger != 4'd0);
    always @(posedge clk) linger <= wake ? LINGER : (linger != 4'd0) ? linger - 4'd1 : 4'd0;
    mnara_clock_gate gate (.clk(clk), .enable(awake), .gated(gclk));

    // ------------------------------------------------------------------ step 2: the command, decoded
    reg [7:0] data;
    reg [1:0] bank;
    reg       fire, probe, back, learn, loading;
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
        fire_lane     <= {LANES{is_fire}} ^ never;
        load_act_lane <= {LANES{in_command == LOAD_ACT}} ^ never;
        for (b = 0; b < BANKS; b = b + 1) begin
            chosen_bank[b] <= in_bank == b;
            for (i = 0; i < LANES; i = i + 1) begin
                load_weight_lane[LANES*b + i] <= ((in_command == LOAD_WEIGHT) && in_bank == b) ^ never[i];
                chosen_lane[LANES*b + i]      <= (in_bank == b) ^ never[i];
                slot_bank[LANES*b + i]        <= (in_data[2:0] == i) ^ never[b];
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
        changes7  <= changes6;
        fours     <= fours_next;
        read7     <= read_next;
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
    always @(posedge gclk) begin : block11
        integer i, b;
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
                write_lane[LANES*b + i] <= (!reset_write && learn7 && !lost7 && lbank7 == b) ^ never[i];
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

    wire [23:0] sum = {high, low};
    assign uo_out = (show == 2'd0) ? sum[7:0]   :
                    (show == 2'd1) ? sum[15:8]  :
                    (show == 2'd2) ? sum[23:16] : count;

    assign uio_out = 8'd0;
    assign uio_oe  = 8'd0;

    wire _unused = &{ena, 1'b0};
endmodule
