/*
 * Register cells for the gate-level simulation only. Nothing here is built
 * into the chip.
 *
 * The library's own simulation models of its registers change their outputs
 * in zero time. The chip's gated clock reaches its registers a few
 * zero-time steps after the main clock, so with those models a register on
 * a gated clock can capture a value that was launched on the very same
 * clock edge, which the real chip cannot do: there, the timing checks of
 * the build (hold, in every corner) guarantee the old value is still present.
 *
 * These stand-ins behave like the library's cells but change their outputs
 * one time unit after the clock edge, the usual way to run a gate-level
 * simulation without wire delays. The Makefile swaps them in for the
 * register and clock-gate cells of the built netlist; every other cell and
 * all of the wiring are the library's and the build's own.
 */

`default_nettype none
`timescale 1ns / 1ps

// rising-edge register (gf180mcu_fd_sc_mcu7t5v0__dffq_*)
module mnara_gl_dffq (
    input  wire D,
    input  wire CLK,
    output reg  Q,
    inout  wire VDD,
    inout  wire VNW,
    inout  wire VPW,
    inout  wire VSS
);
    always @(posedge CLK) Q <= #1 D;
endmodule

// falling-edge register (gf180mcu_fd_sc_mcu7t5v0__dffnq_*)
module mnara_gl_dffnq (
    input  wire D,
    input  wire CLKN,
    output reg  Q,
    inout  wire VDD,
    inout  wire VNW,
    inout  wire VPW,
    inout  wire VSS
);
    always @(negedge CLKN) Q <= #1 D;
endmodule

// clock gate (gf180mcu_fd_sc_mcu7t5v0__icgtp_*): the enable is caught while
// the clock is low, so the gated clock never has a short pulse
module mnara_gl_icgtp (
    input  wire CLK,
    input  wire E,
    input  wire TE,
    output wire Q,
    inout  wire VDD,
    inout  wire VNW,
    inout  wire VPW,
    inout  wire VSS
);
    reg open;
    always @(CLK or E or TE) if (!CLK) open = E | TE;
    assign Q = CLK & open;
endmodule

`default_nettype wire
