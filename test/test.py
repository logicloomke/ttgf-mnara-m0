# Mnara M0 tensor engine: cocotb test against the bit-exact Python reference model.

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge, Timer

from engine_model import (BACK, BANKS, FIRE, HIDDEN, HIDDEN_BIAS, HIDDEN_RATE, LANES, LEARN, LOAD_ACT, LOAD_WEIGHT,
                          OUT_BANK, OUT_RATE, PROBE, SETTLE, TRAIN_RATE, XOR_CASES, Engine, back_data, hidden_error,
                          hidden_value, host_error, learn_data, out_error, pins, xor_input, xor_is_learned,
                          xor_start, xor_wanted)


# Only the registers that watch the pins are clocked all the time; every other
# register is behind one clock gate. Used to tally what share of register clock
# edges the chip actually delivers. Both counts are from the finished layout.
PLAIN_REGISTERS = 34
GATED_REGISTERS = 1543
ALL_REGISTERS = PLAIN_REGISTERS + GATED_REGISTERS


class ClockTally:
    """Counts register clock edges delivered, against every register being clocked on every clock.
    It reads the clock gate's enable, which exists only in the simulation of the source design."""

    def __init__(self, dut):
        self.clocks = self.edges = 0
        try:
            self.awake = dut.user_project.awake
        except AttributeError:
            self.awake = None

    def sample(self):
        if self.awake is None:
            return
        try:
            edges = PLAIN_REGISTERS + (GATED_REGISTERS if int(self.awake.value) else 0)
        except ValueError:                # not yet known, straight after power-up
            edges = ALL_REGISTERS
        self.clocks += 1
        self.edges += edges

    def report(self, dut, what):
        if self.awake is not None and self.clocks:
            share = self.edges / (self.clocks * ALL_REGISTERS)
            dut._log.info(f"    clock edges delivered while {what}: {100 * share:.1f}% of the registers' "
                          f"({self.clocks} clocks)")
        else:
            share = None
        self.clocks = self.edges = 0
        return share


TALLY = None

AFTER_EDGE_NS = 5                 # pins change, and outputs are read, this long after a rising edge


async def step(dut, model, ui_in, uio_in, rst_n=1):
    """Apply inputs a little after a rising edge. The chip reads its pins on the falling edge and
    acts on the next rising edge. A little after that edge, compare the outputs."""
    dut.ui_in.value = ui_in & 0xFF
    dut.uio_in.value = uio_in
    dut.rst_n.value = rst_n
    expected = model.step(ui_in & 0xFF, uio_in, rst_n)
    if TALLY is not None:
        TALLY.sample()                # the enable now on the gate decides the coming edge
    await RisingEdge(dut.clk)
    await Timer(AFTER_EDGE_NS, unit="ns")
    assert int(dut.uo_out.value) == expected, f"got {int(dut.uo_out.value):#04x}, expected {expected:#04x}"


async def settle(dut, model):
    """Idle clocks, until the last command has been carried out and has fully landed."""
    for _ in range(SETTLE):
        await step(dut, model, 0, pins())


async def read_sum(dut, model):
    """Read the 24-bit running sum off the chip's pins, low byte first."""
    value = 0
    for which in range(3):
        await step(dut, model, 0, pins(show=which))
        value |= int(dut.uo_out.value) << (8 * which)
    return value - (1 << 24) if value >> 23 else value


async def load_acts(dut, model, acts):
    for activation in reversed(list(acts) + [0] * (LANES - len(acts))):
        await step(dut, model, activation, pins(LOAD_ACT))


async def fire_and_read(dut, model, bank):
    await step(dut, model, 0, pins(clear=1))
    await step(dut, model, 0, pins(FIRE, bank=bank))
    await settle(dut, model)
    return await read_sum(dut, model)


async def forward2(dut, model, x):
    """Both layers on one input, every sum read off the chip's pins."""
    await load_acts(dut, model, x)
    hidden = [hidden_value(await fire_and_read(dut, model, bank)) for bank in range(HIDDEN)]
    await load_acts(dut, model, hidden + [HIDDEN_BIAS])
    return hidden, await fire_and_read(dut, model, OUT_BANK)


async def train2_step(dut, model, x, wanted):
    """One step of training through both layers. The chip passes the error back itself."""
    hidden, got = await forward2(dut, model, x)
    error = out_error(wanted, got)
    passed = []
    for lane in range(HIDDEN):
        await step(dut, model, 0, pins(clear=1))
        await step(dut, model, back_data(lane, error), pins(BACK, bank=OUT_BANK))
        await settle(dut, model)
        passed.append(await read_sum(dut, model))
    await step(dut, model, learn_data(error, OUT_RATE), pins(LEARN, bank=OUT_BANK))
    await load_acts(dut, model, x)
    for bank in range(HIDDEN):
        await step(dut, model, learn_data(hidden_error(passed[bank], hidden[bank]), HIDDEN_RATE),
                   pins(LEARN, bank=bank))


@cocotb.test()
async def test_project(dut):
    cocotb.start_soon(Clock(dut.clk, 20, unit="ns").start())
    model = Engine()

    dut.ena.value = 1
    dut.ui_in.value = 0
    dut.uio_in.value = 0
    if os.environ.get("GATES") == "yes":
        dut.rst_n.value = 0
        await ClockCycles(dut.clk, 5)
        await Timer(AFTER_EDGE_NS, unit="ns")
        await step(dut, model, 0, 0, rst_n=0)
    else:
        # From power-up, with every register unknown: reset low over one falling edge is enough.
        dut._log.info("Power-up: every register unknown, then reset low for one clock")
        dut.rst_n.value = 1
        await ClockCycles(dut.clk, 3)
        await Timer(AFTER_EDGE_NS, unit="ns")
        dut.rst_n.value = 0
        await ClockCycles(dut.clk, 1)
        await Timer(AFTER_EDGE_NS, unit="ns")
        dut.rst_n.value = 1
        await ClockCycles(dut.clk, 2)                    # the reset acts two clocks after it is read
        await Timer(AFTER_EDGE_NS, unit="ns")

    global TALLY
    TALLY = ClockTally(dut)

    dut._log.info("The worked example from docs/info.md")
    for weight in (3, -1, 7, -8):
        await step(dut, model, weight, pins(LOAD_WEIGHT))
    for activation in (-77, 5, 127, -128):
        await step(dut, model, activation, pins(LOAD_ACT))
    await step(dut, model, 0, pins(FIRE))
    assert model.value == 0, "a fire lands nine clocks after it is presented"
    await settle(dut, model)
    read = []
    for which in range(4):
        await step(dut, model, 0, pins(show=which))
        read.append(int(dut.uo_out.value))
    assert read == [0x8D, 0x06, 0x00, 0x01], read
    assert model.value == 1677

    TALLY.report(dut, "loading, firing once and reading")
    for _ in range(200):
        await step(dut, model, 0, pins())
    share = TALLY.report(dut, "idle")
    assert share is None or share < 0.03, share
    for bank in range(BANKS):
        await step(dut, model, 0, pins(clear=1))
    for _ in range(200):
        await step(dut, model, 0, pins(FIRE, bank=_ % BANKS))
    TALLY.report(dut, "firing on every clock")
    await step(dut, model, 0, pins(clear=1))
    await settle(dut, model)
    TALLY.report(dut, "clearing")

    dut._log.info("A 40-term dot product, eight terms a clock, in bank 1")
    rng = random.Random(11)
    weights = [rng.randrange(-8, 8) for _ in range(40)]
    acts = [rng.randrange(-128, 128) for _ in range(40)]
    await step(dut, model, 0, pins(clear=1))
    for k in range(0, 40, LANES):
        for weight in reversed(weights[k:k + LANES]):
            await step(dut, model, weight, pins(LOAD_WEIGHT, bank=1))
        for activation in reversed(acts[k:k + LANES]):
            await step(dut, model, activation, pins(LOAD_ACT))
        await step(dut, model, 0, pins(FIRE, bank=1))
    await settle(dut, model)
    assert model.value == sum(a * w for a, w in zip(acts, weights))

    dut._log.info("A small layer: four outputs from the same eight activations, one bank each")
    rows = [[rng.randrange(-8, 8) for _ in range(LANES)] for _ in range(BANKS)]
    acts = [rng.randrange(-128, 128) for _ in range(LANES)]
    for bank, row in enumerate(rows):
        for weight in reversed(row):
            await step(dut, model, weight, pins(LOAD_WEIGHT, bank=bank))
    for activation in reversed(acts):
        await step(dut, model, activation, pins(LOAD_ACT))
    for bank, row in enumerate(rows):
        await step(dut, model, 0, pins(clear=1))
        await step(dut, model, 0, pins(FIRE, bank=bank))
        await settle(dut, model)
        assert model.value == sum(a * w for a, w in zip(acts, row))

    dut._log.info("Four fires on consecutive clocks, a bank each")
    await step(dut, model, 0, pins(clear=1))
    for bank in range(BANKS):
        await step(dut, model, 0, pins(FIRE, bank=bank))
    await settle(dut, model)
    assert model.value == sum(a * w for row in rows for a, w in zip(acts, row))
    assert model.count == BANKS

    dut._log.info("A clear drops a fire that has not landed")
    await step(dut, model, 0, pins(FIRE))
    await step(dut, model, 0, pins(clear=1))
    await settle(dut, model)
    assert (model.value, model.count) == (0, 0)

    dut._log.info("Training: bank 2 learns eight weights it is never shown")
    target = [rng.randrange(-8, 8) for _ in range(LANES)]
    for _ in range(LANES):
        await step(dut, model, 0, pins(LOAD_WEIGHT, bank=2))          # start from all zeros
    wrong = []
    for _ in range(120):
        acts = [rng.randrange(-128, 128) for _ in range(LANES)]
        for activation in reversed(acts):
            await step(dut, model, activation, pins(LOAD_ACT))
        await step(dut, model, 0, pins(clear=1))
        await step(dut, model, 0, pins(FIRE, bank=2))
        await settle(dut, model)
        got = await read_sum(dut, model)                              # the chip's own answer
        error = host_error(sum(a * w for a, w in zip(acts, target)), got)
        wrong.append(error)
        await step(dut, model, learn_data(error, TRAIN_RATE), pins(LEARN, bank=2))
    await settle(dut, model)
    assert any(wrong[:10]), "it should start out wrong"
    assert wrong[-20:] == [0] * 20, "and end up right every time"

    TALLY.report(dut, "training one layer")
    dut._log.info("Reading the learned weights back off the chip")
    learned = []
    for lane in range(LANES):
        await step(dut, model, lane, pins(PROBE, bank=2))
        await settle(dut, model)
        learned.append(await read_sum(dut, model) >> 8)               # the top 4 bits of the master copy
    assert learned == target, (learned, target)

    dut._log.info("Training through two layers: whether two inputs differ, which one layer cannot learn")
    start = random.Random(2)
    for bank, row in enumerate(xor_start(start)):
        for weight in reversed(row):
            await step(dut, model, weight, pins(LOAD_WEIGHT, bank=bank))
    before = [(await forward2(dut, model, xor_input(a, b)))[1] for a, b in XOR_CASES]
    assert not xor_is_learned(before), "it should start out wrong"
    for _ in range(250):
        a, b = start.choice(XOR_CASES)
        await train2_step(dut, model, xor_input(a, b), xor_wanted(a, b))
    await settle(dut, model)
    after = [(await forward2(dut, model, xor_input(a, b)))[1] for a, b in XOR_CASES]
    dut._log.info(f"answers before {before}, after {after}")
    assert xor_is_learned(after), after

    TALLY.report(dut, "training two layers")

    dut._log.info("Every 4-bit weight times every 8-bit activation, eight products a fire")
    for weight in range(-8, 8):
        for _ in range(LANES):
            await step(dut, model, weight, pins(LOAD_WEIGHT))
        for first in range(-128, 128, LANES):
            acts = list(range(first, first + LANES))
            await load_acts(dut, model, acts)
            assert await fire_and_read(dut, model, 0) == weight * sum(acts), (weight, first)

    dut._log.info("A learn's write: 100 x 3 is 300, then down to -300, then stopped at both ends")

    async def learn_and_probe(error):
        await step(dut, model, learn_data(error, 0), pins(LEARN))
        await settle(dut, model)
        await step(dut, model, 0, pins(PROBE))
        await settle(dut, model)
        return await read_sum(dut, model)

    await step(dut, model, 0, 0, rst_n=0)
    await step(dut, model, 100, pins(LOAD_ACT))
    assert await learn_and_probe(3) == 300
    assert await learn_and_probe(-6) == -300
    for _ in range(4):
        await learn_and_probe(7)
    assert await learn_and_probe(7) == 2047
    for _ in range(7):
        await learn_and_probe(-8)
    assert await learn_and_probe(-8) == -2048

    dut._log.info("The count wraps after 256 fires and the sum at 24 bits")
    for _ in range(LANES):
        await step(dut, model, -8, pins(LOAD_WEIGHT))
    await load_acts(dut, model, [-128] * LANES)
    await step(dut, model, 0, pins(clear=1))
    for _ in range(257):
        await step(dut, model, 0, pins(FIRE))
    await settle(dut, model)
    await step(dut, model, 0, pins(show=3))
    assert int(dut.uo_out.value) == 1 and model.value == 257 * 8192
    await step(dut, model, 0, pins(clear=1))
    for _ in range(1024):
        await step(dut, model, 0, pins(FIRE))
    await settle(dut, model)
    assert await read_sum(dut, model) == -(1 << 23)          # 1024 x 8192 = 2^23, one past the largest
    await step(dut, model, 0, pins(show=3))
    assert int(dut.uo_out.value) == 0

    dut._log.info("A reset at every step of the commands on their way, with the sum showing, and while asleep")
    for wait in list(range(13)) + [40]:
        await step(dut, model, 3, pins(LOAD_WEIGHT, bank=1))
        await step(dut, model, 7, pins(LOAD_ACT))
        await step(dut, model, 0, pins(FIRE, bank=1))
        await settle(dut, model)
        assert model.value != 0
        await step(dut, model, 0, pins(FIRE, bank=1))
        await step(dut, model, learn_data(5, 0), pins(LEARN, bank=1))
        await step(dut, model, 5, pins(LOAD_WEIGHT, bank=2))
        await step(dut, model, 0, pins(PROBE, bank=1))
        await step(dut, model, back_data(0, 3), pins(BACK, bank=1))
        for k in range(wait):
            await step(dut, model, 0, pins(show=k % 4))
        await step(dut, model, 6, pins(LOAD_WEIGHT, bank=1, show=wait % 3), rst_n=0)   # a command given with it is lost
        await step(dut, model, 9, pins(LOAD_ACT, show=wait % 3))                       # the next ones are not
        await step(dut, model, 2, pins(LOAD_WEIGHT, bank=1, show=wait % 3))
        await step(dut, model, 0, pins(FIRE, bank=1, show=wait % 3))
        await settle(dut, model)
        assert await read_sum(dut, model) == 18
        await step(dut, model, 0, pins(show=3))
        assert int(dut.uo_out.value) == 1
        for bank in (1, 2):
            await step(dut, model, 1, pins(PROBE, bank=bank))
            await settle(dut, model)
            assert await read_sum(dut, model) == 0           # slot 1 of each bank was cleared

    dut._log.info("20,000 random clocks, with occasional resets")
    for _ in range(20000):
        await step(dut, model, rng.randrange(256), rng.randrange(256), rst_n=0 if rng.random() < 0.005 else 1)

    dut._log.info("20,000 more with few clears, so sums build up and resets hit a sum that shows")
    for _ in range(20000):
        uio = rng.randrange(256)
        if rng.random() >= 0.02:
            uio &= ~4
        await step(dut, model, rng.randrange(256), uio, rst_n=0 if rng.random() < 0.005 else 1)

    TALLY.report(dut, "taking random commands")
    dut._log.info("5,000 random commands with idle gaps of up to 40 clocks, so the chip sleeps and wakes")
    for _ in range(5000):
        await step(dut, model, rng.randrange(256), rng.randrange(256))
        for _ in range(rng.choice((0, 0, 1, 3, 9, 11, 12, 13, 25, 40))):
            # no command and no clear; data, bank and byte still change
            await step(dut, model, rng.randrange(256), rng.randrange(256) & 0x78)
    share = TALLY.report(dut, "taking a command now and then")
    assert share is None or share < 0.9, share

    dut._log.info("The same with command 7 held between commands: the chip must never sleep")
    for _ in range(3):                                   # command 7 takes two clocks to reach the gate
        await step(dut, model, 0, 0x83)
    TALLY.clocks = TALLY.edges = 0
    for _ in range(1500):
        await step(dut, model, rng.randrange(256), rng.randrange(256))
        for _ in range(rng.choice((0, 0, 1, 3, 9, 11, 12, 13, 25, 40))):
            await step(dut, model, rng.randrange(256), (rng.randrange(256) & 0x78) | 0x83)
    share = TALLY.report(dut, "kept awake with command 7")
    assert share is None or share == 1.0, share
    assert int(dut.uio_oe.value) == 0
