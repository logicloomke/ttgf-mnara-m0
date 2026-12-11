# Mnara M0 tensor engine: cocotb test against the bit-exact Python reference model.

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge, Timer

from engine_model import (ARM, CHECK, CHECKED, CLEAR_FLAGS, EXT, F_CAN_UNDO, F_INTER, F_LEARN, F_REFUSED, F_STORE, F_UNDO,
                          F_UNVER, FLIP, SEAL, TARGET, UNDONE, UNLEARN, VIEW, WALK, ext_data)
from engine_model import (BACK, BANKS, FIRE, HIDDEN, HIDDEN_BIAS, HIDDEN_RATE, LANES, LEARN, LOAD_ACT, LOAD_WEIGHT,
                          OUT_BANK, OUT_RATE, PROBE, SETTLE, TRAIN_RATE, XOR_CASES, Engine, back_data, hidden_error,
                          hidden_value, host_error, learn_data, out_error, pins, xor_input, xor_is_learned,
                          xor_start, xor_wanted)


# Only the registers that watch the pins, count the gate's clocks and hold the
# checker's display are clocked all the time; every other
# register is behind one clock gate. Used to tally what share of register clock
# edges the chip actually delivers. Both counts are from the finished layout.
PLAIN_REGISTERS = 47
GATED_REGISTERS = 1805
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


async def checker(dut, model, code, value=0, bank=0):
    await step(dut, model, ext_data(code, value), pins(EXT, bank=bank))


async def idle(dut, model, clocks):
    for _ in range(clocks):
        await step(dut, model, 0, pins())


async def status(dut, model, which=0, bank=0, view=1):
    """Read one byte of a checker view off the chip, then go back to the sum."""
    await checker(dut, model, VIEW, view)
    for _ in range(4):
        await step(dut, model, 0, pins(show=which, bank=bank))
    out = int(dut.uo_out.value)
    await checker(dut, model, VIEW, 0)
    await idle(dut, model, 2)
    return out


def as_signed(value, bits):
    return value - (1 << bits) if value >> (bits - 1) else value


async def signatures(dut, model, bank):
    low, high, low1, mid1 = [await status(dut, model, which, bank, view=2) for which in range(4)]
    top1 = (await status(dut, model, 3, bank)) & 3
    return as_signed(low | (high << 8), 16), as_signed(low1 | (mid1 << 8) | (top1 << 16), 18)


async def syndromes(dut, model):
    b = [await status(dut, model, which, view=3) for which in range(4)]
    return as_signed(b[0] | (b[1] << 8), 16), as_signed(b[2] | (b[3] << 8), 16)


async def read_bank(dut, model, bank):
    """Read a bank's eight master copies off the chip's pins."""
    out = []
    for lane in range(LANES):
        await step(dut, model, lane, pins(PROBE, bank=bank))
        await settle(dut, model)
        out.append(await read_sum(dut, model))
    return out


def expected_signatures(masters):
    return sum(masters), sum((LANES - i) * m for i, m in enumerate(masters))


async def load_bank(dut, model, weights, acts, bank):
    for w in reversed(weights):
        await step(dut, model, w, pins(LOAD_WEIGHT, bank=bank))
    await load_acts(dut, model, acts)
    await settle(dut, model)




async def checker_tests(dut, model, rng):
    dut._log.info("The checker: a sealed bank's signatures are the two sums of its master copies")
    weights = [rng.randrange(-8, 8) for _ in range(LANES)]
    acts = [rng.randrange(-128, 128) for _ in range(LANES)]
    await load_bank(dut, model, weights, acts, 1)
    await checker(dut, model, SEAL, bank=1)
    await idle(dut, model, WALK + 2)
    assert await status(dut, model) == 0 and await status(dut, model, 1) == 0b0010
    assert (await status(dut, model, 3)) >> 4 == 0xA
    start = await read_bank(dut, model, 1)
    assert start == [w << 8 for w in weights]
    assert await signatures(dut, model, 1) == expected_signatures(start)

    dut._log.info("A learn for a sealed bank is checked, and can then be undone exactly")
    await step(dut, model, learn_data(5, 1), pins(LEARN, bank=1))
    await idle(dut, model, CHECKED)
    assert await status(dut, model) == F_CAN_UNDO
    learned = await read_bank(dut, model, 1)
    assert learned == [w + ((a * 5) >> 2) for w, a in zip(start, acts)] and learned != start
    assert await signatures(dut, model, 1) == expected_signatures(learned)
    await checker(dut, model, UNLEARN)
    await idle(dut, model, UNDONE)
    assert await status(dut, model) == 0
    assert await read_bank(dut, model, 1) == start
    assert await signatures(dut, model, 1) == expected_signatures(start)
    await checker(dut, model, UNLEARN)                       # nothing left to undo
    await idle(dut, model, 4)
    assert await status(dut, model) == F_REFUSED
    await checker(dut, model, CLEAR_FLAGS)

    dut._log.info("One copy at a stop: what the stop threw away is found from the signatures, and undo is still exact")
    for top, error in ((7, 7), (-8, -7)):
        weights = [top, 1, -2, 3, 0, -1, 2, -3]
        acts = [100, 3, -5, 7, 11, -13, 17, -19]
        await load_bank(dut, model, weights, acts, 1)
        await checker(dut, model, SEAL, bank=1)
        await idle(dut, model, WALK + 2)
        start = [w << 8 for w in weights]
        await step(dut, model, learn_data(error, 0), pins(LEARN, bank=1))
        await idle(dut, model, CHECKED)
        assert await status(dut, model) == F_CAN_UNDO
        learned = await read_bank(dut, model, 1)
        assert learned[0] == (2047 if top > 0 else -2048)
        assert learned[1:] == [w + a * error for w, a in zip(start[1:], acts[1:])]
        assert await signatures(dut, model, 2) == expected_signatures(learned)
        await checker(dut, model, UNLEARN)
        await idle(dut, model, UNDONE)
        assert await status(dut, model) == 0
        assert await read_bank(dut, model, 1) == start

    dut._log.info("Two copies at a stop cannot be told apart: the learn is marked as not checked")
    weights = [7, 7, -2, 3, 0, -1, 2, -3]
    acts = [100, 90, -5, 7, 11, -13, 17, -19]
    await load_bank(dut, model, weights, acts, 1)
    await checker(dut, model, SEAL, bank=1)
    await idle(dut, model, WALK + 2)
    await step(dut, model, learn_data(7, 0), pins(LEARN, bank=1))
    await idle(dut, model, CHECKED)
    assert await status(dut, model) == F_UNVER
    assert await signatures(dut, model, 2) == expected_signatures(model.masters[1])
    await checker(dut, model, CLEAR_FLAGS)

    dut._log.info("A learn whose result is damaged is caught, whichever lane and bit")
    weights = [rng.randrange(-4, 4) for _ in range(LANES)]
    acts = [rng.randrange(-100, 100) for _ in range(LANES)]
    await load_bank(dut, model, weights, acts, 0)
    await checker(dut, model, SEAL, bank=0)
    await idle(dut, model, WALK + 2)
    for lane, bit in ((0, 0), (3, 5), (7, 8), (5, 2)):
        await checker(dut, model, TARGET, lane)
        await checker(dut, model, ARM, bit)
        await step(dut, model, learn_data(rng.choice((-3, -1, 1, 2)), 2), pins(LEARN, bank=0))
        await idle(dut, model, CHECKED)
        assert await status(dut, model) == F_LEARN, (lane, bit)
        t0, t1 = await syndromes(dut, model)
        assert abs(t0) == 1 << bit and t1 == (LANES - lane) * t0, (lane, bit, t0, t1)
        assert (await status(dut, model, 1)) & 15 == 0       # a learn found wrong removes the seal
        await checker(dut, model, CLEAR_FLAGS)
        await checker(dut, model, SEAL, bank=0)
        await idle(dut, model, WALK + 2)
    await step(dut, model, learn_data(1, 2), pins(LEARN, bank=0))    # the next learn is clean again
    await idle(dut, model, CHECKED)
    assert await status(dut, model) == F_CAN_UNDO

    dut._log.info("A damaged copy is caught by a check, and the two results say which lane and by how much")
    for lane, bit in ((0, 11), (2, 0), (6, 7), (7, 3)):
        before = list(model.masters[0])
        await checker(dut, model, TARGET, lane)
        await checker(dut, model, FLIP, bit, bank=0)
        await idle(dut, model, 6)
        await checker(dut, model, CHECK, bank=0)
        await idle(dut, model, WALK + 2)
        assert await status(dut, model) == F_STORE, (lane, bit)
        t0, t1 = await syndromes(dut, model)
        assert t1 == (LANES - lane) * t0 and model.masters[0][lane] + t0 == before[lane], (lane, bit, t0, t1)
        await checker(dut, model, FLIP, bit, bank=0)             # flip it back: the bank checks clean again
        await idle(dut, model, 4)
        await checker(dut, model, CLEAR_FLAGS)
        await checker(dut, model, CHECK, bank=0)
        await idle(dut, model, WALK + 2)
        assert await status(dut, model) == 0 and model.masters[0] == before

    dut._log.info("A load while a learn is being checked stops the check and the bank loses its seal")
    await step(dut, model, learn_data(1, 2), pins(LEARN, bank=0))
    await idle(dut, model, 12)
    await step(dut, model, 9, pins(LOAD_ACT))
    await idle(dut, model, CHECKED)
    assert await status(dut, model) == F_INTER and ((await status(dut, model, 1)) & 1) == 0
    await checker(dut, model, CHECK, bank=0)                     # not sealed: refused
    await idle(dut, model, 4)
    assert await status(dut, model) == F_INTER | F_REFUSED
    await checker(dut, model, CLEAR_FLAGS)

    dut._log.info("Checked training: every learn of a short run is checked, and each can be undone")
    await load_bank(dut, model, [0] * LANES, [0] * LANES, 3)
    await checker(dut, model, SEAL, bank=1)
    await idle(dut, model, WALK + 2)
    checked = 0
    for _ in range(40):
        await load_acts(dut, model, [rng.randrange(-128, 128) for _ in range(LANES)])
        before = list(model.masters[1])
        await step(dut, model, learn_data(rng.randrange(-8, 8), rng.randrange(4)), pins(LEARN, bank=1))
        await idle(dut, model, CHECKED)
        flags = await status(dut, model)
        assert flags in (F_CAN_UNDO, F_UNVER), flags
        if flags == F_CAN_UNDO:
            checked += 1
            if rng.random() < 0.5:
                await checker(dut, model, UNLEARN)
                await idle(dut, model, UNDONE)
                assert await status(dut, model) == 0 and model.masters[1] == before
        await checker(dut, model, CLEAR_FLAGS)
    assert checked >= 20, checked
    dut._log.info(f"    {checked} of 40 learns checked (the rest had two or more copies at a stop)")

    dut._log.info("30,000 random clocks that lean on the checker, with occasional resets")
    for _ in range(30000):
        roll, uio = rng.random(), rng.randrange(256) & 0x78
        ui = rng.randrange(256)
        if roll < 0.10:
            uio |= pins(EXT)
            ui = ext_data(rng.choice((SEAL, SEAL, CHECK, UNLEARN, UNLEARN, FLIP, TARGET, VIEW, ARM, CLEAR_FLAGS,
                                      rng.randrange(16))), rng.randrange(16))
        elif roll < 0.14:
            uio |= pins(LEARN)
        elif roll < 0.17:
            uio |= pins(rng.choice((FIRE, PROBE, BACK)))
        elif roll < 0.18:
            uio |= pins(rng.choice((LOAD_ACT, LOAD_WEIGHT)))
        elif roll < 0.185:
            uio |= 4
        await step(dut, model, ui, uio, rst_n=0 if rng.random() < 0.001 else 1)
    await step(dut, model, 0, 0, rst_n=0)
    await idle(dut, model, 4)

    dut._log.info("2,500 random checker jobs, most given time to finish: seals, checked learns, undos, flips, checks")
    done = {"checked": 0, "undone": 0, "caught": 0, "not checked": 0}
    home = 0                                             # the bank most jobs are for
    for _ in range(2500):
        if rng.random() < 0.05:
            home = rng.randrange(BANKS)
        job, bank = rng.random(), home if rng.random() < 0.85 else rng.randrange(BANKS)
        wait = (rng.choice((0, 1, 3, 7, 12, 17, 18, 19, 26, 27, 35, 44, 45, 46, 47, 62, 63, 64))
                if rng.random() < 0.25 else 70)
        show, view_bank = rng.randrange(4), rng.randrange(BANKS)
        before = model.chk.count, model.chk.flags
        if job < 0.30:
            await step(dut, model, learn_data(rng.randrange(-8, 8), rng.randrange(4)), pins(LEARN, bank=bank))
        elif job < 0.42:
            await checker(dut, model, UNLEARN)
            undoing = model.chk.jr_valid
        elif job < 0.52:
            await checker(dut, model, SEAL, bank=bank)
        elif job < 0.60:
            await checker(dut, model, CHECK, bank=bank)
        elif job < 0.66:
            await checker(dut, model, TARGET, rng.randrange(8))
            await checker(dut, model, FLIP, rng.randrange(16), bank=bank)
        elif job < 0.72:
            await checker(dut, model, TARGET, rng.randrange(8))
            await checker(dut, model, ARM, rng.randrange(16))
        elif job < 0.78:
            await checker(dut, model, VIEW, rng.randrange(4))
        elif job < 0.82:
            await checker(dut, model, CLEAR_FLAGS)
        elif job < 0.90:
            for _ in range(rng.choice((1, 1, 8))):
                await step(dut, model, rng.randrange(256), pins(LOAD_ACT))
        elif job < 0.94:
            for _ in range(rng.choice((1, 8))):
                await step(dut, model, rng.randrange(16), pins(LOAD_WEIGHT, bank=bank))
        elif job < 0.99:
            await step(dut, model, rng.randrange(256), pins(rng.choice((FIRE, PROBE, BACK)), bank=bank,
                                                            clear=rng.randrange(2)))
        else:
            await step(dut, model, 0, pins(), rst_n=0)
        for _ in range(wait):
            await step(dut, model, 0, pins(show=show, bank=view_bank))
        done["checked"] += model.chk.count != before[0]
        if job < 0.30 and wait == 70 and model.chk.jr_valid and rng.random() < 0.4:
            await checker(dut, model, UNLEARN)                   # undo it at once
            await idle(dut, model, UNDONE)
            done["undone"] += 1
        done["caught"] += bool(model.chk.flags & ~before[1] & (F_LEARN | F_STORE | F_UNDO))
        done["not checked"] += bool(model.chk.flags & ~before[1] & F_UNVER)
        if 0.30 <= job < 0.42 and undoing and wait == 70 and not model.chk.flags & F_INTER:
            done["undone"] += 1
    dut._log.info(f"    {done}")
    assert done["checked"] > 100 and done["undone"] > 30 and done["caught"] > 20, done
    await step(dut, model, 0, 0, rst_n=0)
    await idle(dut, model, 4)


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

    dut._log.info("Fires on consecutive clocks, a bank each")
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

    dut._log.info("Training: bank 1 learns eight weights it is never shown")
    target = [rng.randrange(-8, 8) for _ in range(LANES)]
    for _ in range(LANES):
        await step(dut, model, 0, pins(LOAD_WEIGHT, bank=1))          # start from all zeros
    wrong = []
    for _ in range(120):
        acts = [rng.randrange(-128, 128) for _ in range(LANES)]
        for activation in reversed(acts):
            await step(dut, model, activation, pins(LOAD_ACT))
        await step(dut, model, 0, pins(clear=1))
        await step(dut, model, 0, pins(FIRE, bank=1))
        await settle(dut, model)
        got = await read_sum(dut, model)                              # the chip's own answer
        error = host_error(sum(a * w for a, w in zip(acts, target)), got)
        wrong.append(error)
        await step(dut, model, learn_data(error, TRAIN_RATE), pins(LEARN, bank=1))
    await settle(dut, model)
    assert any(wrong[:10]), "it should start out wrong"
    assert wrong[-20:] == [0] * 20, "and end up right every time"

    TALLY.report(dut, "training one layer")
    dut._log.info("Reading the learned weights back off the chip")
    learned = []
    for lane in range(LANES):
        await step(dut, model, lane, pins(PROBE, bank=1))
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
        await step(dut, model, 5, pins(LOAD_WEIGHT, bank=1))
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

    await checker_tests(dut, model, rng)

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
