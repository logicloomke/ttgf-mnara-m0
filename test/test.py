# Mnara M0 tensor engine: cocotb test against the bit-exact Python reference model.

import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge, Timer

from engine_model import (BACK, BANKS, FIRE, HIDDEN, HIDDEN_BIAS, HIDDEN_RATE, LANES, LEARN, LOAD_ACT, LOAD_WEIGHT,
                          OUT_BANK, OUT_RATE, PROBE, SETTLE, TRAIN_RATE, XOR_CASES, Engine, back_data, hidden_error,
                          hidden_value, host_error, learn_data, out_error, pins, xor_input, xor_is_learned,
                          xor_start, xor_wanted)


AFTER_EDGE_NS = 5                 # pins change, and outputs are read, this long after a rising edge


async def step(dut, model, ui_in, uio_in, rst_n=1):
    """Apply inputs a little after a rising edge. The chip reads its pins on the falling edge and
    acts on the next rising edge. A little after that edge, compare the outputs."""
    dut.ui_in.value = ui_in & 0xFF
    dut.uio_in.value = uio_in
    dut.rst_n.value = rst_n
    expected = model.step(ui_in & 0xFF, uio_in, rst_n)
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
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 5)
    await Timer(AFTER_EDGE_NS, unit="ns")

    dut._log.info("The worked example from docs/info.md")
    await step(dut, model, 0, 0, rst_n=0)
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

    dut._log.info("20,000 random clocks, with occasional resets")
    for _ in range(20000):
        await step(dut, model, rng.randrange(256), rng.randrange(256), rst_n=0 if rng.random() < 0.005 else 1)

    assert int(dut.uio_oe.value) == 0
