"""Bit-exact reference for src/tt_um_mnara_engine.v, and the vectors for its testbench.

    python engine_model.py         write engine_vectors.hex beside this file

The engine works in short steps, one a clock, so that every step fits in 20 ns on a
180 nm process:

    1  the pins are stored
    2  the command is decoded
    3  it is carried out: a load lands; a fire takes its bank's 4-bit weights and a copy
       of the activations; a probe or a back takes its master copy; a learn takes the
       activations and its error
    4  each lane multiplies, in two halves
    5  the halves are joined into products (a learn's are its changes, before the rate)
    6  products are added in pairs; a learn's changes are divided by the rate
    7  pairs are added in fours; a learn picks its bank's master copies
    8  the fours are added; a learn adds its changes to the copies, stopping at the ends
    9  the low 12 bits of the running sum are updated; a learn's copies are written back
    10 the high 12 bits of the running sum are updated and a fire is counted

So a fire's, back's or probe's result is complete nine clocks after it is presented,
and a learn's new weights are in place eight clocks after. In view 0 the byte selector
acts at once; in the checker's views it shows the byte chosen on the clock before.
Commands may be given on every clock.

Each weight is a 12-bit master copy. Running uses its top 4 bits. Learning moves the
master copy by activation x error / 4^rate, so small steps add up below the 4 bits
the arithmetic sees.

A `back` command multiplies one weight by an error and adds the product to the
running sum. That is the step that carries an error backwards through a layer, so
the layer before it can be trained too.

Three rules follow from a learn taking several clocks:
  - a fire, back or probe sees a learn's new weights only if it is presented seven or
    more clocks after the learn;
  - a weight loaded into a bank while a learn for that bank is on its way wins, and
    the learn is lost;
  - a learn reads its bank's master copies on step 7 and writes them on step 9, so of
    two learns for the same bank presented one or two clocks apart only the later one
    takes effect. Three clocks apart, both do.
"""
from __future__ import annotations

import os
import random
from types import SimpleNamespace

from mac_model import signed

IDLE, LOAD_WEIGHT, LOAD_ACT, FIRE, LEARN, PROBE, BACK = range(7)
EXT = 7                           # stay awake; with code 1 to 8 in the top half of the data, a checker command
SEAL, CHECK, UNLEARN, FLIP, TARGET, VIEW, ARM, CLEAR_FLAGS = range(1, 9)
W_IDLE, W_SEAL, W_CHECK, W_VERIFY, W_UNDO, W_FLIP = range(6)
F_STORE, F_LEARN, F_UNDO, F_UNVER, F_INTER, F_REFUSED, F_CAN_UNDO, F_BUSY = (1 << n for n in range(8))
CHECKER_ID = 0xA
WALK = 19                         # clocks one walk of the checker surely takes, from its command
VERIFY_WAIT = 10                   # clocks a check waits for the learn's write before it walks
CHECKED = VERIFY_WAIT + 2 * WALK + 14   # clocks until a learn has surely been checked
UNDONE = 2 * WALK + 8             # clocks until an undo has surely finished
LANES = 8
BANKS = 4
FRACTION_BITS = 8                 # bits of a master copy below the 4-bit weight
MASTER_MIN, MASTER_MAX = -2048, 2047


def pins(command: int = IDLE, clear: int = 0, show: int = 0, bank: int = 0) -> int:
    return (command & 3) | (clear << 2) | (show << 3) | (bank << 5) | ((command >> 2) << 7)


def learn_data(error: int, rate: int = 0) -> int:
    """The data byte for a learn command: a 4-bit signed error and a rate from 0 to 3."""
    return (error & 0xF) | (rate << 4)


def ext_data(code: int, value: int = 0) -> int:
    """The data byte for a checker command."""
    return (code << 4) | (value & 0xF)


def back_data(lane: int, error: int) -> int:
    """The data byte for a back command: the lane, and a 4-bit signed error in the top half."""
    return (lane & 7) | ((error & 0xF) << 4)


SETTLE = 9                        # idle clocks until the last command has fully landed
LEARN_GAP = 3                     # clocks between two learns for the same bank, for both to count


def _wrap(value: int, bits: int) -> int:
    return value & ((1 << bits) - 1)


class Engine:
    """LANES multiply-and-add lanes and BANKS sets of weights. step() is one rising clock edge.

    The attributes are the chip's registers, stage by stage, so the model is exact on every clock.
    """

    def __init__(self) -> None:
        self.masters = [[0] * LANES for _ in range(BANKS)]    # 12-bit copies; slot 0 is the newest
        self.acts = [0] * LANES
        self.held = (0, 0)                                    # step 1: the data and command pins
        self.decoded = None                                   # step 2: (command, clear, bank, data)
        self.kind = [IDLE] * 10                               # kind[n]: the fire, probe or back that has done step n
        self.taken = ([0] * LANES, [0] * LANES)               # step 3: activations and multipliers
        self.aside = (0, 0)                                   # step 3: a probe's or back's master copy, and a back's error
        self.halves = [(0, 0)] * LANES                        # step 4
        self.carried = 0                                      # step 4: a probe's or back's value
        self.products = [0] * LANES                           # step 5
        self.pairs = [0] * (LANES // 2)                       # step 6
        self.fours = [0] * (LANES // 4)                       # step 7
        self.total = 0                                        # step 8
        self.learning = [None] * 9                            # learning[n]: (bank, shift) of the learn that has done step n
        self.changes = [[0] * LANES, [0] * LANES]             # steps 6 and 7
        self.read = [0] * LANES                               # step 7: the master copies a learn read
        self.moved = [0] * LANES                              # step 8: what it will write
        self.low, self.high = 0, 0                            # the running sum, 12 bits each
        self.carry, self.upper = 0, 0                         # from step 9 to step 10
        self.count = 0
        self.resets = [False, False]                          # the reset pin, as read one and two clocks ago
        self.asked = None                                     # what the checker asked to write, a clock ago
        self.pending = None                                   # a master copy the checker writes on the next clock
        self.ext_byte = 0                                     # what the checker shows (stored on every clock)
        self.chk = SimpleNamespace(                           # the checker's registers
            mode=W_IDLE, pre=False, ph=0, t=0, bank=0, rate=0, e=0, bit=0, lane=0, arm=False,
            k=0, j=0, top=False, bad=False, c=0, ok=False,
            sealed=[False] * BANKS, sig0=0, sig1=0, jr_valid=False, jr_k1=False,
            flags=0, count=0, view=0, target=0, armed=False, arm_bit=0,
            sel_lane=0, sel_bank=0, rd_w=0, hp=0, prod=0, u=0, x0=0, cx0=0, y=0, cy=0, pb=0, a0=0, a1=0,
            rd=0, by=0, s_fix=False, s_take=False, s_x0=False, s_y=False, s_ny=False, s_save=False,
            s_clear=True, s_start=False)

    @property
    def weights(self) -> list[list[int]]:
        """The 4-bit weights the arithmetic uses."""
        return [[m >> FRACTION_BITS for m in bank] for bank in self.masters]

    @property
    def sum(self) -> int:
        """The running sum as a 24-bit pattern."""
        return (self.high << 12) | self.low

    def step(self, ui_in: int, uio_in: int, rst_n: int = 1) -> int:
        """One rising clock edge. The reset pin is read like any other pin and acts two clocks
        later, on the edge where a command read with it would be carried out. It clears the
        stores, the sum, the count and everything on its way, and wins over that command."""
        self._edge(ui_in, uio_in)
        if self.resets[1]:
            self.masters = [[0] * LANES for _ in range(BANKS)]
            self.acts = [0] * LANES
            self.kind = [IDLE] * 10
            self.learning = [None] * 9
            self.low, self.high, self.carry, self.upper, self.count = 0, 0, 0, 0, 0
            c = self.chk
            c.mode, c.pre, c.ph, c.t, c.k, c.j, c.ok, c.top, c.bad = W_IDLE, False, 0, 0, 0, 0, False, False, False
            c.bank, c.rate, c.e, c.bit, c.lane, c.arm, c.c, c.jr_k1 = 0, 0, 0, 0, 0, False, 0, False
            c.sealed, c.sig0, c.sig1 = [False] * BANKS, 0, 0
            c.s_x0, c.s_y, c.s_ny, c.s_save, c.s_clear, c.s_start = False, False, False, False, True, False
            self.asked = None
            c.jr_valid, c.flags, c.view, c.target, c.armed, c.arm_bit = False, 0, 0, 0, False, 0
        self.resets = [not rst_n, self.resets[0]]
        return self.show(uio_in)

    def _checker(self, command, clear, bank, data, masters, acts, learning, reset):
        """One clock of the checker. Returns the master copy it writes, as (bank, lane, value), or None.
        `c` is its registers after this clock and `p` before: every right-hand side reads `p`.
        (`count` is not a register: it counts the learns that passed, for the tests.)"""
        p = self.chk
        c = SimpleNamespace(**vars(p))
        c.sealed = list(p.sealed)
        self.chk = c
        learn, loading, ext = command == LEARN, command == LOAD_WEIGHT, command == EXT
        changing = learn or loading or command == LOAD_ACT
        disturb = changing or (command in (PROBE, BACK) and not clear)
        code, value = data >> 4, data & 0xF
        two_part = p.mode in (W_VERIFY, W_UNDO)
        in_walk = p.mode in (W_SEAL, W_CHECK) or (two_part and not p.pre and p.ph != 1)
        fix_v = p.mode == W_VERIFY and not p.pre and p.ph == 1
        fix_u = p.mode == W_UNDO and p.ph == 1
        back_u = p.mode == W_UNDO and p.ph == 0
        taking = p.mode == W_CHECK or (p.mode == W_VERIFY and p.ph == 0)
        rd_lane = p.j if fix_u else p.lane if (p.mode == W_FLIP or p.pre) else p.t & 7
        v_u, v_y = in_walk and 3 <= p.t <= 10, in_walk and 5 <= p.t <= 12
        saving = p.mode == W_SEAL or (two_part and not p.pre and p.ph == 2)

        def s12(x):
            return signed(x & 0xFFF, 12)

        def s17(x):
            return signed(x & 0x1FFFF, 17)

        def s19(x):
            return signed(x & 0x7FFFF, 19)

        # the checker reads through the probe's read path, unless the command on the pins needs it
        held_ui, held_uio = self.held
        held_command = (held_uio & 3) | (((held_uio >> 7) & 1) << 2)
        steal = p.mode != W_IDLE and not (held_command in (PROBE, BACK) and not (held_uio >> 2) & 1)
        c.sel_lane, c.sel_bank = (p.rd, p.bank) if steal else (held_ui & 7, (held_uio >> 5) & (BANKS - 1))

        # what the checker asks to write on this clock
        write = None
        if back_u and 4 <= p.t <= 11:
            write = (p.bank, (p.t - 4) & 7, p.u)
        elif fix_u and p.t == 4:
            write = (p.bank, p.j, p.u)
        elif (p.mode == W_FLIP and p.t == 4) or (p.pre and p.t == 9 and p.arm):
            write = (p.bank, p.lane, p.pb)

        # the steering registers, and the walk's numbers, move on every clock
        start0, start1 = p.sig0, s19(p.sig1 - 8 * p.sig0)
        c.rd = rd_lane
        c.by = p.e if (two_part and p.ph == 0) else 0
        c.s_fix, c.s_take = fix_u, taking
        c.rd_w = masters[p.sel_bank][p.sel_lane]
        c.hp = acts[p.rd] * p.by
        c.prod = p.hp
        c.u = s12(p.rd_w + p.c) if p.s_fix else s12(p.rd_w - (p.prod >> (2 * p.rate)))
        c.x0, c.cx0 = ((-p.u - 1, 1) if p.s_take else (p.u, 0)) if p.s_x0 else (0, 0)
        c.a0 = 0 if p.s_clear else start0 if p.s_start else s17(p.a0 + p.x0 + p.cx0)
        c.y, c.cy = (p.a0, 0) if p.s_y else (-p.a0 - 1, 1) if p.s_ny else (0, 0)
        c.a1 = 0 if p.s_clear else start1 if p.s_start else s19(p.a1 + p.y + p.cy)
        c.pb = s12(p.rd_w ^ ((1 << p.bit) if p.bit < 12 else 0))
        c.s_x0, c.s_y, c.s_ny = v_u, v_y, fix_v and p.t < 8
        c.s_save = saving and p.t == 14 and not disturb
        c.s_clear, c.s_start = False, False
        if reset:
            return write
        zero = p.a0 == 0 and p.a1 == 0
        if p.s_save:
            c.sig0, c.sig1 = signed(p.a0 & 0xFFFF, 16), signed(p.a1 & 0x3FFFF, 18)

        on_seal = p.sealed[bank]
        if ext and code == TARGET:
            c.target = value & 7
        if ext and code == VIEW:
            c.view = value & 3
        if ext and code == ARM:
            c.armed, c.arm_bit = True, value
        if ext and code == CLEAR_FLAGS:
            c.flags = 0
        if loading:
            c.sealed[bank] = False
        if changing:
            c.jr_valid = False

        if p.mode != W_IDLE:
            c.t = (p.t + 1) & 15
            if v_u and p.mode == W_VERIFY and p.ph == 0 and p.rd_w in (MASTER_MIN, MASTER_MAX):
                c.k, c.j, c.top = min(2, p.k + 1), (p.t - 3) & 7, p.rd_w == MASTER_MAX
                change = p.prod >> (2 * p.rate)
                if (change > 0) if p.rd_w == MASTER_MIN else (change < 0):
                    c.bad = True                              # no learn leaves a copy at a stop it moved away from
            if disturb:                                       # stopped by a load, a learn, a probe or a back
                c.mode, c.pre = W_IDLE, False
                c.flags |= F_INTER
                if p.mode in (W_SEAL, W_VERIFY, W_UNDO):
                    c.sealed = [False] * BANKS
                if learn or loading:
                    c.sealed[bank] = False
            else:
                if ext and SEAL <= code <= FLIP:
                    c.flags |= F_REFUSED
                if p.mode == W_FLIP:
                    if p.t == 4:
                        c.mode = W_IDLE
                elif p.pre:
                    if p.t == 9:
                        c.pre, c.t, c.s_start = False, 0, True
                elif fix_v:
                    if p.t == 10:
                        if p.a1 == 0 and (p.a0 >= 0 if p.top else p.a0 <= 0):
                            c.ok, c.jr_k1, c.c = True, True, s12(p.a0)
                            c.ph, c.t, c.s_clear = 2, 0, True
                        else:
                            c.flags |= F_LEARN
                            c.sealed, c.mode = [False] * BANKS, W_IDLE
                elif fix_u:
                    if p.t == 4:
                        c.ph, c.t, c.s_clear = 2, 0, True
                elif p.t == 15:
                    c.mode = W_IDLE
                    if p.mode == W_SEAL:
                        c.sealed = [b == p.bank for b in range(BANKS)]
                    elif p.mode == W_CHECK:
                        if not zero:
                            c.flags |= F_STORE
                    elif p.mode == W_UNDO:
                        if p.ph == 0:
                            c.mode, c.t, c.ph, c.s_clear = W_UNDO, 0, 1 if p.jr_k1 else 2, True
                    elif p.ph == 2:
                        if p.ok:
                            c.jr_valid = True
                            c.count += 1
                    elif p.bad:
                        c.flags |= F_LEARN
                        c.sealed = [False] * BANKS
                    elif p.k == 1:
                        c.mode, c.ph, c.t = W_VERIFY, 1, p.j
                    elif p.k == 0 and not zero:
                        c.flags |= F_LEARN
                        c.sealed = [False] * BANKS
                    else:
                        if p.k == 2:
                            c.flags |= F_UNVER
                        else:
                            c.ok, c.jr_k1 = True, False
                        c.mode, c.ph, c.t, c.s_clear = W_VERIFY, 2, 0, True
        else:
            c.t = 0
            if learn and on_seal:
                c.mode, c.pre, c.ph, c.k, c.ok, c.bad = W_VERIFY, True, 0, 0, False, False
                c.bank, c.e, c.rate = bank, signed(data, 4), (data >> 4) & 3
                c.arm, c.bit, c.lane, c.armed = p.armed, p.arm_bit, p.target, False
            elif ext and (code == SEAL or (code == CHECK and on_seal)):
                c.mode, c.pre, c.ph, c.bank = (W_SEAL if code == SEAL else W_CHECK), False, 0, bank
                c.s_clear, c.s_start = code == SEAL, code != SEAL
                if code == SEAL:
                    c.sealed, c.jr_valid = [False] * BANKS, False
            elif ext and code == UNLEARN and p.jr_valid:
                c.mode, c.pre, c.ph, c.bank = W_UNDO, False, 0, p.sealed.index(True)
                c.jr_valid = False
            elif ext and code == FLIP and not any(entry is not None for entry in learning[3:9]):
                c.mode, c.pre, c.bank, c.lane, c.bit = W_FLIP, False, bank, p.target, value
                c.jr_valid = False
            elif ext and CHECK <= code <= FLIP:
                c.flags |= F_REFUSED
        return write

    def _shown(self, uio: int) -> int:
        """The byte the checker shows for these pins, from its registers as they stand."""
        c, which = self.chk, (uio >> 3) & 3
        if c.view == 1:
            flags = c.flags | (F_CAN_UNDO if c.jr_valid else 0) | (F_BUSY if c.mode != W_IDLE else 0)
            return (flags, (c.j << 4) | sum(1 << b for b in range(BANKS) if c.sealed[b]), 0,
                    (CHECKER_ID << 4) | ((c.sig1 >> 16) & 3))[which]
        if c.view == 2:
            return ((c.sig0, c.sig0 >> 8, c.sig1, c.sig1 >> 8)[which]) & 0xFF
        if c.view == 3:
            return ((c.a0, c.a0 >> 8, c.a1, c.a1 >> 8)[which]) & 0xFF
        return 0

    def _edge(self, ui_in: int, uio_in: int) -> None:
        command, clear, bank, data = self.decoded or (IDLE, 0, 0, 0)      # the command being carried out
        kind, learning = self.kind, self.learning
        masters = [list(row) for row in self.masters]                     # everything below reads the values
        acts = list(self.acts)                                            # as they stand before this edge
        self.ext_byte = self._shown(self.held[1])
        wrote = self._checker(command, clear, bank, data, masters, acts, learning, self.resets[1])

        # step 10: the high half of the sum
        if clear:
            self.high, self.count = 0, 0
        elif kind[9] in (FIRE, BACK):
            self.high = _wrap(self.high + self.upper + self.carry, 12)
            if kind[9] == FIRE:
                self.count = _wrap(self.count + 1, 8)
        elif kind[9] == PROBE:
            self.high = self.upper

        # step 9: the low half of the sum, and a learn's write
        if clear:
            self.low, self.carry, self.upper = 0, 0, 0
        elif kind[8] in (FIRE, BACK):
            both = self.low + _wrap(self.total, 12)
            self.low, self.carry, self.upper = _wrap(both, 12), both >> 12, _wrap(self.total >> 12, 12)
        elif kind[8] == PROBE:
            self.low, self.carry, self.upper = _wrap(self.total, 12), 0, _wrap(self.total >> 12, 12)
        loading = command == LOAD_WEIGHT

        def lost(stage):                                      # a load into its bank drops a learn on its way
            return loading and learning[stage] is not None and learning[stage][0] == bank

        if learning[8] is not None and not lost(8):
            self.masters[learning[8][0]] = list(self.moved)

        # step 8
        self.total = sum(self.fours)
        self.moved = [max(MASTER_MIN, min(MASTER_MAX, m + c)) for m, c in zip(self.read, self.changes[1])]
        # step 7
        self.fours = [self.pairs[2 * k] + self.pairs[2 * k + 1] for k in range(LANES // 4)]
        if learning[6] is not None:
            self.read = list(masters[learning[6][0]])
        self.changes[1] = list(self.changes[0])
        # step 6
        self.pairs = [self.products[2 * k] + self.products[2 * k + 1] for k in range(LANES // 2)]
        shift = learning[5][1] if learning[5] is not None else 0
        self.changes[0] = [p >> shift for p in self.products]
        # step 5
        if kind[4] in (PROBE, BACK):
            self.products = [self.carried] + [0] * (LANES - 1)
        else:
            self.products = [low + 4 * high for low, high in self.halves]
        # step 4
        took_acts, took_by = self.taken
        self.halves = [(a * (w & 3), a * (w >> 2)) for a, w in zip(took_acts, took_by)]
        master, error = self.aside
        self.carried = master if kind[3] == PROBE else (master >> FRACTION_BITS) * error
        # step 3: carry the command out
        if command == FIRE and not clear:
            self.taken = (acts, [m >> FRACTION_BITS for m in masters[bank]])
        elif command == LEARN:
            self.taken = (acts, [signed(data, 4)] * LANES)
        else:
            self.taken = (acts, [0] * LANES)
        self.aside = (masters[bank][data & 7], signed(data >> 4, 4))
        gone = self.resets[1]
        wrote, self.pending, self.asked = self.pending, None if gone else self.asked, None if gone else wrote
        if wrote is not None:                                 # the checker's write lands two clocks after it asks
            assert learning[8] is None or lost(8), "checker and learn write at once"
            self.masters[wrote[0]][wrote[1]] = wrote[2]
        if loading:
            self.masters[bank] = [signed(data, 4) << FRACTION_BITS] + masters[bank][:-1]
        if command == LOAD_ACT:
            self.acts = [signed(data, 8)] + acts[:-1]

        arriving = command if command in (FIRE, PROBE, BACK) and not clear else IDLE
        self.kind = [IDLE] * 10 if clear else [IDLE, IDLE, IDLE, arriving] + kind[3:9]
        self.learning = ([None, None, None, (bank, 2 * ((data >> 4) & 3)) if command == LEARN else None]
                         + [None if lost(stage) else learning[stage] for stage in range(3, 8)])

        # step 2: decode what the pins held; step 1: hold the pins
        held_ui, held_uio = self.held
        self.decoded = ((held_uio & 3) | (((held_uio >> 7) & 1) << 2), (held_uio >> 2) & 1,
                        (held_uio >> 5) & (BANKS - 1), held_ui)
        self.held = (ui_in, uio_in)

    def show(self, uio_in: int) -> int:
        if self.chk.view:
            return self.ext_byte
        which = (uio_in >> 3) & 3
        return self.count if which == 3 else (self.sum >> (8 * which)) & 0xFF

    @property
    def value(self) -> int:
        return signed(self.sum, 24)

    def checker(self, code: int, value: int = 0, bank: int = 0) -> None:
        """Give one checker command."""
        self.step(ext_data(code, value), pins(EXT, bank=bank))

    def wait(self, clocks: int) -> None:
        for _ in range(clocks):
            self.step(0, pins())

    def status(self, which: int = 0, bank: int = 0, view: int = 1) -> int:
        """Read one byte of a checker view, then go back to the sum."""
        self.checker(VIEW, view)
        for _ in range(4):
            out = self.step(0, pins(show=which, bank=bank))
        self.checker(VIEW, 0)
        self.step(0, pins())
        self.step(0, pins())
        return out

    def signatures(self, bank: int) -> tuple[int, int]:
        """A bank's two signatures, as the chip holds them."""
        low, high, low1, mid1 = (self.status(which, bank, view=2) for which in range(4))
        top1 = self.status(3, bank) & 3
        return signed(low | (high << 8), 16), signed(low1 | (mid1 << 8) | (top1 << 16), 18)

    def settle(self) -> None:
        """Idle clocks, until the last command has been carried out and has fully landed."""
        for _ in range(SETTLE):
            self.step(0, pins())

    def load(self, weights=None, acts=None, bank: int = 0) -> None:
        """Load whole vectors so that weights[i] meets acts[i]. Short vectors are padded with zeros."""
        for vector, command in ((weights, LOAD_WEIGHT), (acts, LOAD_ACT)):
            if vector is None:
                continue
            padded = list(vector) + [0] * (LANES - len(vector))
            for value in reversed(padded):
                self.step(value & 0xFF, pins(command, bank=bank))

    def read_master(self, bank: int, lane: int) -> int:
        """Probe one master copy and return it. Replaces the running sum."""
        self.step(lane, pins(PROBE, bank=bank))
        self.settle()
        return self.value


def dot_product(engine: Engine, weights: list[int], acts: list[int], bank: int = 0) -> int:
    """A long dot product, LANES terms at a time, the way software would drive the chip."""
    engine.step(0, pins(clear=1))
    for k in range(0, len(weights), LANES):
        engine.load(weights[k:k + LANES], acts[k:k + LANES], bank)
        engine.step(0, pins(FIRE, bank=bank))
    engine.settle()
    return engine.value


def layer(engine: Engine, rows: list[list[int]], acts: list[int]) -> list[int]:
    """One small layer: up to BANKS output values from the same LANES activations."""
    for bank, row in enumerate(rows):
        engine.load(weights=row, bank=bank)
    engine.load(acts=acts)
    engine.settle()
    out = []
    for bank in range(len(rows)):
        engine.step(0, pins(clear=1))
        engine.step(0, pins(FIRE, bank=bank))
        engine.settle()
        out.append(engine.value)
    return out


ERROR_SHIFT = 6       # the host divides the output error by 64 and clips it to 4 bits
TRAIN_RATE = 1        # and the chip divides activation x error by 4


def host_error(wanted: int, got: int) -> int:
    """What the host sends back after a fire: the output error, scaled down and clipped to 4 bits."""
    return max(-8, min(7, (wanted - got) >> ERROR_SHIFT))


def train_step(engine: Engine, acts: list[int], wanted: int, bank: int = 0) -> int:
    """One training step as software would drive it: show an input, fire, read the answer,
    send back the error. Returns the error sent."""
    engine.load(acts=acts)
    engine.step(0, pins(clear=1))
    engine.step(0, pins(FIRE, bank=bank))
    engine.settle()
    error = host_error(wanted, engine.value)
    engine.step(learn_data(error, TRAIN_RATE), pins(LEARN, bank=bank))
    return error


def train(engine: Engine, target: list[int], steps: int, seed: int = 0, bank: int = 0) -> list[int]:
    """Teach one bank to copy `target`, a set of 4-bit weights the chip never sees.
    It is shown random inputs and told only how wrong each answer was."""
    rng = random.Random(seed)
    errors = []
    for _ in range(steps):
        acts = [rng.randrange(-128, 128) for _ in range(LANES)]
        errors.append(train_step(engine, acts, sum(a * t for a, t in zip(acts, target)), bank))
    engine.settle()
    return errors


# Two layers. Banks 0 to 2 are three hidden units, each with a weight for every input. Bank 3
# is the output unit: lanes 0 to 2 weigh the hidden values and lane 3 weighs a constant.
# The chip does every multiply that touches a weight. The host does the steps between them:
# it bends each hidden sum (a negative sum is passed on a quarter as strongly), scales the
# errors to 4 bits and reloads the activations.
HIDDEN = 3
OUT_BANK = 3
HIDDEN_SHIFT = 3          # a hidden value is its weighted sum divided by 8
LEAK_SHIFT = 2            # and by 32 when the sum is negative
HIDDEN_BIAS = 64          # the constant beside the hidden values
OUT_ERROR_SHIFT = 5       # the output error is divided by 32
BACK_SHIFT = 2            # and the error passed back is divided by 4
HIDDEN_RATE, OUT_RATE = 1, 2


def nearest(value: int, shift: int) -> int:
    """Divide by 2^shift, rounding to the nearest whole number."""
    return (value + (1 << (shift - 1))) >> shift


def hidden_value(total: int) -> int:
    scaled = total >> HIDDEN_SHIFT if total > 0 else total >> (HIDDEN_SHIFT + LEAK_SHIFT)
    return max(-128, min(127, scaled))


def out_error(wanted: int, got: int) -> int:
    return max(-8, min(7, nearest(wanted - got, OUT_ERROR_SHIFT)))


def hidden_error(passed_back: int, hidden: int) -> int:
    """The error for one hidden unit, from the chip's weight x error product."""
    return max(-8, min(7, nearest(passed_back, BACK_SHIFT if hidden > 0 else BACK_SHIFT + LEAK_SHIFT)))


def fire_and_read(engine: Engine, bank: int) -> int:
    engine.step(0, pins(clear=1))
    engine.step(0, pins(FIRE, bank=bank))
    engine.settle()
    return engine.value


def pass_back(engine: Engine, errors: dict[int, int], lane: int) -> int:
    """Carry errors backwards through a layer: the sum, over the given banks, of that lane's
    weight times the bank's error. One term a clock."""
    engine.step(0, pins(clear=1))
    for bank, error in errors.items():
        engine.step(back_data(lane, error), pins(BACK, bank=bank))
    engine.settle()
    return engine.value


def forward2(engine: Engine, x: list[int]) -> tuple[list[int], int]:
    """Run the two-layer network on one input. Leaves the hidden values loaded as activations."""
    engine.load(acts=x)
    hidden = [hidden_value(fire_and_read(engine, bank)) for bank in range(HIDDEN)]
    engine.load(acts=hidden + [HIDDEN_BIAS])
    return hidden, fire_and_read(engine, OUT_BANK)


def train2_step(engine: Engine, x: list[int], wanted: int) -> int:
    """One step of training through both layers. Returns the output error sent."""
    hidden, got = forward2(engine, x)
    error = out_error(wanted, got)
    passed = [pass_back(engine, {OUT_BANK: error}, lane) for lane in range(HIDDEN)]   # with the old weights
    engine.step(learn_data(error, OUT_RATE), pins(LEARN, bank=OUT_BANK))              # hidden values are loaded
    engine.load(acts=x)
    for bank in range(HIDDEN):
        engine.step(learn_data(hidden_error(passed[bank], hidden[bank]), HIDDEN_RATE), pins(LEARN, bank=bank))
    return error


# The task no single layer can learn: say whether two inputs differ.
XOR_LEVEL, XOR_TARGET = 100, 300
XOR_CASES = [(a, b) for a in (-XOR_LEVEL, XOR_LEVEL) for b in (-XOR_LEVEL, XOR_LEVEL)]


def xor_input(a: int, b: int) -> list[int]:
    return [a, b, 0, 0, 0, 0, 0, 127]                 # lane 7 is a constant


def xor_wanted(a: int, b: int) -> int:
    return XOR_TARGET if (a > 0) != (b > 0) else -XOR_TARGET


def xor_start(rng: random.Random) -> list[list[int]]:
    """Small random starting weights, a row for each bank."""
    rows = [[0] * LANES for _ in range(BANKS)]
    for bank in range(HIDDEN):
        for lane in (0, 1, 7):
            rows[bank][lane] = rng.randrange(-5, 6)
    for lane in range(HIDDEN):
        rows[OUT_BANK][lane] = rng.choice([-2, -1, 1, 2])
    return rows


def xor_is_learned(outputs: list[int]) -> bool:
    """Every answer on the right side of zero, and at least a quarter of the way to its target."""
    return all((y > 0) == (xor_wanted(a, b) > 0) and abs(y) >= XOR_TARGET // 4
               for (a, b), y in zip(XOR_CASES, outputs))


def train_xor(engine: Engine, steps: int, seed: int = 0) -> list[int]:
    """Train both layers on the task from random starting weights. Returns the four final answers."""
    rng = random.Random(seed)
    for bank, row in enumerate(xor_start(rng)):
        engine.load(weights=row, bank=bank)
    for _ in range(steps):
        a, b = rng.choice(XOR_CASES)
        train2_step(engine, xor_input(a, b), xor_wanted(a, b))
    engine.settle()
    return [forward2(engine, xor_input(a, b))[1] for a, b in XOR_CASES]


def vectors(seed: int = 2) -> list[tuple[int, int, int, int]]:
    rng = random.Random(seed)
    engine, out = Engine(), []

    def push(ui, uio, rst_n=1):
        out.append((rst_n, ui & 0xFF, uio, engine.step(ui & 0xFF, uio, rst_n)))

    push(0, 0, rst_n=0)
    push(0, 0, rst_n=0)
    for bank in range(BANKS):                                   # a different weight set in every bank
        for _ in range(LANES):
            push(rng.randrange(16), pins(LOAD_WEIGHT, bank=bank))
    for _ in range(LANES):
        push(rng.randrange(256), pins(LOAD_ACT))
    for bank in range(BANKS):
        push(0, pins(FIRE, bank=bank))
        for which in range(4):
            push(0, pins(show=which, bank=bank))
    for bank in range(BANKS):                                   # fires on consecutive clocks, a bank each
        push(0, pins(FIRE, bank=bank))
    for which in range(4):
        push(0, pins(show=which))
    push(0, pins(FIRE))                                         # a fire, then a clear before it lands
    push(0, pins(clear=1))
    push(0, pins())
    push(0, pins())
    push(0, pins(FIRE))                                         # and a clear one clock later still drops it
    push(0, pins())
    push(0, pins(clear=1))
    for which in range(4):
        push(0, pins(show=which))
    push(0, pins(FIRE, bank=1))                                 # loads straight after a fire do not change its answer
    push(0x55, pins(LOAD_ACT))
    push(7, pins(LOAD_WEIGHT, bank=1))
    for which in range(4):
        push(0, pins(show=which))
    push(0, pins(FIRE, bank=1))                                 # a fire and a probe one after the other both land
    push(3, pins(PROBE, bank=1))
    for which in range(4):
        push(0, pins(show=which))
    push(9, pins(LOAD_WEIGHT, clear=1))                         # clear and a load on the same edge
    push(0, pins(FIRE, clear=1))                                # clear wins over fire
    push(0, pins())
    for rate in range(4):                                       # learn at every rate, then read every copy back
        for error in (7, -8, 1, -1):
            push(learn_data(error, rate), pins(LEARN, bank=1))
        for lane in range(LANES):
            push(lane, pins(PROBE, bank=1))
            for which in range(3):
                push(0, pins(show=which, bank=1))
    push(learn_data(3, 0), pins(LEARN, bank=1))                 # a fire straight after a learn sees the old weights
    push(0, pins(FIRE, bank=1))
    for which in range(4):
        push(0, pins(show=which, bank=1))
    push(learn_data(-2, 0), pins(LEARN, bank=1))                # a load straight after a learn wins
    push(5, pins(LOAD_WEIGHT, bank=1))
    push(learn_data(1, 1), pins(LEARN, bank=1))                 # two learns in a row both land
    push(learn_data(-4, 2), pins(LEARN, bank=1))
    for lane in range(LANES):
        push(lane, pins(PROBE, bank=1))
        push(0, pins(show=1, bank=1))
    for _ in range(LANES):
        push(-128, pins(LOAD_ACT))
    for _ in range(40):                                         # push the copies into both stops
        push(learn_data(-8, 0), pins(LEARN, bank=1))
    for lane in range(LANES):
        push(lane, pins(PROBE, bank=1, show=1))
    for _ in range(40):
        push(learn_data(7, 0), pins(LEARN, bank=1))
    for lane in range(LANES):
        push(lane, pins(PROBE, bank=1, show=1))
    for bank in range(BANKS):                                   # back: every lane of every bank, both signs
        for lane in range(LANES):
            push(back_data(lane, rng.randrange(-8, 8)), pins(BACK, bank=bank))
        for which in range(4):
            push(0, pins(show=which))
    push(0, pins(clear=1))
    for error in (-8, 7, -1, 1):                                # the largest products
        push(back_data(2, error), pins(BACK, bank=1))
        push(back_data(1, error), pins(BACK, bank=1))
    for which in range(4):
        push(0, pins(show=which))
    push(back_data(3, 5), pins(BACK, bank=1))                   # a clear drops a back on its way
    push(0, pins(clear=1))
    push(back_data(3, 5), pins(BACK, bank=1))
    push(0, pins())
    push(0, pins(clear=1))
    push(back_data(3, 5), pins(BACK, bank=1, clear=1))
    for which in range(4):
        push(0, pins(show=which))
    push(learn_data(7, 0), pins(LEARN, bank=1))                 # a back straight after a learn sees the old weight
    push(back_data(0, 7), pins(BACK, bank=1))
    push(back_data(0, 7), pins(BACK, bank=1))
    push(0, pins(FIRE, bank=1))                                 # a back between a fire and a probe
    push(back_data(4, -3), pins(BACK, bank=1))
    push(4, pins(PROBE, bank=1))
    for which in range(4):
        push(0, pins(show=which, bank=1))
    for _ in range(LANES):
        push(-8, pins(LOAD_WEIGHT, bank=1))
    for _ in range(1200):                                       # 8192 a fire: wraps the sum and the count
        push(0, pins(FIRE, show=rng.randrange(4), bank=1))
    for _ in range(12000):
        push(rng.randrange(256), rng.randrange(256), rst_n=0 if rng.random() < 0.003 else 1)
    return out


if __name__ == "__main__":
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine_vectors.hex")
    rows = vectors()
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        for rst_n, ui, uio, expect in rows:
            handle.write(f"{rst_n:01x}{ui:02x}{uio:02x}{expect:02x}\n")
    print(f"wrote {len(rows)} vectors to {path}")
