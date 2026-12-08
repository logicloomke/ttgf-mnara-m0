"""Bit-exact reference for src/tt_um_mnara_m0.v, and the test vectors for its testbench.

    python mac_model.py            write vectors.hex beside this file
"""
from __future__ import annotations

import os
import random


def signed(value: int, bits: int) -> int:
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


class Mac:
    """One multiply-and-add unit. step() is one rising clock edge."""

    def __init__(self) -> None:
        self.sum = 0      # 24-bit, kept as an unsigned bit pattern
        self.count = 0    # 8-bit

    def step(self, ui_in: int, uio_in: int, rst_n: int = 1) -> int:
        valid, clear = (uio_in >> 4) & 1, (uio_in >> 5) & 1
        if not rst_n or clear:
            self.sum, self.count = 0, 0
        elif valid:
            product = signed(ui_in, 8) * signed(uio_in, 4)
            self.sum = (self.sum + product) & 0xFFFFFF
            self.count = (self.count + 1) & 0xFF
        return self.show(uio_in)

    def show(self, uio_in: int) -> int:
        which = (uio_in >> 6) & 3
        return self.count if which == 3 else (self.sum >> (8 * which)) & 0xFF

    @property
    def value(self) -> int:
        return signed(self.sum, 24)


def pins(weight: int = 0, valid: int = 0, clear: int = 0, show: int = 0) -> int:
    return (weight & 0xF) | (valid << 4) | (clear << 5) | (show << 6)


def vectors(seed: int = 1) -> list[tuple[int, int, int, int]]:
    """(rst_n, ui_in, uio_in, expected uo_out after the clock edge)."""
    rng = random.Random(seed)
    mac, out = Mac(), []

    def push(ui, uio, rst_n=1):
        out.append((rst_n, ui & 0xFF, uio, mac.step(ui & 0xFF, uio, rst_n)))

    push(0, 0, rst_n=0)
    push(0, 0, rst_n=0)
    for a, w in ((1, 1), (-128, -8), (127, 7), (-128, 7), (127, -8), (0, -1)):   # the corners
        push(a, pins(w, valid=1))
    for which in range(4):
        push(0, pins(show=which))
    push(5, pins(3, valid=1, clear=1))                                            # clear wins
    for _ in range(300):                                                          # count wraps past 255
        push(-128, pins(-8, valid=1, show=rng.randrange(4)))
    push(0, pins(clear=1))
    for _ in range(9000):                                                         # sum wraps past 24 bits
        push(-128, pins(-8, valid=1, show=2))
    for _ in range(2000):                                                         # everything at random
        push(rng.randrange(256), rng.randrange(256), rst_n=0 if rng.random() < 0.01 else 1)
    return out


if __name__ == "__main__":
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vectors.hex")
    rows = vectors()
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        for rst_n, ui, uio, expect in rows:
            handle.write(f"{rst_n:01x}{ui:02x}{uio:02x}{expect:02x}\n")
    print(f"wrote {len(rows)} vectors to {path}")
