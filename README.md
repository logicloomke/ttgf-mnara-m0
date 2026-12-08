![](../../workflows/gds/badge.svg) ![](../../workflows/docs/badge.svg) ![](../../workflows/test/badge.svg) ![](../../workflows/fpga/badge.svg)

# Mnara M0 tensor engine

A small test chip for [Tiny Tapeout](https://tinytapeout.com), on the GlobalFoundries 180 nm process. Eight
lanes multiply 8-bit activations by 4-bit weights and add the products to a 24-bit running sum. Four banks
of weights make a small layer. The chip can also learn: each weight has a 12-bit master copy that a `learn`
command moves by activation x error, and a `back` command carries an error back through a layer so that two
layers can be trained with a host's help.

- [What it does, how it works and how to test it](docs/info.md)
- The design: [src/tt_um_mnara_engine.v](src/tt_um_mnara_engine.v)
- A model of it in Python, exact to the clock: [test/engine_model.py](test/engine_model.py), with its own
  checks in [test/test_engine_model.py](test/test_engine_model.py)
- The test that runs the design against the model: [test/test.py](test/test.py)

The clock is 50 MHz. The work is split into ten short steps so that each fits in one clock. With no
command to carry out the chip sleeps: the clock is stopped for all but the 34 registers that watch the pins.
Command 7 keeps it awake.

Made by LogicLoom Limited, Kenya.
