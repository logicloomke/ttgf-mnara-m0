## How it works

Mnara M0 is an eight-lane dot-product engine with a banked weight store. It can learn, and it checks its
own learning. It holds four banks of eight weights, and eight 8-bit signed activations.

**Running.** A `fire` command multiplies each activation by its 4-bit signed weight from the chosen bank and
adds the eight products to a 24-bit running sum. Weights stay loaded while new activations are streamed in,
so software can chain steps into a long dot product. The sum wraps round at 24 bits (it holds
-8,388,608 to 8,388,607, at least 1,023 fires of the largest products) and the fire count at 256. Firing each bank in turn on the same
activations gives four outputs of a small layer.

**Training.** Each weight is kept as a 12-bit master copy, and fire uses only its top 4 bits. A `learn`
command takes a 4-bit signed error and moves every master copy in the chosen bank by
activation x error / 4^rate, rounded down (towards minus infinity). That is one step of the delta rule. The lower 8 bits let small steps add up
before the 4-bit weight changes, and the copies stop at their largest and smallest values. A `probe`
command reads one master copy back.

**Training through two layers.** A `back` command multiplies one weight by a 4-bit signed error and adds
the product to the running sum. Fire adds along a bank. Back, given once for each bank, adds across the
banks: it is the same weights used the other way, which carries an output error back to the layer before.
With that error the earlier layer can be taught with `learn` too. The chip does every multiply that touches
a weight. The host does the steps between them: it bends and scales each hidden sum, scales the errors to
4 bits and reloads the activations.

**Checking.** A bank can be sealed. The chip then adds up the bank's eight master copies two ways and keeps
the two totals as the bank's signatures: sig0 = W0 + W1 + ... + W7, and sig1 = 8·W0 + 7·W1 + ... + 1·W7.
From then on every learn for that bank is checked. After the learn has written, the checker reads the
eight copies one a clock, works the learn's change out again with a multiplier of its own, and takes each
copy less its change (what the copy was before the learn) away from the signatures. Both remainders, T0
and T1, must come to 0. A learn found wrong raises a flag, removes the seal and leaves T0 and T1 to be read.
A second walk then adds up the copies as they stand, for the new signatures.

A copy that stops at its largest or smallest value throws part of its change away, so the plain check
would fail. If exactly one copy sits at a stop, T0 is what was thrown away and T1 must be T0 times that
lane's weight in sig1, so the two signatures still check the learn, and they also give back what it lost.
Two more rules close the gap a stop would open: the lost amount must point past the stop, and a copy found
at a stop that its change pointed away from is a fault. With them, in the software model, every fault in one
copy of a learn's result is caught, also one that leaves the copy exactly on a stop.
If two or more copies sit at a stop the learn cannot be checked with two signatures, and it is flagged as
not checked.

A checked learn can be undone exactly: one command writes each copy less its change back, adds the lost
amount to the lane that stopped, and takes the signatures again. Only the last checked learn can be
undone, and only until the next load, learn or seal.

A check command compares the sealed bank with its signatures at any time. A fault in one copy always
changes sig0 or sig1, and so does a fault in two. A flip command turns over one bit of one master copy
without telling the signatures, and an arm command does the same to the result of the next checked learn.
They are there so that the checks can be measured on the chip itself.

The work is split into ten short steps, one a clock, so that each step fits in a 20 ns clock (50 MHz)
on a 180 nm process:

1. the pins are stored;
2. the command is decoded;
3. it is carried out. A load is finished here. A fire takes its bank's eight 4-bit weights and a copy of
   the activations, a probe or a back takes its master copy, and a learn takes the activations and its error;
4. each lane multiplies, in two halves (the same multipliers serve a fire, a learn and a back);
5. the halves are joined into products;
6. the products are added in pairs, and a learn's products are divided by its rate;
7. the pairs are added in fours, and a learn picks its bank's master copies;
8. the fours are added, and a learn adds its changes to the copies;
9. the low 12 bits of the running sum are updated, and a learn's copies are written back, stopping at
   their largest and smallest values;
10. the high 12 bits of the running sum are updated and a fire is counted.

So a fire's, back's or probe's result is complete nine clocks after the command is presented, and a learn's
new weights are in place eight clocks after. Commands can be given on every clock: each one moves through
the steps behind the one before. A fire uses the weights and activations as they stand on its step 3, so a
load given straight after it does not change its answer. Three rules follow from a learn taking several
clocks:

- a fire, back or probe sees a learn's new weights only if it is presented seven or more clocks after
  the learn;
- a weight loaded into a bank while a learn for that bank is on its way wins, and the learn is lost;
- of two learns for the same bank presented one or two clocks apart, only the later takes effect. Three
  clocks apart, both do.

The chip sleeps when it has no work. Only the 47 registers that watch the pins are clocked all the time.
Every other register gets its clock through one gate. The gate opens when a command, a clear or a reset
has been read from the pins, and closes eleven clocks after the last one, when everything on its way has
landed. It also stays open while the checker is at work. An idle chip so delivers about 3% of its registers' clock edges. A sleeping chip answers the next
command exactly as an awake one does: none of the timing above changes. Command 7 with 0 in the
top half of the data carries nothing out but keeps the gate open, so a host that puts 7 on the command pins
and 0 on the data pins whenever it has no work has a chip that never sleeps.

Reset is read from its pin like a command and needs the clock running. Holding `rst_n` low over one
falling clock edge is enough, from power-up too. The stores, the sum and the count read zero from the
third clock after that, and until then the outputs still show the old sum. A command given while `rst_n`
is low is lost; one given on the next clock is carried out as usual.

The chip reads its input pins on the falling edge of the clock, half a clock before step 1. Change the
pins on the rising edge or shortly after it.

Between the ninth and tenth step the low half of the sum is new and the high half is not, so read the sum
only once the nine clocks have passed. Only the byte selector acts at once.

It is a small test of the arithmetic used by the Mnara M1 chip concept: 4-bit stored weights times 8-bit
activations, with fuller-precision copies kept for training.

| Pins | Use |
| --- | --- |
| `ui_in[7:0]` | Data. Load weight: weight in the low 4 bits. Load activation: all 8 bits. Learn: error in bits 3:0, rate in bits 5:4. Probe: lane in bits 2:0. Back: lane in bits 2:0, error in bits 7:4 |
| `uio_in[7]`, `uio_in[1:0]` | Command: 0 idle, 1 load weight, 2 load activation, 3 fire, 4 learn, 5 probe, 6 back, 7 a command for the checker, chosen by `ui_in[7:4]` (with 0 there nothing is carried out and the clock is kept on) |
| `uio_in[2]` | Clear the sum and the count, and drop every fire, back or probe that has not landed. Weights and activations are kept |
| `uio_in[4:3]` | Byte shown on the outputs: 0 sum[7:0], 1 sum[15:8], 2 sum[23:16], 3 fire count |
| `uio_in[6:5]` | Weight bank, used by load weight, fire, learn, probe and back, and by seal, check and flip |
| `uo_out[7:0]` | The chosen byte: of the sum and count, or of the checker's view when a view is chosen |

A load pushes the new value into slot 0 and moves the others up one slot. A loaded weight becomes a master
copy with its lower 8 bits zero. Fire pairs activation slot i with weight slot i of the chosen bank. A probe
replaces the running sum with the chosen master copy, sign-extended. A back uses the top 4 bits of the chosen
master copy, as a fire does, and is not counted.

The checker's commands are command 7 with a code in `ui_in[7:4]`:

| Code | Command |
| --- | --- |
| 1 | Seal the bank on `uio_in[6:5]`: take its two signatures. Any earlier seal is dropped |
| 2 | Check the sealed bank against its signatures |
| 3 | Undo the last checked learn |
| 4 | Flip bit `ui_in[3:0]` (0 to 11) of the target lane's master copy in the bank on `uio_in[6:5]` |
| 5 | Set the target lane to `ui_in[2:0]` |
| 6 | Set the view to `ui_in[1:0]`. View 0 shows the sum and count |
| 7 | Arm: turn over bit `ui_in[3:0]` of the target lane in the result of the next checked learn |
| 8 | Clear the flags |

The checker reads the copies through the probe's read path, one a clock. Seal and check take 19 clocks, a
flip 8, a checked learn up to 62 and an undo up to 46, counted from the command. A fire may be given at any
time. A load, a learn, a probe or a back given while the checker is at work stops it and raises the
"stopped" flag, and a bank it was sealing, checking a learn of, or undoing loses its seal. A weight loaded
into the sealed bank removes its seal. A seal, check, undo or flip given while the checker is at work is
refused, and so is a check or an undo with nothing to act on.

With a view chosen, `uo_out` shows the checker in place of the sum, four clocks after the view command.
`uio_in[4:3]` picks the byte as before:

| View | Byte 0 | Byte 1 | Byte 2 | Byte 3 |
| --- | --- | --- | --- | --- |
| 1 | flags | bits 6:4 the lane at a stop, bits 3:0 a bit for each bank, set for the sealed one | 0 | 0xA in the top half, sig1[17:16] in bits 1:0 |
| 2 | sig0[7:0] | sig0[15:8] | sig1[7:0] | sig1[15:8] |
| 3 | T0[7:0] | T0[15:8] | T1[7:0] | T1[15:8] |

The flags, from bit 7 down: at work, the last learn can be undone, a command was refused, stopped, a learn
was not checked, 0, a learn was wrong, the bank does not match its signatures. View 3 holds T0 and T1 after
a learn found wrong with no copy at a stop, or after a check that failed, until the checker's next walk.

## How to test

Running:

1. With the clock running, hold `rst_n` low for two clocks or more, then release it.
2. Load up to eight weights into bank 0: put each on `ui_in[3:0]` with the command set to 1 for one clock.
3. Load up to eight activations: put each on `ui_in` with the command set to 2 for one clock.
4. Set the command to 3 for one clock.
5. Set the command to 0. After nine clocks the sum is complete. Step `uio_in[4:3]` through 0, 1 and 2 to
   read it, low byte first.

On a new chip, start with a slow clock or single steps and work up to 50 MHz. If a result is ever wrong
after the chip has been idle, hold command 7 instead of 0 between commands and try again: that tells a
fault in the sleeping from a fault in the arithmetic.

After a reset, with only the weights 3, -1, 7, -8 and the activations -77, 5, 127, -128 loaded in that order
(the other four slots stay zero), the last value loaded sits in slot 0 and the sum is
-8·-128 + 7·127 + -1·5 + 3·-77 = 1677, so the outputs read 0x8D, 0x06, 0x00.

In the three recipes below, wait nine clocks after a fire, back or probe before reading the sum, and eight
clocks after a learn before the next command.

Training a bank to copy a set of weights it is never shown:

1. Load eight random activations, clear, fire, and read the sum.
2. Work out what the answer should have been with the wanted weights. Subtract the chip's answer, divide
   by 64 rounding down, and clip the result to the range -8 to 7.
3. Send that as the error with the learn command, rate 1.
4. Repeat. Within about a hundred steps every answer is right and the error stays at zero.
5. Probe each lane and read the sum. Its top 4 bits, the value divided by 256 rounding down, are the
   learned weight.

Training two layers on a task one layer cannot learn, telling whether two inputs differ:

1. Use banks 0, 1 and 2 as three hidden units and bank 3 as the output unit. Load small random weights:
   -5 to 5 in lanes 0, 1 and 7 of each hidden bank, and 1 or 2 with a random sign in lanes 0 to 2 of bank 3.
2. Pick two inputs, each -100 or 100. Load them as activations in lanes 0 and 1, with 127 in lane 7.
3. Clear, fire and read each hidden bank. Divide a positive sum by 8 and a negative one by 32, rounding
   down, and clip the result to -128 to 127. Those are the three hidden values.
4. Load the hidden values in lanes 0 to 2 with 64 in lane 3. Clear, fire bank 3 and read the answer.
5. The wanted answer is 300 if the inputs differ and -300 if not. Subtract the chip's answer, divide by 32
   to the nearest whole number and clip to -8 to 7. That is the output error.
6. For each hidden unit: clear, give the back command on bank 3 with that unit's lane and the output error,
   and read the sum. Divide it by 4 if the hidden value was above zero and by 16 if not, to the nearest
   whole number, and clip. That is the hidden unit's error.
7. Give learn on bank 3 with the output error and rate 2. Reload the inputs. Give learn on each hidden bank
   with its own error and rate 1.
8. Repeat. In the bit-exact software model (not measured on a chip), 268 of 300 random starts had all four answers right after 1,600 steps,
   and 238 after 800. One layer taught the same task never gets all four right.

Checking a learn, undoing it, and catching a fault put in on purpose:

1. Load eight weights into bank 1 and eight activations. Give command 7 with 0x10 on the data pins and
   bank 1 chosen: that seals the bank. Wait 19 clocks.
2. Give a learn for bank 1 and wait 62 clocks. Set view 1 (command 7, data 0x61), wait four clocks and
   read byte 0. Bit 6 is set: the learn was checked and can be undone. Bits 1 and 0 are clear.
3. Probe the eight lanes and note the copies (set view 0 first, with command 7, data 0x60). A probe while
   the checker is idle disturbs nothing.
4. Give undo (command 7, data 0x30) and wait 46 clocks. Probe the lanes again: every copy is what it was
   before the learn, to the last bit, also when the learn drove one copy to its largest or smallest value.
5. Set the target lane (data 0x50 plus the lane) and arm a fault (data 0x70 plus a bit from 0 to 11). Give
   a learn for bank 1 and wait 62 clocks. In view 1, bit 1 of byte 0 is now set and the seal is gone: the
   learn's result was changed after it was written, and the check caught it. View 3 gives T0 and T1. If no
   copy is at a stop, T1 divided by T0 is 8 less the lane the fault is in, and T0 is the size of the fault
   (or 4096 less that size, when the copy was close to a stop).
6. Seal again, flip a bit (data 0x40 plus the bit), wait 8 clocks and give check (data 0x20). After 19
   clocks bit 0 of byte 0 is set: the bank no longer matches its signatures.

## External hardware

None.
