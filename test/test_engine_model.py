"""Checks on the tensor-engine reference model. Run: python -m unittest test_engine_model -v"""
import random
import unittest

from engine_model import (ARM, CHECK, CHECKED, CLEAR_FLAGS, F_CAN_UNDO, F_INTER, F_LEARN, F_STORE, F_UNVER, FLIP, SEAL, TARGET,
                          UNDONE, UNLEARN, WALK, BACK, BANKS, FIRE, HIDDEN, LANES, LEARN, LOAD_ACT, LOAD_WEIGHT, MASTER_MAX, MASTER_MIN,
                          LEARN_GAP, OUT_BANK, PROBE, SETTLE, XOR_CASES, Engine, back_data, dot_product, fire_and_read, layer,
                          learn_data, pass_back, pins, train, train_step, train_xor, vectors, xor_input,
                          xor_is_learned, xor_wanted)


def rand(rng, n, lo, hi):
    return [rng.randrange(lo, hi) for _ in range(n)]


def dot(a, w):
    return sum(x * y for x, y in zip(a, w))


class TensorEngine(unittest.TestCase):
    def test_a_fire_lands_nine_clocks_later(self):
        rng = random.Random(1)
        w, a = rand(rng, LANES, -8, 8), rand(rng, LANES, -128, 128)
        e = Engine()
        e.load(w, a)
        e.settle()
        e.step(0, pins(FIRE))
        for _ in range(SETTLE - 1):                           # steps 1 to 8: nothing has reached the sum
            self.assertEqual((e.value, e.count), (0, 0))
            e.step(0, pins())
        self.assertEqual(e.count, 0)                          # step 9: the low half is in, the high half is not
        e.step(0, pins())
        self.assertEqual((e.value, e.count), (dot(a, w), 1))
        e.settle()
        self.assertEqual((e.value, e.count), (dot(a, w), 1))  # and it lands once only

    def test_fires_on_consecutive_clocks_all_land(self):
        rng = random.Random(4)
        rows = [rand(rng, LANES, -8, 8) for _ in range(BANKS)]
        a = rand(rng, LANES, -128, 128)
        e = Engine()
        for bank, row in enumerate(rows):
            e.load(weights=row, bank=bank)
        e.load(acts=a)
        for bank in range(BANKS):
            e.step(0, pins(FIRE, bank=bank))
        e.settle()
        self.assertEqual((e.value, e.count), (sum(dot(a, row) for row in rows), BANKS))

    def test_a_fire_uses_the_values_from_its_own_clock(self):
        e = Engine()
        e.load([1] * LANES, [1] * LANES)
        e.step(0, pins(FIRE))
        e.step(100, pins(LOAD_ACT))            # these loads arrive while the fire is on its way
        e.step(7, pins(LOAD_WEIGHT))
        e.step(100, pins(LOAD_ACT))
        e.settle()
        self.assertEqual(e.value, LANES)

    def test_a_fire_and_a_probe_one_after_the_other_both_land(self):
        e = Engine()
        e.load([3] * LANES, [2] * LANES)
        e.settle()
        e.step(0, pins(FIRE))
        e.step(5, pins(PROBE))
        for _ in range(SETTLE - 1):
            e.step(0, pins())
        self.assertEqual(e.count, 1)                           # the fire has landed, the probe is half in
        e.step(0, pins())
        self.assertEqual((e.value, e.count), (3 * 256, 1))     # then the probe replaces the sum

    def test_weights_stay_while_activations_stream(self):
        rng = random.Random(2)
        w = rand(rng, LANES, -8, 8)
        e = Engine()
        e.load(weights=w)
        total = 0
        for _ in range(5):
            a = rand(rng, LANES, -128, 128)
            e.load(acts=a)
            e.step(0, pins(FIRE))
            total += dot(a, w)
        e.settle()
        self.assertEqual(e.value, total)

    def test_each_bank_keeps_its_own_weights(self):
        rng = random.Random(3)
        rows = [rand(rng, LANES, -8, 8) for _ in range(BANKS)]
        a = rand(rng, LANES, -128, 128)
        self.assertEqual(layer(Engine(), rows, a), [dot(a, row) for row in rows])

    def test_loading_one_bank_leaves_the_others_alone(self):
        e = Engine()
        e.load(weights=[1] * LANES, bank=0)
        e.load(weights=[2] * LANES, bank=2)
        e.settle()
        self.assertEqual(e.weights[0], [1] * LANES)
        self.assertEqual(e.weights[1], [0] * LANES)
        self.assertEqual(e.weights[2], [2] * LANES)

    def test_long_dot_product_matches_plain_python(self):
        rng = random.Random(7)
        w, a = rand(rng, 103, -8, 8), rand(rng, 103, -128, 128)      # not a multiple of the lane count
        self.assertEqual(dot_product(Engine(), w, a, bank=1), dot(a, w))

    def test_clear_wins_over_fire_and_drops_one_on_its_way(self):
        e = Engine()
        e.load([2] * LANES, [1] * LANES)
        e.step(0, pins(FIRE))
        e.step(0, pins(clear=1))               # the fire had only picked its weights
        e.settle()
        self.assertEqual((e.value, e.count), (0, 0))
        e.step(0, pins(FIRE))
        e.step(0, pins())
        e.step(0, pins(clear=1))               # the fire was about to land
        e.settle()
        self.assertEqual((e.value, e.count), (0, 0))
        e.step(0, pins(FIRE, clear=1))         # a fire and a clear on the same clock
        e.settle()
        self.assertEqual((e.value, e.count), (0, 0))
        e.step(0, pins(FIRE))                  # the weights and activations were kept
        e.settle()
        self.assertEqual(e.value, 2 * LANES)

    def test_a_load_only_loads(self):
        e = Engine()
        e.load([1] * LANES, [1] * LANES)
        e.step(100, pins(LOAD_ACT))
        e.settle()
        self.assertEqual(e.value, 0)
        e.step(5, pins(LOAD_WEIGHT, bank=1))
        self.assertEqual(e.weights[1][0], 1 * 0)   # still held at the pins
        e.settle()
        self.assertEqual(e.weights[1][0], 5)

    def test_sum_wraps_at_24_bits(self):
        e = Engine()
        e.load([-8] * LANES, [-128] * LANES)
        for _ in range(2 ** 23 // (1024 * LANES)):
            e.step(0, pins(FIRE))
        e.settle()
        self.assertEqual(e.value, -(2 ** 23))

    def test_vectors_cover_every_command_bank_and_reset(self):
        rows = vectors()
        self.assertEqual({r[2] & 3 for r in rows}, {0, 1, 2, 3})
        self.assertEqual({(r[2] >> 5) & 3 for r in rows if r[2] & 3 == FIRE}, set(range(BANKS)))
        self.assertTrue(any(r[0] == 0 for r in rows[10:]))


class Reset(unittest.TestCase):
    def test_a_reset_acts_two_clocks_after_it_is_read(self):
        e = Engine()
        e.load([3], [7])
        e.step(0, pins(FIRE))
        e.settle()
        self.assertEqual(e.value, 21)
        seen = [e.step(0, pins(), rst_n=0)] + [e.step(0, pins()) for _ in range(3)]
        self.assertEqual(seen, [21, 21, 0, 0])
        self.assertEqual(e.read_master(0, 0), 0)

    def test_a_command_given_with_the_reset_is_lost_and_the_next_is_not(self):
        e = Engine()
        e.step(6, pins(LOAD_WEIGHT), rst_n=0)
        e.step(2, pins(LOAD_WEIGHT))
        e.settle()
        self.assertEqual(e.weights[0][:2], [2, 0])


class ByteSelector(unittest.TestCase):
    def test_the_byte_selector_acts_at_once(self):
        e = Engine()
        e.high, e.low, e.count = 0xABC, 0xDEF, 0x12
        self.assertEqual([e.step(0, pins(show=k)) for k in range(4)], [0xEF, 0xCD, 0xAB, 0x12])


class Learning(unittest.TestCase):
    def setUp(self):
        self.e = Engine()
        self.acts = [100, -100, 3, -3, 127, -128, 1, 0]
        self.e.load(acts=self.acts)
        self.e.settle()

    def learn(self, error, rate=0, bank=0):
        self.e.step(learn_data(error, rate), pins(LEARN, bank=bank))
        self.e.settle()

    def test_a_weight_moves_by_its_input_times_the_error(self):
        self.learn(3)
        self.assertEqual(self.e.masters[0], [a * 3 for a in self.acts])

    def test_the_rate_divides_the_step_by_4_16_and_64_rounding_down(self):
        for rate, shift in ((1, 2), (2, 4), (3, 6)):
            e = Engine()
            e.load(acts=self.acts)
            e.step(learn_data(-5, rate), pins(LEARN))
            e.settle()
            self.assertEqual(e.masters[0], [(a * -5) >> shift for a in self.acts])

    def test_master_copies_stop_at_both_ends(self):
        for _ in range(40):
            self.learn(7)
        self.assertEqual(self.e.masters[0][0], MASTER_MAX)
        self.assertEqual(self.e.masters[0][1], MASTER_MIN)
        self.assertEqual(self.e.masters[0][7], 0)              # an input of zero never moves its weight

    def test_running_sees_only_the_top_four_bits(self):
        e = Engine()
        e.load(acts=[1] + [0] * (LANES - 1))
        for master, weight in ((255, 0), (256, 1), (-1, -1), (-256, -1), (-257, -2), (2047, 7), (-2048, -8)):
            e.masters[0][0] = master
            e.step(0, pins(clear=1))
            e.step(0, pins(FIRE))
            e.settle()
            self.assertEqual(e.value, weight, master)

    def test_small_steps_add_up_before_the_weight_changes(self):
        e = Engine()
        e.load(acts=[64] + [0] * (LANES - 1))
        for n in range(1, 5):                                  # each step adds 64 to the master copy
            e.step(learn_data(1), pins(LEARN))
            e.settle()
            self.assertEqual(e.weights[0][0], 1 if n == 4 else 0, n)

    def test_learning_touches_only_its_own_bank(self):
        self.learn(4, bank=2)
        self.assertEqual(self.e.masters[0], [0] * LANES)
        self.assertEqual(self.e.masters[3], [0] * LANES)
        self.assertNotEqual(self.e.masters[2], [0] * LANES)

    def test_a_loaded_weight_is_a_master_copy_with_nothing_below_it(self):
        e = Engine()
        e.load(weights=[-8, 7, 1, -1])
        e.settle()
        self.assertEqual([e.read_master(0, k) for k in range(4)], [-2048, 1792, 256, -256])

    def test_probe_reads_a_master_copy_and_leaves_the_count(self):
        self.learn(3)
        self.e.step(0, pins(FIRE))
        self.e.settle()
        count = self.e.count
        for lane in range(LANES):
            self.assertEqual(self.e.read_master(0, lane), self.acts[lane] * 3)
        self.assertEqual(self.e.count, count)

    def test_clear_drops_a_probe_and_spare_commands_do_nothing(self):
        self.learn(3)
        self.e.step(0, pins(PROBE))
        self.e.step(0, pins(clear=1))
        self.e.settle()
        self.assertEqual(self.e.value, 0)
        before = [list(b) for b in self.e.masters], list(self.e.acts), self.e.sum, self.e.count
        for spare in (6, 7):
            self.e.step(0x5A, pins(spare, bank=1))
        self.e.settle()
        self.assertEqual(before, ([list(b) for b in self.e.masters], list(self.e.acts), self.e.sum, self.e.count))

    def test_a_learn_lands_eight_clocks_after_it_is_presented(self):
        self.e.settle()
        self.e.step(learn_data(3), pins(LEARN))
        for _ in range(SETTLE - 2):                            # steps 1 to 8: the weights have not moved
            self.assertEqual(self.e.masters[0], [0] * LANES)
            self.e.step(0, pins())
        self.assertEqual(self.e.masters[0], [0] * LANES)
        self.e.step(0, pins())                                 # step 9 writes them
        self.assertEqual(self.e.masters[0], [a * 3 for a in self.acts])

    def test_a_fire_straight_after_a_learn_sees_the_old_weights(self):
        self.e.load(weights=[1] * LANES)
        self.e.settle()
        self.e.step(learn_data(7), pins(LEARN))
        self.e.step(0, pins(FIRE))
        self.e.settle()
        self.assertEqual(self.e.value, sum(self.acts))         # the weights were all 1 when it fired
        self.e.step(0, pins(clear=1))
        self.e.step(0, pins(FIRE))                             # one clock later it sees the new ones
        self.e.settle()
        self.assertNotEqual(self.e.value, sum(self.acts))

    def test_a_weight_loaded_straight_after_a_learn_wins(self):
        self.e.step(learn_data(7), pins(LEARN))
        self.e.step(5, pins(LOAD_WEIGHT))
        self.e.settle()
        self.assertEqual(self.e.masters[0], [5 * 256] + [0] * (LANES - 1))
        self.e.step(learn_data(7), pins(LEARN, bank=1))        # but a load into another bank does not disturb it
        self.e.step(5, pins(LOAD_WEIGHT, bank=2))
        self.e.settle()
        self.assertEqual(self.e.masters[1], [a * 7 for a in self.acts])

    def test_learns_for_one_bank_need_three_clocks_between_them(self):
        for error in (1, 2, -3):
            self.e.step(learn_data(error), pins(LEARN))
            for _ in range(LEARN_GAP - 1):
                self.e.step(0, pins())
        self.e.settle()
        self.assertEqual(self.e.masters[0], [0] * LANES)       # 1 + 2 - 3: three clocks apart, all count
        for gap in range(LEARN_GAP):                           # closer than that, only the later one counts
            e = Engine()
            e.load(acts=self.acts)
            e.settle()
            e.step(learn_data(1), pins(LEARN))
            for _ in range(gap):
                e.step(0, pins())
            e.step(learn_data(2), pins(LEARN))
            e.settle()
            both = [a * 3 for a in self.acts]
            later = [a * 2 for a in self.acts]
            self.assertEqual(e.masters[0], both if gap + 1 >= LEARN_GAP else later, gap)
        for bank, error in ((1, 4), (2, -4)):                  # learns for different banks may be back to back
            self.e.step(learn_data(error), pins(LEARN, bank=bank))
        self.e.settle()
        self.assertEqual(self.e.masters[1], [max(-2048, min(2047, a * 4)) for a in self.acts])
        self.assertEqual(self.e.masters[2], [max(-2048, min(2047, a * -4)) for a in self.acts])

    def test_the_chip_learns_weights_it_was_never_shown(self):
        for seed in range(6):
            rng = random.Random(100 + seed)
            target = [rng.randrange(-8, 8) for _ in range(LANES)]
            e = Engine()
            errors = train(e, target, 150, seed=seed, bank=2)
            self.assertEqual(e.weights[2], target, seed)
            self.assertEqual(errors[-20:], [0] * 20, seed)      # and once learned, every answer is right
            self.assertEqual(e.masters[0], [0] * LANES)

    def test_vectors_cover_learning_and_probing(self):
        rows = vectors()
        commands = {(r[2] & 3) | (((r[2] >> 7) & 1) << 2) for r in rows}
        self.assertEqual(commands, set(range(8)))


class TwoLayers(unittest.TestCase):
    def test_back_multiplies_a_weight_by_an_error_and_adds_it(self):
        e = Engine()
        e.load(weights=[3, -8, 7, -1], bank=2)
        e.settle()
        for lane, weight in enumerate([3, -8, 7, -1]):
            for error in (-8, -1, 0, 1, 7):
                self.assertEqual(pass_back(e, {2: error}, lane), weight * error, (lane, error))
        e.step(0, pins(clear=1))
        e.step(back_data(1, -8), pins(BACK, bank=2))
        e.step(back_data(2, 7), pins(BACK, bank=2))
        e.settle()
        self.assertEqual(e.value, 64 + 49)                     # two on consecutive clocks add up

    def test_back_lands_nine_clocks_later_and_is_not_counted(self):
        e = Engine()
        e.load(weights=[5])
        e.settle()
        e.step(back_data(0, 3), pins(BACK))
        for _ in range(SETTLE - 2):
            e.step(0, pins())
            self.assertEqual(e.value, 0)
        e.step(0, pins())
        e.step(0, pins())
        self.assertEqual((e.value, e.count), (15, 0))
        e.settle()
        self.assertEqual((e.value, e.count), (15, 0))          # and it lands once only

    def test_back_sums_down_a_column_of_the_store(self):
        # The same weights seen the other way: fire adds along a bank, back adds across the banks.
        rng = random.Random(9)
        rows = [rand(rng, LANES, -8, 8) for _ in range(BANKS)]
        errors = rand(rng, BANKS, -8, 8)
        e = Engine()
        for bank, row in enumerate(rows):
            e.load(weights=row, bank=bank)
        e.settle()
        for lane in range(LANES):
            expected = sum(rows[bank][lane] * errors[bank] for bank in range(BANKS))
            self.assertEqual(pass_back(e, dict(enumerate(errors)), lane), expected, lane)

    def test_back_sees_only_the_top_four_bits_and_changes_nothing(self):
        e = Engine()
        for master, weight in ((255, 0), (256, 1), (-1, -1), (-257, -2), (2047, 7), (-2048, -8)):
            e.masters[1][6] = master
            self.assertEqual(pass_back(e, {1: 3}, 6), weight * 3, master)
            self.assertEqual(e.masters[1][6], master)

    def test_clear_drops_a_back_wherever_it_is(self):
        e = Engine()
        e.load(weights=[4])
        e.settle()
        for idle_clocks in (0, 1):
            e.step(back_data(0, 2), pins(BACK))
            for _ in range(idle_clocks):
                e.step(0, pins())
            e.step(0, pins(clear=1))
            e.settle()
            self.assertEqual(e.value, 0, idle_clocks)
        e.step(back_data(0, 2), pins(BACK, clear=1))
        e.settle()
        self.assertEqual(e.value, 0)

    def test_a_back_straight_after_a_learn_sees_the_old_weight(self):
        e = Engine()
        e.load(weights=[1], acts=[127])
        e.settle()
        e.step(learn_data(7), pins(LEARN))                     # moves the weight from 1 to 4
        e.step(back_data(0, 5), pins(BACK))
        e.settle()
        self.assertEqual(e.value, 5)
        self.assertEqual(pass_back(e, {0: 5}, 0), 20)

    def test_two_layers_learn_what_one_layer_cannot(self):
        for seed in (0, 1, 2, 3):
            e = Engine()
            self.assertTrue(xor_is_learned(train_xor(e, 1600, seed)), seed)
        # One layer, taught the same task by the delta rule, always gets at least one case wrong.
        for seed in range(4):
            rng = random.Random(seed)
            e = Engine()
            e.load(weights=rand(rng, LANES, -8, 8))
            for _ in range(1600):
                a, b = rng.choice(XOR_CASES)
                train_step(e, xor_input(a, b), xor_wanted(a, b))
            e.settle()
            outputs = []
            for a, b in XOR_CASES:
                e.load(acts=xor_input(a, b))
                outputs.append(fire_and_read(e, 0))
            self.assertFalse(xor_is_learned(outputs), (seed, outputs))
            self.assertFalse(all((y > 0) == (xor_wanted(a, b) > 0) for (a, b), y in zip(XOR_CASES, outputs)))

    def test_most_random_starts_learn_the_task(self):
        learned = sum(xor_is_learned(train_xor(Engine(), 1600, seed)) for seed in range(40))
        self.assertGreaterEqual(learned, 32)                   # 9 in 10 over 300 starts; see the README

    def test_training_two_layers_leaves_the_spare_lanes_alone(self):
        e = Engine()
        train_xor(e, 200, 0)
        for bank in range(HIDDEN):
            self.assertEqual(e.masters[bank][2:7], [0] * 5)    # those inputs were always zero
        self.assertEqual(e.masters[OUT_BANK][HIDDEN + 1:], [0] * (LANES - HIDDEN - 1))


class Checker(unittest.TestCase):
    """The checker: signatures, checked learns, exact undo, and faults put in on purpose."""

    def sealed(self, rng, big=False):
        e = Engine()
        e.step(0, 0, 0)
        e.step(0, 0, 0)
        weights = [rng.choice((-8, 7)) if big and rng.random() < 0.4 else rng.randrange(-8, 8) for _ in range(LANES)]
        acts = rand(rng, LANES, -128, 128)
        e.load(weights=weights, acts=acts, bank=1)
        e.settle()
        e.checker(SEAL, bank=1)
        e.wait(WALK)
        return e, acts

    def test_the_signatures_are_the_two_sums(self):
        rng = random.Random(1)
        for _ in range(20):
            e, _ = self.sealed(rng)
            copies = e.masters[1]
            self.assertEqual(e.signatures(1), (sum(copies), sum((LANES - i) * w for i, w in enumerate(copies))))
            self.assertEqual(e.status(1) & 15, 2)                # bank 1 is the sealed one

    def test_a_checked_learn_passes_and_can_be_undone_exactly(self):
        rng = random.Random(2)
        stopped = 0
        for _ in range(300):
            e, acts = self.sealed(rng, big=True)
            before = list(e.masters[1])
            error, rate = rng.randrange(-8, 8), rng.randrange(4)
            e.step(learn_data(error, rate), pins(LEARN, bank=1))
            e.wait(CHECKED)
            after = [max(MASTER_MIN, min(MASTER_MAX, w + ((a * error) >> (2 * rate)))) for w, a in zip(before, acts)]
            self.assertEqual(e.masters[1], after)
            lost = sum(w + ((a * error) >> (2 * rate)) != n for w, a, n in zip(before, acts, after))
            flags = e.status()
            self.assertFalse(flags & (F_LEARN | F_STORE), flags)
            if lost >= 2 or (flags & F_UNVER):                 # two copies at a stop: not checked, cannot be undone
                self.assertTrue(flags & F_UNVER)
                self.assertFalse(flags & F_CAN_UNDO)
                continue
            self.assertTrue(flags & F_CAN_UNDO, flags)
            self.assertEqual(e.signatures(1), (sum(after), sum((LANES - i) * w for i, w in enumerate(after))))
            stopped += lost
            e.checker(UNLEARN)
            e.wait(UNDONE)
            self.assertEqual(e.masters[1], before)
            self.assertEqual(e.signatures(1), (sum(before), sum((LANES - i) * w for i, w in enumerate(before))))
        self.assertGreater(stopped, 20)                        # with a copy at a stop, many times

    def test_every_fault_in_one_copy_of_a_learns_result_is_caught(self):
        rng = random.Random(3)
        caught = on_stop = 0
        for _ in range(2000):
            e, acts = self.sealed(rng, big=True)
            before = list(e.masters[1])
            error, rate, lane, bit = rng.randrange(-8, 8), rng.randrange(4), rng.randrange(LANES), rng.randrange(12)
            e.checker(TARGET, lane)
            e.checker(ARM, bit)
            e.step(learn_data(error, rate), pins(LEARN, bank=1))
            e.wait(CHECKED)
            after = [max(MASTER_MIN, min(MASTER_MAX, w + ((a * error) >> (2 * rate)))) for w, a in zip(before, acts)]
            self.assertNotEqual(e.masters[1], after)            # the fault is in
            flags = e.status()
            self.assertFalse(flags & F_CAN_UNDO, (flags, before, acts, error, rate, lane, bit))
            if flags & F_UNVER:                                 # two copies at a stop: flagged as not checked
                continue
            self.assertTrue(flags & F_LEARN)
            self.assertEqual(e.status(1) & 15, 0)                # and the seal is gone
            caught += 1
            on_stop += e.masters[1][lane] in (MASTER_MIN, MASTER_MAX)
        self.assertGreater(caught, 1300)
        self.assertGreater(on_stop, 4)                         # also when the fault left the copy on a stop

    def test_a_flip_in_one_copy_or_two_never_passes_a_check(self):
        rng = random.Random(4)
        e, _ = self.sealed(rng)
        for lane in range(LANES):
            for bit in range(12):
                e.checker(SEAL, bank=1)
                e.wait(WALK)
                e.checker(TARGET, lane)
                e.checker(FLIP, bit, bank=1)
                e.wait(8)
                e.checker(CLEAR_FLAGS)
                e.checker(CHECK, bank=1)
                e.wait(WALK)
                self.assertTrue(e.status() & F_STORE, (lane, bit))
        for _ in range(200):                                    # two copies, any change to each
            e.checker(SEAL, bank=1)
            e.wait(WALK)
            first, second = rng.sample(range(LANES), 2)
            for lane in (first, second):
                e.masters[1][lane] = rng.choice([w for w in range(MASTER_MIN, MASTER_MAX + 1) if w != e.masters[1][lane]])
            e.checker(CLEAR_FLAGS)
            e.checker(CHECK, bank=1)
            e.wait(WALK)
            self.assertTrue(e.status() & F_STORE, (first, second))

    def test_a_clean_bank_passes_a_check_and_fires_do_not_disturb_it(self):
        rng = random.Random(5)
        e, _ = self.sealed(rng)
        e.checker(CHECK, bank=1)
        for _ in range(WALK):
            e.step(0, pins(FIRE, bank=rng.randrange(BANKS)))
        self.assertEqual(e.status() & (F_STORE | F_INTER), 0)
        self.assertEqual(e.status(1) & 15, 2)

    def test_a_command_that_needs_the_store_stops_the_checker(self):
        rng = random.Random(6)
        for command, data in ((PROBE, 3), (BACK, 0x13), (LOAD_ACT, 9), (LOAD_WEIGHT, 2), (LEARN, 1)):
            e, _ = self.sealed(rng)
            e.step(learn_data(1), pins(LEARN, bank=1))
            e.wait(20)                                          # the check of that learn is under way
            e.step(data, pins(command, bank=0))
            e.wait(CHECKED)
            self.assertTrue(e.status() & F_INTER, command)
            self.assertEqual(e.status(1) & 15, 0, command)       # the bank being checked has lost its seal
            self.assertFalse(e.status() & F_CAN_UNDO, command)


if __name__ == "__main__":
    unittest.main()
