import unittest
from fractions import Fraction as F

from looporask.core import (
    Lake, ask_chunk_accuracy, ask_lake_expected, chain_accuracy, chain_ask,
    chain_loop, chain_token, combine_capacity, cost_ask, cost_loop,
    cost_token, crossover_n, deterministic_lookahead_policy,
    evaluate_stationary, finite_horizon_optimal, greedy_policy,
    loop_lake_value, majority_lookup_error, read_error, rules_accuracy,
    rules_ask,
    rules_ask_expected_lookups, rules_loop, rules_token,
)


class TestReadCombine(unittest.TestCase):
    def test_read_error_halves(self):
        for l in range(6):
            self.assertEqual(read_error(l + 1), read_error(l) / 2)

    def test_capacity_saturates(self):
        self.assertEqual([combine_capacity(l) for l in range(7)],
                         [1, 2, 3, 4, 4, 4, 4])

    def test_single_fact_loop_is_pure_reading(self):
        for l in range(7):
            self.assertEqual(rules_loop(1, l), 1 - read_error(l))


class TestRules(unittest.TestCase):
    def test_perfect_read_full_capacity_is_exact(self):
        self.assertEqual(rules_accuracy(6, F(0), None), F(1))

    def test_capacity_below_n_caps_accuracy_even_perfect_read(self):
        acc = rules_accuracy(8, F(0), 4)
        self.assertLess(acc, F(1))
        # only wrong when first true rule is beyond capacity
        self.assertEqual(acc, 1 - F(2, 3) ** 4 * (1 - F(2, 3) ** 4))

    def test_ask_beats_loop_for_many_rules(self):
        best_loop = max(rules_loop(12, l) for l in range(9))
        self.assertGreater(rules_ask(12), best_loop)

    def test_loop_wins_for_few_rules(self):
        self.assertGreater(rules_loop(2, 6), rules_ask(2))

    def test_crossover_exists(self):
        n = crossover_n()
        self.assertIsNotNone(n)
        self.assertGreater(rules_ask(n),
                           max(rules_loop(n, l) for l in range(9)))

    def test_token_budget_truncates(self):
        self.assertLess(rules_token(8, budget=3), rules_token(8))
        self.assertEqual(rules_token(8, budget=8), rules_token(8))

    def test_ask_early_stop_saves_lookups(self):
        self.assertLess(rules_ask_expected_lookups(8), F(8))
        self.assertGreater(rules_ask_expected_lookups(8), F(1))

    def test_chunk_one_is_pure_ask(self):
        self.assertEqual(ask_chunk_accuracy(6, 1), rules_ask(6))

    def test_combining_subquestions_hurt(self):
        self.assertLess(ask_chunk_accuracy(8, 4), ask_chunk_accuracy(8, 1))
        self.assertLess(ask_chunk_accuracy(8, 8), ask_chunk_accuracy(8, 2))


class TestChain(unittest.TestCase):
    def test_chain_closed_form(self):
        e = F(1, 8)
        self.assertEqual(chain_accuracy(5, e, None),
                         (1 - e) ** 5 + (1 - (1 - e) ** 5) / 4)

    def test_capacity_guess_floor(self):
        # beyond capacity: at best the uniform-guess floor structure
        self.assertLess(chain_loop(12, 6), chain_ask(12))
        self.assertEqual(chain_loop(12, 6), F(1, 4))

    def test_token_follows_long_chains(self):
        self.assertGreater(chain_token(12), chain_ask(12))
        self.assertLess(chain_token(12, budget=4), chain_token(12))


class TestCostsAndVotes(unittest.TestCase):
    def test_cost_ordering(self):
        self.assertLess(cost_loop(3), cost_ask(8))
        self.assertLess(cost_ask(8), cost_token(8))

    def test_majority_independent_helps(self):
        self.assertLess(majority_lookup_error(F(1, 8), 5),
                        majority_lookup_error(F(1, 8), 1))

    def test_majority_correlated_floor(self):
        self.assertEqual(majority_lookup_error(F(1, 8), 7, F(1)), F(1, 8))
        self.assertGreater(majority_lookup_error(F(1, 8), 7, F(1, 2)),
                           majority_lookup_error(F(1, 8), 7, F(0)))


class TestLake(unittest.TestCase):
    def setUp(self):
        self.lake = Lake(3, 3, {(1, 1)}, (2, 2))

    def test_optimal_beats_greedy_and_lookahead(self):
        val, _ = finite_horizon_optimal(self.lake, 12)
        self.assertGreaterEqual(val, evaluate_stationary(
            self.lake, greedy_policy(self.lake), 12))
        for depth in range(1, 7):
            self.assertGreaterEqual(val, loop_lake_value(self.lake, depth))

    def test_ask_perfect_read_is_optimal(self):
        val, _ = finite_horizon_optimal(self.lake, 12)
        self.assertEqual(ask_lake_expected(self.lake, F(0)), val)

    def test_ask_noisy_read_below_optimal_but_above_loop(self):
        val, _ = finite_horizon_optimal(self.lake, 12)
        ask = ask_lake_expected(self.lake)
        self.assertLess(ask, val)
        self.assertGreater(ask, max(loop_lake_value(self.lake, d)
                                    for d in range(1, 9)))

    def test_lookahead_depth_saturates_then_declines_4x4(self):
        lake4 = Lake(4, 4, {(1, 1), (2, 3), (3, 1)}, (3, 3))
        vals = [loop_lake_value(lake4, d) for d in range(1, 9)]
        self.assertEqual(max(vals), vals[2])
        self.assertLess(vals[-1], vals[2])

    def test_policy_evaluation_bounds(self):
        pol = deterministic_lookahead_policy(self.lake, 3)
        val = evaluate_stationary(self.lake, pol, 12)
        self.assertTrue(F(0) <= val <= F(1))


class TestFindings(unittest.TestCase):
    def test_crossover_is_nine_rules(self):
        self.assertEqual(crossover_n(24), 9)

    def test_chain_capacity_floor_exact(self):
        for loops in range(7):
            self.assertEqual(chain_loop(12, loops), F(1, 4))

    def test_ask_asymptote_five_sixths(self):
        self.assertLess(abs(rules_ask(60) - F(5, 6)), F(1, 1000))

    def test_loop_gain_cliff_at_capacity_saturation(self):
        gains = [rules_loop(12, l + 1) - rules_loop(12, l) for l in range(6)]
        self.assertLess(gains[3], gains[2] / 4)

    def test_voted_ask_beats_token(self):
        e = majority_lookup_error(F(1, 16), 5, F(1, 4))
        self.assertGreater(rules_ask(12, error=e), rules_token(12))


if __name__ == "__main__":
    unittest.main()
