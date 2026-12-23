import unittest
from itertools import combinations, product

import numpy as np
import pandas as pd

from evaluate_fah_allocation import allocate, evaluate_policy, floor_free_shape
from evaluate_fah_random_selection import random_moments, ranked_orders, bootstrap_selection
from fah_headline_intervals import selection


class AllocationTests(unittest.TestCase):
    def test_unconstrained_spread_proportional_solution(self):
        n = allocate([1., 2., 3.], 60., 1.)
        np.testing.assert_allclose(n, [10., 20., 30.])
        # A small feasible perturbation increases the true quadratic risk.
        s = np.array([1., 2., 3.])
        perturbed = n + np.array([1., -1., 0.])
        self.assertLess(np.sum(s*s/n), np.sum(s*s/perturbed))

    def test_active_floor_water_filling(self):
        n = allocate([.01, 1., 3.], 10., 2.)
        np.testing.assert_allclose(n, [2., 2., 6.])
        self.assertAlmostEqual(n.sum(), 10.)
        self.assertTrue((n >= 2.).all())

    def test_scale_invariance_including_floor(self):
        weights = np.array([.01, .1, 1., 10.])
        np.testing.assert_allclose(allocate(weights, 20, 2),
                                   allocate(weights * 1e6, 20, 2))
        self.assertAlmostEqual(floor_free_shape([1, 2, 3, 4], weights),
                               floor_free_shape([1, 2, 3, 4], weights * 17))

    def test_budget_gate_and_exact_minimum(self):
        self.assertIsNone(allocate([1., 2.], 3., 2.))
        np.testing.assert_array_equal(allocate([1., 2.], 4., 2.), [2., 2.])
        self.assertEqual(evaluate_policy([1, 2], [1, 2], 20, 18, 2, 1)["status"], "infeasible")

    def test_pilot_charge_and_production_cost_conserved(self):
        result = evaluate_policy([1, 2, 3], [1, 2, 3], 100., 40., 2., 1.)
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["production_effort"], 30.)
        self.assertAlmostEqual(result["total_cost"], 100.)
        self.assertAlmostEqual(result["mean_variance_proxy"], np.mean([1/5, 4/10, 9/15]))

    def test_uniform_pilot_overhead_ratio(self):
        s = np.array([1., 2., 4.])
        free = evaluate_policy(s, np.ones(3), 120., 0., 1., 1.)
        paid = evaluate_policy(s, np.ones(3), 120., 40., 1., 1.)
        self.assertAlmostEqual(paid["mean_variance_proxy"] / free["mean_variance_proxy"], 1.5)

    def test_analytic_floor_free_ratio_and_break_even(self):
        s, w = np.array([1., 2., 4.]), np.array([1., 2., 3.])
        factor = floor_free_shape(s, w)
        self.assertLess(factor, 1.)
        cost = 30.
        budget = cost / (1 - factor)
        baseline = evaluate_policy(s, np.ones(3), budget, 0., 1., 1.)
        candidate = evaluate_policy(s, w, budget, cost, 1., 1.)
        self.assertAlmostEqual(candidate["mean_variance_proxy"], baseline["mean_variance_proxy"])

    def test_oracle_is_lower_bound_with_floors(self):
        s = np.array([.1, 2., 10., 30.])
        for budget in (4., 10., 100.):
            oracle = evaluate_policy(s, s, budget, 0., 1., 1.)
            for weights in (np.ones(4), s[::-1], np.array([5., .01, 3., 2.])):
                result = evaluate_policy(s, weights, budget, 0., 1., 1.)
                self.assertGreaterEqual(result["mean_variance_proxy"] + 1e-12,
                                        oracle["mean_variance_proxy"])

    def test_invalid_weights_rejected(self):
        for weights in ([0., 1.], [-1., 1.], [np.nan, 1.], [np.inf, 1.], []):
            with self.assertRaises(ValueError):
                allocate(weights, 10., 1.)


class RandomSelectionTests(unittest.TestCase):
    def test_random_moments_match_exhaustive_without_replacement(self):
        # Bootstrap multiplicities create a multiset; also test an omitted source.
        y = np.array([1., 3., 6., 2., 8., 50.])
        w = np.array([2, 1, 2, 1, 2, 0])
        sources = [np.array([0, 1, 2]), np.array([3, 4]), np.array([5])]
        expected, variance, selected = random_moments(y, w, sources)
        populations = [np.repeat(y[idx], w[idx]) for idx in sources]
        choices = [[sum(c) for c in combinations(pop, (len(pop) + 3) // 4)]
                   for pop in populations]
        enumerated = np.array([sum(c) / selected for c in product(*choices)])
        self.assertEqual(selected, 3)
        self.assertAlmostEqual(expected, enumerated.mean())
        self.assertAlmostEqual(variance, enumerated.var())

    def test_ranked_selection_matches_expanded_records_at_quota(self):
        y = np.array([8., 3., 7., 2.])
        w = np.array([3, 0, 2, 4])
        orders = [np.array([1, 0, 2]), np.array([3])]
        actual, n = selection(y, w, orders)
        chosen = []
        for idx in orders:
            population = np.repeat(y[idx], w[idx])
            chosen.extend(population[:(len(population) + 3) // 4])
        self.assertEqual(n, len(chosen))
        self.assertAlmostEqual(actual, np.mean(chosen))

    def test_outcome_free_ties_and_paired_identical_policies(self):
        frame = pd.DataFrame({
            "edge_id": list("abcdefgh"), "source_sha256": ["a"] * 4 + ["b"] * 4,
            "resample_group_a": list("aabbccdd"), "resample_group_b": list("aabbccdd"),
            "hypersphere": [1.] * 8, "lomap": [1.] * 8, "target": np.arange(1., 9.)})
        _, orders = ranked_orders(frame, ["hypersphere"])
        changed = frame.copy()
        changed.target = changed.target[::-1].to_numpy()
        _, new_orders = ranked_orders(changed, ["hypersphere"])
        for original, new in zip(orders["hypersphere"], new_orders["hypersphere"]):
            np.testing.assert_array_equal(original, new)
        boot, groups = bootstrap_selection(frame, ["lomap", "hypersphere"], repetitions=50)
        self.assertEqual(groups, 4)
        np.testing.assert_array_equal(boot.hypersphere_minus_lomap, 0.)
        np.testing.assert_allclose(boot.hypersphere_minus_random,
                                   boot.hypersphere - boot.random_expected)
        self.assertAlmostEqual(boot.iloc[0].random_expected, 4.5)


if __name__ == "__main__":
    unittest.main()
