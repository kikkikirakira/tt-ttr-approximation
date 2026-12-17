import itertools
import unittest

import numpy as np

from ttttr import TTTTR, make_sparse_ttttr_sum, sparse_ttttr_mean_std
from ttttr.approximation import (
    CachedBlackBoxTensor, cdf_from_value_tt_by_enumeration,
    cdf_ground_truth_by_enumeration, histogram_from_value_tt_by_enumeration,
    exact_histogram_small, tt_sum,
)


class TestTTTTR(unittest.TestCase):
    def setUp(self):
        self.values = [np.array([-1., 0., 2.])] * 3
        self.masses = [np.array([.2, .3, .5])] * 3
        self.dist = TTTTR(self.values, self.masses)

    def test_value_and_expectation(self):
        def func(x):
            return x[..., 0] * x[..., 1] + x[..., 2] ** 2
        tt, info = self.dist.value_tt(func, verbose=False)
        ids = np.array(list(itertools.product(range(3), repeat=3)))
        X = np.column_stack([v[ids[:, i]] for i, v in enumerate(self.values)])
        np.testing.assert_allclose(tt.eval_batch(ids), func(X), atol=1e-10)
        self.assertLessEqual(info["num_evals"], len(ids))
        self.assertAlmostEqual(tt_sum(self.dist.mass_tt), 1.0)
        self.assertAlmostEqual(self.dist.expectation_from_value_tt(tt), 2.84)

    def test_histogram_and_cdf(self):
        func = lambda x: np.sum(x, axis=-1)
        tt, _ = self.dist.value_tt(func, verbose=False)
        bins = np.arange(-3.5, 7.5, 1)
        probs, info = histogram_from_value_tt_by_enumeration(tt, self.dist.mass_tt, bins, normalize=False)
        exact = exact_histogram_small(self.values, self.masses, func, bins, normalize=False)
        np.testing.assert_allclose(probs, exact[0], atol=1e-10)
        self.assertAlmostEqual(info["raw_probability_sum_in_bins"], 1.0)
        grid = bins
        cdf, _ = cdf_from_value_tt_by_enumeration(tt, self.dist.mass_tt, grid)
        ref, _ = cdf_ground_truth_by_enumeration(self.values, self.masses, func, grid)
        np.testing.assert_allclose(cdf, ref, atol=1e-10)
        with self.assertRaises(ValueError):
            histogram_from_value_tt_by_enumeration(tt, self.dist.mass_tt, bins, max_states=10)

    def test_sparse_dice_moments(self):
        rv = make_sparse_ttttr_sum([np.arange(1., 7.)]*5, [np.ones(6)/6]*5)
        mu, sigma = sparse_ttttr_mean_std(rv)
        self.assertAlmostEqual(mu, 17.5)
        self.assertAlmostEqual(sigma, np.sqrt(5*35/12))

    def test_invalid_distribution(self):
        for bad in ([0, 0], [1, -1], [1, np.nan]):
            with self.assertRaises(ValueError):
                TTTTR([[0, 1]], [bad])

    def test_cache_counts_unique_points(self):
        bb = CachedBlackBoxTensor(self.values, lambda x: x.sum(axis=-1))
        x = np.array([[0, 0, 0], [0, 0, 0], [1, 1, 1]])
        np.testing.assert_allclose(bb.eval_many(x), [-3, -3, 0])
        bb.eval_many(x)
        self.assertEqual(bb.num_evals, 2)


if __name__ == "__main__":
    unittest.main()
