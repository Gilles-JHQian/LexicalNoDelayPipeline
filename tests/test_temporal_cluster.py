"""Independent small-ensemble oracles and support/numerical contracts."""
import itertools
import unittest

import numpy as np
from scipy.stats import ttest_ind

from lexical_pipeline.stats.temporal_cluster import (
    METHOD_VERSION, _clusters, _point_ranks, temporal_cluster_permutation,
)


def maps_for(n, count=79, seed=13):
    rng = np.random.default_rng(seed)
    return np.asarray([rng.permutation(n) for _ in range(count)])


def brute_clusters(t, p, alpha):
    groups = []
    for index in range(len(t)):
        if not p[index] <= alpha or t[index] == 0:
            continue
        if groups and groups[-1][-1] == index - 1 and np.sign(t[index]) == np.sign(t[index - 1]):
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def brute_ranks(values, tails=2):
    transformed = abs(values) if tails == 2 else tails * values
    result = np.full(values.shape, np.nan)
    for row in range(len(values)):
        for point in range(values.shape[1]):
            target = transformed[row, point]
            if np.isnan(target):
                continue
            lower = target - 100 * np.finfo(float).eps * abs(target) if np.isfinite(target) else target
            result[row, point] = sum(np.isnan(v) or v >= lower for v in transformed[:, point]) / len(values)
    return result


class TemporalClusterTests(unittest.TestCase):
    def test_scipy_welch_and_independent_cluster_oracle(self):
        rng = np.random.default_rng(9)
        data = rng.normal(size=(9, 2, 8))
        labels = np.r_[np.ones(3), np.zeros(6)]
        data[:3, 0, 2:5] += 3
        maps = maps_for(9)
        result = temporal_cluster_permutation(data, np.arange(8.), labels, (1, 6),
            n_perm=len(maps), permutation_indices=maps, alpha=.2, cluster_forming_alpha=.2)
        indices = np.arange(1, 7)
        for channel in range(2):
            all_labels = np.r_[labels[None], labels[maps]]
            ensemble = np.array([ttest_ind(data[y == 1, channel][:, indices],
                data[y == 0, channel][:, indices], equal_var=False, axis=0).statistic for y in all_labels])
            ranks = brute_ranks(ensemble)
            np.testing.assert_allclose(result['statistic'][channel, indices], ensemble[0], rtol=1e-12)
            np.testing.assert_allclose(result['point_pvalues'][channel, indices], ranks[0])
            np.testing.assert_allclose(result['null_t_mean'][channel, indices], ensemble[1:].mean(axis=0), atol=1e-12)
            np.testing.assert_allclose(result['null_t_sd'][channel, indices], ensemble[1:].std(axis=0, ddof=1), atol=1e-12)
            maxima = np.array([max(map(len, brute_clusters(row, p, .2)), default=0)
                               for row, p in zip(ensemble[1:], ranks[1:])])
            np.testing.assert_array_equal(result['null_max_size'][:, channel], maxima)
            expected_p = np.ones(len(indices))
            for group in brute_clusters(ensemble[0], ranks[0], .2):
                expected_p[group] = (1 + np.count_nonzero(maxima >= len(group))) / (len(maps) + 1)
            np.testing.assert_allclose(result['cluster_pvalues'][channel, indices], expected_p)
        self.assertTrue((result['n_positive'][:, indices] == 3).all())
        self.assertTrue((result['n_negative'][:, indices] == 6).all())
        self.assertEqual(result['method_version'], METHOD_VERSION)

    def test_rank_equivariance_ties_and_infinities(self):
        values = np.array([[np.inf, -np.inf, 1., 0.], [np.inf, -3., 1., 0.],
                           [np.nan, -np.inf, 1 + 3e-15, 0.], [-np.inf, 2., -1., 0.]])
        order = [3, 0, 2, 1]
        for tails in (-1, 1, 2):
            actual = _point_ranks(values, tails)
            np.testing.assert_allclose(actual, brute_ranks(values, tails), equal_nan=True)
            np.testing.assert_allclose(_point_ranks(values[order], tails), actual[order], equal_nan=True)
            self.assertTrue((actual[:, 3] == 1).all())
        finite_limit = np.array([[-np.finfo(float).max], [-np.inf], [np.nan]])
        self.assertEqual(_point_ranks(finite_limit, 1)[0, 0], 2 / 3)

    def test_background_and_opposite_signs(self):
        ids, sizes = _clusters(np.array([1, 1, -1, -1, 0, 1]), np.array([.01] * 6), .05, 2)
        np.testing.assert_array_equal(ids, [1, 1, 2, 2, 0, 3])
        self.assertEqual(sizes, [2, 2, 1])
        self.assertEqual(_clusters(np.ones(100), np.ones(100), .05, 2)[1], [])

    def test_inclusive_thresholds_and_directional_tails(self):
        labels = np.r_[np.ones(4), np.zeros(4)]
        data = np.broadcast_to((2 * labels - 1)[:, None, None], (8, 1, 4)).copy()
        mixed = np.arange(8); mixed[[0, 4]] = mixed[[4, 0]]
        mappings = np.tile(mixed, (19, 1))
        for tails, accepted in ((2, True), (1, True), (-1, False)):
            r = temporal_cluster_permutation(data, np.arange(4.), labels, (0, 3), tails=tails,
                n_perm=19, permutation_indices=mappings)
            self.assertEqual(r['strict_mask'].all(), accepted)
            if accepted:
                np.testing.assert_array_equal(r['point_pvalues'], np.full((1, 4), .05))
                np.testing.assert_array_equal(r['cluster_pvalues'], np.full((1, 4), .05))

    def test_constant_flat_separated_and_missing(self):
        labels = np.array([1, 1, 1, 0, 0, 0])
        data = np.zeros((6, 4, 5))
        data[:3, 1] = 2
        data[3:, 1] = -2
        data[:, 2] = -data[:, 1]
        data[:, 3] = np.nan
        maps = np.asarray(list(itertools.permutations(range(6))))
        result = temporal_cluster_permutation(data, np.arange(5.), labels, (1, 3),
            n_perm=len(maps), permutation_indices=maps, alpha=.2, cluster_forming_alpha=.2)
        self.assertTrue((result['statistic'][0, 1:4] == 0).all())
        self.assertTrue((result['point_pvalues'][0, 1:4] == 1).all())
        self.assertTrue(np.isposinf(result['statistic'][1, 1:4]).all())
        self.assertTrue(np.isneginf(result['statistic'][2, 1:4]).all())
        self.assertTrue(result['strict_mask'][1:3, 1:4].all())
        self.assertFalse(result['strict_mask'][3].any())
        self.assertTrue(np.isnan(result['point_pvalues'][3]).all())
        self.assertTrue((result['null_max_size'][:, 0] == 0).all())
        self.assertTrue((result['null_max_size'][:, 3] == 3).all())
        self.assertTrue((result['null_max_size'] <= 3).all())
        total = sum(result[key] for key in ('null_t_count', 'null_invalid_count', 'null_posinf_count', 'null_neginf_count'))
        np.testing.assert_array_equal(total[:, 1:4], np.full((4, 3), len(maps)))
        np.testing.assert_array_equal(result['null_posinf_count'][1, 1:4], [36, 36, 36])
        np.testing.assert_array_equal(result['null_neginf_count'][1, 1:4], [36, 36, 36])

    def test_unequal_constant_counts_do_not_create_roundoff_variance(self):
        data = np.r_[np.full(7, .1), np.full(11, .3)][:, None, None] * np.ones((1, 1, 3))
        labels = np.r_[np.ones(7), np.zeros(11)]
        r = temporal_cluster_permutation(data, np.arange(3.), labels, (0, 2), n_perm=1,
            permutation_indices=np.arange(18)[None])
        self.assertTrue(np.isneginf(r['statistic']).all())
        np.testing.assert_allclose(r['effect'], -.2)

    def test_empty_one_trial_and_empty_group(self):
        for n in (0, 1, 5):
            result = temporal_cluster_permutation(np.ones((n, 2, 5)), np.arange(5.),
                np.ones(n), (1, 3), n_perm=11)
            self.assertEqual(result['permutation_indices'].shape, (11, n))
            self.assertEqual(result['trial_valid'].shape, (n, 2))
            self.assertEqual(result['statistic'].shape, (2, 5))
            self.assertFalse(result['observed_valid'].any())
            self.assertTrue(np.isnan(result['point_pvalues']).all())
            self.assertTrue((result['null_max_size'] == 3).all())

    def test_incomplete_support_and_failed_draws(self):
        data = np.arange(6 * 4., dtype=float).reshape(6, 1, 4)
        data[4:, :, 1] = np.nan
        data[4, :, 1] = np.inf  # Nonfinite input is missing support, never extreme T.
        labels = np.array([1, 1, 0, 0, 1, 0])
        maps = np.array([np.arange(6), [0, 2, 4, 1, 3, 5]])
        result = temporal_cluster_permutation(data, np.arange(4.), labels, (0, 3),
            n_perm=2, permutation_indices=maps)
        np.testing.assert_array_equal(result['trial_valid'][:, 0], [1, 1, 1, 1, 0, 0])
        self.assertTrue(result['observed_valid'][0])
        self.assertFalse(result['null_valid'][1, 0])
        self.assertEqual(result['null_max_size'][1, 0], 4)
        self.assertTrue((result['null_invalid_count'][0] == 1).all())

    def test_units_blocks_and_collisions(self):
        labels = np.repeat([0, 0, 1, 1], [1, 3, 2, 4])
        units = np.repeat(np.arange(4), [1, 3, 2, 4])
        values = np.repeat([1., 3., 6., 9.], [1, 3, 2, 4])
        data = np.repeat(values[:, None, None], 4, axis=2)
        maps = np.array([[0, 1, 2, 3], [1, 0, 3, 2]])
        result = temporal_cluster_permutation(data, np.arange(4.), labels, (0, 3),
            unit_ids=units, blocks=np.repeat([0, 0, 1, 1], [1, 3, 2, 4]),
            n_perm=2, permutation_indices=maps)
        np.testing.assert_allclose(result['effect'], 5.5)
        self.assertTrue((result['n_positive'] == 2).all())
        self.assertTrue(result['unit_valid'].all())
        with self.assertRaisesRegex(ValueError, 'single label'):
            temporal_cluster_permutation(data, np.arange(4.), labels, (0, 3), unit_ids=np.zeros(10), n_perm=2)
        crossing = np.zeros(10); crossing[-1] = 1
        with self.assertRaisesRegex(ValueError, 'single label'):
            temporal_cluster_permutation(data, np.arange(4.), labels, (0, 3), unit_ids=units, blocks=crossing, n_perm=2)
        with self.assertRaisesRegex(ValueError, 'cross exchangeability'):
            temporal_cluster_permutation(data, np.arange(4.), labels, (0, 3), unit_ids=units,
                blocks=labels, n_perm=1, permutation_indices=np.array([[2, 1, 0, 3]]))

    def test_sign_swap_and_batching(self):
        rng = np.random.default_rng(27)
        data = rng.normal(size=(11, 3, 9)); data[0, 1, 3] = np.nan
        labels = np.arange(11) % 2; maps = maps_for(11)
        kwargs = dict(n_perm=len(maps), permutation_indices=maps, alpha=.2, cluster_forming_alpha=.2)
        a = temporal_cluster_permutation(data, np.arange(9.), labels, (2, 6), permutation_batch=1, channel_batch=1, **kwargs)
        b = temporal_cluster_permutation(data, np.arange(9.), labels, (2, 6), permutation_batch=23, channel_batch=3, **kwargs)
        flipped = temporal_cluster_permutation(data, np.arange(9.), 1-labels, (2, 6), **kwargs)
        for key in ('statistic', 'effect', 'point_pvalues', 'cluster_pvalues', 'null_max_size', 'null_t_mean', 'null_t_sd'):
            np.testing.assert_allclose(a[key], b[key], atol=1e-12, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(a['statistic'], -flipped['statistic'], equal_nan=True)
        np.testing.assert_array_equal(a['strict_mask'], flipped['strict_mask'])
        np.testing.assert_array_equal(a['null_max_size'], flipped['null_max_size'])

    def test_extreme_scale_and_underflow(self):
        data = np.random.default_rng(8).normal(size=(8, 1, 4))
        labels = np.arange(8) % 2; maps = maps_for(8)
        kwargs = dict(n_perm=len(maps), permutation_indices=maps)
        a = temporal_cluster_permutation(data, np.arange(4.), labels, (0, 3), **kwargs)
        for scale in (1e300, 1e-300):
            b = temporal_cluster_permutation(data * scale, np.arange(4.), labels, (0, 3), **kwargs)
            np.testing.assert_allclose(a['statistic'], b['statistic'], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(a['effect'], b['effect'] / scale, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(a['point_pvalues'], b['point_pvalues'])
        mixed = np.broadcast_to(np.array([0, 1e-300, 2e-300, 3e-300, 1e300, 1e300, 1e300, 1e300])[:, None, None], (8, 1, 4))
        invalid = temporal_cluster_permutation(mixed, np.arange(4.), labels, (0, 3), **kwargs)
        self.assertFalse(invalid['observed_valid'][0])
        self.assertEqual(invalid['invalid_reason'][0], 'numerical_invalid')
        self.assertTrue((invalid['n_positive'] == 4).all())

    def test_large_offset_translation_and_opposite_extremes(self):
        labels = np.r_[np.zeros(4), np.ones(4)]
        data = np.broadcast_to((1e16 + 2 * np.arange(8))[:, None, None], (8, 1, 3))
        maps = maps_for(8)
        kwargs = dict(n_perm=len(maps), permutation_indices=maps)
        a = temporal_cluster_permutation(data, np.arange(3.), labels, (0, 2), **kwargs)
        b = temporal_cluster_permutation(data - 1e16, np.arange(3.), labels, (0, 2), **kwargs)
        oracle = ttest_ind(data[labels == 1, 0, 0] - 1e16,
                           data[labels == 0, 0, 0] - 1e16, equal_var=False).statistic
        np.testing.assert_allclose(a['statistic'], oracle, rtol=1e-14)
        np.testing.assert_allclose(a['effect'], 8., rtol=1e-14)
        for key in ('statistic', 'effect', 'point_pvalues', 'null_max_size'):
            np.testing.assert_allclose(a[key], b[key], equal_nan=True)
        extremes = np.broadcast_to(np.r_[np.full(4, -1e308), np.full(4, 1e308)][:, None, None], (8, 1, 3))
        extreme = temporal_cluster_permutation(extremes, np.arange(3.), labels, (0, 2), **kwargs)
        self.assertTrue(extreme['observed_valid'][0])
        self.assertTrue(np.isposinf(extreme['statistic']).all())
        self.assertTrue(np.isposinf(extreme['effect']).all())

    def test_extent_fixed_support_and_missing_sample_stops(self):
        labels = np.repeat([1, 1, 1, 1, 0, 0, 0, 0], 2)
        units = np.repeat(np.arange(8), 2)
        data = np.broadcast_to((2 * labels - 1)[:, None, None], (16, 2, 10)).astype(float).copy()
        data[0, 0, 1] = np.nan
        data[0, 1, 4] = np.nan  # This trial never belongs to formal support.
        data[0, 1, :] = np.nan
        maps = maps_for(8, 399)
        kwargs = dict(n_perm=len(maps), permutation_indices=maps, unit_ids=units,
                      alpha=.1, cluster_forming_alpha=.1)
        plain = temporal_cluster_permutation(data, np.arange(10.), labels, (3, 5), **kwargs)
        extent = temporal_cluster_permutation(data, np.arange(10.), labels, (3, 5), descriptive_extent=True, **kwargs)
        for key in ('strict_mask', 'null_max_size', 'trial_valid', 'unit_valid', 'permutation_indices'):
            np.testing.assert_array_equal(plain[key], extent[key])
        self.assertTrue(extent['strict_mask'][:, 3:6].all())
        self.assertTrue(extent['extent_mask'][0, 2])
        self.assertFalse(extent['extent_mask'][0, :2].any())
        self.assertTrue(extent['extent_mask'][0, 6:].all())
        self.assertTrue(extent['extent_mask'][1, :3].all())
        self.assertFalse(extent['extent_mask'][:, 3:6].any())
        self.assertTrue(np.isnan(extent['point_pvalues'][0, 1]))

    def test_validation_and_identity_maps(self):
        x = np.ones((4, 1, 5)); labels = [0, 0, 1, 1]
        for times in ([0, 1, 2, 3, 5], [0, 1, 1, 3, 4], [0, 1, np.nan, 3, 4]):
            with self.assertRaises(ValueError):
                temporal_cluster_permutation(x, times, labels, (0, 3), n_perm=3)
        for maps in (np.zeros((3, 4), dtype=int), np.tile(np.arange(4), (3, 1)).astype(float)):
            with self.assertRaises(ValueError):
                temporal_cluster_permutation(x, np.arange(5.), labels, (0, 3), n_perm=3, permutation_indices=maps)
        identity = np.tile(np.arange(4), (3, 1))
        r = temporal_cluster_permutation(x, np.arange(5.), labels, (0, 3), n_perm=3, permutation_indices=identity)
        np.testing.assert_array_equal(r['permutation_indices'], identity)
        self.assertTrue((r['point_pvalues'][0, :4] == 1).all())


if __name__ == '__main__':
    unittest.main()
