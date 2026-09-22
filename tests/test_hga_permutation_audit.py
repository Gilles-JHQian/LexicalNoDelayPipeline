import unittest
import numpy as np
from scipy import ndimage
from ieeg.calc.stats import time_perm_cluster, tail_compare
from lexical_pipeline.stats.permutation_audit import time_perm_cluster_audited


class AuditTests(unittest.TestCase):
    def test_exact_upstream_and_reconstruct_mask(self):
        rng = np.random.default_rng(721)
        active = rng.normal(size=(14, 3, 21))
        active[:, 0, 6:16] += 1.8
        baseline = rng.normal(size=(17, 3, 27))
        for threshold in (0.1, 0.05):
            kwargs = dict(p_thresh=threshold, n_perm=99, tails=1,
                          ignore_adjacency=1, n_jobs=1, seed=93)
            expected = time_perm_cluster(active, baseline, **kwargs)
            records = {}
            actual = time_perm_cluster_audited(
                active, baseline, audit_callback=records.__setitem__, **kwargs)
            for before, after in zip(expected, actual):
                np.testing.assert_array_equal(before, after)
            self.assertEqual(set(records), {0, 1, 2})
            for ch, record in records.items():
                draws = record['cluster_null_max_size']
                self.assertEqual(draws.shape, (99,))
                self.assertTrue(np.isfinite(record['statistic_null_mean']).all())
                labels, n = ndimage.label(actual[1][ch] < threshold)
                rebuilt = np.zeros(21, dtype=bool)
                for label in range(1, n + 1):
                    mask = labels == label
                    rebuilt[mask] = tail_compare(np.mean(mask.sum() > draws),
                                                  1 - threshold, 1)
                np.testing.assert_array_equal(rebuilt, actual[0][ch])

    def test_threaded_channel_assignment(self):
        rng = np.random.default_rng(2)
        a, b = rng.normal(size=(2, 12, 4, 15))
        records = {}
        _, p = time_perm_cluster_audited(
            a, b, p_thresh=.05, n_perm=49, tails=1, n_jobs=2,
            ignore_adjacency=1, audit_callback=records.__setitem__)
        self.assertEqual(set(records), set(range(4)))
        for ch in records:
            np.testing.assert_array_equal(records[ch]['pointwise_pvalues'], p[ch])


if __name__ == '__main__':
    unittest.main()
