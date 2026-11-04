"""Cross-task extensions must match the established generalized fits exactly."""
import unittest
from unittest.mock import patch
import numpy as np
from mne.decoding import LinearModel, Vectorizer, get_coef
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from tests.test_generalization import GeneralizationTests
from lexical_pipeline.decoding.generalization import generalization_cluster_pvalues


class CrossTaskTests(unittest.TestCase):
    run_decode = GeneralizationTests.run_decode
    def setUp(self):
        GeneralizationTests.setUp(self)
        self.targets.pop("Passive")

    def test_resolved_matches_generalized_diagonal_and_1d_inference(self):
        full = self.run_decode()
        resolved = self.run_decode(evaluation="resolved")
        for name in self.targets:
            a, b = full["targets"][name], resolved["targets"][name]
            np.testing.assert_array_equal(b["scores"], np.stack([a["scores"][i,i] for i in range(2)]))
            np.testing.assert_array_equal(b["baseline"], np.stack([a["baseline"][i,i] for i in range(2)]))
            np.testing.assert_array_equal(b["p_values"], generalization_cluster_pvalues(b["scores"], b["baseline"]))
        self.assertIsNone(resolved["patterns"])
        self.assertEqual(full["fit_counts"], resolved["fit_counts"])

    def test_windowed_matches_one_generalized_cell_and_empirical_tail(self):
        full = self.run_decode(window=1, step=1)
        whole = self.run_decode(evaluation="windowed")
        for name in self.targets:
            a, b = full["targets"][name], whole["targets"][name]
            np.testing.assert_array_equal(b["scores"], a["scores"][:,0])
            np.testing.assert_array_equal(b["baseline"], a["baseline"][:,0])
            expected = (1 + (b["baseline"].mean(-1) >= b["scores"].mean(-1)[:,None]).sum(-1)) / 4
            np.testing.assert_array_equal(b["p_values"], expected)
        self.assertEqual(whole["fit_counts"], {"observed":3, "permutation":9})

    def test_pattern_hook_is_source_only_and_optional(self):
        self.model.estimator = make_pipeline(Vectorizer(), LinearModel(LinearSVC(max_iter=10000)))
        calls = []
        def extract(estimator, train):
            calls.append(train.shape)
            return get_coef(estimator, "patterns_", inverse_transform=True)
        out = self.run_decode(evaluation="resolved", pattern_callback=extract)
        self.assertEqual(len(calls), 6)
        self.assertTrue(all(c == (20,3,3) for c in calls))
        self.assertEqual(out["patterns"].shape, (2,3,3,3))
        without = self.run_decode(evaluation="resolved")
        self.assertIsNone(without["patterns"])
        np.testing.assert_array_equal(out["targets"]["Decision"]["scores"], without["targets"]["Decision"]["scores"])

    def test_mismatched_time_grid_rejected_before_fitting(self):
        from lexical_pipeline.decoding.generalization import GeneralizationTarget
        target = GeneralizationTarget(np.zeros((10,3,9)), np.tile([0,1],5))
        with patch("lexical_pipeline.decoding.generalization.fit_checked") as fit:
            for mode in ("resolved", "windowed"):
                with self.assertRaises(ValueError):
                    self.run_decode({"Other": target}, evaluation=mode)
            fit.assert_not_called()

    def test_multi_target_resolved_replay_and_permutation_rebuild(self):
        both = self.run_decode(evaluation="resolved")
        one = self.run_decode({"Decision": self.targets["Decision"]}, evaluation="resolved", n_jobs=2)
        np.testing.assert_array_equal(both["targets"]["Decision"]["baseline"], one["targets"]["Decision"]["baseline"])
