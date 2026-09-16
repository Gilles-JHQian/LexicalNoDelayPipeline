"""JIA-144: shared fits, independent target sampling and legacy diagonal parity."""
import unittest
from unittest.mock import patch

import numpy as np
from mne.decoding import Vectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
from sklearn.exceptions import ConvergenceWarning

from lexical_pipeline.decoding.cross_decoder import (
    DirectCrossDecoder, direct_cross_domain_generalized_permutation_scores,
)
from lexical_pipeline.decoding.decoder import classwise_feature_mixup
from lexical_pipeline.decoding.generalization import (
    GeneralizationTarget as Target,
    direct_cross_domain_generalized_multi_target_scores as decode,
    stratified_target_indices, target_seed,
)


class GeneralizationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(8)
        self.X = rng.randn(30, 3, 6)
        self.y = np.tile([0, 1], 15)
        self.X[self.y == 1, 0] += 2
        self.X[::7, 1, 0] = np.nan
        self.targets = {
            "Decision": Target(rng.randn(23, 3, 6), np.r_[np.zeros(17), np.ones(6)]),
            "Passive": Target(rng.randn(4, 3, 9), np.array([0, 0, 0, 1])),
            "Repeat": Target(self.X, self.y, "source-heldout"),
        }
        self.cv = StratifiedKFold(3, shuffle=True, random_state=42)
        self.model = DirectCrossDecoder(make_pipeline(
            Vectorizer(), StandardScaler(), PCA(.6, random_state=42),
            LinearSVC(max_iter=10000, random_state=42)))
        self.kw = dict(n_permutations=3, n_jobs=1, fs=6, window=.5, step=.5,
                       train_duration=1, source_id="Repeat")

    def run_decode(self, targets=None, **kw):
        return decode(self.X, self.y, self.targets if targets is None else targets,
                      self.cv, self.model, **(self.kw | kw))

    def test_single_multi_reorder_and_replay_are_exact(self):
        joint = self.run_decode()
        reordered = self.run_decode(dict(reversed(list(self.targets.items()))))
        for name, target in self.targets.items():
            single = self.run_decode({name: target})
            replay = Target(target.X, target.y, target.sampling,
                            test_indices=joint["targets"][name]["test_indices"])
            replayed = self.run_decode({name: replay})
            for other in (single, reordered, replayed):
                for field in ("scores", "baseline", "p_values", "test_seeds", "class_counts"):
                    np.testing.assert_array_equal(joint["targets"][name][field],
                                                  other["targets"][name][field])
                np.testing.assert_array_equal(joint["permutation_seeds"], other["permutation_seeds"])
            for tr, te in joint["source_splits"]:
                self.assertEqual(len(tr) + len(te), 30)
        self.assertEqual(joint["targets"]["Passive"]["scores"].shape, (2, 3, 3))
        for name, output in joint["targets"].items():
            for idx in output["test_indices"]:
                self.assertEqual(len(idx), min(10, len(self.targets[name].y)))
                self.assertEqual(len(idx), len(np.unique(idx)))
                self.assertLess(idx.max(), len(self.targets[name].y))
            self.assertEqual(output["inclusion_counts"].sum(), output["actual_counts"].sum())
        self.assertTrue(joint["targets"]["Passive"]["sample_size_capped"].all())
        np.testing.assert_array_equal(joint["targets"]["Decision"]["class_counts"],
                                      np.tile([7, 3], (3, 1)))

    def test_diagonal_matches_legacy_with_nan_imputation(self):
        new = self.run_decode({"Repeat": self.targets["Repeat"]})
        old = direct_cross_domain_generalized_permutation_scores(
            self.X, self.y, self.X, self.y, self.cv, self.model,
            n_permutations=3, n_jobs=1, window=.5, step=.5, fs=6,
            train_tmin=0, train_tmax=1, test_tmin=0, test_tmax=1,
            return_nonconvergence=True)
        for field, expected in zip(("scores", "baseline", "p_values"), old[:3]):
            np.testing.assert_array_equal(new["targets"]["Repeat"][field], expected)
        np.testing.assert_array_equal(new["perm_nonconverged"], old[3])
        for (tr, te), selected in zip(new["source_splits"], new["targets"]["Repeat"]["test_indices"]):
            np.testing.assert_array_equal(te, selected)
            self.assertEqual(np.intersect1d(tr, selected).size, 0)

    def test_shared_observed_and_null_fit_counts_and_warning_audit(self):
        calls = []
        def audited(est, X, y, allow_nonconvergence=False):
            calls.append(allow_nonconvergence)
            est.fit(X, y)
            est.lexical_pipeline_nonconverged_ = allow_nonconvergence
            return est
        with patch("lexical_pipeline.decoding.generalization.fit_checked", side_effect=audited):
            result = self.run_decode()
        self.assertEqual(calls.count(False), 6)
        self.assertEqual(calls.count(True), 18)
        self.assertEqual(result["fit_counts"], {"observed": 6, "permutation": 18})
        self.assertEqual(result["perm_nonconverged"].shape, (2, 3, 3))
        self.assertTrue(result["perm_nonconverged"].all())
        with patch("lexical_pipeline.decoding.generalization.fit_checked", side_effect=ConvergenceWarning):
            with self.assertRaises(ConvergenceWarning):
                self.run_decode()

    def test_each_null_reimputes_raw_fold_with_shuffled_classes(self):
        raw_masks = []

        def audited_mixup(train, labels):
            raw_masks.append(np.isnan(train).any())
            classwise_feature_mixup(train, labels)

        with patch(
            "lexical_pipeline.decoding.generalization.classwise_feature_mixup",
            side_effect=audited_mixup,
        ):
            self.run_decode({"Decision": self.targets["Decision"]})
        self.assertEqual(len(raw_masks), 9)  # folds × permutations
        self.assertTrue(all(raw_masks))

    def test_parallel_null_replay(self):
        one = self.run_decode({"Decision": self.targets["Decision"]})
        two = self.run_decode({"Decision": self.targets["Decision"]}, n_jobs=2)
        np.testing.assert_array_equal(one["targets"]["Decision"]["baseline"],
                                      two["targets"]["Decision"]["baseline"])

    def test_rare_classes_and_small_samples(self):
        y = np.r_[np.zeros(99), 1]
        idx = stratified_target_indices(y, 3, 42)
        self.assertEqual(len(idx), 3)
        self.assertEqual(y[idx].sum(), 0)
        np.testing.assert_array_equal(stratified_target_indices(y, 200, 42), np.arange(100))
        self.assertNotEqual(target_seed(42, "Repeat", "Decision", 0),
                            target_seed(42, "Repeat", "Passive", 0))

    def test_rejects_leakage_misalignment_and_invalid_windows_before_fit(self):
        bad = [Target(self.X, self.y), Target(self.X[::-1], self.y, "source-heldout"),
               Target(np.zeros((4, 2, 6)), np.array([0, 0, 1, 1])),
               Target(np.zeros((4, 3, 6)), np.array([0, 0, 1, 2])),
               Target(np.zeros((4, 3, 1)), np.array([0, 0, 1, 1])),
               Target(self.targets["Decision"].X, self.targets["Decision"].y,
                      test_indices=[np.array([0, 0])] * 3)]
        with patch("lexical_pipeline.decoding.generalization.fit_checked") as fit:
            for target in bad:
                with self.subTest(target=target.sampling), self.assertRaises(ValueError):
                    self.run_decode({"bad": target})
            fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
