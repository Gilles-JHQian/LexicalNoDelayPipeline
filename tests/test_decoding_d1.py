import unittest
import warnings
from unittest.mock import patch
import numpy as np
import pandas as pd
from mne.decoding import Vectorizer, LinearModel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold
from lexical_pipeline.decoding.decoder import sample_fold, decode_windowed_permutation
from lexical_pipeline.decoding.patterns import fit_checked, score_pattern, signed_clusters, pattern_cluster_family
from lexical_pipeline.decoding.parc_utils import decoding_channel_indices
from lexical_pipeline.decoding.cross_decoder import (
    DirectCrossDecoder,
    direct_cross_domain_generalized_permutation_scores,
)


class D1Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.RandomState(12)
        self.X = self.rng.randn(80, 3, 6)
        self.y = np.tile([0, 1], 40)
        self.X[self.y == 1, 0, :] += 2
        self.model = make_pipeline(Vectorizer(), StandardScaler(), PCA(.6),
                                  LinearModel(LinearSVC(C=1, max_iter=10000, random_state=42)))

    def test_imputation_does_not_use_labels_or_held_out_data(self):
        X = self.X.copy()
        X[::3, 1] = np.nan
        tr, te = np.arange(60), np.arange(60, 80)
        a = sample_fold(X, self.y, tr, te)
        b = sample_fold(X, self.y[::-1], tr, te)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        X[te] = 1e6
        np.testing.assert_array_equal(a[0], sample_fold(X, self.y, tr, te)[0])

    def test_pattern_matches_direct_covariance_and_offset_invariance(self):
        self.model.fit(self.X, self.y)
        pat = score_pattern(self.model, self.X)
        score = self.model.decision_function(self.X)
        expected = np.cov(self.X.reshape(80, -1).T, score)[:-1, -1] / score.std(ddof=1)
        np.testing.assert_allclose(pat.ravel(), expected)
        shifted = self.X + 1234
        self.model.fit(shifted, self.y)
        np.testing.assert_allclose(score_pattern(self.model, shifted), pat, atol=1e-9)
        self.assertGreater(pat[0].mean(), .5)

    def test_score_scale_invariance(self):
        self.model.fit(self.X, self.y)
        model = self.model
        class Scaled:
            classes_ = model.classes_
            def decision_function(self, X):
                return 57 * model.decision_function(X) + 123
        np.testing.assert_allclose(score_pattern(Scaled(), self.X), score_pattern(model, self.X))

    def test_opposite_signs_channels_and_windows_do_not_merge(self):
        clusters = signed_clusters(np.array([[3., -4., 0], [3., 0, 0]]), 2)
        self.assertEqual(sorted(m for _, m in clusters), [3., 3., 4.])

    def test_full_window_family_is_stricter_and_planted_effect_detected(self):
        null = self.rng.randn(199, 5, 3, 6)
        obs = self.rng.randn(5, 3, 6)
        obs[0, 0, :4] = 5
        mask, p = pattern_cluster_family(obs, null)
        self.assertTrue(mask[0, 0, :4].all())
        for w in range(5):
            _, local = pattern_cluster_family(obs[w], null[:, w])
            self.assertTrue(np.all(p[w] >= local))

    def test_exchangeable_null_calibration(self):
        # Monte Carlo family error check, independent synthetic observed draws.
        rejected = 0
        for _ in range(100):
            null = self.rng.randn(199, 2, 3, 6)
            obs = self.rng.randn(2, 3, 6)
            mask, _ = pattern_cluster_family(obs, null)
            rejected += mask.any()
        self.assertLessEqual(rejected, 12)

    def test_windowed_api_preserves_null_and_binary_direction(self):
        result = decode_windowed_permutation(
            self.X, self.y, StratifiedKFold(2, shuffle=True, random_state=42), self.model,
            [0, 3], 3, n_permutations=9, n_jobs=1)
        self.assertEqual(result['perm_pattern'].shape, (9, 2, 3, 3))
        self.assertEqual(result['perm_accuracy'].shape, (9, 2))
        self.assertEqual(result['perm_nonconverged'].shape, (9, 2))
        self.assertEqual(result['perm_nonconverged'].sum(), 0)
        self.assertGreater(result['pattern_obs'][:, :, 0].mean(), .5)

    def test_only_permutation_fits_may_retain_nonconvergence(self):
        class AlwaysWarns:
            def fit(self, X, y):
                warnings.warn('iteration cap', ConvergenceWarning)
                return self

        with self.assertRaises(ConvergenceWarning):
            fit_checked(AlwaysWarns(), self.X, self.y)
        fitted = fit_checked(
            AlwaysWarns(), self.X, self.y, allow_nonconvergence=True)
        self.assertTrue(fitted.lexical_pipeline_nonconverged_)

    def test_cross_generalization_retains_and_audits_only_null_nonconvergence(self):
        calls = []

        def audited_fit(estimator, X, y, allow_nonconvergence=False):
            calls.append(allow_nonconvergence)
            estimator.fit(X, y)
            estimator.lexical_pipeline_nonconverged_ = allow_nonconvergence
            return estimator

        decoder = DirectCrossDecoder(self.model)
        with patch(
            'lexical_pipeline.decoding.cross_decoder.fit_checked',
            side_effect=audited_fit,
        ):
            result = direct_cross_domain_generalized_permutation_scores(
                self.X, self.y, self.X, self.y,
                StratifiedKFold(2, shuffle=True, random_state=42),
                decoder,
                n_permutations=3,
                n_jobs=1,
                window=.5,
                step=.5,
                fs=6,
                train_tmin=0,
                train_tmax=1,
                test_tmin=0,
                test_tmax=1,
                return_nonconvergence=True,
            )

        obs, null, pvals, nonconverged = result
        self.assertEqual(obs.shape, (2, 2, 2))
        self.assertEqual(null.shape, (2, 2, 3, 2))
        self.assertEqual(pvals.shape, (2, 2))
        self.assertEqual(nonconverged.shape, (2, 3, 2))
        self.assertTrue(nonconverged.all())
        self.assertEqual(calls.count(False), 4)
        self.assertEqual(calls.count(True), 12)

    def test_exact_anatomy_filter(self):
        parc = pd.DataFrame({'name':['S_A1','S_A1-A2','S_B1','S_C1'],
                             'roi':['WM','Unknown','STG','Intersection']})
        np.testing.assert_array_equal(decoding_channel_indices(['S_C1','S_A1','S_B1'], parc), [0,2])
        with self.assertRaises(ValueError):
            decoding_channel_indices(['S_missing'], parc)


if __name__ == '__main__':
    unittest.main()
