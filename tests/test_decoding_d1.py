import unittest
import warnings
from unittest.mock import patch
import numpy as np
import pandas as pd
from mne.decoding import Vectorizer, LinearModel, get_coef
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold
from lexical_pipeline.decoding.decoder import (
    sample_fold, classwise_feature_mixup, decode_permutation_scores,
    decode_windowed_permutation,
)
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

    def test_imputation_uses_fold_local_class_donors_not_held_out_data(self):
        X = np.array([np.nan, 2., 20., 40., 1e6]).reshape(5, 1, 1)
        y = np.array([0, 0, 1, 1, 0])
        tr, te = np.arange(4), np.array([4])
        a = sample_fold(X, y, tr, te)
        b = sample_fold(X, np.array([0, 1, 0, 1, 0]), tr, te)
        self.assertEqual(a[0][0, 0, 0], 2.)
        self.assertEqual(b[0][0, 0, 0], 20.)
        np.testing.assert_array_equal(a[1], b[1])
        X[te] = -1e6
        np.testing.assert_array_equal(a[0], sample_fold(X, y, tr, te)[0])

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

    def test_legacy_inverse_pattern_adds_scaler_mean(self):
        self.model.fit(self.X, self.y)
        old = get_coef(self.model, "patterns_", inverse_transform=True)
        score_sd = self.model.decision_function(self.X).std(ddof=1)
        np.testing.assert_allclose(
            old - self.X.mean(axis=0),
            score_pattern(self.model, self.X) * score_sd,
            atol=1e-10,
        )
        shifted = self.X + 1234
        self.model.fit(shifted, self.y)
        old_shifted = get_coef(self.model, "patterns_", inverse_transform=True)
        self.assertGreater(np.mean(np.abs(old_shifted - old)), 1000)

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

    def test_foldwise_null_reimputes_from_raw_missing_entries(self):
        X = self.X.copy()
        X[::4, 1, 0] = np.nan
        cv = StratifiedKFold(2, shuffle=True, random_state=42)
        raw_masks = []

        def audited_mixup(train, labels):
            raw_masks.append(np.isnan(train).any())
            classwise_feature_mixup(train, labels)

        with patch(
            'lexical_pipeline.decoding.decoder.classwise_feature_mixup',
            side_effect=audited_mixup,
        ):
            decode_permutation_scores(
                X, self.y, cv, self.model, n_permutations=3, n_jobs=1,
            )
        # Two observed folds plus three fresh, raw-data null imputations each.
        self.assertEqual(len(raw_masks), 8)
        self.assertTrue(all(raw_masks))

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
        raw_masks = []
        X = self.X.copy()
        X[::4, 1, 0] = np.nan

        def audited_fit(estimator, X, y, allow_nonconvergence=False):
            calls.append(allow_nonconvergence)
            estimator.fit(X, y)
            estimator.lexical_pipeline_nonconverged_ = allow_nonconvergence
            return estimator

        decoder = DirectCrossDecoder(self.model)
        def audited_mixup(train, labels):
            raw_masks.append(np.isnan(train).any())
            classwise_feature_mixup(train, labels)

        with patch(
            'lexical_pipeline.decoding.cross_decoder.fit_checked',
            side_effect=audited_fit,
        ), patch(
            'lexical_pipeline.decoding.cross_decoder.classwise_feature_mixup',
            side_effect=audited_mixup,
        ):
            result = direct_cross_domain_generalized_permutation_scores(
                X, self.y, X, self.y,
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
        self.assertEqual(len(raw_masks), 6)  # one raw reimputation per fold/permutation
        self.assertTrue(all(raw_masks))

    def test_exact_anatomy_filter(self):
        parc = pd.DataFrame({'name':['S_A1','S_A1-A2','S_B1','S_C1'],
                             'roi':['WM','Unknown','STG','Intersection']})
        np.testing.assert_array_equal(decoding_channel_indices(['S_C1','S_A1','S_B1'], parc), [0,2])
        with self.assertRaises(ValueError):
            decoding_channel_indices(['S_missing'], parc)


if __name__ == '__main__':
    unittest.main()
