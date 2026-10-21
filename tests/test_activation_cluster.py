import numpy as np
from scipy.stats import ttest_ind
from lexical_pipeline.stats.activation_cluster import activation_cluster_permutation
from lexical_pipeline.behavior import response_errors
from tests.test_hga_qc import epochs
from lexical_pipeline.stats.hga import zscore_against_baseline


def test_unequal_trials_legacy_time_and_replay():
    rng = np.random.default_rng(248)
    x, b = rng.normal(size=(11, 2, 9)), rng.normal(size=(7, 2, 5))
    x[0, 0, 3] = np.nan
    t = np.arange(9) / 10
    r = activation_cluster_permutation(x, b, t, (0, .8), n_perm=49)
    assert r['permutation_indices'].shape == (49, 18)
    np.testing.assert_array_equal(r['baseline_time_indices'], [0,1,2,3,4,3,2,1,0])
    expected = ttest_ind(x[1:, 0], b[:, 0, r['baseline_time_indices']], axis=0, equal_var=False).statistic
    np.testing.assert_allclose(r['statistic'][0], expected, rtol=1e-12, atol=1e-12)
    replay = activation_cluster_permutation(x, b, t, (0, .8), n_perm=49,
        permutation_indices=r['permutation_indices'])
    np.testing.assert_array_equal(r['strict_mask'], replay['strict_mask'])
    np.testing.assert_array_equal(r['null_max_size'], replay['null_max_size'])
    assert r['null_max_size'].max() <= 9
    assert not r['trial_valid'][0, 0]


def test_delay_baseline_error_vocabulary_preserves_policy():
    b = epochs([[1., 3., 5.], [100., 200., 300.], [2., 4., 6.]],
               annotations=['ERR_RESP', 'NOISY_BSL', 'CORRECT'])
    x = epochs([[3., 4., 5.], [4., 5., 6.]])
    _, _, qc = zscore_against_baseline(x, b, copy=True, outlier_removal=False,
        return_qc=True, error_tags=response_errors('LexicalDelay'))
    assert qc['baseline']['keep_mask'] == [True, False, True]
    assert qc['baseline']['mean'] == [3.5]
