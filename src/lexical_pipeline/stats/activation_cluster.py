"""Activation adapter: historical baseline time padding, repaired cluster test."""
import numpy as np
from ieeg.calc.stats import make_data_same
from .permutation import within_group_permutation_indices
from .temporal_cluster import temporal_cluster_permutation
from .window_response import window_trial_means


def activation_cluster_permutation(task, baseline, times, window, *, n_perm=5000,
                                   random_state=42, permutation_indices=None,
                                   alpha=.05, cluster_forming_alpha=.05):
    """Test task > pre-Cue using legacy reflected baseline samples.

    Baseline trials retain their full sample trajectories; no baseline time
    averaging, task pairing, or trial-count matching is performed. The legacy
    IEEG time-axis padding is retained. Shorter task windows, which would split
    baseline trials into pseudo-trials, are rejected. Returned arrays use the
    formal task window; no descriptive extension is requested.
    """
    x, b, t = np.asarray(task, float), np.asarray(baseline, float), np.asarray(times, float)
    if x.ndim != 3 or b.ndim != 3 or x.shape[1] != b.shape[1] or x.shape[2] != len(t):
        raise ValueError('Expected task/baseline trial x channel x time and identical channels')
    _, _, indices = window_trial_means(x, t, window)
    if not len(b) or b.shape[2] < 2 or len(indices) < b.shape[2]:
        raise ValueError('Require nonempty baseline and task window at least as long as baseline')
    active = x[..., indices]
    aligned = make_data_same(b, (len(b), b.shape[1], len(indices)),
                             stack_ax=0, pad_ax=-1, make_stacks_same=False)
    # Preserve an exact source-sample map, including reflected padding.
    source_map = make_data_same(np.arange(b.shape[2])[None, None, :],
                               (1, 1, len(indices)), make_stacks_same=False)[0, 0]
    np.testing.assert_array_equal(aligned, b[..., source_map])
    data = np.concatenate((active, aligned), axis=0)
    labels = np.r_[np.ones(len(active), bool), np.zeros(len(aligned), bool)]
    if permutation_indices is None:
        permutation_indices = within_group_permutation_indices(
            np.zeros(len(data), int), n_perm, random_state=random_state, exclude_identity=False)
    result = temporal_cluster_permutation(data, t[indices], labels,
        (float(t[indices[0]]), float(t[indices[-1]])), n_perm=n_perm,
        permutation_indices=permutation_indices, tails=1, alpha=alpha,
        cluster_forming_alpha=cluster_forming_alpha, descriptive_extent=False)
    result.update(activation_adapter_version='activation_legacy_time_v1',
        task_time_indices=indices, baseline_time_indices=source_map,
        n_task_trials=len(active), n_baseline_trials=len(aligned),
        baseline_alignment='legacy_reflect_time_padding_no_trial_resampling')
    return result
