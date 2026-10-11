"""Per-channel time-frequency cluster inference against a separate baseline.

The task and baseline are per-trial power TFRs. Clusters connect frequency and
time bins within a channel; channels are tested independently by the installed
``ieeg`` permutation routine. The returned p-values are pointwise, whereas the
boolean mask has passed that routine's within-channel cluster correction.
There is no correction across channels or condition/phase tests.
"""

import logging

import numpy as np
from ieeg.calc.stats import time_perm_cluster


logger = logging.getLogger(__name__)


def cluster_tfr_against_baseline(task_tfr, baseline_tfr, window, *,
                                 p_thresh=0.05, tails=1, n_perm=1000,
                                 n_jobs=-1, seed=None):
    """Test task power against baseline over an inclusive task time window.

    Parameters
    ----------
    task_tfr, baseline_tfr : mne.time_frequency.EpochsTFR
        Per-trial, unnormalized power with dimensions trial × channel ×
        frequency × time. Trial counts and time axes may differ. Channel order
        and frequency bins must match exactly. Baseline resp_annotation metadata
        is required; NOISY_BSL references are excluded without dropping task trials.
    window : (float, float)
        Inclusive task time window in seconds. Its endpoints must lie within
        the task TFR time axis.
    p_thresh : float
        Both the cluster-forming and cluster-level threshold used by ``ieeg``.
    tails : {1, -1, 2}
        Task greater than, less than, or different from baseline.
    n_perm : int
        Number of permutations. ``seed`` allows reproducible independent runs.

    Returns
    -------
    mask, pvals, times : ndarray
        Arrays of shape channel × frequency × window time, plus the sampled
        window time axis. ``mask`` is cluster corrected within each channel;
        ``pvals`` holds pointwise values and must not be read as cluster p-values.

    Notes
    -----
    A parallel failure is retried once with one worker. If both attempts fail,
    the error propagates; failure must never be published as an empty mask.
    """
    if len(window) != 2 or not np.isfinite(window).all():
        raise ValueError("window must contain two finite time endpoints")
    tmin, tmax = map(float, window)
    if tmin > tmax or tmin < task_tfr.times[0] or tmax > task_tfr.times[-1]:
        raise ValueError("window must lie inside the task TFR time axis")
    if not 0 < p_thresh < 1:
        raise ValueError("p_thresh must be between 0 and 1")
    if tails not in (1, -1, 2):
        raise ValueError("tails must be 1, -1, or 2")
    if isinstance(n_perm, bool) or not isinstance(n_perm, int) or n_perm < 1:
        raise ValueError("n_perm must be a positive integer")
    if task_tfr.ch_names != baseline_tfr.ch_names:
        raise ValueError("task and baseline channel names/order differ")
    if not np.array_equal(task_tfr.freqs, baseline_tfr.freqs):
        raise ValueError("task and baseline frequency bins differ")

    from lexical_pipeline.behavior import clean_baseline_epochs
    baseline_tfr = clean_baseline_epochs(baseline_tfr)
    task_window = task_tfr.copy().crop(tmin=tmin, tmax=tmax)
    act = task_window.data
    bsl = baseline_tfr.data
    if act.ndim != 4 or bsl.ndim != 4 or not act.shape[0] or not bsl.shape[0]:
        raise ValueError("task and baseline must contain nonempty 4-D trial TFRs")
    if act.shape[1:3] != bsl.shape[1:3] or not act.shape[-1]:
        raise ValueError("task and baseline channel/frequency dimensions differ")

    def run(workers):
        return time_perm_cluster(
            act, bsl, p_thresh=p_thresh, tails=tails,
            ignore_adjacency=1, n_perm=n_perm, n_jobs=workers, seed=seed,
        )

    try:
        mask, pvals = run(n_jobs)
    except Exception:
        if n_jobs == 1:
            raise
        logger.warning("Parallel TFR cluster test failed; retrying with one worker",
                       exc_info=True)
        mask, pvals = run(1)

    expected = act.shape[1:]
    if mask.shape != expected or pvals.shape != expected:
        raise ValueError(f"cluster test returned shapes {mask.shape}, {pvals.shape}; expected {expected}")
    return mask, pvals, task_window.times.copy()
