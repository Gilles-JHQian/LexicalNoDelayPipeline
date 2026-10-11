"""Time-window responses and subject-level paired inference, with no dataset I/O."""
import numpy as np
from scipy import stats


def window_trial_means(data, times, window):
    """Mean over inclusive sampled window, retaining only wholly finite trials.

    data: trial x channel x time. Return means, finite sample counts and indices.
    Out-of-coverage windows fail; the requested end need not fall on a sample.
    """
    x = np.asarray(data)
    t = np.asarray(times, float)
    lo, hi = map(float, window)
    if (x.ndim != 3 or t.ndim != 1 or len(t) < 2 or x.shape[-1] != len(t)
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or not np.isfinite([lo, hi]).all() or lo >= hi):
        raise ValueError('Invalid trial/time/window shape or coordinates')
    dt = np.median(np.diff(t))
    if lo < t[0] - dt/2 or hi > t[-1] + dt/2:
        raise ValueError('Requested window outside epoch coverage')
    indices = np.flatnonzero((t >= lo) & (t <= hi))
    if not len(indices):
        raise ValueError('Empty sampled window')
    sub = x[..., indices]
    if np.isinf(sub).any():
        raise ValueError('Infinite response samples')
    finite = np.isfinite(sub)
    counts = finite.sum(axis=-1)
    means = np.where(counts == len(indices), np.where(finite, sub, 0).sum(axis=-1)/len(indices), np.nan)
    return means, counts, indices


def one_sample_summary(values, confidence=.95):
    """Subject mean, t CI and two-sided zero-mean test; NaN rows are explicit."""
    x = np.asarray(values, float)
    if x.ndim != 1 or np.isinf(x).any() or not 0 < confidence < 1:
        raise ValueError('Expected one finite-or-NaN subject vector')
    x = x[np.isfinite(x)]
    n = len(x)
    result = dict(n_subjects=n, estimate=float(x.mean()) if n else np.nan,
                  se=np.nan, ci_low=np.nan, ci_high=np.nan, t=np.nan, df=n-1,
                  p=np.nan, dz=np.nan, status='insufficient_subjects')
    if n < 2:
        return result
    sd = x.std(ddof=1)
    if sd == 0:
        result['status'] = 'zero_variance'
        return result
    se = sd / np.sqrt(n)
    estimate = x.mean()
    half = stats.t.ppf((1+confidence)/2, n-1)*se
    result.update(se=float(se), ci_low=float(estimate-half), ci_high=float(estimate+half),
                  t=float(estimate/se), p=float(2*stats.t.sf(abs(estimate/se), n-1)),
                  dz=float(estimate/sd), status='ok')
    return result


def task_interaction(subject_deltas):
    """Hotelling T2 of task contrasts; tests equal lexicality effects across tasks.

    Rows are independent subjects, columns repeated tasks. Requires complete
    cases and multivariate normal subject contrasts. No sphericity assumption.
    """
    x = np.asarray(subject_deltas, float)
    if x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError('Expected complete subjects x tasks')
    n, k = x.shape
    p = k-1
    result = dict(n_subjects=n, df1=p, df2=n-p, t2=np.nan, f=np.nan, p=np.nan,
                  status='insufficient_subjects')
    if n <= p:
        return result
    differences = x[:, 1:] - x[:, :1]
    cov = np.atleast_2d(np.cov(differences, rowvar=False, ddof=1))
    if np.linalg.matrix_rank(cov) < p:
        result['status'] = 'singular_covariance'
        return result
    mean = differences.mean(axis=0)
    t2 = n * float(mean @ np.linalg.solve(cov, mean))
    f = (n-p) / (p*(n-1)) * t2
    result.update(t2=t2, f=f, p=float(stats.f.sf(f, p, n-p)), status='ok')
    return result
