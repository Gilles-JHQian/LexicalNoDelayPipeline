"""Synchronized, directional ROI combination of token-level Welch statistics.

No I/O or dataset constants. These are conditional pooled-label tests: callers
must justify exchangeability separately from numerical validity. They are not
prevalence estimates or tests of a general directional composite null.
"""

import numpy as np
from scipy.stats import rankdata

from .window_mean import assigned_welch


def canonical_token_values(values, unit_ids, canonical_ids):
    """Align aggregated token rows to a unique canonical axis, missing as NaN."""
    values = np.asarray(values, dtype=float)
    units, canonical = np.asarray(unit_ids), np.asarray(canonical_ids)
    if (values.ndim != 2 or units.shape != (len(values),) or canonical.ndim != 1
            or not len(canonical) or len(set(units)) != len(units)
            or len(set(canonical)) != len(canonical) or np.isinf(values).any()):
        raise ValueError('Require unique token axes and token x feature values')
    index = {token: i for i, token in enumerate(canonical)}
    if not set(units) <= set(index):
        raise ValueError('Unknown token outside canonical axis')
    aligned = np.full((len(canonical), values.shape[1]), np.nan)
    aligned[[index[token] for token in units]] = values
    return aligned


def token_label_plan(labels, *, n_perm, seed):
    """Observed row followed by IID pooled permutations, preserving class sizes.

    Persist this matrix and the canonical token axis once, and reuse exactly
    these assignments across every subject/reference/task/window. Identity draws
    and repeated assignments are allowed for a Monte Carlo randomization test.
    """
    labels = np.asarray(labels)
    if (labels.ndim != 1 or not np.isin(labels, [0, 1]).all()
            or len(np.unique(labels)) != 2 or not isinstance(n_perm, (int, np.integer))
            or n_perm < 1):
        raise ValueError('Require binary labels with both classes and n_perm >= 1')
    rng = np.random.default_rng(seed)
    plan = np.empty((n_perm + 1, len(labels)), dtype=bool)
    plan[0] = labels
    for row in range(1, len(plan)):
        plan[row] = rng.permutation(labels)
    return plan



def directional_ranks(statistics):
    """Symmetric conservative upper/lower ranks over observed plus null rows.

    An invalid value in ANY row invalidates that entire feature in BOTH tails.
    Ties receive their maximum rank; p is always >= 1 / number of rows.
    """
    t = np.asarray(statistics, dtype=float)
    if t.ndim != 2 or len(t) < 2:
        raise ValueError('Expected at least two assignment rows x features')
    valid = ~np.isnan(t).any(axis=0)
    result = {}
    for direction, sign in [('NwWd', 1), ('WdNw', -1)]:
        p = np.full(t.shape, np.nan)
        p[:, valid] = rankdata(-sign * t[:, valid], method='max', axis=0) / len(t)
        result[direction] = p
    return result


def combine_roi(pvalues, subjects, *, threshold=.05, min_subjects=5,
                min_electrodes=10, fisher_weighting='subject_equal'):
    """Return separate enrichment and Fisher-NPC tests for one fixed ROI.

    Method 1 and default Fisher: equal electrodes within subject, equal subjects
    across ROI. Fisher ``electrode_equal`` instead sums -2 log(p) over all members;
    its subject_statistic contains per-subject sums. No sign or significance
    selection. Every row is combined identically. A missing partial
    test makes the entire ROI non-testable, never a reduced denominator.
    Outer ties are conservative (including roundoff-equivalent values).
    """
    p = np.asarray(pvalues, dtype=float)
    subjects = np.asarray(subjects)
    if fisher_weighting not in ('subject_equal', 'electrode_equal'):
        raise ValueError('Unknown Fisher weighting')
    if (p.ndim != 2 or len(p) < 2 or subjects.shape != (p.shape[1],)
            or not 0 < threshold < 1
            or not isinstance(min_subjects, (int, np.integer)) or min_subjects < 1
            or not isinstance(min_electrodes, (int, np.integer)) or min_electrodes < 1):
        raise ValueError('Invalid ROI shape or thresholds')
    if np.any(np.isinf(p) | ((p <= 0) & ~np.isnan(p)) | (p > 1)):
        raise ValueError('Partial p-values must be in (0, 1] or NaN')
    groups = np.unique(subjects)
    reason = ('invalid_partial_test' if np.isnan(p).any() else
              'insufficient_coverage' if len(groups) < min_subjects or p.shape[1] < min_electrodes else '')
    result = {}
    for method in ('method1', 'method3'):
        evidence = np.where(np.isnan(p), np.nan, (p < threshold).astype(float)) if method == 'method1' else -2 * np.log(p)
        by_subject = (np.column_stack([evidence[:, subjects == s].mean(axis=1) for s in groups])
                      if len(groups) else np.empty((len(p), 0)))
        combined = by_subject.mean(axis=1) if len(groups) else np.full(len(p), np.nan)
        if method == 'method3' and fisher_weighting == 'electrode_equal' and len(groups):
            by_subject = np.column_stack([evidence[:, subjects == s].sum(axis=1) for s in groups])
            combined = evidence.sum(axis=1)
        draws, observed = combined[1:], combined[0]
        outer = float((1 + np.sum((draws >= observed) | np.isclose(draws, observed, rtol=1e-12, atol=0))) / len(p)) if not reason else np.nan
        result[method] = dict(statistic=observed, p_raw=outer, null=draws,
                              subject_ids=groups, subject_statistic=by_subject[0],
                              n_subjects=len(groups), n_electrodes=p.shape[1],
                              n_perm=len(p) - 1, status='not_testable' if reason else 'ok',
                              reason=reason,
                              raw_count=int(np.sum(p[0] < threshold)),
                              invalid_electrodes=int(np.isnan(p).any(axis=0).sum()))
    return result
