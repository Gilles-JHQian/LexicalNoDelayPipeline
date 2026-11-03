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
    result = {}
    for method in ('method1', 'method3'):
        evidence = np.where(np.isnan(p), np.nan, (p < threshold).astype(float)) if method == 'method1' else -2 * np.log(p)
        result[method] = _combine_evidence(
            evidence, subjects, weighting=fisher_weighting if method == 'method3' else 'subject_equal',
            min_subjects=min_subjects, min_electrodes=min_electrodes,
            invalid=np.isnan(p).any(axis=0), invalid_reason='invalid_partial_test',
            raw_count=int(np.sum(p[0] < threshold)))
    return result


def _combine_evidence(evidence, subjects, *, weighting, min_subjects,
                      min_electrodes, invalid, invalid_reason, raw_count):
    """Fixed-member aggregation and one shared conservative permutation tail."""
    groups = np.unique(subjects)
    reason = (invalid_reason if invalid.any() else 'insufficient_coverage'
              if len(groups) < min_subjects or evidence.shape[1] < min_electrodes else '')
    with np.errstate(over='ignore', invalid='ignore'):
        by_subject = (np.column_stack([evidence[:, subjects == s].mean(axis=1) for s in groups])
                      if len(groups) else np.empty((len(evidence), 0)))
        combined = by_subject.mean(axis=1) if len(groups) else np.full(len(evidence), np.nan)
        if weighting == 'electrode_equal' and len(groups):
            by_subject = np.column_stack([evidence[:, subjects == s].sum(axis=1) for s in groups])
            combined = evidence.sum(axis=1)
    if not reason and not np.isfinite(combined).all():
        reason = 'nonfinite_combined_statistic'
    draws, observed = combined[1:], combined[0]
    outer = float((1 + np.sum((draws >= observed) | np.isclose(draws, observed, rtol=1e-12, atol=0))) / len(evidence)) if not reason else np.nan
    return dict(statistic=observed, p_raw=outer, null=draws,
                subject_ids=groups, subject_statistic=by_subject[0],
                n_subjects=len(groups), n_electrodes=evidence.shape[1],
                n_perm=len(evidence) - 1, status='not_testable' if reason else 'ok',
                reason=reason, raw_count=raw_count, invalid_electrodes=int(invalid.sum()))


METHODS = ('method1', 'method3', 'sum_t')


def validate_methods(methods):
    """Explicit selection, without cross-method multiplicity or winner selection."""
    if (not isinstance(methods, (list, tuple)) or not methods
            or len(set(methods)) != len(methods) or not set(methods) <= set(METHODS)):
        raise ValueError('Require a nonempty unique list of supported ROI methods')
    return tuple(methods)


def combine_statistics(pvalues, subjects, *, methods=('method1', 'method3'),
                       signed_t=None, direction='NwWd', **kwargs):
    """Adapt fixed evidence to the common ROI aggregation/tail contract.

    sum_t is the DIRECT signed Welch sum: +t for NwWd, -t for WdNw.
    Signs cancel; no absolute value, clipping, rank conversion or p preselection.
    Any nonfinite member in any assignment invalidates the entire sum_t ROI,
    retaining all members and draws. Fisher still accepts infinite t via ranks.
    raw_count is a p<.05 diagnostic only, never a sum_t selection rule.
    """
    methods = validate_methods(methods)
    if direction not in ('NwWd', 'WdNw'):
        raise ValueError('Unknown direction')
    # Validate the common p/subject/coverage contract using the legacy adapter.
    legacy = combine_roi(pvalues, subjects, **kwargs)
    result = {m: legacy[m] for m in methods if m != 'sum_t'}
    if 'sum_t' in methods:
        t = np.asarray(signed_t, dtype=float)
        p = np.asarray(pvalues, dtype=float)
        if t.shape != p.shape:
            raise ValueError('signed_t must match assignment rows and fixed members')
        result['sum_t'] = _combine_evidence(
            t if direction == 'NwWd' else -t, np.asarray(subjects),
            weighting='electrode_equal', min_subjects=kwargs.get('min_subjects', 5),
            min_electrodes=kwargs.get('min_electrodes', 10),
            invalid=~np.isfinite(t).all(axis=0), invalid_reason='nonfinite_signed_t',
            raw_count=int(np.sum(p[0] < kwargs.get('threshold', .05))))
    return {m: result[m] for m in methods}
