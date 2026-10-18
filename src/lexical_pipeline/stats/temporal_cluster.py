"""Replayable, unequal-n temporal cluster-size permutation inference.

Labels are exchanged on fixed, label-blind support. Point ranks use the same
observed-plus-Monte-Carlo ensemble for every row; clusters never include the
background or connect opposite signs. There is no cross-channel correction.
"""

import numpy as np

from .permutation import within_group_permutation_indices
from .window_mean import aggregate_units, _welch
from .window_response import window_trial_means

METHOD_VERSION = 'temporal_cluster_v1'
DIRECTIONAL_METHOD_VERSION = 'temporal_cluster_directional_v2'


def _point_ranks(statistics, tails):
    """Inclusive, row-symmetric empirical ranks, with conservative failed refs."""
    values = (np.abs(statistics) if tails == 2 else tails * statistics)
    ranks = np.full(values.shape, np.nan)
    for column in range(values.shape[1]):
        target = values[:, column]
        valid = ~np.isnan(target)
        reference = np.sort(np.where(valid, target, np.inf))
        threshold = target.copy()
        finite = np.isfinite(target)
        with np.errstate(over='ignore'):
            threshold[finite] = np.maximum(target[finite]
                - 100 * np.finfo(float).eps * np.abs(target[finite]), -np.finfo(float).max)
        ranks[valid, column] = (len(target) - np.searchsorted(
            reference, threshold[valid], side='left')) / len(target)
    return ranks


def _clusters(statistic, pvalues, threshold, tails):
    """Return positive IDs and sizes; IDs are not signed and zero is background."""
    selected = (pvalues <= threshold) & ~np.isnan(statistic)
    if tails != 2:
        selected &= tails * statistic > 0
    signs = np.where(selected, np.sign(statistic), 0)
    starts = (signs != 0) & np.r_[True, signs[1:] != signs[:-1]]
    labels = np.cumsum(starts, dtype=np.int64) * (signs != 0)
    return labels, np.bincount(labels)[1:].tolist()


def _safe_welch(membership, values, finite, centered, squared, min_units):
    """Reuse the stable Welch implementation; only true separated constants inf."""
    with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
        statistic, effect, positive, negative = _welch(
            membership, centered, finite.astype(float), squared, min_units)
    enough = (positive >= min_units) & (negative >= min_units)
    # Repeated floating means can leave a tiny artificial variance even for
    # exact constants. Two constant groups imply at most two pooled values;
    # detect this exactly on uncentered unit values, without a tolerance.
    low = np.min(np.where(finite, values, np.inf), axis=0, initial=np.inf)
    high = np.max(np.where(finite, values, -np.inf), axis=0, initial=-np.inf)
    candidates = np.flatnonzero(finite.any(axis=0) & np.all(
        ~finite | (values == low) | (values == high), axis=0))
    constant = np.zeros(statistic.shape, dtype=bool)
    if len(candidates):
        high_member = (finite[:, candidates] & (values[:, candidates] == high[candidates])).astype(float)
        plus_high = membership @ high_member
        minus_high = high_member.sum(axis=0) - plus_high
        both_constant = (enough[:, candidates]
            & ((plus_high == 0) | (plus_high == positive[:, candidates]))
            & ((minus_high == 0) | (minus_high == negative[:, candidates])))
        delta = (np.where(plus_high > 0, high[candidates], low[candidates])
                 - np.where(minus_high > 0, high[candidates], low[candidates]))
        exact_t = np.where(delta == 0, 0., np.copysign(np.inf, delta))
        statistic[:, candidates] = np.where(both_constant, exact_t, statistic[:, candidates])
        effect[:, candidates] = np.where(both_constant, delta, effect[:, candidates])
        constant[:, candidates] = both_constant
    statistic[~np.isfinite(statistic) & ~constant] = np.nan
    statistic[~enough] = np.nan
    effect[~enough] = np.nan
    return statistic, effect, positive, negative


def _null_moments(draws):
    """Finite-only moments with explicit invalid and signed-infinity counts."""
    finite = np.isfinite(draws)
    count = finite.sum(axis=0)
    scale = np.max(np.where(finite, np.abs(draws), 0), axis=0, initial=0)
    scale = np.where(scale > 0, scale, 1)
    normalized = np.where(finite, draws, 0) / scale
    mean = np.divide(normalized.sum(axis=0), count,
                     out=np.full(count.shape, np.nan), where=count > 0)
    residual = np.where(finite, normalized - mean, 0)
    variance = np.divide((residual * residual).sum(axis=0), count - 1,
                         out=np.full(count.shape, np.nan), where=count > 1)
    with np.errstate(over='ignore', invalid='ignore'):
        return (mean * scale, np.sqrt(variance) * scale, count,
                np.isnan(draws).sum(axis=0), np.isposinf(draws).sum(axis=0),
                np.isneginf(draws).sum(axis=0))


def _scale_trials(selected, supported):
    """Label-blind stable translation/scale, with explicit precision failures."""
    anchor = np.min(np.where(supported, selected, np.inf), axis=0, initial=np.inf)
    anchor = np.where(np.isfinite(anchor), anchor, 0)
    safe = np.where(supported, selected, anchor)
    with np.errstate(over='ignore', invalid='ignore'):
        shifted = safe - anchor
    half = np.any(~np.isfinite(shifted), axis=0)
    # Only overflowing differences need halving; preserve ordinary close offsets.
    shifted = np.where(half[None], safe * .5 - anchor * .5, shifted)
    scale = np.max(np.abs(shifted), axis=0, initial=0)
    scale = np.where(scale > 0, scale, 1)
    with np.errstate(under='ignore'):
        scaled = shifted / scale
    invalid = np.any(supported & (shifted != 0) & (scaled == 0), axis=0)
    # Distinct raw values must not collapse into false constants after scaling.
    # Channel-sized sorting bounds scratch memory independently of channel count.
    for channel in range(selected.shape[1]):
        order = np.argsort(np.where(supported[:, channel], selected[:, channel], np.inf), axis=0)
        original = np.take_along_axis(selected[:, channel], order, axis=0)
        transformed = np.take_along_axis(scaled[:, channel], order, axis=0)
        valid = np.take_along_axis(supported[:, channel], order, axis=0)
        invalid[channel] |= np.any(valid[1:] & valid[:-1]
            & (original[1:] != original[:-1]) & (transformed[1:] == transformed[:-1]), axis=0)
    return np.where(supported, scaled, np.nan), scale, np.where(half, 2., 1.), invalid


def apply_temporal_trial_support(data, trial_valid):
    """Copy trial/channel/time samples onto fixed formal-window trial support.

    ``trial_valid`` is a boolean trial/channel mask determined from complete
    finite formal-window samples (for example the inference result's mask).
    Excluded trial/channel cells remain NaN throughout the supplied time axis.
    If any retained trial is nonfinite at a channel/time sample, all trials at
    that channel/time become NaN; changing outside support cannot change weights.
    No labels, balancing, interpolation or value scaling are used.
    """
    values = np.asarray(data, dtype=float)
    valid = np.asarray(trial_valid)
    if values.ndim != 3 or valid.shape != values.shape[:2] or valid.dtype.kind != 'b':
        raise ValueError('Expected trial/channel/time data and boolean trial/channel support')
    finite = np.isfinite(values)
    complete = np.all(~valid[..., None] | finite, axis=0)
    return np.where(valid[..., None] & finite & complete[None], values, np.nan)


def temporal_cluster_permutation(data, times, labels, window, *, unit_ids=None,
                                 blocks=None, n_perm=5000, min_units=2, alpha=.05,
                                 cluster_forming_alpha=.05, extent_alpha=None,
                                 tails=2, permutation_indices=None,
                                 permutation_batch=128, channel_batch=8,
                                 descriptive_extent=False, _shared_directions=False):
    """Cluster-size test of group 1 minus group 0 on an inclusive formal window.

    Trial-channel eligibility requires every formal sample to be finite, before
    labels are permuted. Optional repeated units receive equal weight after
    averaging their eligible trials. All draws are independent Monte Carlo
    permutations (identity allowed); supplied maps replay this same convention.
    Descriptive extent uses exactly the formal support and maps and never alters
    formal significance. See ``docs/temporal_cluster.md`` for statistical limits.
    """
    for name, value in [('n_perm', n_perm), ('min_units', min_units),
                        ('permutation_batch', permutation_batch), ('channel_batch', channel_batch)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if extent_alpha is None:
        extent_alpha = cluster_forming_alpha
    if (min_units < 2 or tails not in (-1, 1, 2)
            or not all(np.isfinite(a) and 0 < a < 1
                       for a in (alpha, cluster_forming_alpha, extent_alpha))):
        raise ValueError('Require min_units >= 2, valid tails, and probabilities in (0, 1)')
    x = np.asarray(data, dtype=float)
    t = np.asarray(times, dtype=float)
    y = np.asarray(labels)
    if x.ndim != 3 or y.shape != (len(x),) or not np.isin(y, [0, 1]).all():
        raise ValueError('Expected trial x channel x time data and binary labels')
    # The established helper owns sampled-window validation and complete support.
    _, counts, indices = window_trial_means(np.where(np.isfinite(x), 0., np.nan), t, window)
    if not np.allclose(np.diff(t), np.diff(t)[0], rtol=1e-7, atol=1e-12):
        raise ValueError('Temporal clusters require uniformly sampled times')
    trial_valid = counts == len(indices)
    sample_indices = np.arange(len(t)) if descriptive_extent else indices
    selected = apply_temporal_trial_support(x[..., sample_indices], trial_valid)
    supported = np.isfinite(selected)
    scaled, scale, scale_factor, numerical_invalid = _scale_trials(selected, supported)
    if len(x):
        values, unit_labels, units, inverse, unit_blocks = aggregate_units(scaled, y, unit_ids, blocks)
    else:
        for name, supplied in [('unit_ids', unit_ids), ('blocks', blocks)]:
            if supplied is not None and np.asarray(supplied).shape != (0,):
                raise ValueError(f'{name} must have one entry per trial')
        units = np.asarray(unit_ids) if unit_ids is not None else np.arange(0)
        unit_blocks = np.asarray(blocks) if blocks is not None else np.zeros(0, dtype=int)
        inverse = np.zeros(0, dtype=int)
        unit_labels = np.zeros(0, dtype=bool)
        values = np.empty((0, x.shape[1], len(sample_indices)))
    for name, array in [('unit IDs', units), ('blocks', unit_blocks)]:
        if array.dtype.kind in 'fc' and not np.isfinite(array).all():
            raise ValueError(f'Nonfinite {name}')
    n_units, n_channels, n_samples = values.shape
    if permutation_indices is None:
        mappings = (within_group_permutation_indices(unit_blocks, n_perm, exclude_identity=False)
                    if n_units else np.empty((n_perm, 0), dtype=np.int64))
    else:
        mappings = np.asarray(permutation_indices)
        if (mappings.shape != (n_perm, n_units) or mappings.dtype.kind not in 'iu'
                or not np.all(np.sort(mappings, axis=1) == np.arange(n_units))):
            raise ValueError('Invalid permutation mappings')
        if not np.all(unit_blocks[mappings] == unit_blocks):
            raise ValueError('Permutation mappings cross exchangeability blocks')
        mappings = mappings.copy()
    shape = (n_channels, len(t))
    result = {key: np.full(shape, np.nan) for key in
              ('statistic', 'effect', 'point_pvalues', 'cluster_pvalues', 'null_t_mean', 'null_t_sd')}
    for key in ('n_positive', 'n_negative', 'cluster_labels', 'null_t_count',
                'null_invalid_count', 'null_posinf_count', 'null_neginf_count'):
        result[key] = np.zeros(shape, dtype=np.int64)
    result.update(strict_mask=np.zeros(shape, dtype=bool), extent_mask=np.zeros(shape, dtype=bool),
                  null_max_size=np.zeros((n_perm, n_channels), dtype=np.int64),
                  null_valid=np.zeros((n_perm, n_channels), dtype=bool),
                  observed_valid=np.zeros(n_channels, dtype=bool),
                  invalid_reason=np.full(n_channels, '', dtype='<U64'))
    results = {tail: {key: value.copy() for key, value in result.items()}
               for tail in ((1, -1) if _shared_directions else (tails,))}
    formal = np.searchsorted(sample_indices, indices)
    unit_valid = np.all(np.isfinite(values[..., formal]), axis=-1)
    for first in range(0, n_channels, channel_batch):
        last = min(first + channel_batch, n_channels)
        width = last - first
        raw = values[:, first:last].reshape(n_units, width * n_samples)
        finite = np.isfinite(raw)
        offset = np.divide(np.where(finite, raw, 0).sum(axis=0), finite.sum(axis=0),
                           out=np.zeros(raw.shape[1]), where=finite.sum(axis=0) > 0)
        centered = np.where(finite, raw - offset, 0)
        squared = centered * centered
        ensemble = np.empty((n_perm + 1, width, n_samples))
        observed, delta, positive, negative = _safe_welch(
            unit_labels[None].astype(float), raw, finite, centered, squared, min_units)
        bad_features = numerical_invalid[first:last].reshape(-1)
        observed[:, bad_features] = np.nan
        delta[:, bad_features] = np.nan
        ensemble[0] = observed.reshape(width, n_samples)
        for directional_result in results.values():
            for key, array in [('statistic', observed), ('n_positive', positive), ('n_negative', negative)]:
                directional_result[key][first:last, sample_indices] = array.reshape(width, n_samples)
            with np.errstate(over='ignore', invalid='ignore'):
                directional_result['effect'][first:last, sample_indices] = (delta.reshape(width, n_samples)
                    * scale[first:last] * scale_factor[first:last])
        for start in range(0, n_perm, permutation_batch):
            stop = min(start + permutation_batch, n_perm)
            weights = unit_labels[mappings[start:stop]].astype(float)
            shuffled = _safe_welch(weights, raw, finite, centered, squared, min_units)[0]
            shuffled[:, bad_features] = np.nan
            ensemble[start + 1:stop + 1] = shuffled.reshape(stop - start, width, n_samples)
        moments = _null_moments(ensemble[1:])
        for tail, result in results.items():
            for key, array in zip(('null_t_mean', 'null_t_sd', 'null_t_count', 'null_invalid_count',
                                   'null_posinf_count', 'null_neginf_count'), moments):
                result[key][first:last, sample_indices] = array
            for local, channel in enumerate(range(first, last)):
                trajectories = ensemble[:, local]
                ranks = _point_ranks(trajectories, tail)
                result['point_pvalues'][channel, sample_indices] = ranks[0]
                valid_rows = ~np.isnan(trajectories[:, formal]).any(axis=1)
                result['observed_valid'][channel] = valid_rows[0]
                result['null_valid'][:, channel] = valid_rows[1:]
                observed_labels = None
                observed_sizes = None
                for row in range(n_perm + 1):
                    labels_row, sizes = _clusters(trajectories[row, formal], ranks[row, formal],
                                                  cluster_forming_alpha, tail)
                    if row:
                        result['null_max_size'][row - 1, channel] = max(sizes, default=0) if valid_rows[row] else len(indices)
                    else:
                        observed_labels, observed_sizes = labels_row, sizes
                if not valid_rows[0]:
                    positive = result['n_positive'][channel, indices]
                    negative = result['n_negative'][channel, indices]
                    result['invalid_reason'][channel] = ('insufficient_units' if np.any(
                        (positive < min_units) | (negative < min_units)) else 'numerical_invalid')
                    continue
                result['cluster_labels'][channel, indices] = observed_labels
                result['cluster_pvalues'][channel, indices] = 1.
                for cluster, size in enumerate(observed_sizes, 1):
                    pvalue = (1 + np.count_nonzero(result['null_max_size'][:, channel] >= size)) / (n_perm + 1)
                    members = observed_labels == cluster
                    result['cluster_pvalues'][channel, indices[members]] = pvalue
                    result['strict_mask'][channel, indices[members]] = pvalue <= alpha
                if descriptive_extent:
                    for edge, direction in ((indices[0], -1), (indices[-1], 1)):
                        if not result['strict_mask'][channel, edge]:
                            continue
                        sign = np.sign(result['statistic'][channel, edge])
                        outside = edge + direction
                        while (0 <= outside < len(t) and result['point_pvalues'][channel, outside] <= extent_alpha
                               and np.sign(result['statistic'][channel, outside]) == sign):
                            result['extent_mask'][channel, outside] = True
                            outside += direction
    for tail, result in results.items():
        result.update(method_version=METHOD_VERSION, window_indices=indices, permutation_indices=mappings,
                      unit_ids=units, unit_labels=unit_labels, unit_blocks=unit_blocks, trial_to_unit=inverse,
                      trial_valid=trial_valid, unit_valid=unit_valid, n_perm=n_perm, min_units=min_units,
                      alpha=alpha, cluster_forming_alpha=cluster_forming_alpha, extent_alpha=extent_alpha,
                      tails=tail, window=tuple(map(float, window)), descriptive_extent=bool(descriptive_extent))
    if _shared_directions:
        return dict(method_version=DIRECTIONAL_METHOD_VERSION,
                    directions={'NwWd': results[1], 'WdNw': results[-1]},
                    trial_valid=trial_valid, permutation_indices=mappings,
                    multiplicity='time within each direction separately; no correction across directions')
    return results[tails]


def directional_temporal_cluster_permutation(data, times, labels, window, **kwargs):
    """Two one-sided cluster tests sharing support, mappings and Welch computation.

    Each direction independently uses its own point ranks and maximum-cluster
    null. Defaults are point/cluster alpha=.05 per direction. This is not a
    joint two-sided alpha=.05 test. Existing single/two-sided API is unchanged.
    """
    if 'tails' in kwargs or '_shared_directions' in kwargs:
        raise ValueError('Directional inference fixes tails to the two separate one-sided tests')
    return temporal_cluster_permutation(data, times, labels, window,
                                        _shared_directions=True, **kwargs)
