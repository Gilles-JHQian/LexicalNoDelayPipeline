"""Two-sided, unequal-group Welch permutation tests of temporal means."""

import numpy as np

from .permutation import within_group_permutation_indices
from .window_response import window_trial_means


def temporal_means(data, times, window, *, width_samples=None, step_samples=1):
    """Return trial means and exact support; require complete trial-channel windows.

    A missing sample anywhere in the requested window excludes that trial-channel
    from every center. Sliding windows use rectangular kernels and valid support. Odd kernels have
    sample-aligned centers; even kernels have half-sample centers. No padding, interpolation, or extent growth occurs.
    """
    data = np.asarray(data, dtype=np.float64)
    whole, counts, indices = window_trial_means(data, times, window)
    if not isinstance(step_samples, (int, np.integer)) or step_samples < 1:
        raise ValueError('step_samples must be a positive integer')
    valid = counts == len(indices)
    if width_samples is None:
        if step_samples != 1:
            raise ValueError('Whole-window means do not take a sliding step')
        return whole[..., None], indices[[0]], indices[[-1]], valid
    if (not isinstance(width_samples, (int, np.integer)) or width_samples < 1
            or width_samples > len(indices)):
        raise ValueError('width_samples must be positive and fit the window')
    times = np.asarray(times, dtype=float)
    if not np.allclose(np.diff(times), np.diff(times)[0], rtol=1e-7, atol=1e-12):
        raise ValueError('Sliding means require uniformly sampled times')
    selected = np.where(valid[..., None], data[..., indices], 0)
    cumulative = np.concatenate((np.zeros((*selected.shape[:-1], 1)),
                                 np.cumsum(selected, axis=-1)), axis=-1)
    starts = np.arange(0, len(indices) - width_samples + 1, step_samples)
    means = (cumulative[..., starts + width_samples] - cumulative[..., starts]) / width_samples
    means[~valid] = np.nan
    return means, indices[starts], indices[starts + width_samples - 1], valid


def aggregate_units(values, labels, unit_ids=None, blocks=None):
    """Equal-weight unit means; each unit must have one label and one block.

    Repeated tokens should use the same unit ID. With no IDs every trial is an
    independent unit. Missing units remain explicit, never resampled or imputed.
    """
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels)
    if (values.ndim != 3 or labels.shape != (len(values),)
            or not np.isin(labels, [0, 1]).all() or np.isinf(values).any()):
        raise ValueError('Expected trial x channel x center values and binary labels')
    if len(values) == 0:
        raise ValueError('No trials supplied')
    identities = np.arange(len(values)) if unit_ids is None else np.asarray(unit_ids)
    block_ids = np.zeros(len(values), dtype=int) if blocks is None else np.asarray(blocks)
    if identities.shape != labels.shape or block_ids.shape != labels.shape:
        raise ValueError('Unit IDs and blocks must have one entry per trial')
    units, inverse = np.unique(identities, return_inverse=True)
    result = np.full((len(units), *values.shape[1:]), np.nan)
    unit_labels = np.empty(len(units), dtype=bool)
    unit_blocks = []
    for index in range(len(units)):
        members = inverse == index
        if len(np.unique(labels[members])) != 1 or len(np.unique(block_ids[members])) != 1:
            raise ValueError('Each unit must have a single label and exchangeability block')
        unit_labels[index] = labels[members][0]
        unit_blocks.append(block_ids[members][0])
        finite = np.isfinite(values[members])
        count = finite.sum(axis=0)
        np.divide(np.where(finite, values[members], 0).sum(axis=0), count,
                  out=result[index], where=count > 0)
    return result, unit_labels, units, inverse, np.asarray(unit_blocks)


def _welch(membership, values, finite, squared, min_units):
    summaries = []
    for weights in (membership, 1 - membership):
        count = weights @ finite
        total = weights @ values
        square = weights @ squared
        with np.errstate(divide='ignore', invalid='ignore'):
            mean = total / count
            residual = np.maximum(square - total * mean, 0)
        unstable = (count >= 2) & (residual <= 1e-6 * np.abs(square))
        for row in np.flatnonzero(unstable.any(axis=1)):
            features = np.flatnonzero(unstable[row])
            members = weights[row] > 0
            selected = values[members][:, features]
            supported = finite[members][:, features] > 0
            residual[row, features] = np.where(
                supported, (selected - mean[row, features]) ** 2, 0).sum(axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            variance = residual / (count - 1)
        summaries.append((count, mean, variance))
    count_positive, mean_positive, variance_positive = summaries[0]
    count_negative, mean_negative, variance_negative = summaries[1]
    effect = mean_positive - mean_negative
    with np.errstate(divide='ignore', invalid='ignore'):
        denominator = np.sqrt(variance_positive / count_positive + variance_negative / count_negative)
        statistic = effect / denominator
    statistic = np.where((denominator == 0) & (effect == 0), 0, statistic)
    valid = (count_positive >= min_units) & (count_negative >= min_units)
    return np.where(valid, statistic, np.nan), effect, count_positive, count_negative


def window_mean_permutation(data, times, labels, window, *, unit_ids=None,
                            blocks=None, width_samples=None, step_samples=1,
                            n_perm=5000, min_units=2, alpha=.05,
                            permutation_indices=None, permutation_batch=128,
                            channel_batch=16, inference="two-sided"):
    """Test group 1 minus group 0, with max-|Welch t| across sliding centers.

    Labels are permuted once per unit across the entire trajectory, optionally
    within blocks. Monte Carlo draws include identity and use (r+1)/(B+1).
    Explicit maps replay the same Monte Carlo test, not an exact-enumeration test.
    Invalid null statistics count conservatively as infinite maxima. No correction
    across electrodes, tasks, windows or scales is performed. Returned mappings,
    null maxima, counts and QC identities must be retained by the caller.
    """
    if inference not in ('two-sided', 'separate-directions'):
        raise ValueError('Unknown inference policy')
    directional = inference == 'separate-directions'
    for name, value in [('n_perm', n_perm), ('min_units', min_units),
                        ('permutation_batch', permutation_batch), ('channel_batch', channel_batch)]:
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if min_units < 2 or not 0 < alpha < 1:
        raise ValueError('Require min_units >= 2 and 0 < alpha < 1')
    means, starts, stops, trial_valid = temporal_means(
        data, times, window, width_samples=width_samples, step_samples=step_samples)
    values, unit_labels, units, inverse, unit_blocks = aggregate_units(means, labels, unit_ids, blocks)
    if permutation_indices is None:
        mappings = within_group_permutation_indices(unit_blocks, n_perm, exclude_identity=False)
    else:
        mappings = np.asarray(permutation_indices)
        if (mappings.shape != (n_perm, len(units)) or mappings.dtype.kind not in 'iu'
                or not np.all(np.sort(mappings, axis=1) == np.arange(len(units)))):
            raise ValueError('Invalid permutation mappings')
        if not np.all(unit_blocks[mappings] == unit_blocks):
            raise ValueError('Permutation mappings cross exchangeability blocks')
    n_units, n_channels, n_centers = values.shape
    observed = np.full((n_channels, n_centers), np.nan)
    effect = observed.copy()
    pvalues = observed.copy()
    count_positive = np.zeros_like(observed, dtype=int)
    count_negative = np.zeros_like(observed, dtype=int)
    null_max = np.full((n_perm, n_channels), np.nan)
    directional_null = {name: np.full_like(null_max, np.nan)
                        for name in ('NwWd', 'WdNw')} if directional else {}
    directional_p = {name: observed.copy() for name in directional_null}
    null_valid = np.zeros((n_perm, n_channels), dtype=bool)
    null_t_mean = observed.copy()
    null_t_sd = observed.copy()
    null_t_count = np.zeros_like(observed, dtype=int)
    for first_channel in range(0, n_channels, channel_batch):
        last_channel = min(first_channel + channel_batch, n_channels)
        selected = values[:, first_channel:last_channel].reshape(n_units, -1)
        finite = np.isfinite(selected)
        offset = np.divide(np.where(finite, selected, 0).sum(axis=0), finite.sum(axis=0),
                           out=np.zeros(selected.shape[1]), where=finite.sum(axis=0) > 0)
        centered = np.where(finite, selected - offset, 0)
        squared = centered * centered
        finite = finite.astype(float)
        chunk_shape = (last_channel - first_channel, n_centers)
        statistic, delta, positive, negative = _welch(
            unit_labels[None].astype(float), centered, finite, squared, min_units)
        observed[first_channel:last_channel] = statistic.reshape(chunk_shape)
        effect[first_channel:last_channel] = delta.reshape(chunk_shape)
        count_positive[first_channel:last_channel] = positive.reshape(chunk_shape).astype(int)
        count_negative[first_channel:last_channel] = negative.reshape(chunk_shape).astype(int)
        null_total = np.zeros(chunk_shape)
        null_square = np.zeros(chunk_shape)
        null_count = np.zeros(chunk_shape, dtype=int)
        for first_perm in range(0, n_perm, permutation_batch):
            last_perm = min(first_perm + permutation_batch, n_perm)
            weights = unit_labels[mappings[first_perm:last_perm]].astype(float)
            shuffled = _welch(weights, centered, finite, squared, min_units)[0]
            shuffled = shuffled.reshape(last_perm - first_perm, *chunk_shape)
            valid = ~np.isnan(shuffled).any(axis=-1)
            maximum = np.max(np.where(np.isnan(shuffled), np.inf, np.abs(shuffled)), axis=-1)
            null_max[first_perm:last_perm, first_channel:last_channel] = maximum
            for name, sign in (('NwWd', 1), ('WdNw', -1)):
                if directional:
                    directional_null[name][first_perm:last_perm, first_channel:last_channel] = np.max(
                        np.where(np.isnan(shuffled), np.inf, sign * shuffled), axis=-1)
            null_valid[first_perm:last_perm, first_channel:last_channel] = valid
            finite_null = np.isfinite(shuffled)
            safe_null = np.where(finite_null, shuffled, 0)
            null_total += safe_null.sum(axis=0)
            null_square += (safe_null * safe_null).sum(axis=0)
            null_count += finite_null.sum(axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            null_t_mean[first_channel:last_channel] = null_total / null_count
            null_t_sd[first_channel:last_channel] = np.sqrt(np.maximum(
                null_square - null_total * null_total / null_count, 0) / (null_count - 1))
        null_t_count[first_channel:last_channel] = null_count
        target = np.abs(statistic.reshape(chunk_shape))
        exceedances = np.zeros(chunk_shape, dtype=int)
        for first_perm in range(0, n_perm, permutation_batch):
            draws = null_max[first_perm:first_perm + permutation_batch, first_channel:last_channel, None]
            exceedances += ((draws >= target) | np.isclose(draws, target, rtol=1e-12, atol=0)).sum(axis=0)
        pvalues[first_channel:last_channel] = np.where(np.isnan(target), np.nan, (exceedances + 1) / (n_perm + 1))
        for name, null_draws in directional_null.items():
            target = statistic.reshape(chunk_shape) * (1 if name == 'NwWd' else -1)
            exceedances = np.zeros(chunk_shape, dtype=int)
            for first_perm in range(0, n_perm, permutation_batch):
                draws = null_draws[first_perm:first_perm + permutation_batch, first_channel:last_channel, None]
                exceedances += ((draws >= target) | np.isclose(draws, target, rtol=1e-12, atol=0)).sum(axis=0)
            directional_p[name][first_channel:last_channel] = np.where(
                np.isnan(target), np.nan, (exceedances + 1) / (n_perm + 1))
    result = dict(method='whole' if width_samples is None else 'sliding',
                statistic=observed, effect=effect, pvalues=pvalues,
                significant=pvalues <= alpha, n_positive=count_positive, n_negative=count_negative,
                null_max_abs_t=null_max, null_valid=null_valid, permutation_indices=mappings,
                null_t_mean=null_t_mean, null_t_sd=null_t_sd, null_t_count=null_t_count,
                unit_ids=units, unit_labels=unit_labels, unit_blocks=unit_blocks,
                trial_to_unit=inverse, trial_valid=trial_valid,
                support_start_indices=starts, support_stop_indices=stops,
                center_times=(np.asarray(times)[starts] + np.asarray(times)[stops]) / 2,
                alpha=alpha, n_perm=n_perm, min_units=min_units)

    result['inference'] = inference
    result['method_version'] = ('window_mean_directional_v2' if directional else 'window_mean_v1')
    if directional:
        result['directions'] = {
            name: dict(pvalues=directional_p[name], significant=directional_p[name] <= alpha,
                       null_max_t=directional_null[name], tails=1 if name == 'NwWd' else -1)
            for name in directional_null}
    return result


def assigned_welch(values, assignments, *, min_units=2, batch_size=256):
    """Evaluate explicit canonical label rows using the established Welch kernel.

    Return statistic/effect/count arrays of shape (assignments, features).
    Fixed missingness is retained; each assignment recomputes both valid counts.
    Infinite signed t from nonzero constant differences is valid; 0/0 is t=0.
    Insufficient support produces NaN. No assignment or feature is dropped.
    """
    values = np.asarray(values, dtype=float)
    plan = np.asarray(assignments)
    if (values.ndim != 2 or np.isinf(values).any() or plan.ndim != 2
            or plan.shape[1] != len(values) or len(plan) < 2
            or not np.isin(plan, [0, 1]).all()
            or not np.all(plan.sum(axis=1) == plan[0].sum())
            or not 0 < plan[0].sum() < len(values)):
        raise ValueError('Require token x feature values and fixed-size binary assignments')
    if (not isinstance(min_units, (int, np.integer)) or min_units < 2
            or not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
        raise ValueError('Require integer min_units >= 2 and batch_size >= 1')
    finite = np.isfinite(values)
    offset = np.divide(np.where(finite, values, 0).sum(axis=0), finite.sum(axis=0),
                       out=np.zeros(values.shape[1]), where=finite.sum(axis=0) > 0)
    centered = np.where(finite, values - offset, 0)
    outputs = [np.empty((len(plan), values.shape[1])) for _ in range(4)]
    for start in range(0, len(plan), batch_size):
        stop = min(start + batch_size, len(plan))
        result = _welch(plan[start:stop].astype(float), centered,
                        finite.astype(float), centered ** 2, min_units)
        for output, chunk in zip(outputs, result):
            output[start:stop] = chunk
    return dict(zip(('statistic', 'effect', 'n_positive', 'n_negative'), outputs))
