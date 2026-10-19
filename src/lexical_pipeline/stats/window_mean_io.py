"""HGA-compatible HDF5 fields for mean-permutation results; callers own paths."""

import h5py
import numpy as np


def write_window_mean_stats(handle, result, times, ch_names, direction):
    """Write one directional view of a single shared two-sided test.

    Whole-window files have channel-level pvals and no temporal mask. Sliding
    files embed tested centers on a full-length axis and additionally save
    every significant center's exact support. Even kernels shift that axis by
    half a sample; source_times retains the unshifted epoch axis. Untested p-values remain NaN.
    """
    if direction not in ('NwWd', 'WdNw'):
        raise ValueError('direction must be NwWd or WdNw')
    sign = 1 if direction == 'NwWd' else -1
    common = result
    directional = result.get('inference') == 'separate-directions'
    if directional:
        result = dict(result, **result['directions'][direction])
    effect = sign * result['effect']
    mask = result['significant'] & (effect > 0)
    names = np.asarray(ch_names, dtype=object)
    if len(names) != len(effect):
        raise ValueError('Channel names do not align with statistics')
    strings = h5py.string_dtype('utf-8')
    handle.create_dataset('ch_names', data=names, dtype=strings)
    handle.create_dataset('sig_ch_names', data=names[mask.any(axis=1)], dtype=strings)
    handle.attrs.update(method=result['method'], direction=direction, tails=2,
                        significance_p_threshold=result['alpha'],
                        n_permutations=result['n_perm'], min_units=result['min_units'],
                        n_sig_channels=int(mask.any(axis=1).sum()),
                        missing_policy='complete trial-channel over requested window before unit aggregation',
                        permutation_sampling='Monte Carlo with replacement; identity allowed; plus-one p',
                        invalid_null_policy='count as infinite max statistic; never drop failed draws',
                        pvals_kind='two-sided absolute Welch t; maximum over tested centers',
                        multiplicity='within channel over centers and signs; no cross-channel/task/window/scale correction')
    if directional:
        handle.attrs.update(tails=sign, method_version=common['method_version'],
                            inference='separate-directions',
                            pvals_kind='one-sided Welch t; maximum over tested centers within this direction',
                            multiplicity='within channel over centers separately per direction; no cross-direction/channel/task/window/scale correction')
    for name, values in [('effect', effect), ('statistic', sign * result['statistic']),
                         ('n_nonword_units', result['n_positive']), ('n_word_units', result['n_negative'])]:
        handle.create_dataset(name, data=values[:, 0] if result['method'] == 'whole' else values)
    if result['method'] == 'whole':
        handle.create_dataset('pvals', data=result['pvalues'][:, 0])
    else:
        starts = result['support_start_indices']
        stops = result['support_stop_indices']
        centers = (starts + stops) // 2
        offset = (result['center_times'][0] - np.asarray(times)[centers[0]]
                  if (stops[0] - starts[0] + 1) % 2 == 0 else 0.)
        display_times = np.asarray(times) + offset
        if offset != 0:
            handle.create_dataset('source_times', data=times)
            handle.attrs['center_axis_offset_seconds'] = offset
        full_mask = np.zeros((len(names), len(times)), dtype=bool)
        full_pvalues = np.full(full_mask.shape, np.nan)
        full_mask[:, centers] = mask
        full_pvalues[:, centers] = result['pvalues']
        for name, values in [('mask', full_mask), ('pvals', full_pvalues), ('times', display_times),
                             ('window_mask', mask), ('window_pvals', result['pvalues']),
                             ('window_times', result['center_times']),
                             ('sig_window_indices', np.argwhere(mask))]:
            handle.create_dataset(name, data=values)
        handle.attrs['time_mask_semantics'] = 'tested centers only; support intervals are descriptive, not instantaneous significance'
    handle.create_dataset('support_seconds', data=np.column_stack((np.asarray(times)[result['support_start_indices']],
                                                                  np.asarray(times)[result['support_stop_indices']])))
    audit = handle.create_group('permutation_audit')
    for name in ('null_max_abs_t', 'null_valid', 'permutation_indices', 'unit_labels',
                 'trial_to_unit', 'trial_valid', 'support_start_indices', 'support_stop_indices',
                 'null_t_mean', 'null_t_sd', 'null_t_count'):
        audit.create_dataset(name, data=result[name], compression='gzip')
    for name in ('unit_ids', 'unit_blocks'):
        audit.create_dataset(name, data=np.asarray(result[name], dtype=str).astype(object), dtype=strings)
    audit.create_dataset('n_valid_permutations', data=result['null_valid'].sum(axis=0))
    if directional:
        audit.create_dataset('null_max_t', data=result['null_max_t'], compression='gzip')
        audit.attrs['null_max_t_direction'] = direction
        audit.attrs['null_max_abs_t_role'] = 'shared two-sided diagnostic only; not used for directional inference'
    audit.attrs['statistic_direction'] = 'group 1 minus group 0 (Nonword minus Word), shared by both files'
    return list(names[mask.any(axis=1)])
