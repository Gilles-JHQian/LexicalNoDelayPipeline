"""Dataset-independent artifact contract for the established ROI computation.

This module validates identity/layout only. Numerical inference stays in
roi_contrast/window_mean; source acceptance and output ownership stay in drivers.
"""
from itertools import product
from .roi_contrast import validate_methods

SCHEMA = 'directional-roi-v1'
HEMISPHERE_SCHEMA = 'directional-roi-hemispheres-v1'
FAMILY = ['method', 'reference', 'task', 'window', 'direction']


def validate_config(config, *, hemispheres=False):
    """Accept the common protocol and read-only historical dataset schemas."""
    suffix = 'directional-roi-hemispheres-v1' if hemispheres else SCHEMA
    if config['schema'] not in {suffix, 'up-' + suffix, 'nd-' + suffix}:
        raise ValueError('Unsupported ROI artifact schema')
    if config['schema'] == suffix and not config.get('dataset'):
        raise ValueError('Common ROI schema requires explicit dataset identity')
    if config.get('fisher_weighting', 'subject_equal') not in ('subject_equal', 'electrode_equal'):
        raise ValueError('Unknown Fisher weighting')
    validate_methods(config.get('methods', ['method1', 'method3']))
    tokens, labels = config['canonical']['tokens'], config['canonical']['labels']
    if (not tokens or len(tokens) != len(set(tokens)) or len(tokens) != len(labels)
            or set(labels) != {'Word', 'Nonword'}):
        raise ValueError('Invalid canonical token/label identity')
    if config['bh_family'] != FAMILY:
        raise ValueError('Changed ROI multiplicity family')
    expected = set(product(config['subjects'], config['references'], config['tasks']))
    actual = [(g['subject'], g['reference'], g['task']) for g in config['groups']]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError('Incomplete or duplicate ROI extraction groups')
    if hemispheres and (config['hemispheres'] != ['L', 'R']
                        or config['hypothesis_key'] != FAMILY + ['roi', 'hemi']):
        raise ValueError('Changed hemisphere hypothesis contract')
    return config


def expected_artifacts(config, *, hemispheres=False):
    """Required products; dataset size never changes their naming convention."""
    validate_config(config, hemispheres=hemispheres)
    paths = ['meta/config.json', 'meta/computation.json', 'meta/validation.json',
             'meta/membership.csv.gz', 'meta/summary_by_family.csv', 'README.md']
    if not hemispheres:
        paths += ['meta/assignments.npy', 'meta/anatomy.csv', 'meta/source_cells.csv',
                  'meta/electrode_p_raw.csv.gz', 'meta/exchangeability_audit.json',
                  'meta/null_diagnostics.json']
        paths += [f'cache/{i:03d}/complete.json' for i in range(len(config['groups']))]
        paths += [f'cache/{i:03d}/{window}.npz'
                  for i in range(len(config['groups'])) for window in config['windows']]
    for method in config.get('methods', ['method1', 'method3']):
        paths += [f'{method}/meta/{name}.csv' for name in ['roi_p_raw', 'roi_bh']]
    for reference, task, window in product(config['references'], config['tasks'], config['windows']):
        stem = f'null/ref-{reference}_task-{task}_window-{window}'
        paths += [stem + '.h5', stem + '_membership.csv']
    return paths
