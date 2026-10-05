import pytest

from lexical_pipeline.stats.phase_windows import resolve_phase_windows


def test_legacy_order_and_source_identity():
    specs = resolve_phase_windows({'A': (0, .75), 'B': (-.5, .5)}, ['B', 'A'])
    assert [(s.input_phase, s.output_phase, s.window) for s in specs] == [
        ('B', 'B', (-.5, .5)), ('A', 'A', (0, .75))]


def test_shared_source_independent_output_and_resume_filter():
    mapping = {'Pre': {'input_phase': 'Offset', 'window': [-.5, 0]},
               'Post': {'input_phase': 'Offset', 'window': [0, .5]}}
    specs = resolve_phase_windows(mapping, ['Offset'])
    assert [s.output_phase for s in specs] == ['Pre', 'Post']
    assert resolve_phase_windows(mapping, output_phases=['Post']) == (specs[1],)
    assert mapping['Pre']['window'] == [-.5, 0]
    with pytest.raises(ValueError):
        resolve_phase_windows(mapping, ['Pre'])


@pytest.mark.parametrize('mapping', [{}, {'../A': (0, 1)}, {'A': (1, 0)},
    {'A': (0, float('nan'))}, {'A': [0, 1, 2]},
    {'A': {'input_phase': 'X', 'window': [0, 1], 'typo': True}}])
def test_reject_invalid_mapping(mapping):
    with pytest.raises(ValueError):
        resolve_phase_windows(mapping)


def test_reject_unknown_and_duplicate_output_selection():
    for selected in (['missing'], ['A', 'A'], []):
        with pytest.raises(ValueError):
            resolve_phase_windows({'A': (0, 1)}, output_phases=selected)
