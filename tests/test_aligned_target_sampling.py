import numpy as np
import pytest
from lexical_pipeline.decoding.generalization import (
    aligned_target_indices, GeneralizationTarget, window_grid,
)
from tests.test_generalization import GeneralizationTests


def test_identity_matching_survives_reorder_and_reserves_all_matches():
    sy = np.array([0, 1, 0, 1, 0, 1])
    sid = np.array(['a1', 'b1', 'a2', 'b2', 'c1', 'd1'])
    tid = np.array(['b2', 'c1', 'a1', 'd1', 'b1'])  # a2 missing
    ty = np.array([1, 0, 0, 1, 1])
    idx, audit = aligned_target_indices(sy, sid, np.array([0, 1, 2, 3]), ty, tid, 42)
    np.testing.assert_array_equal(idx, [0, 1, 2, 4])
    assert audit == dict(matched_count=3, fallback_same_class_count=1,
                         fallback_other_class_count=0)
    assert set(tid[idx]) >= {'a1', 'b1', 'b2'}


def test_complete_match_ignores_seed_and_partial_fallback_caps_without_replacement():
    sy = np.array([0, 0, 1, 1]); sid = np.array(['a', 'b', 'c', 'd'])
    for seed in [0, 42, 91]:
        idx, audit = aligned_target_indices(sy, sid, np.array([1, 3]), sy, sid, seed)
        np.testing.assert_array_equal(idx, [1, 3]); assert audit['matched_count'] == 2
    idx, audit = aligned_target_indices(sy, sid, np.arange(4), np.array([0, 0]),
                                      np.array(['a', 'x']), 42)
    np.testing.assert_array_equal(idx, [0, 1]); assert audit['matched_count'] == 1
    idx, audit = aligned_target_indices(sy, sid, np.array([2, 3]), np.array([0, 0]),
                                      np.array(['x', 'y']), 42)
    np.testing.assert_array_equal(idx, [0, 1]); assert audit['fallback_other_class_count'] == 2


@pytest.mark.parametrize('ids,labels', [(['a', 'a'], [0, 1]), (['a', ''], [0, 1]),
                                      (['a', 'b'], [1, 0])])
def test_bad_identity_or_conflicting_label_rejected(ids, labels):
    with pytest.raises(ValueError):
        aligned_target_indices([0, 1], ['a', 'b'], np.array([0]), labels, ids, 42)


def test_aligned_observed_and_null_equal_explicit_same_rows_replay():
    fixture = GeneralizationTests(); fixture.setUp()
    ids = np.array([f'row{i}' for i in range(len(fixture.y))])
    X = fixture.X.copy() + .25
    target = GeneralizationTarget(X, fixture.y.copy(), 'row-aligned', row_ids=ids)
    both = fixture.run_decode({'Other': target, 'Repeat': fixture.targets['Repeat']},
                              source_row_ids=ids, evaluation='resolved')
    splits = [te for _, te in both['source_splits']]
    replay = GeneralizationTarget(X, fixture.y.copy(), test_indices=splits)
    old = fixture.run_decode({'Other': replay}, evaluation='resolved')
    for key in ['scores', 'baseline', 'p_values']:
        np.testing.assert_array_equal(both['targets']['Other'][key], old['targets']['Other'][key])
    np.testing.assert_array_equal(both['targets']['Other']['matched_count'], [10]*3)
    assert both['sampling_version'] == 'row-aligned-fallback-v1'
    assert both['fit_counts'] == old['fit_counts']


def test_twenty_ms_grid_tracks_requested_times_not_truncated_two_samples():
    ends, times = window_grid(160, 128, .2, .02, 1.25)
    assert len(ends) == 53
    assert set(np.diff(ends)) == {2, 3}
    assert np.max(abs(times - (.2 + np.arange(53)*.02))) <= .5/128
