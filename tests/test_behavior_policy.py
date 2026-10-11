"""JIA-224: independent task and pre-Cue baseline selection."""
import numpy as np
import pandas as pd
import pytest
from lexical_pipeline.behavior import (response_valid_mask, clean_baseline_mask,
    clean_baseline_epochs, require_trial_policy, NOISY_BASELINE_POLICY)

TAGS = [["CORRECT"], ["NOISY_BSL"], ["CORRECT", "NOISY_BSL"],
        ["RESP_ERR"], ["NOISY_BSL", "EARLY_RESP"], ["LATE_RESP"],
        ["CORRECT", "RESP_ERR"]]


def test_task_and_baseline_are_independent():
    assert response_valid_mask(TAGS).tolist() == [1, 1, 1, 0, 0, 0, 0]
    assert clean_baseline_mask(TAGS).tolist() == [1, 0, 0, 1, 0, 1, 1]
    for representation in (["NOISY_BSL", "CORRECT/NOISY_BSL", "['RESP_ERR', 'NOISY_BSL']"],
                           [["NOISY_BSL"], ("CORRECT", "NOISY_BSL"), {"RESP_ERR", "NOISY_BSL"}]):
        assert response_valid_mask(representation).tolist() == [1, 1, 0]


@pytest.mark.parametrize("bad", [None, np.nan, [], "", "INCORRECT", "CORRECT/UNKNOWN"])
def test_missing_or_unknown_is_not_silently_recovered(bad):
    with pytest.raises(ValueError):
        response_valid_mask([bad])


def test_rerp_fit_retains_noisy_but_reference_pool_does_not():
    from lexical_pipeline.rerp.design import filter_trials, good_baseline_onsets
    table = pd.DataFrame({"condition": ["Repeat"] * 7,
                          "accuracy": ["/".join(t) for t in TAGS],
                          "cue_samp": np.arange(7), "up_samp": np.arange(7)})
    assert filter_trials(table, "Repeat", False).cue_samp.tolist() == [0, 1, 2]
    assert len(filter_trials(table, "Repeat", True)) == 7
    assert good_baseline_onsets(table).tolist() == [0, 3, 5, 6]
    with pytest.raises(ValueError, match="diagnostic"):
        filter_trials(table, "Repeat", False, keep_noisy_baseline=False)
    assert len(filter_trials(table, "Repeat", False, keep_noisy_baseline=False,
                             legacy_noisy_diagnostic=True)) == 1


def test_zscore_uses_clean_reference_without_losing_task_trial():
    import mne
    from lexical_pipeline.stats.hga import zscore_against_baseline
    def epochs(data, tags):
        return mne.EpochsArray(np.asarray(data, float)[:, None, :],
            mne.create_info(["A"], 10., "seeg"),
            metadata=pd.DataFrame({"resp_annotation": tags}), verbose=False)
    baseline = epochs([[1, 3], [10000, 20000], [3, 5]],
                      [["CORRECT"], ["NOISY_BSL"], ["RESP_ERR"]])
    task = epochs([[3, 5], [5, 7]], [["NOISY_BSL"], ["CORRECT"]])
    out, mask = zscore_against_baseline(task, baseline, copy=True, outlier_removal=False)
    expected = (task.get_data() - 3) / np.std([1, 3, 3, 5], ddof=1)
    np.testing.assert_allclose(out.get_data(), expected)
    assert len(out) == 2 and len(baseline) == 3 and not mask.any()
    with pytest.raises(ValueError, match="No clean"):
        clean_baseline_epochs(baseline[[1]])
    task.metadata = None
    with pytest.raises(ValueError, match="metadata"):
        clean_baseline_epochs(task)


def test_cache_policy_must_match():
    require_trial_policy(NOISY_BASELINE_POLICY)
    for value in (None, "old"):
        with pytest.raises(ValueError, match="rebuild"):
            require_trial_policy(value)


def test_delay_errors_and_spoken_payload_are_preserved():
    from lexical_pipeline.behavior import response_errors
    errors = response_errors("LexicalDelay")
    tags = ["NOISY_BSL", "ERR_TASK/NOISY_BSL", "REP_MIS/wrongword", "CORRECT/ERR_RESP"]
    assert response_valid_mask(tags, error_tags=errors).tolist() == [True,False,False,False]
    assert clean_baseline_mask(tags, error_tags=errors).tolist() == [False,False,True,True]
    with pytest.raises(ValueError):
        response_valid_mask(["unknown"], error_tags=errors)
