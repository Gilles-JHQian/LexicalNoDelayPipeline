import json
import pandas as pd
import pytest

from lexical_pipeline.subject_selection import (
    ENV, excluded_subjects, filter_subject_frame, policy_provenance,
    require_policy_match, require_subject, select_subjects,
)


@pytest.fixture
def policy(tmp_path, monkeypatch):
    path = tmp_path / "subjects.json"
    path.write_text(json.dumps({"version": 1, "datasets": {
        "UniquenessPoint": {"*": ["D0028"], "Decision": ["sub-D0100"]},
        "LexicalNoDelay": {"Repeat": ["D0054"]},
    }}))
    monkeypatch.setenv(ENV, str(path))
    return path


def test_disabled_preserves_frame_and_order(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    df = pd.DataFrame({"x": [1, 2]}, index=[8, 3])
    assert filter_subject_frame(df, None) is df
    assert select_subjects(["D0100", "D0028"], "UniquenessPoint") == ["D0100", "D0028"]
    assert policy_provenance() == {}
    require_policy_match({})


def test_dataset_task_isolation_and_common_cohort(policy):
    assert select_subjects(["D0100", "D0028", "D0144"], "UniquenessPoint", "Decision") == ["D0144"]
    assert select_subjects(["D0100", "D0028"], "UniquenessPoint", "Repeat") == ["D0100"]
    assert select_subjects(["D0100", "D0054"], "LexicalDecRepNoDelay", "Decision") == ["D0100", "D0054"]
    assert select_subjects(["D0100", "D0054"], "LexicalNoDelay", "Repeat") == ["D0100"]
    assert excluded_subjects("UniquenessPoint", ["Repeat", "Yes_No"], excluded=["D0001"]) == {"D0001", "D0028", "D0100"}
    assert select_subjects(["sub-D0100"], "UniquenessPoint", "Yes_No") == []


def test_mixed_frame_preserves_unexcluded_tasks_and_indices(policy):
    df = pd.DataFrame({"subject": ["D0100"] * 3, "task_type": ["Yes_No", "Repeat", ":=:"],
                       "response": [["CORRECT"], ["NOISY_BSL"], ["RESP_ERR"]]}, index=[8, 2, 9])
    out = filter_subject_frame(df, "UniquenessPoint", condition_col="task_type")
    assert out.index.tolist() == [2, 9]
    pd.testing.assert_frame_equal(out, df.loc[[2, 9]])
    with pytest.raises(ValueError, match="explicit dataset"):
        filter_subject_frame(df, None, condition_col="task_type")
    with pytest.raises(ValueError, match="Subject filtering needs"):
        filter_subject_frame(pd.DataFrame({"a": [1]}), "UniquenessPoint")


def test_direct_excluded_request_and_stale_cache_fail(policy):
    with pytest.raises(ValueError, match="excludes"):
        require_subject("D0100", "UniquenessPoint", "Decision")
    require_subject("D0100", "UniquenessPoint", "Repeat")
    with pytest.raises(ValueError, match="frozen plan/cache"):
        require_policy_match({})
    snapshot = policy_provenance()
    require_policy_match({"subject_policy": snapshot})
    snapshot["datasets"].clear()
    assert policy_provenance()["datasets"]


@pytest.mark.parametrize("data", [
    {"version": 2, "datasets": {}},
    {"version": 1, "datasets": {"UniquenessPoint": {"Decison": []}}},
    {"version": 1, "datasets": {"UniquenessPoint": {"Decision": "D0100"}}},
    {"version": 1, "datasets": {"UniquenessPoint": {"Decision": [100]}}},
])
def test_malformed_policy_fails(tmp_path, data):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        policy_provenance(path)


def test_token_counts_exclude_only_selected_subject_task(policy, tmp_path):
    from lexical_pipeline.lexicon.token_sets import retained_trial_counts
    folder = tmp_path / "derivatives/behav/sub-D0100/behav"
    folder.mkdir(parents=True)
    pd.DataFrame({"task_type": ["Yes_No", "Repeat", "Repeat"],
                  "content": ["decisionword", "repeatword", "noisyword"],
                  "response": ["CORRECT", "CORRECT", "NOISY_BSL"]}).to_csv(
        folder / "sub-D0100_desc-trial_end.tsv", sep="\t", index=False)
    counts, subjects = retained_trial_counts(tmp_path, [], dataset="UniquenessPoint")
    assert counts == {"repeatword": 1, "noisyword": 1}  # task baseline-noise exemption
    assert subjects == ["D0100"]
    counts, _ = retained_trial_counts(tmp_path, [], require_correct=False, dataset="UniquenessPoint")
    assert counts == {"repeatword": 1, "noisyword": 1}
