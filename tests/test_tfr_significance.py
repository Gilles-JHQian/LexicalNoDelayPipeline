"""Regression for the historical NoDelay TFR cluster call and failure handling."""

import pandas as pd
import numpy as np
import pytest

from lexical_pipeline.stats import tfr as stats_tfr


class _TFR:
    def __init__(self, data, times, ch_names=("A", "B"), freqs=(10., 20., 30.)):
        self.metadata = pd.DataFrame({"resp_annotation": [["CORRECT"]] * len(data)})
        self.data = np.asarray(data)
        self.times = np.asarray(times)
        self.ch_names = list(ch_names)
        self.freqs = np.asarray(freqs)

    def __getitem__(self, keep):
        out = _TFR(self.data[keep], self.times, self.ch_names, self.freqs)
        out.metadata = self.metadata.iloc[np.flatnonzero(keep)].reset_index(drop=True)
        return out

    def copy(self):
        return _TFR(self.data.copy(), self.times.copy(), self.ch_names, self.freqs)

    def crop(self, tmin, tmax):
        keep = (self.times >= tmin) & (self.times <= tmax)
        self.data = self.data[..., keep]
        self.times = self.times[keep]
        return self


def _inputs():
    rng = np.random.default_rng(7)
    task = _TFR(rng.random((8, 2, 3, 6)), np.arange(6) / 10)
    baseline = _TFR(rng.random((9, 2, 3, 4)), np.arange(4) / 10 - 0.3)
    return task, baseline


def test_cluster_tfr_matches_direct_ieeg_call():
    task, baseline = _inputs()
    mask, pvals, times = stats_tfr.cluster_tfr_against_baseline(
        task, baseline, (0.1, 0.4), n_perm=19, n_jobs=1, seed=23,
    )
    expected_mask, expected_pvals = stats_tfr.time_perm_cluster(
        task.data[..., 1:5], baseline.data, p_thresh=0.05, tails=1,
        ignore_adjacency=1, n_perm=19, n_jobs=1, seed=23,
    )
    np.testing.assert_array_equal(mask, expected_mask)
    np.testing.assert_array_equal(pvals, expected_pvals)
    np.testing.assert_array_equal(times, task.times[1:5])
    assert mask.shape == (2, 3, 4)
    assert task.data.shape == (8, 2, 3, 6)


def test_parallel_retry_never_turns_failure_into_nonsignificance(monkeypatch):
    task, baseline = _inputs()
    calls = []

    def fails_once(*args, **kwargs):
        calls.append(kwargs["n_jobs"])
        if len(calls) == 1:
            raise RuntimeError("parallel error")
        shape = args[0].shape[1:]
        return np.ones(shape, bool), np.full(shape, 0.01)

    monkeypatch.setattr(stats_tfr, "time_perm_cluster", fails_once)
    mask, _, _ = stats_tfr.cluster_tfr_against_baseline(
        task, baseline, (0.1, 0.4), n_jobs=4,
    )
    assert calls == [4, 1]
    assert mask.all()

    def always_fails(*args, **kwargs):
        raise RuntimeError("test failure")

    monkeypatch.setattr(stats_tfr, "time_perm_cluster", always_fails)
    with pytest.raises(RuntimeError, match="test failure"):
        stats_tfr.cluster_tfr_against_baseline(task, baseline, (0.1, 0.4), n_jobs=4)


def test_axis_alignment_is_checked_before_inference(monkeypatch):
    task, baseline = _inputs()
    monkeypatch.setattr(stats_tfr, "time_perm_cluster", lambda *a, **k: pytest.fail("called"))
    baseline.ch_names.reverse()
    with pytest.raises(ValueError, match="channel"):
        stats_tfr.cluster_tfr_against_baseline(task, baseline, (0.1, 0.4))
    baseline.ch_names.reverse()
    baseline.freqs[0] = 9
    with pytest.raises(ValueError, match="frequency"):
        stats_tfr.cluster_tfr_against_baseline(task, baseline, (0.1, 0.4))


def test_only_reference_trials_are_filtered(monkeypatch):
    task, baseline = _inputs()
    baseline.metadata.loc[0, "resp_annotation"] = "NOISY_BSL"
    task.metadata.loc[0, "resp_annotation"] = "NOISY_BSL"
    def inspect(act, bsl, **kwargs):
        assert act.shape[0] == 8
        np.testing.assert_array_equal(bsl, baseline.data[1:])
        return np.zeros(act.shape[1:], bool), np.ones(act.shape[1:])
    monkeypatch.setattr(stats_tfr, "time_perm_cluster", inspect)
    stats_tfr.cluster_tfr_against_baseline(task, baseline, (0.1, 0.4), n_jobs=1)
