"""Round-trip and compatibility checks for the repaired HGA wire contract."""

import hashlib

import h5py
import numpy as np
import pytest

from lexical_pipeline.stats.temporal_cluster import temporal_cluster_permutation
from lexical_pipeline.stats.temporal_cluster_io import (
    AUDIT_VERSION, write_temporal_cluster_audit, write_temporal_cluster_stats,
)


def _result():
    # All label assignments are retained as explicit Monte Carlo replay maps.
    # The middle channel has a genuine constant-separated biphasic response;
    # the last channel has no finite support and must never be selected.
    import itertools
    times = np.arange(7, dtype=float) / 10
    labels = np.array([0, 0, 0, 1, 1, 1])
    data = np.zeros((6, 3, 7))
    data[3:, 0, :] = 2
    data[3:, 1, :3] = 2
    data[3:, 1, 3:] = -2
    data[:, 2, :] = np.nan
    maps = np.array(list(itertools.permutations(range(6))), dtype=int)
    result = temporal_cluster_permutation(
        data, times, labels, (.1, .5), n_perm=len(maps),
        permutation_indices=maps, alpha=.3, cluster_forming_alpha=.3,
        descriptive_extent=True)
    return result, times, ["A1", "A2", "A3"]


def test_shared_audit_and_legacy_five_key_directional_views(tmp_path):
    result, times, names = _result()
    audit_path = tmp_path / "shared-audit.h5"
    with h5py.File(audit_path, "x") as handle:
        write_temporal_cluster_audit(handle, result, times, names)
    digest = hashlib.sha256(audit_path.read_bytes()).hexdigest()
    with h5py.File(audit_path) as handle:
        assert handle.attrs["audit_version"] == AUDIT_VERSION
        np.testing.assert_array_equal(handle["permutation_indices"], result["permutation_indices"])
        np.testing.assert_array_equal(handle["point_pvalues"], result["point_pvalues"])
        assert np.isnan(handle["point_pvalues"][2]).all()
        assert not handle["strict_mask"][:, [0, -1]].any()
        assert not handle["extent_mask"][:, result["window_indices"]].any()
    views = {}
    for direction, sign in (("NwWd", 1), ("WdNw", -1)):
        path = tmp_path / f"{direction}.h5"
        with h5py.File(path, "x") as handle:
            chosen = write_temporal_cluster_stats(
                handle, result, times, names, direction,
                significance_p_threshold=.3, audit_path=audit_path,
                audit_sha256=digest)
        with h5py.File(path) as handle:
            assert set(handle) == {"mask", "pvals", "times", "ch_names", "sig_ch_names"}
            assert handle.attrs["tails"] == 2
            assert handle.attrs["audit_sha256"] == digest
            assert handle["ch_names"].asstr()[:].tolist() == names
            assert handle["sig_ch_names"].asstr()[:].tolist() == chosen
            assert "A3" not in chosen
            assert np.isfinite(handle["pvals"][:]).all()
            assert (handle["pvals"][2] == 1).all()
            expected = (result["strict_mask"] | result["extent_mask"]) & (np.sign(result["statistic"]) == sign)
            np.testing.assert_array_equal(handle["mask"], expected)
            views[direction] = handle["mask"][:]
    assert not (views["NwWd"] & views["WdNw"]).any()
    # A biphasic electrode may belong to both directional sets at different times.
    assert views["NwWd"][1].any() and views["WdNw"][1].any()


def test_invalid_input_does_not_create_partially_valid_wire_file(tmp_path):
    result, times, names = _result()
    arguments = dict(audit_path="audit.h5", audit_sha256="a" * 64)
    with h5py.File(tmp_path / "invalid.h5", "x") as handle:
        with pytest.raises(ValueError, match="unique"):
            write_temporal_cluster_stats(handle, result, times, ["A1"] * 3, "NwWd", **arguments)
        with pytest.raises(ValueError, match="audit path"):
            write_temporal_cluster_stats(handle, result, times, names, "NwWd", audit_path=None, audit_sha256="a" * 64)
        with pytest.raises(ValueError, match="two-sided"):
            write_temporal_cluster_stats(handle, {**result, "tails": 1}, times, names, "NwWd", **arguments)
        with pytest.raises(ValueError, match="align"):
            write_temporal_cluster_stats(handle, result, times + 1., names, "NwWd", **arguments)
        broken = {**result, "strict_mask": result["strict_mask"].copy()}
        broken["strict_mask"][0, 0] = True
        with pytest.raises(ValueError, match="mixed"):
            write_temporal_cluster_stats(handle, broken, times, names, "NwWd", **arguments)
        assert not len(handle)


def test_empty_selection_is_explicit_and_readable(tmp_path):
    result, times, names = _result()
    path = tmp_path / "empty.h5"
    with h5py.File(path, "x") as handle:
        selected = write_temporal_cluster_stats(
            handle, result, times, names, "NwWd", significance_p_threshold=.001,
            audit_path="audit.h5", audit_sha256="b" * 64)
        assert selected == []
    with h5py.File(path) as handle:
        assert handle["sig_ch_names"].asstr()[:].tolist() == []
        assert handle.attrs["n_sig_channels"] == 0
