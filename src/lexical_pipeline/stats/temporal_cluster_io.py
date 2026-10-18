"""Compatible HGA directional views and a shared temporal-cluster audit.

Dataset drivers own filenames, source fingerprints, and publication. The legacy
statistic file keeps its five root datasets; the separate, hash-linked audit
retains raw missing values, strict inference, descriptive extent, and actual maps.
"""

from os import PathLike
import re

import h5py
import numpy as np

from .temporal_cluster import METHOD_VERSION, DIRECTIONAL_METHOD_VERSION


AUDIT_VERSION = "hga_temporal_audit_v1"
_POINT_FIELDS = (
    "statistic", "effect", "point_pvalues", "cluster_pvalues",
    "strict_mask", "extent_mask", "cluster_labels", "n_positive", "n_negative",
    "null_t_mean", "null_t_sd", "null_t_count", "null_invalid_count",
    "null_posinf_count", "null_neginf_count",
)
_ARRAY_FIELDS = _POINT_FIELDS + (
    "window_indices", "null_max_size", "null_valid", "permutation_indices",
    "unit_labels", "trial_to_unit", "trial_valid", "unit_valid", "observed_valid",
)


def _coordinates(result, times, ch_names):
    times = np.asarray(times, dtype=float)
    names = list(ch_names)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError("Expected finite, increasing epoch times")
    if not np.allclose(np.diff(times), np.diff(times)[0], rtol=1e-7, atol=1e-12):
        raise ValueError("Expected uniformly sampled epoch times")
    if (any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Expected unique nonempty channel names")
    if result["method_version"] != METHOD_VERSION:
        raise ValueError("Unsupported temporal-cluster method version")
    shape = (len(names), len(times))
    for key in _POINT_FIELDS:
        if np.shape(result[key]) != shape:
            raise ValueError(f"{key} does not match channel/time axes")
    indices = np.asarray(result["window_indices"])
    if (indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu"
            or indices[0] < 0 or indices[-1] >= len(times)
            or np.any(np.diff(indices) != 1)):
        raise ValueError("Invalid contiguous formal-window indices")
    lo, hi = result["window"]
    if not np.array_equal(indices, np.flatnonzero((times >= lo) & (times <= hi))):
        raise ValueError("Formal window does not align with supplied epoch times")
    inside = np.zeros(len(times), dtype=bool)
    inside[indices] = True
    strict = np.asarray(result["strict_mask"])
    extent = np.asarray(result["extent_mask"])
    if strict.dtype.kind != "b" or extent.dtype.kind != "b":
        raise ValueError("Inference and extent masks must be Boolean")
    if strict[:, ~inside].any() or extent[:, inside].any():
        raise ValueError("Strict inference and outside-only extent are mixed")
    if not result["descriptive_extent"] and extent.any():
        raise ValueError("Extent is present although it was disabled")
    observed_valid = np.asarray(result["observed_valid"])
    if observed_valid.shape != (len(names),) or observed_valid.dtype.kind != "b":
        raise ValueError("Invalid observed-channel validity map")
    combined = strict | extent
    if combined[~observed_valid].any():
        raise ValueError("An invalid channel has a selected sample")
    pvalues = np.asarray(result["point_pvalues"], dtype=float)
    if np.isinf(pvalues).any() or ((pvalues < 0) | (pvalues > 1)).any():
        raise ValueError("Invalid pointwise p-values")
    statistic = np.asarray(result["statistic"], dtype=float)
    if (combined & (~np.isfinite(pvalues) | np.isnan(statistic) | (statistic == 0))).any():
        raise ValueError("Selected samples lack a defined p-value and direction")
    if np.shape(result["invalid_reason"]) != (len(names),):
        raise ValueError("Invalid-channel reasons do not align with channels")
    return times, names, inside


def _common_attributes(handle, result):
    handle.attrs.update(
        method="temporal_cluster",
        method_version=METHOD_VERSION,
        audit_version=AUDIT_VERSION,
        tails=int(result["tails"]),
        n_permutations=int(result["n_perm"]),
        min_units=int(result["min_units"]),
        cluster_forming_p_threshold=float(result["cluster_forming_alpha"]),
        cluster_p_threshold=float(result["alpha"]),
        extent_p_threshold=float(result["extent_alpha"]),
        strict_region_seconds=np.asarray(result["window"], dtype=float),
        descriptive_extent=bool(result["descriptive_extent"]),
        permutation_sampling="Monte Carlo with replacement; identity allowed; actual maps retained",
        cluster_pvalue_convention="(1 + number of null maxima >= observed size) / (B + 1)",
        cluster_statistic="contiguous same-sign sample count; background excluded",
        multiplicity=("within channel over formal-window time and "
                      + ("both signs" if result["tails"] == 2 else "one prespecified sign")
                      + "; no cross-channel/task/window correction"),
        invalid_null_policy="invalid row contributes formal-window length to cluster maximum; never drop draws",
        missing_policy="complete formal-window trial/channel support before unit aggregation",
    )


def write_temporal_cluster_audit(handle, result, times, ch_names):
    """Write the shared, direction-independent evidence to an empty H5 handle.

Raw undefined p-values remain NaN. ``extent_mask`` contains only descriptive
outside-window additions; ``strict_mask`` contains the formal inference. Numeric
unit identities are saved as strings with their original NumPy dtype recorded;
actual replay uses the preserved unit order, labels, blocks and permutation maps.
    """
    times, names, _ = _coordinates(result, times, ch_names)
    if len(handle):
        raise ValueError("Audit destination must be empty")
    units = len(result["unit_ids"])
    trials = len(result["trial_to_unit"])
    channels = len(names)
    n_perm = int(result["n_perm"])
    expected = {
        "null_max_size": (n_perm, channels), "null_valid": (n_perm, channels),
        "permutation_indices": (n_perm, units), "unit_labels": (units,),
        "unit_blocks": (units,), "trial_valid": (trials, channels),
        "unit_valid": (units, channels),
    }
    for key, shape in expected.items():
        if np.shape(result[key]) != shape:
            raise ValueError(f"{key} does not match the audit axes")
    strings = h5py.string_dtype("utf-8")
    _common_attributes(handle, result)
    handle.attrs["statistic_direction"] = "group 1 minus group 0 (Nonword minus Word)"
    handle.attrs["point_pvalue_convention"] = "row-symmetric ranks over observed plus B draws; inclusive floating-point ties"
    handle.attrs["null_moments"] = "finite signed statistics only; invalid and signed infinities counted separately"
    handle.create_dataset("times", data=times)
    handle.create_dataset("ch_names", data=np.asarray(names, dtype=object), dtype=strings)
    for key in _ARRAY_FIELDS:
        value = np.asarray(result[key])
        handle.create_dataset(key, data=value, compression="gzip" if value.size else None)
    for key in ("unit_ids", "unit_blocks", "invalid_reason"):
        value = np.asarray(result[key])
        handle.create_dataset(key, data=value.astype(str).astype(object), dtype=strings)
        handle.attrs[f"{key}_numpy_dtype"] = value.dtype.str


def write_temporal_cluster_stats(handle, result, times, ch_names, direction, *,
                                 significance_p_threshold=.05,
                                 audit_path, audit_sha256, _allow_one_sided=False):
    """Write one legacy five-key directional view of a shared two-sided test.

The wire p-values use 1 for undefined/untested positions to support existing
readers. Raw NaN values and their support/validity remain in the mandatory audit.
The existing strict-window, pointwise ``p < threshold`` channel gate is retained.
Both directions use the same inferential result and the same audit digest.
    """
    times, names, inside = _coordinates(result, times, ch_names)
    allowed_tail = {"NwWd": 1, "WdNw": -1}.get(direction)
    if direction not in ("NwWd", "WdNw") or (result["tails"] != 2 and not (
            _allow_one_sided and result["tails"] == allowed_tail)):
        raise ValueError("Directional HGA views require one shared two-sided test")
    if not 0 < significance_p_threshold < 1:
        raise ValueError("significance_p_threshold must be between zero and one")
    if (not isinstance(audit_path, (str, PathLike)) or not str(audit_path)
            or not re.fullmatch(r"[0-9a-f]{64}", str(audit_sha256))):
        raise ValueError("A valid audit path and SHA256 are required")
    if len(handle):
        raise ValueError("Statistic destination must be empty")
    sign = 1 if direction == "NwWd" else -1
    directional = np.sign(result["statistic"]) == sign
    strict = np.asarray(result["strict_mask"]) & directional
    combined = (np.asarray(result["strict_mask"]) | np.asarray(result["extent_mask"])) & directional
    raw_p = np.asarray(result["point_pvalues"], dtype=float)
    chosen = (strict[:, inside] & (raw_p[:, inside] < significance_p_threshold)).any(axis=1)
    selected_names = [name for name, keep in zip(names, chosen) if keep]
    strings = h5py.string_dtype("utf-8")
    for key, value in (("mask", combined), ("pvals", np.where(np.isnan(raw_p), 1., raw_p)),
                       ("times", times)):
        handle.create_dataset(key, data=value)
    for key, value in (("ch_names", names), ("sig_ch_names", selected_names)):
        handle.create_dataset(key, data=np.asarray(value, dtype=object), dtype=strings)
    _common_attributes(handle, result)
    handle.attrs.update(
        direction=direction,
        significance_p_threshold=float(significance_p_threshold),
        n_sig_channels=len(selected_names),
        audit_path=str(audit_path), audit_sha256=str(audit_sha256),
        pvals_kind="two-sided pointwise permutation p-values; mask contains temporal cluster correction",
        pvals_invalid_fill_value=1., pvals_invalid_count=int(np.isnan(raw_p).sum()),
        mask_semantics="formal strict mask plus descriptive edge extent; separated in linked audit",
        actual_window_seconds=times[np.asarray(result["window_indices"])[[0, -1]]],
        window_endpoint_policy="inclusive sampled window; adjacent windows may share their boundary sample",
    )
    return selected_names


_DIRECTION_FIELDS = (
    "point_pvalues", "cluster_pvalues", "strict_mask", "extent_mask",
    "cluster_labels", "null_max_size",
)


def write_directional_temporal_cluster_audit(handle, result, times, ch_names):
    """Serialize shared computation once and two distinct one-sided nulls."""
    if result["method_version"] != DIRECTIONAL_METHOD_VERSION:
        raise ValueError("Expected shared directional inference")
    positive = result["directions"]["NwWd"]
    negative = result["directions"]["WdNw"]
    for name, side, tail in (("NwWd", positive, 1), ("WdNw", negative, -1)):
        _coordinates(side, times, ch_names)
        if side["tails"] != tail:
            raise ValueError("Direction/tail mismatch")
    for key in _ARRAY_FIELDS:
        if key not in _DIRECTION_FIELDS and not np.array_equal(
                positive[key], negative[key], equal_nan=True):
            raise ValueError("Directional computation evidence differs: " + key)
    write_temporal_cluster_audit(handle, positive, times, ch_names)
    for key in _DIRECTION_FIELDS:
        del handle[key]
    handle.attrs.update(method_version=DIRECTIONAL_METHOD_VERSION,
                        audit_version="hga_temporal_directional_audit_v2",
                        tails="separate positive and negative one-sided tests",
                        multiplicity="time within each direction separately; no cross-direction/channel/task/window correction")
    for name, side in result["directions"].items():
        group = handle.create_group(name)
        group.attrs.update(tails=side["tails"], alpha=side["alpha"],
                           cluster_forming_alpha=side["cluster_forming_alpha"],
                           extent_alpha=side["extent_alpha"])
        for key in _DIRECTION_FIELDS:
            value = np.asarray(side[key])
            group.create_dataset(key, data=value, compression="gzip" if value.size else None)


def write_directional_temporal_cluster_stats(handle, result, times, ch_names, direction, **kwargs):
    """Preserve the five-key view, using this direction's one-sided p-values."""
    if result["method_version"] != DIRECTIONAL_METHOD_VERSION:
        raise ValueError("Expected shared directional inference")
    if direction not in ("NwWd", "WdNw"):
        raise ValueError("Unknown direction")
    side = result["directions"][direction]
    names = write_temporal_cluster_stats(handle, side, times, ch_names, direction,
                                        _allow_one_sided=True, **kwargs)
    handle.attrs.update(method_version=DIRECTIONAL_METHOD_VERSION,
                        audit_version="hga_temporal_directional_audit_v2",
                        audit_group=direction,
                        multiplicity="time within this direction; no cross-direction/channel/task/window correction",
                        pvals_kind="one-sided pointwise permutation p-values for this direction; mask contains directional temporal cluster correction")
    return names
