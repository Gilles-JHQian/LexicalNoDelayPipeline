"""Versioned, immutable HDF5 artifacts and coordinate-aware timewarp reader."""
from __future__ import annotations
from pathlib import Path
import hashlib
import io
import json
import os
import tempfile
import h5py
import numpy as np
import pandas as pd
from lexical_pipeline.storage import require_dataset_output
from .timewarp import METHOD_VERSION, build_piecewise_time_map, warp_trial_array, map_piecewise

SCHEMA_VERSION = "event-warp-zscore-v1"
SOURCE_SCHEMA_VERSION = "supported-long-hga-v1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8*1024*1024), b""): h.update(b)
    return h.hexdigest()


def _dataset(h, name, value):
    a = np.asarray(value)
    if a.dtype.kind in "OUS":
        h.create_dataset(name, data=a.astype(object), dtype=h5py.string_dtype())
    else:
        kw = dict(compression="gzip", compression_opts=4, shuffle=True) if a.ndim and a.size else {}
        h.create_dataset(name, data=a, **kw)


def write_artifact(path, arrays, trials, metadata, *, bids_root, schema):
    """Guard the destination and atomically publish once, never replace a file."""
    path = require_dataset_output(path, bids_root)
    if path.exists(): raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".writing-", suffix=".h5", dir=path.parent)
    os.close(fd)
    try:
        with h5py.File(tmp, "w") as h:
            h.attrs.update(schema_version=schema, metadata_json=json.dumps(metadata, sort_keys=True, allow_nan=False))
            _dataset(h, "trial_table_json", trials.to_json(orient="table", index=False))
            for name, value in arrays.items(): _dataset(h, name, value)
            h.flush()
        # link(2) refuses existing destinations atomically (also race-safe).
        os.link(tmp, path)
    finally:
        os.unlink(tmp)
    return sha256(path)


def write_long_source(path, source, metadata, *, bids_root):
    arrays = {k:v for k,v in source.items() if k != "trials"}
    return write_artifact(path, arrays, source["trials"], metadata, bids_root=bids_root, schema=SOURCE_SCHEMA_VERSION)


def build_warp_product(source, *, passive=False, intervals=128, pre_seconds=1., post_seconds=.5, min_segment_seconds=2/128):
    """Map active 0/1/2 or passive 0/1 phases, with explicitly timed flanks.

    One coordinate unit in a flank equals one source second. Interior units
    denote fractions of event intervals; the common axis is never called Hz/s.
    """
    if intervals < 2 or pre_seconds <= 0 or post_seconds <= 0:
        raise ValueError("Invalid grid/flanks")
    table = source["trials"].copy()
    s = table.stimulus_in_epoch_seconds.to_numpy(float)
    d = table.duration_seconds.to_numpy(float)
    r = table.response_rt_seconds.to_numpy(float)
    terminal = d if passive else r
    last = 1. if passive else 2.
    target = np.array([-pre_seconds, 0., 1., last+post_seconds]) if passive else np.array([-pre_seconds,0.,1.,2.,2.+post_seconds])
    knots = np.column_stack([s-pre_seconds,s,s+d,s+terminal+post_seconds]) if passive else np.column_stack([s-pre_seconds,s,s+d,s+r,s+r+post_seconds])
    span = (target[-1]-target[0])*intervals
    if abs(span-round(span)) > 1e-9: raise ValueError("Flanks must land on output grid")
    grid = target[0]+np.arange(int(round(span))+1)/intervals
    mapping = build_piecewise_time_map(knots,target,grid,min_source_segment=min_segment_seconds)
    if not passive:
        native_positive = (table.response_sample-table.offset_sample).to_numpy(float) > 0
        bad = ~native_positive & mapping["mapping_valid"]
        mapping["mapping_valid"][bad] = False
        mapping["invalid_reason"][bad] = "nonpositive_native_segment"
        for k in ("inverse_source_times","forward_slopes","inverse_slopes"): mapping[k][bad] = np.nan
    resampled = warp_trial_array(source["zscore"],source["source_times"],mapping)
    table["mapping_valid"] = mapping["mapping_valid"]
    table["mapping_invalid_reason"] = mapping["invalid_reason"]
    core = (grid >= 0) & (grid <= last)
    resampled["core_complete_channel"] = resampled["finite_mask"][...,core].all(axis=-1)
    table["core_supported_channel_count"] = resampled["core_complete_channel"].sum(axis=1)
    table["analysis_eligible"] = table.mapping_valid & table.response_valid & (table.core_supported_channel_count > 0)
    # Passive response markers are metadata only, never a response anchor.
    events = dict(stimulus=np.zeros(len(table)),offset=d,response=r,
        cue=(table.cue_onset_seconds-table.stimulus_onset_seconds).to_numpy(float),
        next_cue=(table.next_cue_seconds-table.stimulus_onset_seconds).to_numpy(float), up=table.up_seconds.to_numpy(float))
    for name, values in events.items():
        mapped = np.full(len(table),np.nan)
        for i in np.flatnonzero(mapping["mapping_valid"]): mapped[i] = map_piecewise(values[i]+s[i],knots[i],target)
        table[f"event_{name}_source_seconds"] = values
        table[f"event_{name}_coordinate"] = mapped
        table[f"event_{name}_output_sample"] = (mapped-grid[0])*intervals
        table[f"event_{name}_coordinate_status"] = np.where(~mapping["mapping_valid"],"invalid_mapping",np.where(~np.isfinite(values),"missing_event",np.where(np.isfinite(mapped),"mapped","outside_mapping_domain")))
    arrays = dict(**mapping, **resampled, channel_names=source["channel_names"],
        source_times=source["source_times"], source_trial_ids=table.trial_id.tolist(),
        inverse_stimulus_seconds=mapping["inverse_source_times"]-s[:,None])
    meta = dict(method=METHOD_VERSION, coordinate_unit="event_phase", coordinate_id="stim-offset-v1" if passive else "stim-offset-response-v1",
        anchor_names=["stimulus","offset"] if passive else ["stimulus","offset","response"],
        anchor_coordinates=[0.,1.] if passive else [0.,1.,2.],
        intervals_per_phase=int(intervals), pre_stimulus_seconds=pre_seconds,
        post_terminal_seconds=post_seconds, flank_coordinate_units_per_second=1.,
        minimum_source_segment_seconds=min_segment_seconds,
        interpolation="linear after support-aware FIR for compression", amplitude="point_value_no_jacobian",
        anti_alias="one Kaiser-beta5 FIR per trial at worst local compression; cutoff 0.9 * output-source Nyquist; full finite support",
        significance_selection="none", response_alignment="offline; passive has no true response anchor")
    return arrays, table, meta


def read_warp_zscore(path, *, channels=None, trial_ids=None, window=None, expected_coordinate_id=None, expected_sha256=None):
    """Return a view with explicit coordinates and identities, never MNE seconds.

    No automatic behavior/significance selection, NaN imputation or missing-ID
    fallback. Stored invalid trials remain available unless explicitly selected.
    """
    if expected_sha256 is not None and sha256(path) != expected_sha256: raise ValueError("Source SHA mismatch")
    with h5py.File(path,"r") as h:
        if h.attrs.get("schema_version") != SCHEMA_VERSION: raise ValueError("Unknown warp schema")
        meta = json.loads(h.attrs["metadata_json"])
        if meta.get("coordinate_unit") != "event_phase": raise ValueError("Unexpected coordinate units")
        if expected_coordinate_id is not None and meta["coordinate_id"] != expected_coordinate_id: raise ValueError("Coordinate identity mismatch")
        table = pd.read_json(io.StringIO(h["trial_table_json"].asstr()[()]), orient="table")
        names = h["channel_names"].asstr()[:].tolist(); ids = table.trial_id.tolist()
        u = h["coordinate"][:]
        if len(set(ids)) != len(ids) or len(set(names)) != len(names): raise ValueError("Duplicate IDs")
        def choose(request, available):
            if request is None: return list(range(len(available)))
            if len(set(request)) != len(request): raise ValueError("Duplicate selection")
            if set(request)-set(available): raise ValueError("Unknown selection identity")
            return [available.index(k) for k in request]
        ri, ci = choose(trial_ids,ids),choose(channels,names)
        ti = np.arange(len(u))
        if window is not None:
            lo,hi=map(float,window)
            if not np.isfinite([lo,hi]).all() or lo>hi or lo<u[0] or hi>u[-1]: raise ValueError("Unsupported coordinate window")
            ti=ti[(u>=lo)&(u<=hi)]
            if not len(ti): raise ValueError("Empty coordinate window")
        data = h["zscore"][:][np.ix_(ri,ci,ti)]
        valid = h["finite_mask"][:][np.ix_(ri,ci,ti)]
        if not np.array_equal(np.isfinite(data),valid): raise ValueError("Finite mask disagrees with data")
    return dict(zscore=data,coordinate=u[ti],coordinate_unit="event_phase",trials=table.iloc[ri].reset_index(drop=True),
                channel_names=[names[c] for c in ci],finite_mask=valid,metadata=meta)
