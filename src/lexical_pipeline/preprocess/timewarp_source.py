"""Strict native-event identities and supported long HGA sources for timewarp.

Reuses the production rERP parser, long-epoch cutter and HGA normalizer. It
adds the missing partial-support protocol; legacy long products are unchanged.
"""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
from lexical_pipeline.rerp.design import build_trial_table
from lexical_pipeline.behavior import response_valid, clean_baseline_mask
from lexical_pipeline.preprocess.long_epoch import cut_epochs_at_rate, condition_drop_table, expand_to_full_trials
from lexical_pipeline.stats.hga import zscore_against_baseline


def native_trial_table(events, *, sfreq, subject, run_id, source_file, up_offsets=None):
    """One immutable row per stimulus, with separately verified Cue/Resp IDs."""
    e = events.sort_values("onset", kind="stable").reset_index(drop=True).copy()
    if not {"onset", "duration", "trial_type"} <= set(e): raise ValueError("Incomplete events")
    ann = [dict(onset=float(r.onset), duration=float(r.duration), description=str(r.trial_type)) for r in e.itertuples()]
    tt = build_trial_table(SimpleNamespace(info={"sfreq": sfreq}, annotations=ann), up_offsets or {})
    stim = e[e.trial_type.str.startswith("Auditory_stim/")].reset_index(names="event_row")
    if len(tt) != len(stim): raise ValueError("Core parser stimulus count differs")
    resp, cues = e[e.trial_type.str.startswith("Resp/")], e[e.trial_type.str.startswith("Cue/")]
    records = []
    for j, row in tt.iterrows():
        sr = stim.iloc[j]; identity = [row.condition, row.lexicality, row.token]
        if sr.trial_type.split("/")[1:4] != identity: raise ValueError("Core parser identity differs")
        matches = resp[np.rint(resp.onset*sfreq) == row.resp_samp] if np.isfinite(row.resp_samp) else resp.iloc[:0]
        pair = len(matches) == 1 and matches.iloc[0].trial_type.split("/")[1:4] == identity
        pair_reason = "" if pair else ("missing_response" if len(matches)==0 else "ambiguous_response" if len(matches)>1 else "response_identity_mismatch")
        candidate = float(matches.iloc[0].onset) if len(matches)==1 else np.nan
        cm = cues[np.rint(cues.onset*sfreq) == row.cue_samp] if pd.notna(row.cue_samp) else cues.iloc[:0]
        cue_ok = len(cm) == 1 and cm.iloc[0].trial_type.split("/")[1:4] == identity
        next_cues = cues[cues.onset > sr.onset]
        nxt = float(next_cues.iloc[0].onset) if len(next_cues) else np.nan
        # Responses cannot belong to a later trial even if its token repeats.
        if pair and np.isfinite(nxt) and float(matches.iloc[0].onset) >= nxt:
            pair = False; pair_reason = "response_after_next_cue"
        response = float(matches.iloc[0].onset) if pair else np.nan
        accuracy = "/".join(matches.iloc[0].trial_type.split("/")[4:]) if pair else row.accuracy
        rec = dict(subject=subject, run_id=run_id, trial_id=f"{subject}:{run_id}:stim-{j:04d}",
            source_file=str(source_file), event_row=int(sr.event_row), trial_ordinal=j,
            condition=row.condition, lexicality=row.lexicality, token=row.token,
            stimulus_description=sr.trial_type, accuracy_stimulus=row.accuracy,
            accuracy_response=accuracy, accuracy_cue="/".join(cm.iloc[0].trial_type.split("/")[4:]) if cue_ok else "",
            response_pair_valid=bool(pair), response_pair_reason=pair_reason,
            candidate_response_onset_seconds=candidate, candidate_response_description=str(matches.iloc[0].trial_type) if len(matches)==1 else "",
            cue_pair_valid=bool(cue_ok),
            response_valid=bool(response_valid(accuracy)) if pair else False,
            native_sfreq=float(sfreq), stimulus_onset_seconds=float(sr.onset),
            cue_onset_seconds=float(cm.iloc[0].onset) if cue_ok else np.nan,
            offset_onset_seconds=float(sr.onset+sr.duration), response_onset_seconds=response,
            stimulus_sample=int(row.stim_samp), offset_sample=int(row.offset_samp),
            response_sample=float(row.resp_samp) if pair else np.nan,
            duration_seconds=float(sr.duration), response_rt_seconds=response-float(sr.onset),
            gap_seconds=response-float(sr.onset+sr.duration), next_cue_seconds=nxt,
            up_seconds=(up_offsets or {}).get(row.token, np.nan))
        records.append(rec)
    result = pd.DataFrame(records)
    if len(result):
        duplicated_cues = result.cue_onset_seconds.duplicated(keep=False) & result.cue_onset_seconds.notna()
        result.loc[duplicated_cues,"cue_pair_valid"] = False
    return result


def bind_native_trials(raw_hg, *, subject, up_offsets=None):
    """Bind source TSV/native clocks to the loaded continuous annotation order."""
    paths = list(dict.fromkeys(str(p) for p in raw_hg.filenames if p))
    if not paths: raise ValueError("Continuous source lost original filenames")
    tables, sources = [], []
    for file in paths:
        p = Path(file); ev = p.with_name(p.name.replace("_ieeg.edf", "_events.tsv"))
        js = p.with_suffix(".json")
        fs = float(json.loads(js.read_text())["SamplingFrequency"])
        frame = pd.read_csv(ev, sep="\t")
        tables.append(native_trial_table(frame, sfreq=fs, subject=subject,
            run_id=p.stem.split("_desc-")[0], source_file=ev, up_offsets=up_offsets))
        sources.extend([p, ev, js, p.with_name(p.name.replace("_ieeg.edf", "_channels.tsv"))])
    tt = pd.concat(tables, ignore_index=True)
    ann = [a for a in raw_hg.annotations if str(a["description"]).startswith("Auditory_stim/")]
    if len(ann) != len(tt) or [a["description"] for a in ann] != tt.stimulus_description.tolist():
        raise ValueError("Loaded annotation order differs from native run/token order")
    tt["hg_stimulus_seconds"] = [a["onset"] for a in ann]
    tt["epoch_origin_seconds"] = np.rint(tt.hg_stimulus_seconds*raw_hg.info["sfreq"])/raw_hg.info["sfreq"]
    tt["stimulus_in_epoch_seconds"] = tt.hg_stimulus_seconds-tt.epoch_origin_seconds
    # Transfer native relative times to the concatenated HGA clock. Onsets
    # remain in native seconds even though epoch zero rounds to the cut grid.
    for name in ("cue", "offset", "response"):
        tt[f"hg_{name}_seconds"] = tt.hg_stimulus_seconds + tt[f"{name}_onset_seconds"]-tt.stimulus_onset_seconds
    tt["hg_next_cue_seconds"] = tt.hg_stimulus_seconds+tt.next_cue_seconds-tt.stimulus_onset_seconds
    if tt.trial_id.duplicated().any(): raise ValueError("Duplicate trial IDs")
    return tt, sources


def supported_sample_mask(raw, origins, times, *, next_cues=None, halo_seconds=0.):
    """Mask bad intervals, run joins and other trials without losing row IDs."""
    o, t = np.asarray(origins, float), np.asarray(times, float)
    absolute = o[:,None] + t[None,:]
    valid = (absolute >= halo_seconds) & (absolute <= raw.times[-1]-halo_seconds)
    boundaries = [a["onset"] for a in raw.annotations if str(a["description"]).lower() in ("bad boundary", "edge boundary")]
    bounds = np.unique([0., *boundaries, raw.times[-1]+1/raw.info["sfreq"]])
    for i, origin in enumerate(o):
        b = np.searchsorted(bounds, origin, side="right")
        valid[i] &= (absolute[i] >= bounds[b-1]+halo_seconds) & (absolute[i] < bounds[min(b,len(bounds)-1)]-halo_seconds)
    for a in raw.annotations:
        name = str(a["description"]).upper()
        if name.startswith(("BAD", "EDGE")):
            lo, hi = a["onset"]-halo_seconds, a["onset"]+a["duration"]+halo_seconds
            valid &= ~((absolute >= lo) & (absolute <= hi))
    if next_cues is not None:
        n = np.asarray(next_cues, float)
        valid &= ~np.isfinite(n[:,None]) | (absolute < n[:,None]-halo_seconds)
    return valid


def _recover_recording_edges(raw, task, table, kept, reasons, fs, window):
    """Reuse the existing cutter on available grid-aligned recording spans.

    Only NaN storage extends the fixed output shape. A 0.1 s halo masks the
    shortened cut's polyphase edges; no reflected/padded samples become signal.
    """
    import mne
    if kept.all(): return task,kept,kept.copy(),list(reasons),np.zeros(len(table),bool),None
    full = expand_to_full_trials(task.get_data(copy=False), kept)
    available = np.broadcast_to(kept[:,None], (len(table),len(task.times))).copy()
    partial = np.zeros(len(table),bool)
    final_kept = kept.copy(); final_reasons = list(reasons)
    raw_fs = float(raw.info['sfreq']); pad = (round(raw_fs/fs)-1)/raw_fs
    expected = np.rint(table.hg_stimulus_seconds.to_numpy()*raw_fs).astype(int)
    for i in np.flatnonzero(~kept):
        if not set(reasons[i].split('|')) <= {'TOO_SHORT','NO_DATA'}: continue
        origin = float(table.epoch_origin_seconds.iloc[i])
        lo = max(window[0], np.ceil((-origin)*fs)/fs)
        hi = min(window[1], np.floor((raw.times[-1]-origin-pad)*fs)/fs)
        if hi-lo < 2/fs: continue
        piece = cut_epochs_at_rate(raw,[table.stimulus_description.iloc[i]],(lo,hi),
                                   fs_out=fs,reject_by_annotation=False)
        matches = np.flatnonzero(piece.events[:,0]==expected[i])
        if len(matches)!=1: raise ValueError('Partial source lost exact stimulus identity')
        ix = np.rint((piece.times-window[0])*fs).astype(int)
        np.testing.assert_allclose(task.times[ix],piece.times,atol=1e-12,rtol=0)
        full[i][:,ix] = piece.get_data(copy=False)[matches[0]]
        available[i,ix] = (piece.times>=lo+.1)&(piece.times<=hi-.1)
        partial[i]=True;final_kept[i]=True;final_reasons[i]=''
    if not partial.any(): return task,kept,final_kept,final_reasons,partial,None
    events = np.column_stack([expected,np.zeros(len(table),int),
                              [task.event_id[d] for d in table.stimulus_description]])
    expanded=mne.EpochsArray(full,task.info.copy(),events=events,event_id=task.event_id,
                            tmin=window[0],baseline=None,on_missing='ignore',verbose=False)
    return expanded,np.ones(len(table),bool),final_kept,final_reasons,partial,available


def build_supported_long_source(raw_hg, trials, condition, *, fs=128, window=(-2.,5.), outlier_window=(-1.,1.4921875)):
    """Build a fresh, all-stimulus long product with explicit partial support.

    The conventional all-or-nothing BAD rejection is disabled only here, then
    replaced by sample masks including a conservative 0.1 s polyphase halo.
    The historical canonical/full-window union outlier rule is retained.
    """
    table = trials[trials.condition == condition].reset_index(drop=True).copy()
    if not len(table): raise ValueError(f"No trials for {condition}")
    events = list(dict.fromkeys(table.stimulus_description))
    task = cut_epochs_at_rate(raw_hg, events, window, fs_out=fs, reject_by_annotation=False)
    kept, reasons = condition_drop_table(task, n_expected=len(table))
    expected = np.rint(table.hg_stimulus_seconds.to_numpy()*raw_hg.info["sfreq"]).astype(int)[kept]
    if not np.array_equal(task.events[:,0], expected): raise ValueError("Epoch rows do not match stimulus identities")
    initial_reasons = list(reasons)
    task, working_rows, kept, reasons, partial, available = _recover_recording_edges(
        raw_hg,task,table,kept,reasons,fs,window)
    task.metadata = pd.DataFrame(dict(resp_annotation=table.accuracy_stimulus[working_rows].tolist(), trial_id=table.trial_id[working_rows].tolist()))
    support = supported_sample_mask(raw_hg, table.epoch_origin_seconds[working_rows], task.times,
        next_cues=table.hg_next_cue_seconds[working_rows], halo_seconds=.1)
    if available is not None: support &= available
    task._data = np.where(support[:,None,:], task.get_data(copy=False), np.nan)
    # Keep only independently paired cues, never orphan/mismatched cues.
    cue_desc = [a["description"] for a in raw_hg.annotations if str(a["description"]).startswith(f"Cue/{condition}/")]
    baseline = cut_epochs_at_rate(raw_hg, list(dict.fromkeys(cue_desc)), (-1.,.5), fs_out=fs)
    cue_samples = np.rint(table.hg_cue_seconds.to_numpy()*raw_hg.info["sfreq"])
    paired = np.isin(baseline.events[:,0], cue_samples[table.cue_pair_valid])
    baseline = baseline[paired]
    lookup = {int(s):i for i,s in enumerate(cue_samples) if np.isfinite(s) and bool(table.cue_pair_valid.iloc[i])}
    indices = [lookup[int(s)] for s in baseline.events[:,0]]
    baseline.metadata = pd.DataFrame(dict(resp_annotation=table.accuracy_cue.iloc[indices].tolist(), trial_id=table.trial_id.iloc[indices].tolist()))
    baseline.crop(tmin=-.5, tmax=-1/fs)
    bmask = supported_sample_mask(raw_hg, baseline.events[:,0]/raw_hg.info["sfreq"], baseline.times, halo_seconds=.1)
    baseline._data = np.where(bmask[:,None,:], baseline.get_data(copy=False), np.nan)
    z, mc, qc = zscore_against_baseline(task, baseline, outlier_window=outlier_window, copy=True, return_qc=True)
    _, mf = zscore_against_baseline(task, baseline, outlier_window=None, copy=True)
    union = mc | mf
    z._data[union] = np.nan
    table["source_epoch_kept"] = kept
    table["source_drop_reason"] = reasons
    table["source_initial_drop_reason"] = initial_reasons
    table["source_epoch_partial"] = partial
    basekeep = clean_baseline_mask(baseline.metadata.resp_annotation)
    return dict(zscore=expand_to_full_trials(z.get_data(copy=False),working_rows),
        power=expand_to_full_trials(task.get_data(copy=False),working_rows), source_times=task.times,
        source_support=expand_to_full_trials(support,working_rows,fill=False).astype(bool),
        outlier_cells=expand_to_full_trials(union,working_rows,fill=False).astype(bool),
        outlier_canonical=expand_to_full_trials(mc,working_rows,fill=False).astype(bool),
        outlier_full=expand_to_full_trials(mf,working_rows,fill=False).astype(bool),
        trials=table, channel_names=z.ch_names,
        baseline_power=baseline.get_data(copy=False), baseline_times=baseline.times,
        baseline_trial_ids=baseline.metadata.trial_id.tolist(), baseline_keep=basekeep,
        baseline_mean=qc["baseline"]["mean"], baseline_sd=qc["baseline"]["sd"],
        baseline_finite_n=qc["baseline"]["finite_n"], baseline_valid_channel=qc["baseline"]["valid_channel"])
