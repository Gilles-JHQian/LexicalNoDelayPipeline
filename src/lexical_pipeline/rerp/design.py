"""Event-table + design construction for the rERP overlap-deconvolution fit.

Builds, from a continuous ``Raw``'s hierarchical annotations
(``Phase/Condition/Lexicality/token/Accuracy``), a per-trial table of anchor
sample indices (Stim onset / UP / Offset / Response), applies the same trial
selection as the decoding/decomposition pipelines (``remove_response_error`` /
``drop_bad_trials`` conventions), and assembles the MNE ``events`` array +
``event_id`` + a per-event-row ``covariates`` frame in the contrast-coded form
consumed by :func:`mne.stats.linear_regression_raw`:

  * event_id kernels ``{Stim, UP, Offset, Resp[, Resp_err]}`` = mean anchor responses;
  * covariate ``up_lex``  (Nonword +0.5 / Word -0.5, UP rows only)  -> TARGET 1
    = the UP-locked Nonword-Word lexical kernel;
  * covariate ``off_lex`` (same contrast, Offset rows only)          -> TARGET 2
    = the offset-locked lexical kernel;
  * nuisance covariates ``up_logfreq`` (centered Zipf, UP rows) and ``stim_dur``
    (centered duration, Stim rows).

Also builds the time-expanded (Toeplitz/FIR) design matrix and a per-subject x
task VIF / estimability report used as the go/no-go gate BEFORE fitting -- the
UP and Offset FIR blocks are only separable when the UP->offset gap varies
enough across trials (early group), so this must be checked, not assumed.

Dataset-specific vocabulary (condition tags, accuracy tags) is passed in by the
caller; the parsing of the hierarchical description reuses the same 5-field
grammar as ``lexical_pipeline.preprocess.epoching.pick_event_name``.
"""
import logging

import numpy as np
import pandas as pd
from scipy import sparse

logger = logging.getLogger(__name__)

# Per-anchor FIR windows (seconds), keyed by event_id name AND covariate name so
# they can be handed straight to linear_regression_raw(tmin=..., tmax=...) dicts.
DEFAULT_WINDOWS = {
    "Stim": (-0.2, 0.6),
    "UP": (-0.3, 0.8),
    "Offset": (-0.3, 0.9),
    "Resp": (-0.5, 0.5),
    "Resp_err": (-0.5, 0.5),
    "up_lex": (-0.3, 0.8),
    "off_lex": (-0.3, 0.9),
    "up_lex_err": (-0.3, 0.8),    # error-trial lexical contrast (split_lex)
    "off_lex_err": (-0.3, 0.9),
    "up_logfreq": (-0.3, 0.8),
    "stim_dur": (-0.2, 0.6),
}

# Integer codes for the anchor event types.
EVENT_CODES = {"Stim": 1, "UP": 2, "Offset": 3, "Resp": 4, "Resp_err": 5}


def _parse_desc(desc):
    """'Phase/Condition/Lexicality/token/Accuracy[/Accuracy...]' -> dict.

    Accuracy can be COMPOUND: the upstream scorer flags baseline-noise and
    response-errors independently, so a trial may carry several accuracy tags in
    fields 5+ (e.g. ``.../RESP_ERR/NOISY_BSL``). Capture ALL of them (join fields
    4:) so downstream ``contains(tag)`` checks see every flag, not just the first.
    """
    p = desc.split("/")
    return {
        "phase": p[0] if len(p) > 0 else "",
        "condition": p[1] if len(p) > 1 else "",
        "lexicality": p[2] if len(p) > 2 else "",
        "token": p[3] if len(p) > 3 else "",
        "accuracy": "/".join(p[4:]) if len(p) > 4 else "",
    }


def build_trial_table(raw, up_offsets, stim_phase="Auditory_stim",
                      cue_phase="Cue", resp_phase="Resp"):
    """Group a Raw's annotations into trials and compute anchor sample indices.

    Walks the onset-sorted annotations assuming the per-trial order
    ``Cue -> <stim_phase> -> Resp``. For each trial records the sample indices
    (at ``raw`` sfreq) of the Cue, Stim onset, UP (=Stim + up_offsets[token]),
    Offset (=Stim + stimulus duration) and Response anchors.

    Parameters
    ----------
    raw : mne.io.Raw
    up_offsets : dict[str, float]
        token -> UP offset in seconds from stimulus onset (``load_up_offsets``).
    stim_phase, cue_phase, resp_phase : str
        Phase tags (this dataset: Auditory_stim / Cue / Resp).

    Returns
    -------
    pandas.DataFrame
        One row per trial with columns: condition, lexicality, token, accuracy,
        cue_samp, stim_samp, up_samp, offset_samp, resp_samp, duration.
        ``up_samp``/``resp_samp`` are NaN when unavailable.
    """
    sf = raw.info["sfreq"]
    ann = sorted(
        ({"onset": a["onset"], "dur": a["duration"], "desc": a["description"]}
         for a in raw.annotations),
        key=lambda a: a["onset"],
    )
    rows = []
    cur = None
    last_cue_samp = None
    for a in ann:
        meta = _parse_desc(a["desc"])
        ph = meta["phase"]
        if ph == cue_phase:
            last_cue_samp = int(round(a["onset"] * sf))
        elif ph == stim_phase:
            # close any dangling trial without a Resp
            if cur is not None:
                rows.append(cur)
            stim_samp = int(round(a["onset"] * sf))
            offset_samp = int(round((a["onset"] + a["dur"]) * sf))
            tok = meta["token"]
            up_off = up_offsets.get(tok)
            up_samp = (stim_samp + int(round(up_off * sf))
                       if up_off is not None else np.nan)
            cur = {
                "condition": meta["condition"],
                "lexicality": meta["lexicality"],
                "token": tok,
                "accuracy": meta["accuracy"],
                "cue_samp": last_cue_samp,
                "stim_samp": stim_samp,
                "up_samp": up_samp,
                "offset_samp": offset_samp,
                "resp_samp": np.nan,
                "duration": a["dur"],
            }
        elif ph == resp_phase and cur is not None:
            cur["resp_samp"] = int(round(a["onset"] * sf))
            rows.append(cur)
            cur = None
    if cur is not None:
        rows.append(cur)

    tt = pd.DataFrame(rows)
    n_missing_up = int(tt["up_samp"].isna().sum()) if len(tt) else 0
    if n_missing_up:
        logger.warning("build_trial_table: %d trials missing UP offset "
                       "(tokens not in up_offsets)", n_missing_up)
    logger.info("build_trial_table: %d trials", len(tt))
    return tt


# Accuracy tags marking a response error, INDEPENDENT of baseline quality. The
# upstream scorer flags baseline-noise and response-errors separately (a trial can
# carry both), so response validity is the ABSENCE of any of these -- not the
# presence of a literal CORRECT tag.
RESP_ERROR_TAGS = ("RESP_ERR", "LATE_RESP", "EARLY_RESP")


def filter_trials(tt, condition, keep_response_errors, keep_noisy_baseline=True,
                  noisy_tag="NOISY_BSL", resp_error_tags=RESP_ERROR_TAGS, *,
                  subject=None, dataset=None, legacy_noisy_diagnostic=False, require_up=True):
    """Select a task's trials, mirroring ``remove_response_error``.

    ``resp_correct`` marks trials with a VALID response, defined as the ABSENCE of
    any response-error tag (``RESP_ERR``/``LATE_RESP``/``EARLY_RESP``) -- NOT the
    presence of a ``CORRECT`` tag. Baseline-noise and response-error tags are
    independent upstream (a trial can carry both), so a ``NOISY_BSL`` trial with no
    response-error tag had a valid response; only its baseline span is bad. (For
    non-``NOISY_BSL`` trials this is identical to the old ``contains(CORRECT)``.)

    Parameters
    ----------
    tt : DataFrame from :func:`build_trial_table`.
    condition : str   raw condition tag to keep (e.g. 'Yes_No').
    keep_response_errors : bool
        Keep response-error trials (True for Decision -- the pre-response UP/Offset
        kernels are unaffected by a later button error -- False for Repeat/Passive).
    keep_noisy_baseline : bool
        Keep ``NOISY_BSL`` trials in the FIT set. Their stimulus/UP/offset/response
        portion is behaviorally valid (RT distribution matches CORRECT), so with a
        valid response they carry usable signal; only their baseline span is bad,
        and that span is already excluded from the pooled mu/sd baseline
        (:func:`good_baseline_onsets`), so the z-scoring is unaffected. Default
        True implements JIA-224. False is allowed only with the explicit
        ``legacy_noisy_diagnostic=True`` sensitivity-analysis flag; production
        fits must retain these task trials.
    """
    from lexical_pipeline.behavior import response_valid_mask
    if not keep_noisy_baseline and not legacy_noisy_diagnostic:
        raise ValueError("Task fits must retain NOISY_BSL; legacy drop is diagnostic only")
    from lexical_pipeline.subject_selection import filter_subject_frame
    tt = filter_subject_frame(tt, dataset, subject=subject, condition=condition)
    df = tt[tt["condition"] == condition].copy()
    n0 = len(df)
    acc = df["accuracy"].fillna("")
    df["resp_correct"] = response_valid_mask(acc, error_tags=resp_error_tags)
    if not keep_noisy_baseline:
        df = df[~acc.str.contains(noisy_tag, na=False)]
    if not keep_response_errors:
        df = df[df["resp_correct"]]
    # UP anchor is required for the target kernels; drop trials without it.
    if require_up:
        df = df[df["up_samp"].notna()]
    n_noisy = int(df["accuracy"].str.contains(noisy_tag, na=False).sum())
    logger.info("filter_trials[%s]: %d -> %d trials (keep_response_errors=%s, "
                "keep_noisy_baseline=%s, %d NOISY_BSL kept)",
                condition, n0, len(df), keep_response_errors,
                keep_noisy_baseline, n_noisy)
    return df.reset_index(drop=True)


def good_baseline_onsets(tt, noisy_tag="NOISY_BSL"):
    """Cue onset samples of non-``NOISY_BSL`` trials (for baseline normalization)."""
    from lexical_pipeline.behavior import clean_baseline_mask
    if noisy_tag != "NOISY_BSL":
        raise ValueError("The baseline quality marker is NOISY_BSL")
    good = tt[clean_baseline_mask(tt["accuracy"])]
    return good["cue_samp"].dropna().astype(int).to_numpy()


def assemble_rerp_events(df, log_freq_map=None, include_resp=True,
                         split_resp=False, split_lex=False, nonword_sign=+0.5, *,
                         include_up=True, lexical_anchors=("UP", "Offset"),
                         frequency_anchor="UP", nudge_collisions=True):
    """Build (events, event_id, covariates) for ``linear_regression_raw``.

    One event row per (trial, anchor). Lexicality is contrast-coded on the UP and
    Offset covariate columns only (``up_lex``/``off_lex``); nuisance covariates
    ``up_logfreq`` (centered log-frequency on UP rows) and ``stim_dur`` (centered
    duration on Stim rows). Rows are sorted by sample.

    Parameters
    ----------
    df : DataFrame from :func:`filter_trials` (needs ``resp_correct``).
    log_freq_map : dict[str, float] | None
        token -> log/Zipf frequency (words). Missing/NaN -> treated as no
        frequency modulation (0 after centering).
    include_resp : bool          include a Response anchor.
    split_resp : bool            split Response into Resp (correct) / Resp_err.
    split_lex : bool
        If True, restrict the interpreted lexical contrast (``up_lex``/``off_lex``)
        to response-CORRECT trials, routing response-ERROR trials' contrast into
        separate nuisance covariates ``up_lex_err``/``off_lex_err``. This guards
        against genuine lexical misjudgments (a real word judged as a nonword)
        contaminating the stimulus-lexicality kernel with wrong-sign responses,
        while still estimating each anchor's mean kernel from ALL trials. The
        error kernels are a bonus: comparing ``up_lex_err`` to ``up_lex`` directly
        tests whether the neural lexical signature attenuates/flips on misjudged
        trials. Requires the ``resp_correct`` column; no-op if all trials correct.
    nonword_sign : float
        Contrast value for Nonword (Word = -nonword_sign). Default +0.5 so a
        covariate coefficient reads as the Nonword-Word effect.

    Returns
    -------
    events : np.ndarray (n_events, 3) int
    event_id : dict[str, int]
    covariates : pandas.DataFrame (n_events rows; up_lex, off_lex,
        up_lex_err, off_lex_err, up_logfreq, stim_dur)
    """
    log_freq_map = log_freq_map or {}
    # Centered nuisance covariates.
    dur_c = df["duration"].to_numpy(float)
    dur_c = dur_c - np.nanmean(dur_c)
    lf = np.array([log_freq_map.get(t, np.nan) for t in df["token"]], float)
    lf_words = lf[np.isfinite(lf)]
    lf_mean = lf_words.mean() if lf_words.size else 0.0
    lf_c = np.where(np.isfinite(lf), lf - lf_mean, 0.0)

    def lex_val(lex):
        return nonword_sign if lex == "Nonword" else -nonword_sign

    prefix = {"Stim": "stim", "UP": "up", "Offset": "off", "Resp": "resp"}
    lexical_anchors = tuple(lexical_anchors)
    if len(set(lexical_anchors)) != len(lexical_anchors) or not set(lexical_anchors) <= set(prefix):
        raise ValueError("Invalid lexical_anchors")
    if not include_up and ("UP" in lexical_anchors or frequency_anchor == "UP"):
        raise ValueError("Disabled UP cannot carry a lexical/frequency predictor")
    if frequency_anchor not in ("UP", "Stim", None):
        raise ValueError("frequency_anchor must be UP, Stim or None")
    # Keep historical default column order for exact compatibility.
    columns = [prefix[k]+"_lex" for k in lexical_anchors]
    columns += [prefix[k]+"_lex_err" for k in lexical_anchors]
    if frequency_anchor:
        columns += [prefix[frequency_anchor]+"_logfreq"]
    columns += ["stim_dur"]
    recs, weights = [], []
    for i, r in df.reset_index(drop=True).iterrows():
        if r["lexicality"] not in ("Word", "Nonword"):
            raise ValueError("Expected Word/Nonword lexicality")
        lv = lex_val(r["lexicality"])
        is_err = split_lex and not r["resp_correct"]
        anchors = [("Stim", r["stim_samp"])]
        if include_up:
            anchors.append(("UP", r["up_samp"]))
        anchors.append(("Offset", r["offset_samp"]))
        if include_resp and np.isfinite(r["resp_samp"]):
            anchors.append(("Resp", r["resp_samp"]))
        for anchor, sample in anchors:
            if not np.isfinite(sample):
                raise ValueError(f"Missing {anchor} sample")
            code = EVENT_CODES[anchor]
            if anchor == "Resp" and split_resp and not r["resp_correct"]:
                code = EVENT_CODES["Resp_err"]
            row = dict.fromkeys(columns, 0.0)
            if anchor in lexical_anchors:
                key = prefix[anchor]+"_lex"+("_err" if is_err else "")
                row[key] = lv
            if anchor == frequency_anchor:
                row[prefix[anchor]+"_logfreq"] = lf_c[i]
            if anchor == "Stim":
                row["stim_dur"] = dur_c[i]
            recs.append((int(sample), 0, code))
            weights.append([row[k] for k in columns])
    if not recs:
        raise ValueError("No events to assemble")
    events = np.asarray(recs, dtype=int)
    order = np.argsort(events[:, 0], kind="stable")
    events = events[order]
    covariates = pd.DataFrame(np.asarray(weights)[order], columns=columns)
    if nudge_collisions:
        n_nudge = 0
        for i in range(1, len(events)):
            if events[i, 0] <= events[i - 1, 0]:
                events[i, 0] = events[i - 1, 0] + 1
                n_nudge += 1
        if n_nudge:
            logger.info("assemble_rerp_events: nudged %d colliding samples", n_nudge)
    present = set(events[:, 2])
    event_id = {name: code for name, code in EVENT_CODES.items() if code in present}

    return events, event_id, covariates


def reduce_response_error_nuisance(events, event_id, covariates, windows):
    """Remove only an exact alias of the error-response mean FIR block.

    With one lexical class among response errors, ``resp_lex_err`` equals a
    constant times ``Resp_err``. If their windows are identical, dropping the
    former preserves the design column space and all estimable main contrasts.
    The retained Resp_err coefficient absorbs that contribution; it is not a
    separately estimated error lexical contrast. Other deficiencies still fail
    the strict rank gate. Call explicitly in both observed and permutation fits.
    """
    report = {}
    name, anchor = "resp_lex_err", "Resp_err"
    if anchor not in event_id or name not in covariates:
        return covariates, report
    if tuple(windows.get(name, ())) != tuple(windows.get(anchor, ())):
        return covariates, report
    if name not in windows or anchor not in windows:
        return covariates, report
    indicator = np.asarray(events)[:, 2] == event_id[anchor]
    weights = covariates[name].to_numpy(float)
    values = weights[indicator]
    if (values.size and np.isfinite(values).all() and values[0] != 0
            and np.all(values == values[0]) and np.all(weights[~indicator] == 0)):
        report = dict(dropped=name, retained=anchor, multiplier=float(values[0]),
                      reason="exact_alias_same_FIR_window")
        return covariates.drop(columns=[name]), report
    return covariates, report


# ---------------------------------------------------------------------------
# Time-expanded design matrix + VIF / estimability gate
# ---------------------------------------------------------------------------

def _predictor_impulses(events, event_id, covariates):
    """Yield (name, samples, values) for each event_id kernel and covariate.

    Matches linear_regression_raw's convention: event_id kernels place a unit
    impulse at every matching event sample; a covariate places its (nonzero)
    value at the sample of the event row it belongs to.
    """
    for name, code in event_id.items():
        m = events[:, 2] == code
        yield name, events[m, 0], np.ones(int(m.sum()))
    for col in covariates.columns:
        v = covariates[col].to_numpy(float)
        m = v != 0.0
        yield col, events[m, 0], v[m]


def build_design_matrix(events, event_id, covariates, windows, sfreq, n_times):
    """Sparse time-expanded (FIR) design matrix, one block per predictor.

    Returns
    -------
    X : scipy.sparse.csr_matrix, shape (n_times, total_cols)
    col_slices : dict[str, slice]   predictor name -> its column block
    """
    rows_i, cols_i, data_i = [], [], []
    col_slices = {}
    base = 0
    for name, samps, vals in _predictor_impulses(events, event_id, covariates):
        t0, t1 = windows[name]
        l0 = int(round(t0 * sfreq))
        l1 = int(round(t1 * sfreq))
        L = l1 - l0 + 1
        col_slices[name] = slice(base, base + L)
        lags = np.arange(l0, l1 + 1)
        for s, v in zip(samps, vals):
            tt = s + lags
            ok = (tt >= 0) & (tt < n_times)
            rows_i.append(tt[ok])
            cols_i.append(base + (lags[ok] - l0))
            data_i.append(np.full(int(ok.sum()), v))
        base += L
    X = sparse.csr_matrix(
        (np.concatenate(data_i), (np.concatenate(rows_i), np.concatenate(cols_i))),
        shape=(n_times, base),
    )
    return X, col_slices


def design_vif_report(X, col_slices, targets=("up_lex", "off_lex"),
                      vif_threshold=20.0, cond_threshold=1e3, *,
                      strict=False, rank_rtol=1e-10):
    """Per-predictor max VIF, condition number, and go/no-go on the target blocks.

    VIF_j = diag(pinv(corr(X)))_j. A near-singular design drives VIF up. Note two
    distinct failure modes, so ``go`` guards BOTH: (1) the target contrast
    (up_lex/off_lex) becomes non-estimable -> its VIF exceeds ``vif_threshold``;
    (2) two *other* anchors coincide (e.g. Passive's placeholder Resp == Offset)
    -> the whole design's condition number explodes past ``cond_threshold`` even
    while the target VIF stays low. Empirically (D0028, all runs) the target
    contrast is well-identified (VIF ~1.1-1.4) even late-only, because up_lex/
    off_lex are lexicality-contrast-weighted and separable regardless of the raw
    UP->offset gap; the gate mainly catches coincident-anchor mistakes.
    """
    XtX = np.asarray((X.T @ X).todense(), dtype=float)
    d = np.sqrt(np.diag(XtX))
    nz = d > 0
    report = {"n_cols": int(XtX.shape[0]), "n_zero_cols": int((~nz).sum())}

    # Correlation matrix on non-degenerate columns; VIF = diag(pinv(R)).
    Xtx = XtX[np.ix_(nz, nz)]
    dd = np.sqrt(np.diag(Xtx))
    R = Xtx / np.outer(dd, dd)
    vif_full = np.full(XtX.shape[0], np.nan)
    try:
        vif_full[nz] = np.diag(np.linalg.pinv(R, rcond=1e-12))
    except np.linalg.LinAlgError:
        vif_full[nz] = np.inf

    per_pred = {}
    for name, sl in col_slices.items():
        block = vif_full[sl]
        finite = block[np.isfinite(block)]
        per_pred[name] = float(finite.max()) if finite.size else np.nan
    report["max_vif_per_predictor"] = per_pred

    eig = np.linalg.eigvalsh(R)
    if strict:
        rank = int(np.count_nonzero(eig > rank_rtol * eig.max())) if eig.size else 0
        report.update(rank=rank, n_active_cols=int(nz.sum()), rank_rtol=rank_rtol,
                      full_rank=rank == int(nz.sum()) and rank > 0)
    pos = eig[eig > 0]
    report["condition_number"] = float(pos.max() / pos.min()) if pos.size else np.inf

    target_vif = [per_pred.get(t, np.inf) for t in targets]
    report["target_max_vif"] = float(np.nanmax(target_vif)) if target_vif else np.inf
    report["targets"] = list(targets)
    report["vif_threshold"] = vif_threshold
    report["cond_threshold"] = cond_threshold
    report["go"] = bool(
        np.isfinite(report["target_max_vif"])
        and report["target_max_vif"] < vif_threshold
        and report["condition_number"] < cond_threshold
    )
    if strict:
        target_active = all(t in col_slices and nz[col_slices[t]].all() for t in targets)
        report["targets_active"] = bool(target_active)
        if not report["full_rank"]:
            report["condition_number"] = float("inf")
        report["go"] = bool(report["go"] and report["full_rank"] and target_active)
    return report
