"""Resolve which stimulus tokens an analysis should run on.

Why this exists
---------------
A stimulus CSV lists the tokens a paradigm *designed*; it does not say which
ones a given BIDS root actually *presented*. In the NoDelay dataset those are
not the same set: ``stim_properties.csv`` has 168 tokens, but the excluded
subjects (D0024..D0029) were run on a different stimulus list, so the retained
cohort only ever heard 84 of them. Analysing the design list silently mixes in
84 tokens no retained subject was exposed to, which is not a subset difference
but a different stimulus distribution -- e.g. positional-phoneme lexicality
decoding reads AUC 0.867 on all 168 and 0.736 on the presented 84.

``resolve_token_set`` makes that choice explicit and one line long.

Provenance of the "presented" set
---------------------------------
Presented-ness is read from ``derivatives/behav/`` (via
``retained_trial_counts``), *not* from ``sub-*/ieeg/*_events.tsv``. The behav
derivatives cover the whole analysed cohort and are what the epoch/decoding
pipelines are built from; a raw BIDS root may hold only a subset of subjects, in
which case filtering its events by an exclusion list removes nothing and quietly
returns a pool that was never exclusion-filtered at all.

Dataset-agnostic: every path is injected by the caller (a driver passes them
from its ``dataset.toml``). Nothing here assumes a token count, a phoneme count,
or which optional columns the stimulus CSV carries.
"""
from __future__ import annotations

import glob
import logging
import os

import pandas as pd

logger = logging.getLogger(__name__)

#: Columns every dataset's stimulus CSV is expected to provide. Anything else
#: (``log_freq``, ``up_bin``, ...) is dataset-specific and must not be relied on
#: by shared analysis code -- the Uniqueness Point dataset and NoDelay only
#: overlap on these.
CORE_COLUMNS = ("content", "word_type", "neighborhood_density", "phonemes",
                "uniqueness_point")

MODES = ("all", "presented", "match")


def retained_trial_counts(bids_root, excluded_subj, require_correct=True, *, dataset=None):
    """Count trials per token among the *retained* subjects.

    Reads ``derivatives/behav/sub-*/behav/*desc-trial_end.tsv`` (one row per
    trial: ``content`` = token, ``response`` = list-string). Subjects in
    ``excluded_subj`` are dropped. With ``require_correct`` (default) only trials
    with no response-error tag are counted (including ``NOISY_BSL``-only) -- the
    same rule as ``remove_response_error`` in the dataset builder.

    Returns ``(counts: dict[token -> n_trials], retained_subjects: list[str])``.
    """
    from lexical_pipeline.subject_selection import (filter_subject_frame,
        policy_provenance, subject_excluded)
    if dataset is None and policy_provenance():
        from lexical_pipeline.config import load
        dataset = load(os.path.join(bids_root, "code", "dataset.toml")).output_task
    excluded = set(excluded_subj or [])
    pattern = os.path.join(bids_root, "derivatives", "behav", "sub-*", "behav",
                           "*desc-trial_end.tsv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No behav trial files found under {pattern}. Subject-aware matching "
            f"needs them; pass --no_subject_filter to fall back to stimulus-only "
            f"matching."
        )
    counts = {}
    retained = []
    for f in files:
        subj = os.path.basename(f).split("_")[0].replace("sub-", "")
        if subject_excluded(subj, dataset, excluded=excluded):
            continue
        d = pd.read_csv(f, sep="\t")
        d = filter_subject_frame(d, dataset, subject=subj, condition_col="task_type")
        if d.empty and policy_provenance():
            continue
        retained.append(subj)
        if require_correct:
            from lexical_pipeline.behavior import response_valid_mask
            d = d[response_valid_mask(d["response"])]
        for tok, n in d["content"].value_counts().items():
            counts[tok] = counts.get(tok, 0) + int(n)
    return counts, sorted(retained)


def resolve_token_set(mode, stim_csv, bids_root=None, excluded_subj=(),
                      match_csv=None, min_trials=1, require_correct=True):
    """Return the stimulus table restricted to the tokens an analysis should use.

    Parameters
    ----------
    mode : {'all', 'presented', 'match'}
        ``all``       -- every token in ``stim_csv`` (the design list).
        ``presented`` -- only tokens with >= ``min_trials`` retained-subject
                         trials. This is the honest default for any analysis
                         whose conclusion is compared against neural data.
        ``match``     -- only tokens listed in ``match_csv`` (a matched-token
                         table with a ``token`` column, e.g. the caliper-matched
                         sets under ``decoding/config/``).
    stim_csv : str
        Path to the stimulus properties CSV (needs at least ``content``).
    bids_root : str, optional
        Required for ``mode='presented'`` (locates ``derivatives/behav``).
    excluded_subj : sequence[str]
        Subjects dropped before counting trials (``mode='presented'``).
    match_csv : str, optional
        Required for ``mode='match'``.
    min_trials : int
        Minimum retained-subject trials for ``mode='presented'``.
    require_correct : bool
        Count response-valid task trials (``mode='presented'``).

    Returns
    -------
    pandas.DataFrame
        ``stim_csv``'s rows for the selected tokens, plus a ``token`` column
        (lowercased ``content``, the join key used by the matched-token tables)
        and ``n_trials_retained`` (NaN when trial counts were not consulted).
        Row order follows ``stim_csv``.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    d = pd.read_csv(stim_csv)
    missing = [c for c in CORE_COLUMNS if c not in d.columns]
    if missing:
        raise ValueError(
            f"{stim_csv} is missing required column(s) {missing}. Shared analysis "
            f"code only relies on {list(CORE_COLUMNS)}."
        )
    d["token"] = d["content"].astype(str).str.lower()
    d["n_trials_retained"] = float("nan")
    n_all = len(d)

    if mode == "all":
        logger.info("Token set 'all': %d tokens from %s (the DESIGN list -- may "
                    "include tokens no subject was presented).", n_all, stim_csv)
        return d.reset_index(drop=True)

    if mode == "presented":
        if not bids_root:
            raise ValueError("mode='presented' needs bids_root (for derivatives/behav).")
        counts, retained = retained_trial_counts(
            bids_root, excluded_subj, require_correct=require_correct)
        counts = {str(t).lower(): n for t, n in counts.items()}
        d["n_trials_retained"] = d["token"].map(counts)
        keep = d["n_trials_retained"].fillna(0) >= min_trials
        # Tokens the cohort heard but the stimulus CSV does not describe: a real
        # metadata gap, not a filter outcome, so it is surfaced rather than dropped.
        unknown = sorted(set(counts) - set(d["token"]))
        if unknown:
            logger.warning("%d presented token(s) absent from %s: %s",
                           len(unknown), os.path.basename(stim_csv), unknown[:10])
        d = d[keep].reset_index(drop=True)
        logger.info(
            "Token set 'presented': %d/%d tokens with >= %d %s trial(s) across "
            "%d retained subjects (excluded=%s).",
            len(d), n_all, min_trials,
            "correct" if require_correct else "any-response",
            len(retained), sorted(set(excluded_subj or [])),
        )
        return d

    # mode == "match"
    if not match_csv:
        raise ValueError("mode='match' needs match_csv.")
    m = pd.read_csv(match_csv)
    if "token" not in m.columns:
        raise ValueError(f"{match_csv} has no 'token' column.")
    matched = {str(t).lower() for t in m["token"]}
    d = d[d["token"].isin(matched)].reset_index(drop=True)
    absent = sorted(matched - set(d["token"]))
    if absent:
        logger.warning("%d matched token(s) not found in %s: %s",
                       len(absent), os.path.basename(stim_csv), absent[:10])
    logger.info("Token set 'match': %d/%d tokens from %s.",
                len(d), n_all, os.path.basename(match_csv))
    return d


def describe_token_set(d, label=""):
    """Log the lexicality x neighborhood balance of a resolved token set.

    Balance is a property of the *selected* tokens, not of the design: the
    NoDelay design is 42/42/42/42 but its presented 84 is 21/21/20/22. Analyses
    that quote a design balance they did not verify get this wrong.
    """
    n = len(d)
    has_nb = "neighborhood_density" in d.columns and d["neighborhood_density"].notna().any()
    parts = [f"{label}n={n}"]
    if "word_type" in d.columns:
        vc = d["word_type"].value_counts().to_dict()
        parts.append("word_type=" + ", ".join(f"{k}:{v}" for k, v in sorted(vc.items())))
    if has_nb:
        tab = pd.crosstab(d["neighborhood_density"], d["word_type"])
        parts.append("neighborhood x word_type=\n" + tab.to_string())
    else:
        parts.append("neighborhood_density: EMPTY (not available in this dataset)")
    logger.info(" | ".join(parts))
