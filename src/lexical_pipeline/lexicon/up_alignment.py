"""Uniqueness-point (UP) aligned epoching utilities.

The stimuli are spoken words/nonwords with forced-alignment phoneme timing in
``<annotations_dir>/<token>_phones.txt``. Each token has a uniqueness point (UP,
words) / deviation point (DP, nonwords) -- a 1-indexed phoneme position stored in
the stimulus-properties CSV (``uniqueness_point`` column).

This module converts that phoneme index into a per-trial time offset (seconds
from auditory-stimulus onset) and cuts ``Auditory_stim`` epochs re-aligned to
that moment -- i.e. time-locked to when the word becomes lexically identifiable.

Dataset-agnostic: all stimulus paths are passed in by the caller (the per-dataset
driver supplies them from ``dataset.toml``). Mirrors the per-trial event-shifting
used for the Delay phase in the epoching engine, but shifts by the UP-phoneme
onset instead of the stimulus duration.

Also builds the UPShuffle null control: ``shuffle_up_indices`` swaps the UP
phoneme index between the two ``up_bin`` groups so every trial keeps its
acoustics, identity, lexicality and bin label while its landmark becomes a real
but wrong one borrowed from the opposite bin. ``cut_up_aligned_epochs`` is
unchanged by this -- it consumes whatever ``token -> offset`` mapping it is
given, so the null is just a different dict.
"""
import csv
import logging
from pathlib import Path

import mne
import numpy as np

logger = logging.getLogger(__name__)


def load_last_phone_onsets(stim_csv, ann_dir, *, wav_durations=None):
    """Return one last-phone **start** per CSV token, or fail on invalid input.

    Unlike the historical UP loader, this never silently skips tokens. All
    intervals must be finite, nonnegative, ordered and nonoverlapping. Optional
    ``wav_durations`` maps every token to its measured WAV duration in seconds;
    when supplied, LP must also lie strictly inside the audio. The driver owns
    audio discovery and the annotated-offset vs last-phone-end timing audit.
    """
    offsets = {}
    with open(stim_csv, newline="") as stream:
        reader = csv.DictReader(stream)
        if "content" not in (reader.fieldnames or []):
            raise ValueError(f"{stim_csv}: missing content column")
        for row in reader:
            token = row["content"].strip()
            if not token or token in offsets or Path(token).name != token:
                raise ValueError(f"Invalid or duplicate stimulus token: {token!r}")
            path = Path(ann_dir) / f"{token}_phones.txt"
            phones = []
            previous_end = 0.0
            with path.open() as annotation:
                for line_number, line in enumerate(annotation, 1):
                    if not line.strip():
                        continue
                    fields = line.split()
                    if len(fields) != 3:
                        raise ValueError(f"{path}:{line_number}: expected start end PHONE")
                    start, end = map(float, fields[:2])
                    if (not np.isfinite([start, end]).all()
                            or start < previous_end or start >= end):
                        raise ValueError(f"{path}:{line_number}: invalid/nonmonotonic interval")
                    phones.append((start, end))
                    previous_end = end
            if not phones:
                raise ValueError(f"{path}: empty phone annotation")
            onset = phones[-1][0]
            if wav_durations is not None:
                duration = wav_durations.get(token, np.nan)
                if not np.isfinite(duration) or not 0 <= onset < duration:
                    raise ValueError(f"{token}: LP {onset} outside WAV duration {duration}")
            offsets[token] = onset
    if not offsets:
        raise ValueError(f"{stim_csv}: no stimulus tokens")
    return offsets


def read_phone_timings(token, ann_dir):
    """Read forced-alignment phoneme timings for one token.

    File format: tab-separated ``start  end  PHONE`` per line, times in seconds
    relative to stimulus onset. Returns a list of ``(phone, start, end)`` tuples
    in order, or ``None`` if the annotation file is absent/empty.
    """
    import os
    path = os.path.join(ann_dir, f"{token}_phones.txt")
    if not os.path.exists(path):
        return None
    out = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3:
                out.append((parts[2], float(parts[0]), float(parts[1])))
    return out or None


def load_up_offsets(stim_csv, ann_dir, *, up_index=None):
    """Build ``dict[token -> offset_seconds]`` for UP-aligned epoching.

    ``offset`` is the onset time of the UP-th phoneme (relative to stimulus
    onset). When ``UP == n_phonemes + 1`` (word unique only at offset) the
    offset is the end time of the last phoneme (the word offset). Words use UP,
    nonwords use DP -- both are 1-indexed phoneme positions in the same column.

    ``up_index`` optionally overrides the CSV's ``uniqueness_point`` per token
    (``dict[token -> 1-indexed phoneme position]``). Tokens absent from it keep
    their CSV value. This is how the UPShuffle null control re-points the
    landmark: the index changes, but it is still resolved through the token's
    OWN forced-alignment file, so the offset always lands on a real phoneme
    onset of that token (or its word offset). Leave it ``None`` for the true UP.
    """
    offsets = {}
    with open(stim_csv, newline="") as f:
        for row in csv.DictReader(f):
            token = row.get("content")
            up_raw = row.get("uniqueness_point", "")
            if not token or up_raw == "":
                continue
            phones = read_phone_timings(token, ann_dir)
            if not phones:
                logger.warning(f"UP offsets: no phone annotation for {token!r}")
                continue
            up = int(up_raw) if up_index is None else int(up_index.get(token, up_raw))
            if up <= len(phones):
                offsets[token] = phones[up - 1][1]      # UP phoneme onset
            else:
                offsets[token] = phones[-1][2]          # word offset (last end)
    return offsets


def load_up_bins(stim_csv):
    """Build ``dict[token -> up_bin]`` from the stimulus-properties CSV.

    ``up_bin`` is the DESIGN factor ('early' / 'late' -- the w4/nw4 vs w7/nw7
    stimulus groups the experiment actually manipulated). It is deliberately NOT
    re-derived from the computed ``uniqueness_point`` column, so it stays stable
    when the landmark truth changes.
    """
    bins = {}
    with open(stim_csv, newline="") as f:
        for row in csv.DictReader(f):
            token = row.get("content")
            up_bin = row.get("up_bin", "")
            if not token or up_bin == "":
                continue
            bins[token] = up_bin
    return bins


def load_up_indices(stim_csv):
    """Build ``dict[token -> uniqueness_point]`` (1-indexed phoneme position)."""
    indices = {}
    with open(stim_csv, newline="") as f:
        for row in csv.DictReader(f):
            token = row.get("content")
            up_raw = row.get("uniqueness_point", "")
            if not token or up_raw == "":
                continue
            indices[token] = int(up_raw)
    return indices


def shuffle_up_indices(stim_csv, *, seed):
    """Swap UP phoneme indices between the two ``up_bin`` groups (UPShuffle null).

    Pairs the early-bin and late-bin tokens by a single random bijection and
    exchanges their ``uniqueness_point`` indices. Every token therefore keeps its
    acoustics, identity, lexicality and ``up_bin`` label -- only the landmark
    index is wrong, and it is wrong by borrowing a real index from the opposite
    bin. The bijection (rather than sampling with replacement) makes each group
    receive the other group's index pool exactly, with no resampling drift.

    Shuffling the INDEX rather than the offset in seconds is what keeps the
    result physically meaningful: ``load_up_offsets(..., up_index=...)`` resolves
    the borrowed index through the token's own annotation, so the shuffled
    landmark still sits on one of that token's real phoneme onsets.

    Parameters
    ----------
    stim_csv : str    stimulus-properties CSV (needs ``content``, ``up_bin``,
                      ``uniqueness_point``)
    seed : int        RNG seed (deterministic; ``np.random.default_rng``)

    Returns
    -------
    (dict[str, int], list[dict])
        token -> shuffled UP index, and a per-token audit record
        (``content``, ``up_bin``, ``up_index_true``, ``up_index_new``,
        ``donor_token``) for provenance.

    Notes
    -----
    This is a CROSS-group exchange, not a within-group permutation -- do not
    reach for ``stats.permutation.within_group_permutation_indices``, which
    permutes inside each block and would leave every index in its own bin.
    """
    bins = load_up_bins(stim_csv)
    indices = load_up_indices(stim_csv)

    groups = {}
    for token, up_bin in bins.items():
        if token in indices:
            groups.setdefault(up_bin, []).append(token)
    if set(groups) != {"early", "late"}:
        raise ValueError(
            f"shuffle_up_indices expects exactly the up_bin values "
            f"{{'early', 'late'}}, got {sorted(groups)}."
        )
    early, late = sorted(groups["early"]), sorted(groups["late"])
    if len(early) != len(late):
        raise ValueError(
            f"shuffle_up_indices needs equally sized bins to pair one-to-one, "
            f"got early={len(early)} late={len(late)}. Extend this function "
            f"with an explicit rule before running an unbalanced stimulus set."
        )

    rng = np.random.default_rng(seed)
    pairing = rng.permutation(len(late))

    new_index, donor = {}, {}
    for i, e_token in enumerate(early):
        l_token = late[pairing[i]]
        new_index[e_token], donor[e_token] = indices[l_token], l_token
        new_index[l_token], donor[l_token] = indices[e_token], e_token

    audit = [
        {
            "content": token,
            "up_bin": bins[token],
            "up_index_true": indices[token],
            "up_index_new": new_index[token],
            "donor_token": donor[token],
        }
        for token in sorted(new_index)
    ]
    return new_index, audit


def read_up_offset_map(csv_path, *, token_col="content", offset_col="up_offset_new"):
    """Read a frozen ``token -> offset_seconds`` map produced ahead of a run.

    Consumes a CSV the caller generated and committed, so an epoching job needs
    no RNG, no stimulus-properties CSV and no annotation directory at run time.
    That matters here: the UP landmark used to be resolved from the git working
    tree mid-run, and a branch checkout during a job silently changed it.
    """
    offsets = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for col in (token_col, offset_col):
            if col not in (reader.fieldnames or []):
                raise ValueError(
                    f"{csv_path}: expected column {col!r}, found "
                    f"{reader.fieldnames}."
                )
        for row in reader:
            token = row.get(token_col)
            raw = row.get(offset_col, "")
            if not token or raw == "":
                continue
            offsets[token] = float(raw)
    if not offsets:
        raise ValueError(f"{csv_path}: no usable rows.")
    return offsets


def _token_from_description(desc):
    """Extract the stimulus token from a hierarchical annotation description.

    e.g. ``'Auditory_stim/Yes_No/Word/humor/CORRECT'`` -> ``'humor'`` (index 3).
    """
    parts = desc.split("/")
    return parts[3] if len(parts) > 3 else None


def cut_up_aligned_epochs(raw, events, event_id, condition, tmin, tmax,
                          up_offsets, logger=logger):
    """Compatibility wrapper: retain UP rounding, padding and missing-token policy."""
    return cut_landmark_aligned_epochs(
        raw, events, event_id, condition, tmin, tmax, up_offsets,
        logger=logger, landmark="UP", strict=False,
    )


def cut_landmark_aligned_epochs(raw, events, event_id, condition, tmin, tmax,
                                offsets, logger=logger, *, landmark="landmark",
                                strict=True):
    """Cut ``Auditory_stim`` epochs at token-specific landmark offsets.

    Mirrors the Delay-phase event shifting in the epoching engine but shifts each
    event by its token's offset instead of the stimulus duration. The default
    strict mode rejects missing/nonfinite offsets, event mismatches and boundary
    drops (reporting source events), so a new alignment cannot silently change
    the trial population. The UP wrapper retains historical warn/drop behavior.

    Parameters
    ----------
    raw : mne.io.Raw
    events, event_id : output of ``mne.events_from_annotations(raw)``
    condition : str   one of the raw condition tags ('Yes_No', 'Repeat', ':=:')
    tmin, tmax : float   epoch window (the ``+/-0.5`` padding matches Delay)
    offsets : dict[str, float]   token -> offset seconds

    Returns
    -------
    mne.Epochs | None
        UP-aligned epochs (original event names; caller runs ``pick_event_name``
        and saving), or ``None`` if nothing alignable.
    """
    src_events = [e for e in event_id.keys() if f"Auditory_stim/{condition}" in e]
    if not src_events:
        logger.warning(f"{landmark}: no Auditory_stim events for condition={condition!r}. "
                       "Skipping.")
        return None

    sfreq = raw.info["sfreq"]
    src_set = set(src_events)
    code_set = set(event_id[n] for n in src_events if n in event_id)

    # Auditory_stim events (sample-ordered) and matching annotations (onset-ordered).
    aud_events_arr = events[np.isin(events[:, 2], list(code_set))].copy()
    aud_anns = sorted(
        [ann for ann in raw.annotations if ann["description"] in src_set],
        key=lambda a: a["onset"],
    )
    if len(aud_events_arr) != len(aud_anns):
        if strict:
            raise ValueError(f"{landmark}: event/annotation count mismatch for {condition}")
        logger.warning(
            f"{landmark}: events ({len(aud_events_arr)}) and annotations "
            f"({len(aud_anns)}) count mismatch for Auditory_stim/{condition}. "
            "Skipping."
        )
        return None

    # Shift each event sample by its token's UP offset; drop unmatched tokens.
    offset_events = aud_events_arr.copy()
    keep = np.ones(len(aud_anns), dtype=bool)
    missing = []
    for i, ann in enumerate(aud_anns):
        token = _token_from_description(ann["description"])
        off = offsets.get(token)
        if strict and (off is None or not np.isfinite(off) or off < 0):
            raise ValueError(f"{landmark}: missing/invalid offset for token {token!r}")
        if off is None:
            keep[i] = False
            missing.append(token)
            continue
        offset_events[i, 0] += int(round(off * sfreq))

    if missing:
        logger.warning(
            f"{landmark}: dropping {int((~keep).sum())} trials with no {landmark} offset "
            f"(tokens: {sorted(set(missing))})"
        )
    offset_events = offset_events[keep]
    if len(offset_events) == 0:
        logger.warning(f"{landmark}: no alignable trials for condition={condition!r}.")
        return None
    order = offset_events[:, 0].argsort()
    offset_events = offset_events[order]

    # Restrict event_id to codes actually present (avoids MNE zero-event error).
    present = set(offset_events[:, 2])
    code_to_name = {event_id[n]: n for n in src_events if n in event_id}
    offset_event_id = {code_to_name[c]: c for c in present if c in code_to_name}

    epochs = mne.Epochs(
        raw,
        events=offset_events,
        event_id=offset_event_id,
        tmin=tmin - 0.5,
        tmax=tmax + 0.5,
        preload=True,
        baseline=None,
    )
    if strict and len(epochs) != len(offset_events):
        source_events = aud_events_arr[keep][order]
        dropped = [(source_events[i].tolist(), reason)
                   for i, reason in enumerate(epochs.drop_log) if reason]
        raise ValueError(f"{landmark}: epoch drops (source event, reason): {dropped}")
    return epochs
