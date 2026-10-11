"""Behavioral QC: baseline quality is independent of task response validity.

JIA-224: only a consumer of pre-Cue baseline samples excludes NOISY_BSL.
Task/phase-specific response-error exemptions remain the caller's responsibility.
"""
from __future__ import annotations

import ast
import re
import numpy as np

NOISY_BASELINE_POLICY = "noisy_bsl_precue_only_v2"
RESPONSE_ERRORS = frozenset({"RESP_ERR", "EARLY_RESP", "LATE_RESP"})
KNOWN_TAGS = RESPONSE_ERRORS | {"CORRECT", "NOISY_BSL"}


def annotation_tags(value, *, error_tags=RESPONSE_ERRORS):
    """Parse metadata lists, list strings, or delimiter-separated accuracy tags.

    Missing/unknown annotations raise: they are not evidence of a valid trial.
    Dataset-specific error tags may be supplied explicitly.
    """
    if isinstance(value, str):
        value = value.strip()
        if value.startswith(("[", "(")):
            try:
                value = ast.literal_eval(value)
            except (SyntaxError, ValueError) as exc:
                raise ValueError(f"Malformed response annotation: {value!r}") from exc
        else:
            value = re.split(r"[\s,+;|/]+", value)
    if not isinstance(value, (list, tuple, set, frozenset, np.ndarray)):
        raise ValueError(f"Missing/malformed response annotation: {value!r}")
    tags = frozenset(value)
    if not tags or not tags <= (frozenset(error_tags) | {"CORRECT", "NOISY_BSL"}):
        raise ValueError(f"Unknown/empty response annotation: {value!r}")
    return tags


def response_valid(value, *, error_tags=RESPONSE_ERRORS):
    """Keep NOISY_BSL-only task trials; any independent response error wins."""
    return not bool(annotation_tags(value, error_tags=error_tags) & set(error_tags))


def response_valid_mask(values, *, error_tags=RESPONSE_ERRORS):
    """Boolean mask in input order, accepting a Series or an iterable of tags."""
    return np.asarray([response_valid(v, error_tags=error_tags) for v in values], bool)


def clean_baseline_mask(values):
    """Select pre-Cue references only; response errors do not invalidate baseline."""
    return np.asarray(["NOISY_BSL" not in annotation_tags(v) for v in values], bool)


def clean_baseline_epochs(epochs):
    """Select baseline references using resp_annotation; never select task epochs.

    Metadata is required so an unverified baseline cannot silently contaminate
    normalization. This applies to Epochs and EpochsTFR. No input is mutated.
    """
    metadata = getattr(epochs, "metadata", None)
    if metadata is None or "resp_annotation" not in metadata:
        raise ValueError("Pre-Cue baseline requires resp_annotation metadata")
    keep = clean_baseline_mask(metadata["resp_annotation"])
    if not keep.any():
        raise ValueError("No clean pre-Cue baseline trials remain")
    return epochs if keep.all() else epochs[keep]


def require_trial_policy(saved, *, context="cache"):
    """Reject caches whose derived trial flags/membership predate this policy."""
    if saved != NOISY_BASELINE_POLICY:
        raise ValueError(f"{context}: trial policy {saved!r} != "
                         f"{NOISY_BASELINE_POLICY!r}; rebuild this product")
