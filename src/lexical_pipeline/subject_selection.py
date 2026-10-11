"""Opt-in, dataset/condition-specific subject exclusions (JIA-94).

Set LEXPIPE_SUBJECT_POLICY to an immutable JSON file. With no policy, existing
cohorts and trial filters are unchanged. This module never decides trial quality.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import logging
import os
from pathlib import Path
import re

ENV = "LEXPIPE_SUBJECT_POLICY"
_CONDITIONS = {"Yes_No": "Decision", ":=:": "Passive"}
_DATASETS = {"LexicalDecRepNoDelay": "LexicalNoDelay"}
logger = logging.getLogger(__name__)


def subject_id(value):
    """Normalize BIDS sub- prefix without fuzzy matching or integer conversion."""
    value = str(value).removeprefix("sub-")
    if not re.fullmatch(r"[A-Za-z0-9]+", value):
        raise ValueError(f"Invalid subject ID: {value!r}")
    return value


def condition_name(value):
    return _CONDITIONS.get(value, value)


def dataset_name(value):
    return _DATASETS.get(value, value)


@lru_cache(maxsize=16)
def _load(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if set(data) != {"version", "datasets"} or data["version"] != 1:
        raise ValueError("Subject policy requires version=1 and datasets")
    if not isinstance(data["datasets"], dict):
        raise ValueError("Subject policy datasets must be a mapping")
    normalized = {}
    for dataset, rules in data["datasets"].items():
        if not isinstance(dataset, str) or not dataset.strip() or not isinstance(rules, dict):
            raise ValueError("Each dataset needs a nonempty name and condition mapping")
        name = dataset_name(dataset)
        if name in normalized:
            raise ValueError(f"Duplicate dataset alias: {name}")
        normalized[name] = {}
        for condition, subjects in rules.items():
            cond = condition_name(condition)
            if cond not in ("*", "Decision", "Repeat", "Passive"):
                raise ValueError(f"Unknown subject-policy condition: {condition!r}")
            if cond in normalized[name] or not isinstance(subjects, list):
                raise ValueError(f"Duplicate condition or invalid subject list: {condition}")
            if any(not isinstance(s, str) for s in subjects):
                raise ValueError("Subject IDs must be strings")
            normalized[name][cond] = tuple(sorted({subject_id(s) for s in subjects}))
    result = {"path": path, "sha256": hashlib.sha256(raw).hexdigest(),
              "version": 1, "datasets": normalized}
    logger.warning("Subject exclusion policy: %s", json.dumps(result, sort_keys=True))
    return result


def policy_provenance(policy=None):
    """Return the resolved policy snapshot; empty dict means disabled.

    Contents are frozen on first use per absolute path in a process. Use a new
    file path/new process after changing a policy; retain the JSON with outputs.
    Passing False explicitly disables environment lookup (e.g. a frozen reader).
    """
    path = os.environ.get(ENV) if policy is None else policy
    if not path:
        return {}
    # Return an independent object so callers cannot mutate the cached policy.
    return json.loads(json.dumps(_load(str(Path(path).expanduser().resolve()))))


def excluded_subjects(dataset, condition=None, *, excluded=(), policy=None):
    """Union configured exclusions with legacy flags.

    A sequence of conditions requests a common cohort and uses the union of
    their exclusions. None checks only the dataset-wide '*' rule; it must not
    be used in place of a known task at the final selection boundary.
    """
    result = {subject_id(s) for s in (excluded or ())}
    snapshot = policy_provenance(policy)
    if not snapshot:
        return result
    if not dataset:
        raise ValueError("Enabled subject policy requires an explicit dataset")
    rules = snapshot["datasets"].get(dataset_name(dataset), {})
    if not rules:
        return result
    result.update(rules.get("*", ()))
    conditions = [condition] if isinstance(condition, str) else (condition or ())
    for name in conditions:
        name = condition_name(name)
        if name not in ("Decision", "Repeat", "Passive"):
            raise ValueError(f"Unknown analysis condition: {name!r}")
        result.update(rules.get(name, ()))
    return result


def subject_excluded(subject, dataset, condition=None, *, excluded=(), policy=None):
    return subject_id(subject) in excluded_subjects(
        dataset, condition, excluded=excluded, policy=policy)


def select_subjects(subjects, dataset, condition=None, *, excluded=(), policy=None):
    """Preserve input order and spelling; remove only explicitly excluded IDs."""
    drop = excluded_subjects(dataset, condition, excluded=excluded, policy=policy)
    return [s for s in subjects if subject_id(s) not in drop]


def filter_subject_frame(frame, dataset, *, subject_col="subject", condition_col=None,
                         subject=None, condition=None, excluded=(), policy=None):
    """Filter trial/feature rows by subject and task, preserving index/order.

    For one subject use subject=...; for mixed task rows use condition_col=....
    This is independent of response/noise/RT masks. Disabled policy is a no-op.
    """
    if not policy_provenance(policy) and not excluded:
        return frame
    if subject is None and subject_col not in frame:
        raise ValueError(f"Subject filtering needs {subject_col!r} or subject=")
    if condition_col is not None and condition_col not in frame:
        raise ValueError(f"Subject filtering needs {condition_col!r}")
    subjects = frame[subject_col] if subject is None else [subject] * len(frame)
    conditions = frame[condition_col] if condition_col else [condition] * len(frame)
    keep = [not subject_excluded(s, dataset, c, excluded=excluded, policy=policy)
            for s, c in zip(subjects, conditions)]
    return frame.loc[keep].copy()


def require_subject(subject, dataset, condition=None, *, policy=None):
    """Reject a direct request for an excluded cell before loading/writing data.

    Cohort runners should call select_subjects/subject_excluded and omit that
    cell. A direct single-cell call fails explicitly; it cannot fake completion.
    """
    if subject_excluded(subject, dataset, condition, policy=policy):
        raise ValueError(f"Subject policy excludes {dataset}/{condition}/{subject}; "
                         "omit this cell from the run plan")


def require_policy_match(record, *, key="subject_policy", policy=None):
    """Refuse an old frozen plan/cache under a different cohort policy."""
    current = policy_provenance(policy)
    saved = record.get(key, {})
    if saved != current:
        raise ValueError("Subject policy differs from frozen plan/cache; rebuild "
                         "the plan/data in a separate output root")


def main():
    """CLI cohort preview; safe to use before sbatch submission."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default=None)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--condition", nargs="*", default=None)
    parser.add_argument("--subjects", nargs="+", required=True)
    args = parser.parse_args()
    selected = select_subjects(args.subjects, args.dataset, args.condition, policy=args.policy)
    print(json.dumps({"subjects": selected, "subject_policy": policy_provenance(args.policy)}, indent=2))


if __name__ == "__main__":
    main()
