"""Command-line interface for the JIA-84 storage guard."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import sys
import time
import tomllib
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

from . import core


DEFAULT_CONFIG = Path(__file__).with_name("storage_guard.toml")
CONFIG_SCHEMA_VERSION = 1
RECOVERY_CATALOG_ANCHOR = Path("/hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access")


@dataclasses.dataclass(frozen=True, slots=True)
class RootConfig:
    root_id: str
    source_root: Path
    backup_root: Path


@dataclasses.dataclass(frozen=True, slots=True)
class GuardConfig:
    path: Path
    catalog_root: Path
    workers: int
    metadata_policy: str
    roots: tuple[RootConfig, ...]

    def root(self, root_id: str) -> RootConfig:
        for item in self.roots:
            if item.root_id == root_id:
                return item
        raise core.GuardError(f"unknown configured root: {root_id}")


def _absolute_path(value: object, *, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise core.GuardError(f"{field} must be a non-empty path string")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise core.GuardError(f"{field} must be an absolute path without '..': {value!r}")
    return path


def _require_under(path: Path, anchor: Path, *, field: str) -> None:
    if not path.is_relative_to(anchor):
        raise core.GuardError(f"{field} must remain below {anchor}: {path}")
    resolved_anchor = anchor.resolve(strict=True)
    resolved_path = path.resolve(strict=False)
    if not resolved_path.is_relative_to(resolved_anchor):
        raise core.GuardError(f"{field} resolves outside {anchor}: {path}")


def _validate_root_id(root_id: str) -> None:
    if not root_id or "/" in root_id or root_id in {".", ".."}:
        raise core.GuardError(f"invalid root id: {root_id!r}")


def _same_inventory_metadata(expected: core.Entry, current: core.Entry) -> bool:
    return (
        expected.relative_path == current.relative_path
        and expected.entry_type == current.entry_type
        and expected.size_bytes == current.size_bytes
        and expected.mode == current.mode
        and expected.uid == current.uid
        and expected.gid == current.gid
        and expected.mtime_ns == current.mtime_ns
        and expected.ctime_ns == current.ctime_ns
        and expected.inode == current.inode
        and expected.nlink == current.nlink
        and expected.symlink_target == current.symlink_target
    )


def _assert_manifest_matches_current_metadata(
    root: Path,
    expected: Sequence[core.Entry],
) -> None:
    current = core.scan_tree(root)
    if len(expected) != len(current):
        raise core.GuardError(
            f"source inventory differs from frozen manifest: expected {len(expected)} entries, found {len(current)}"
        )
    for frozen, observed in zip(expected, current):
        if not _same_inventory_metadata(frozen, observed):
            raise core.GuardError(
                f"source metadata differs from frozen manifest: {frozen.relative_path}"
            )


def _load_verified_source_manifest(root: Path, manifest: Path) -> list[core.Entry]:
    header, entries, _ = core.read_manifest(manifest, require_sidecar=True)
    if header.get("root") != str(root.absolute()):
        raise core.GuardError(
            f"source manifest root {header.get('root')!r} does not match {root.absolute()}"
        )
    missing_hashes = [
        entry.relative_path
        for entry in entries
        if entry.entry_type == "file" and not entry.content_sha256
    ]
    if missing_hashes:
        raise core.GuardError(f"source manifest lacks file hashes: {missing_hashes[0]}")
    _assert_manifest_matches_current_metadata(root, entries)
    return entries


def _assert_destination_capacity(
    source: Path,
    target: Path,
    copy_bytes: int,
    *,
    source_anchor: Path,
    target_anchor: Path,
) -> None:
    parent = target.parent
    if not parent.is_dir():
        raise core.GuardError(f"destination parent is not a directory: {parent}")
    source_device = source.stat().st_dev
    target_device = parent.stat().st_dev
    if source_device != source_anchor.stat().st_dev:
        raise core.GuardError(f"source is not on the expected {source_anchor} filesystem: {source}")
    if target_device != target_anchor.stat().st_dev:
        raise core.GuardError(f"destination is not on the expected {target_anchor} filesystem: {parent}")
    if source_device == target_device:
        raise core.GuardError("source and destination must be on distinct filesystems")
    if not os.access(parent, os.W_OK | os.X_OK):
        raise core.GuardError(f"destination parent is not writable/searchable: {parent}")
    reserve = max(1024**3, copy_bytes // 100)
    free = shutil.disk_usage(parent).free
    if free < copy_bytes + reserve:
        raise core.GuardError(
            f"insufficient destination space: free={free}, copy={copy_bytes}, reserve={reserve}"
        )


def load_config(path: Path) -> GuardConfig:
    try:
        with path.open("rb") as handle:
            payload = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise core.GuardError(f"cannot load config {path}: {exc}") from exc

    if set(payload) != {"schema_version", "defaults", "roots"}:
        raise core.GuardError("config must contain only schema_version, defaults, and roots")
    if payload.get("schema_version") != CONFIG_SCHEMA_VERSION:
        raise core.GuardError(f"unsupported config schema: {payload.get('schema_version')}")
    defaults = payload.get("defaults")
    roots_payload = payload.get("roots")
    if not isinstance(defaults, dict) or set(defaults) != {"catalog_root", "workers", "metadata_policy"}:
        raise core.GuardError("[defaults] must define catalog_root, workers, and metadata_policy")
    if not isinstance(roots_payload, list) or not roots_payload:
        raise core.GuardError("config must contain at least one [[roots]] entry")

    catalog_root = _absolute_path(defaults["catalog_root"], field="defaults.catalog_root")
    _require_under(catalog_root, Path("/work"), field="defaults.catalog_root")
    workers = defaults["workers"]
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise core.GuardError("defaults.workers must be a positive integer")
    metadata_policy = defaults["metadata_policy"]
    if metadata_policy != "safe-scratch":
        raise core.GuardError("config metadata_policy must be 'safe-scratch'")

    roots: list[RootConfig] = []
    seen_ids: set[str] = set()
    for index, record in enumerate(roots_payload):
        if not isinstance(record, dict) or set(record) != {"id", "source_root", "backup_root"}:
            raise core.GuardError(f"roots[{index}] must define only id, source_root, and backup_root")
        root_id = record["id"]
        if not isinstance(root_id, str):
            raise core.GuardError(f"invalid roots[{index}].id: {root_id!r}")
        _validate_root_id(root_id)
        if root_id in seen_ids:
            raise core.GuardError(f"duplicate root id: {root_id}")
        seen_ids.add(root_id)
        source_root = _absolute_path(record["source_root"], field=f"roots[{index}].source_root")
        backup_root = _absolute_path(record["backup_root"], field=f"roots[{index}].backup_root")
        _require_under(source_root, Path("/cwork"), field=f"roots[{index}].source_root")
        _require_under(backup_root, Path("/work"), field=f"roots[{index}].backup_root")
        if source_root == backup_root:
            raise core.GuardError(f"source and backup roots are identical for {root_id}")
        roots.append(RootConfig(root_id, source_root, backup_root))
    return GuardConfig(path.absolute(), catalog_root, workers, metadata_policy, tuple(roots))


def _snapshot_id() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{uuid.uuid4().hex[:8]}"


def _hash_entries(root: Path, entries: Sequence[core.Entry], workers: int) -> list[core.Entry]:
    result = list(entries)
    file_indices = [index for index, entry in enumerate(entries) if entry.entry_type == "file"]
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="storage-guard-hash") as pool:
        futures = {
            pool.submit(core.sha256_file, root / entries[index].relative_path): index
            for index in file_indices
        }
        for future in as_completed(futures):
            index = futures[future]
            result[index] = entries[index].with_hash(future.result())
    return result


def _missing_digest(plan: core.RecoveryPlan) -> str:
    paths = sorted(
        (
            item.source.relative_path.encode("utf-8")
            for item in plan.missing
            if item.source.entry_type == "file"
        )
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path)
        digest.update(b"\n")
    return digest.hexdigest()


def _plan_summary(plan: core.RecoveryPlan) -> dict[str, object]:
    counts: dict[str, int] = {}
    for item in plan.entries:
        counts[item.action] = counts.get(item.action, 0) + 1
    missing_regular = [
        item for item in plan.missing if item.source.entry_type == "file"
    ]
    preserved_differences = [
        item for item in plan.entries if item.action == "present" and "differs" in item.reason
    ]
    return {
        "source_root": str(plan.source_root),
        "target_root": str(plan.target_root),
        "actions": counts,
        "copy_regular_files": len(missing_regular),
        "copy_bytes": plan.copy_bytes,
        "missing_paths_sha256": _missing_digest(plan),
        "conflicts": len(plan.conflicts),
        "preserved_differences": len(preserved_differences),
    }


def _print_json(payload: object) -> None:
    print(json.dumps(payload, sort_keys=True, separators=(",", ":")), flush=True)


def _progress(completed: int, total: int, completed_bytes: int, relative_path: str) -> None:
    if completed != total and completed % 10:
        return
    _print_json(
        {
            "event": "copy-progress",
            "completed": completed,
            "total": total,
            "completed_bytes": completed_bytes,
            "relative_path": relative_path,
        }
    )


def _check_expectations(args: argparse.Namespace, plan: core.RecoveryPlan) -> None:
    summary = _plan_summary(plan)
    expectations = {
        "copy_regular_files": args.expect_copy_files,
        "copy_bytes": args.expect_copy_bytes,
        "missing_paths_sha256": args.expect_missing_paths_sha256,
    }
    for name, expected in expectations.items():
        if expected is not None and summary[name] != expected:
            raise core.GuardError(f"precondition failed: {name} is {summary[name]!r}, expected {expected!r}")


def command_snapshot(args: argparse.Namespace) -> int:
    root = args.root.absolute()
    entries = core.scan_tree(root)
    if args.hash:
        entries = _hash_entries(root, entries, args.workers)
    digest = core.write_manifest(
        args.output.absolute(),
        root=root,
        root_id=args.root_id,
        snapshot_id=_snapshot_id(),
        entries=entries,
        metadata={"hash_regular_files": args.hash},
    )
    _print_json({"manifest": str(args.output.absolute()), "entries": len(entries), "sha256": digest})
    return 0


def command_recover_missing(args: argparse.Namespace) -> int:
    source = args.source.absolute()
    target = args.target.absolute()
    catalog = args.catalog.absolute()
    _validate_root_id(args.root_id)
    _require_under(source, Path("/work"), field="recovery source")
    _require_under(target, Path("/cwork"), field="recovery target")
    _require_under(catalog, RECOVERY_CATALOG_ANCHOR, field="recovery catalog")

    if args.source_manifest is not None:
        entries = _load_verified_source_manifest(source, args.source_manifest)
    else:
        entries = core.scan_tree(source)
    plan = core.plan_missing(
        source,
        target,
        entries,
        existing_policy="preserve",
    )
    summary = _plan_summary(plan)
    summary.update({"event": "recovery-plan", "execute": args.execute})
    _print_json(summary)
    _check_expectations(args, plan)
    if plan.conflicts:
        details = [
            {"path": item.source.relative_path, "reason": item.reason}
            for item in plan.conflicts[:20]
        ]
        _print_json({"event": "conflicts", "items": details})
        raise core.GuardError(f"recovery plan contains {len(plan.conflicts)} conflicts")
    if not args.execute:
        return 0
    if any(
        value is None
        for value in (
            args.expect_copy_files,
            args.expect_copy_bytes,
            args.expect_missing_paths_sha256,
        )
    ):
        raise core.GuardError("execute requires all three --expect-* preconditions")
    if args.source_manifest is None:
        raise core.GuardError("execute requires a frozen --source-manifest with SHA-256 hashes")
    _assert_destination_capacity(
        source,
        target,
        plan.copy_bytes,
        source_anchor=Path("/work"),
        target_anchor=Path("/cwork"),
    )

    result = core.execute_missing_plan(
        plan,
        catalog_root=catalog,
        root_id=args.root_id,
        workers=args.workers,
        metadata_policy=args.metadata_policy,
        progress=_progress,
    )
    audit = core.audit_manifest(
        result.manifest_path,
        target,
        actions={"copied"},
        verify_hashes=True,
    )
    if not audit.ok:
        raise core.GuardError("post-recovery copied-file SHA-256 audit failed")
    _print_json(
        {
            "event": "recovery-complete",
            "run_id": result.run_id,
            "copied_files": result.copied_files,
            "copied_bytes": result.copied_bytes,
            "manifest": str(result.manifest_path),
            "manifest_sha256": result.manifest_sha256,
            "full_hash_audit_checked": audit.checked,
        }
    )
    return 0


def _load_latest(catalog_root: Path) -> dict[str, Any]:
    latest = catalog_root / "LATEST.json"
    if not latest.exists():
        return {"schema_version": 1, "roots": {}}
    try:
        payload = json.loads(latest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise core.GuardError(f"cannot read latest catalog index {latest}: {exc}") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != 1
        or not isinstance(payload.get("roots"), dict)
    ):
        raise core.GuardError(f"invalid latest catalog index: {latest}")
    return payload


def _latest_manifest(config: GuardConfig, root_id: str) -> Path | None:
    record = _load_latest(config.catalog_root)["roots"].get(root_id)
    if record is None:
        return None
    if not isinstance(record, dict) or not isinstance(record.get("manifest"), str):
        raise core.GuardError(f"invalid latest record for {root_id}")
    manifest = Path(record["manifest"])
    if not manifest.is_absolute() or not manifest.resolve(strict=True).is_relative_to(
        config.catalog_root.resolve(strict=True)
    ):
        raise core.GuardError(f"latest manifest escapes catalog for {root_id}: {manifest}")
    if not isinstance(record.get("manifest_sha256"), str):
        raise core.GuardError(f"latest record lacks manifest digest for {root_id}")
    core.read_manifest(manifest, require_sidecar=True)
    if core.sha256_file(manifest) != record["manifest_sha256"]:
        raise core.GuardError(f"LATEST digest disagrees with manifest for {root_id}")
    return manifest


def _publish_latest(config: GuardConfig, item: RootConfig, result: core.ExecutionResult) -> None:
    config.catalog_root.mkdir(parents=True, exist_ok=True)
    with core.ExclusiveLock(config.catalog_root / ".LATEST.lock"):
        payload = _load_latest(config.catalog_root)
        roots = dict(payload["roots"])
        roots[item.root_id] = {
            "run_id": result.run_id,
            "manifest": str(result.manifest_path),
            "manifest_sha256": result.manifest_sha256,
            "source_root": str(item.source_root),
            "backup_root": str(item.backup_root),
            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        updated = {
            "schema_version": 1,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "roots": roots,
        }
        core._atomic_text(config.catalog_root / "LATEST.json", json.dumps(updated, sort_keys=True) + "\n")


def _assert_not_degraded(
    source_root: Path,
    entries: Sequence[core.Entry],
    previous_manifest: Path,
    workers: int,
) -> list[core.Entry]:
    _, previous, _ = core.read_manifest(previous_manifest, require_sidecar=True)
    current_by_path = {entry.relative_path: entry for entry in entries}
    missing = [entry.relative_path for entry in previous if entry.relative_path not in current_by_path]
    changed_metadata = [
        frozen.relative_path
        for frozen in previous
        if frozen.relative_path in current_by_path
        and not _same_inventory_metadata(frozen, current_by_path[frozen.relative_path])
    ]
    if missing or changed_metadata:
        example = (missing or changed_metadata)[0]
        raise core.GuardError(
            f"SOURCE_DEGRADED relative to {previous_manifest}: "
            f"missing={len(missing)}, metadata_changed={len(changed_metadata)}, first={example}"
        )

    previous_by_path = {entry.relative_path: entry for entry in previous}
    old_files = [
        entry
        for entry in entries
        if entry.entry_type == "file" and entry.relative_path in previous_by_path
    ]
    missing_hash = [
        entry.relative_path
        for entry in old_files
        if not previous_by_path[entry.relative_path].content_sha256
    ]
    if missing_hash:
        raise core.GuardError(f"previous manifest lacks required SHA-256: {missing_hash[0]}")
    enriched = {entry.relative_path: entry for entry in entries}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="storage-guard-source-audit") as pool:
        futures = {
            pool.submit(core.sha256_file, source_root / entry.relative_path): entry
            for entry in old_files
        }
        for future in as_completed(futures):
            entry = futures[future]
            digest = future.result()
            expected = previous_by_path[entry.relative_path].content_sha256
            if digest != expected:
                raise core.GuardError(
                    f"SOURCE_DEGRADED content changed relative to {previous_manifest}: {entry.relative_path}"
                )
            enriched[entry.relative_path] = entry.with_hash(digest)
    return [enriched[entry.relative_path] for entry in entries]


def _selected_roots(config: GuardConfig, args: argparse.Namespace) -> tuple[RootConfig, ...]:
    if args.all:
        return config.roots
    if args.root_id:
        return (config.root(args.root_id),)
    raise core.GuardError("select --all or --root")


def command_backup(args: argparse.Namespace, config: GuardConfig) -> int:
    for item in _selected_roots(config, args):
        if not item.source_root.is_dir():
            raise core.GuardError(f"configured source root is absent: {item.source_root}")
        if args.execute and not item.backup_root.parent.is_dir():
            raise core.GuardError(f"backup root parent is absent: {item.backup_root.parent}")
        entries = core.scan_tree(item.source_root)
        previous = _latest_manifest(config, item.root_id)
        if previous is not None:
            entries = _assert_not_degraded(
                item.source_root,
                entries,
                previous,
                args.workers or config.workers,
            )
        quick_plan = core.plan_missing(
            item.source_root,
            item.backup_root,
            entries,
            existing_policy="require-match",
            allow_missing_target=True,
        )
        summary = _plan_summary(quick_plan)
        summary.update(
            {
                "event": "backup-plan",
                "root_id": item.root_id,
                "execute": args.execute,
                "baseline_required": previous is None,
                "existing_content_verification": "deferred-to-execute",
            }
        )
        _print_json(summary)
        if quick_plan.conflicts:
            raise core.GuardError(f"backup plan for {item.root_id} has {len(quick_plan.conflicts)} conflicts")
        if not args.execute:
            continue
        if previous is None:
            if args.all:
                raise core.GuardError(
                    "first baselines must be approved one root at a time with --root and "
                    "--accept-baseline-manifest"
                )
            if args.accept_baseline_manifest is None:
                raise core.GuardError(
                    f"{item.root_id} has no trusted baseline; provide the exact reviewed "
                    "--accept-baseline-manifest"
                )
            entries = _load_verified_source_manifest(
                item.source_root,
                args.accept_baseline_manifest,
            )
            full_audit = core.audit_manifest(
                args.accept_baseline_manifest,
                item.source_root,
                verify_hashes=True,
            )
            if not full_audit.ok or full_audit.extra:
                raise core.GuardError(
                    f"approved baseline does not fully match source for {item.root_id}"
                )
        elif args.accept_baseline_manifest is not None:
            raise core.GuardError(
                f"{item.root_id} already has a baseline; --accept-baseline-manifest is not allowed"
            )

        verified_plan = core.plan_missing(
            item.source_root,
            item.backup_root,
            entries,
            existing_policy="require-match",
            verify_existing_hashes=True,
            allow_missing_target=True,
        )
        if verified_plan.conflicts:
            raise core.GuardError(
                f"full content verification found {len(verified_plan.conflicts)} conflicts for {item.root_id}"
            )
        _assert_destination_capacity(
            item.source_root,
            item.backup_root,
            verified_plan.copy_bytes,
            source_anchor=Path("/cwork"),
            target_anchor=Path("/work"),
        )
        result = core.execute_missing_plan(
            verified_plan,
            catalog_root=config.catalog_root,
            root_id=item.root_id,
            workers=args.workers or config.workers,
            metadata_policy=config.metadata_policy,
            progress=_progress,
        )
        audit = core.audit_manifest(result.manifest_path, item.backup_root)
        if not audit.ok:
            raise core.GuardError(f"post-backup audit failed for {item.root_id}")
        _publish_latest(config, item, result)
        _print_json(
            {
                "event": "backup-complete",
                "root_id": item.root_id,
                "run_id": result.run_id,
                "copied_files": result.copied_files,
                "copied_bytes": result.copied_bytes,
                "manifest": str(result.manifest_path),
            }
        )
    return 0


def _audit_output(root_id: str, manifest: Path, root: Path, *, verify_hashes: bool) -> bool:
    result = core.audit_manifest(manifest, root, verify_hashes=verify_hashes)
    _print_json(
        {
            "event": "audit",
            "root_id": root_id,
            "manifest": str(manifest),
            "root": str(root),
            "verify_hashes": verify_hashes,
            "checked": result.checked,
            "missing": len(result.missing),
            "mismatched": len(result.mismatched),
            "extra": len(result.extra),
            "problems": [
                dataclasses.asdict(problem)
                for problem in (*result.missing, *result.mismatched, *result.extra)[:50]
            ],
            "ok": result.ok,
        }
    )
    return result.ok


def command_audit(args: argparse.Namespace, config: GuardConfig) -> int:
    ok = True
    if args.manifest is not None:
        if args.path is None:
            raise core.GuardError("--manifest requires --path")
        return 0 if _audit_output("direct", args.manifest, args.path, verify_hashes=args.verify_hashes) else 1
    if not args.latest:
        raise core.GuardError("configured audit requires --latest")
    for item in _selected_roots(config, args):
        manifest = _latest_manifest(config, item.root_id)
        if manifest is None:
            raise core.GuardError(f"no latest completed manifest for {item.root_id}")
        ok = _audit_output(
            item.root_id,
            manifest,
            item.backup_root,
            verify_hashes=args.verify_hashes,
        ) and ok
    return 0 if ok else 1


def command_restore(args: argparse.Namespace, config: GuardConfig) -> int:
    item = config.root(args.root_id)
    manifest = args.manifest.resolve(strict=True)
    expected_catalog = (config.catalog_root / item.root_id).resolve(strict=True)
    if not manifest.is_relative_to(expected_catalog) or manifest.name != "source-completed.jsonl":
        raise core.GuardError(
            f"restore manifest must be a completed run below {expected_catalog}: {manifest}"
        )
    header, truth_entries, _ = core.read_manifest(manifest, require_sidecar=True)
    if header.get("status") != "complete":
        raise core.GuardError(f"restore manifest is not marked complete: {manifest}")
    if header.get("root") != str(item.source_root.absolute()):
        raise core.GuardError(
            f"manifest root {header.get('root')!r} does not match configured source {item.source_root}"
        )
    backup_audit = core.audit_manifest(manifest, item.backup_root, verify_hashes=True)
    if not backup_audit.ok:
        raise core.GuardError(
            f"backup failed full manifest verification before restore: "
            f"missing={len(backup_audit.missing)}, mismatched={len(backup_audit.mismatched)}"
        )
    backup_by_path = {entry.relative_path: entry for entry in core.scan_tree(item.backup_root)}
    copy_entries: list[core.Entry] = []
    truth_by_path = {entry.relative_path: entry for entry in truth_entries}
    for truth in truth_entries:
        backup = backup_by_path.get(truth.relative_path)
        if backup is None:
            raise core.GuardError(f"backup is missing manifest path: {truth.relative_path}")
        if backup.entry_type != truth.entry_type or backup.size_bytes != truth.size_bytes:
            raise core.GuardError(f"backup metadata conflicts with manifest: {truth.relative_path}")
        if truth.entry_type == "file":
            if not truth.content_sha256:
                raise core.GuardError(f"manifest lacks content hash required for restore: {truth.relative_path}")
            backup = backup.with_hash(truth.content_sha256)
        elif truth.entry_type == "symlink" and backup.symlink_target != truth.symlink_target:
            raise core.GuardError(f"backup symlink conflicts with manifest: {truth.relative_path}")
        copy_entries.append(backup)

    plan = core.plan_missing(
        item.backup_root,
        item.source_root,
        copy_entries,
        existing_policy="require-match",
        verify_existing_hashes=True,
        require_complete_source=False,
    )
    summary = _plan_summary(plan)
    summary.update({"event": "restore-plan", "root_id": item.root_id, "execute": args.execute})
    _print_json(summary)
    if plan.conflicts:
        raise core.GuardError(f"restore plan contains {len(plan.conflicts)} existing-path conflicts")
    if not args.execute:
        return 0
    _assert_destination_capacity(
        item.backup_root,
        item.source_root,
        plan.copy_bytes,
        source_anchor=Path("/work"),
        target_anchor=Path("/cwork"),
    )
    result = core.execute_missing_plan(
        plan,
        catalog_root=config.catalog_root / "restores",
        root_id=item.root_id,
        workers=args.workers or config.workers,
        metadata_policy=args.metadata_policy,
        metadata_entries=truth_by_path,
        progress=_progress,
    )
    audit = core.audit_manifest(result.manifest_path, item.source_root, actions={"copied"}, verify_hashes=True)
    if not audit.ok:
        raise core.GuardError(f"post-restore full audit failed for {item.root_id}")
    _print_json(
        {
            "event": "restore-complete",
            "root_id": item.root_id,
            "run_id": result.run_id,
            "copied_files": result.copied_files,
            "copied_bytes": result.copied_bytes,
            "manifest": str(result.manifest_path),
        }
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)

    snapshot = commands.add_parser("snapshot", help="write an immutable tree manifest")
    snapshot.add_argument("--root", type=Path, required=True)
    snapshot.add_argument("--root-id", required=True)
    snapshot.add_argument("--output", type=Path, required=True)
    snapshot.add_argument("--hash", action="store_true", help="hash every regular file")
    snapshot.add_argument("--workers", type=int, default=2)

    recover = commands.add_parser("recover-missing", help="copy only paths absent from a target")
    recover.add_argument("--source", type=Path, required=True)
    recover.add_argument("--target", type=Path, required=True)
    recover.add_argument("--catalog", type=Path, required=True)
    recover.add_argument("--root-id", required=True)
    recover.add_argument("--source-manifest", type=Path)
    recover.add_argument("--workers", type=int, default=2)
    recover.add_argument(
        "--metadata-policy",
        choices=("safe-scratch", "source-mtime", "source-times"),
        default="safe-scratch",
    )
    recover.add_argument("--expect-copy-files", type=int)
    recover.add_argument("--expect-copy-bytes", type=int)
    recover.add_argument("--expect-missing-paths-sha256")
    recover.add_argument("--execute", action="store_true")

    backup = commands.add_parser("backup", help="back up configured roots without deletion or overwrite")
    selection = backup.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--root", dest="root_id")
    backup.add_argument("--workers", type=int)
    backup.add_argument("--accept-baseline-manifest", type=Path)
    backup.add_argument("--execute", action="store_true")

    audit = commands.add_parser("audit", help="audit latest configured copies or a direct manifest/root")
    audit_selection = audit.add_mutually_exclusive_group(required=True)
    audit_selection.add_argument("--all", action="store_true")
    audit_selection.add_argument("--root", dest="root_id")
    audit_selection.add_argument("--manifest", type=Path)
    audit.add_argument("--path", type=Path)
    audit.add_argument("--latest", action="store_true")
    audit.add_argument("--verify-hashes", action="store_true")

    restore = commands.add_parser("restore", help="restore missing paths from a configured backup")
    restore.add_argument("--root", dest="root_id", required=True)
    restore.add_argument("--manifest", type=Path, required=True)
    restore.add_argument("--workers", type=int)
    restore.add_argument(
        "--metadata-policy",
        choices=("safe-scratch", "source-mtime", "source-times"),
        default="safe-scratch",
    )
    restore.add_argument("--execute", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "snapshot":
            if args.workers < 1:
                raise core.GuardError("workers must be positive")
            return command_snapshot(args)
        if args.command == "recover-missing":
            if args.workers < 1:
                raise core.GuardError("workers must be positive")
            return command_recover_missing(args)
        config = load_config(args.config)
        if getattr(args, "workers", None) is not None and args.workers < 1:
            raise core.GuardError("workers must be positive")
        if args.command == "backup":
            return command_backup(args, config)
        if args.command == "audit":
            return command_audit(args, config)
        if args.command == "restore":
            return command_restore(args, config)
        parser.error(f"unknown command: {args.command}")
    except core.GuardError as exc:
        print(f"storage-guard: ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    except OSError as exc:
        print(f"storage-guard: OS ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
