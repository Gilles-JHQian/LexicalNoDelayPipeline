"""Version-retaining, verified snapshots for unattended JIA-84 backups.

Unlike the incident CLI, each run has a new destination. Existing snapshots
are never rewritten or pruned. Only unchanged, reverified files are hardlinked.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
from fnmatch import fnmatchcase
import json
import os
import shutil
import stat
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import core


STAGING_CLEANUP_ATTEMPTS = 10
STAGING_CLEANUP_DELAY_SECONDS = 1.0


def emit(**record):
    print(json.dumps(record, sort_keys=True), flush=True)


def write_json(path, record):
    core._atomic_text(path, json.dumps(record, sort_keys=True, indent=2) + "\n")


def stable(before, after):
    # Directory enumeration affects atime, and adding children affects mtime.
    # File identity/content metadata and the complete path set are checked.
    fields = ("relative_path", "entry_type", "mode", "uid", "gid", "symlink_target")
    if before.entry_type != "directory":
        fields += ("size_bytes", "mtime_ns", "ctime_ns", "inode", "nlink")
    return all(getattr(before, field) == getattr(after, field) for field in fields)


def validate_exclusions(patterns):
    if not isinstance(patterns, (list, tuple)):
        raise core.GuardError("exclude_subtrees must be a list of root-relative patterns")
    for pattern in patterns:
        if (not isinstance(pattern, str) or not pattern
                or any(p in {"", ".", "..", "**"} for p in pattern.split("/"))):
            raise core.GuardError(f"invalid exclude_subtrees pattern: {pattern!r}")
    return tuple(patterns)


def excluded(relative_path, patterns):
    """Match a root-relative subtree prefix, with globbing per component only."""
    parts = relative_path.split("/")
    for pattern in patterns:
        prefix = pattern.split("/")
        if len(parts) >= len(prefix) and all(
            fnmatchcase(part, rule) for part, rule in zip(parts, prefix)
        ):
            return True
    return False


def selected_entries(source, exclude_subtrees=()):
    patterns = validate_exclusions(exclude_subtrees)
    return [entry for entry in core.scan_tree(source)
            if not excluded(entry.relative_path, patterns)]


def check_source(source, entries, exclude_subtrees=()):
    observed = selected_entries(source, exclude_subtrees)
    if len(entries) != len(observed) or any(
        not stable(a, b) for a, b in zip(entries, observed)
    ):
        raise core.GuardError(f"source changed during backup: {source}; retry when writers are idle")


def remove_empty_staging(path):
    """Remove only empty directories, retrying stale listings for at most 9 s.

    A fresh bottom-up walk is required after each wait: NFS may briefly list a
    file already unlinked by a copy worker. Never unlink a listed file or follow
    a symlink. Persistent residue prevents snapshot publication.
    """
    path = Path(path)

    def walk_error(exc):
        # os.walk otherwise suppresses permission and I/O errors.
        raise exc

    for attempt in range(1, STAGING_CLEANUP_ATTEMPTS + 1):
        if path.is_symlink():
            raise core.GuardError(f"unexpected staging symlink: {path}")
        if not os.path.lexists(path):
            return
        if not path.is_dir():
            raise core.GuardError(f"staging root is not a directory: {path}")
        pending = []
        for current, directories, files in os.walk(
            path, topdown=False, followlinks=False, onerror=walk_error
        ):
            current = Path(current)
            core._assert_no_symlink_ancestors(path, current.relative_to(path))
            for name in sorted(directories + files):
                child = current / name
                if child.is_symlink():
                    raise core.GuardError(f"unexpected staging symlink: {child}")
            if files:
                pending.append({"directory": str(current), "files": sorted(files)})
                continue
            try:
                os.rmdir(current)
            except FileNotFoundError:
                # A directory already removed during cleanup needs no action.
                continue
            except OSError as exc:
                if exc.errno != errno.ENOTEMPTY:
                    raise
                pending.append({"directory": str(current), "errno": "ENOTEMPTY"})
        if not os.path.lexists(path):
            if attempt > 1:
                emit(event="staging-cleanup-complete", path=str(path), attempts=attempt)
            return
        if attempt == STAGING_CLEANUP_ATTEMPTS:
            raise core.GuardError(
                f"unexpected unpromoted staging files or nonempty directories after {attempt} attempts: "
                + json.dumps(pending, sort_keys=True)
            )
        emit(event="staging-cleanup-retry", path=str(path), attempt=attempt,
             max_attempts=STAGING_CLEANUP_ATTEMPTS,
             delay_seconds=STAGING_CLEANUP_DELAY_SECONDS, pending=pending)
        time.sleep(STAGING_CLEANUP_DELAY_SECONDS)


def load_config(path):
    config = json.loads(path.read_text())
    if config["schema_version"] != 1 or not config["roots"]:
        raise core.GuardError("unsupported or empty snapshot configuration")
    if type(config["workers"]) is not int or not 1 <= config["workers"] <= 4:
        raise core.GuardError("workers must be between 1 and 4")
    seen = set()
    for root in config["roots"]:
        name = root["id"]
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in name) or name in seen:
            raise core.GuardError(f"invalid/duplicate root id: {name}")
        seen.add(name)
        validate_exclusions(root.get("exclude_subtrees", ()))
        source = Path(root["source"])
        if not source.is_absolute() or source.is_symlink() or not source.is_dir():
            raise core.GuardError(f"invalid source directory: {source}")
        if not source.resolve().is_relative_to(Path(config["source_mount"]).resolve()):
            raise core.GuardError(f"source escapes configured mount: {source}")
        if source.stat().st_dev != Path(config["source_mount"]).stat().st_dev:
            raise core.GuardError(f"source is on an unexpected filesystem: {source}")
    backup = Path(config["backup_root"])
    catalog = Path(config["catalog_root"])
    mount = Path(config["backup_mount"])
    for path in (backup, catalog):
        if not path.is_absolute() or ".." in path.parts or path.is_symlink():
            raise core.GuardError(f"invalid output root: {path}")
    if not backup.resolve().is_relative_to(mount.resolve()):
        raise core.GuardError("backup root escapes backup mount")
    if mount.stat().st_dev == Path(config["source_mount"]).stat().st_dev:
        raise core.GuardError("backup and source must be on distinct filesystems")
    parent = catalog
    while not parent.exists():
        parent = parent.parent
    if parent.stat().st_dev in (mount.stat().st_dev, Path(config["source_mount"]).stat().st_dev):
        raise core.GuardError("catalog must be on persistent storage outside both scratch filesystems")
    return config


def previous_snapshot(catalog, backup):
    index = catalog / "LATEST.json"
    if not index.exists():
        return None, {}
    record = json.loads(index.read_text())
    manifest = Path(record["manifest"])
    if not manifest.resolve().is_relative_to(catalog.resolve()):
        raise core.GuardError("previous manifest escapes catalog")
    header, entries, _ = core.read_manifest(manifest, require_sidecar=True)
    if core.sha256_file(manifest) != record["manifest_sha256"]:
        raise core.GuardError("LATEST manifest digest mismatch")
    tree = Path(header["target_root"])
    if not tree.resolve().is_relative_to(backup.resolve()):
        raise core.GuardError("previous snapshot escapes backup root")
    return tree, {e.relative_path: e for e in entries}


def copy_entry(source, tree, staging, entry, previous_tree, old):
    path = source / entry.relative_path
    if not stable(entry, core.Entry.from_path(source, path)):
        raise core.GuardError(f"source changed after scan: {path}")
    target = tree / entry.relative_path
    if entry.entry_type == "symlink":
        os.symlink(entry.symlink_target, target)
        if not stable(entry, core.Entry.from_path(source, path)):
            raise core.GuardError(f"source symlink changed: {path}")
        return entry, "symlink"
    if old and old.entry_type == "file" and old.size_bytes == entry.size_bytes:
        digest = core.sha256_file(path)
        entry = entry.with_hash(digest)
        prior = previous_tree / entry.relative_path
        # Full hash verification catches same-size corruption and scratch purge.
        # Mode differences require a new inode: never chmod a shared hardlink.
        if digest == old.content_sha256 and os.path.lexists(prior):
            core._assert_no_symlink_ancestors(previous_tree, Path(entry.relative_path).parent)
            info = prior.lstat()
            if stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == entry.mode:
                if core.sha256_file(prior) == digest:
                    os.link(prior, target, follow_symlinks=False)
                    if not stable(entry, core.Entry.from_path(source, path)):
                        raise core.GuardError(f"source changed while reusing backup: {path}")
                    return entry, "reused"
                emit(event="backup-corruption-repaired-in-new-snapshot", path=str(prior))
    # The core copies, fsyncs, checks source identity, and hashes destination bytes.
    copied = core._copy_and_verify(source, staging, entry)
    if not stable(entry, core.Entry.from_path(source, path)):
        raise core.GuardError(f"source changed while copying: {path}")
    staged = staging / entry.relative_path
    os.link(staged, target, follow_symlinks=False)
    staged.unlink()
    return copied, "copied"


def backup_root(source, backup, catalog, run_id, workers=2, *, exclude_subtrees=()):
    exclude_subtrees = validate_exclusions(exclude_subtrees)
    entries = selected_entries(source, exclude_subtrees)
    if not any(e.entry_type == "file" for e in entries):
        raise core.GuardError(f"refusing an empty source baseline: {source}")
    backup.mkdir(parents=True, exist_ok=True)
    catalog.mkdir(parents=True, exist_ok=True)
    previous_tree, old = previous_snapshot(catalog, backup)
    missing = sorted({p for p in old if not excluded(p, exclude_subtrees)}
                     - {e.relative_path for e in entries})
    partial = backup / (".partial-" + run_id)
    final = backup / run_id
    tree = partial / "tree"
    staging = partial / "staging"
    run_catalog = catalog / run_id
    run_catalog.mkdir(exist_ok=False)
    tree.mkdir(parents=True, exist_ok=False)
    staging.mkdir()
    core.write_manifest(run_catalog / "source-plan.jsonl", root=source,
                        root_id=catalog.name, snapshot_id=run_id, entries=entries,
                        metadata={"baseline": "observed-current-tree", "target_root": str(final / "tree"),
                                  "exclude_subtrees": exclude_subtrees})
    write_json(run_catalog / "removed-since-previous.json", {"paths": missing,
               "policy": "retain all previous snapshots; investigate source removals"})
    # Conservative capacity check; hardlinks can make actual allocation smaller.
    required = sum(e.size_bytes for e in entries if e.entry_type == "file")
    if shutil.disk_usage(backup).free < required + max(10 * 1024**3, required // 100):
        raise core.GuardError("insufficient free space for a conservative full snapshot")
    for entry in entries:
        if entry.entry_type == "directory":
            (tree / entry.relative_path).mkdir(parents=True, exist_ok=True)
    files = [e for e in entries if e.entry_type != "directory"]
    completed = {e.relative_path: e for e in entries if e.entry_type == "directory"}
    counts = {"copied": 0, "reused": 0, "symlink": 0}
    copied_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # map preserves deterministic ordering while bounding active disk I/O.
        def task(entry):
            return copy_entry(source, tree, staging, entry, previous_tree, old.get(entry.relative_path))
        for i, (entry, action) in enumerate(pool.map(task, files), 1):
            completed[entry.relative_path] = entry
            counts[action] += 1
            if action == "copied":
                copied_bytes += entry.size_bytes
            if i % 100 == 0 or i == len(files):
                emit(event="progress", root=catalog.name, checked=i, total=len(files),
                     copied_bytes=copied_bytes, **counts)
    check_source(source, entries, exclude_subtrees)
    for entry in reversed(entries):
        if entry.entry_type == "directory":
            os.chmod(tree / entry.relative_path, entry.mode)
    enriched = [completed[e.relative_path] for e in entries]
    manifest = run_catalog / "source-completed.jsonl"
    digest = core.write_manifest(manifest, root=source, root_id=catalog.name,
                                snapshot_id=run_id, entries=enriched,
                                metadata={"target_root": str(final / "tree"),
                                          "baseline": "observed-current-tree",
                                          "exclude_subtrees": exclude_subtrees,
                                          "generator_commit": os.environ.get("BACKUP_RELEASE_COMMIT"),
                                          "job_id": os.environ.get("SLURM_JOB_ID"),
                                          "verification": "all file bytes SHA-256 checked before publication"})
    audit = core.audit_manifest(manifest, tree)
    if not audit.ok or audit.extra:
        raise core.GuardError("final tree inventory audit failed")
    # Persist a second manifest alongside the payload, before publishing it.
    for name in ("source-completed.jsonl", "source-completed.jsonl.sha256", "removed-since-previous.json"):
        shutil.copyfile(run_catalog / name, partial / name)
    record = {"run_id": run_id, "manifest": str(manifest), "manifest_sha256": digest,
              "snapshot": str(final), "files": len(files), "copied_bytes": copied_bytes,
              "source_removed_paths": len(missing), "counts": counts,
              "exclude_subtrees": exclude_subtrees,
              "status": "verified-with-source-removals" if missing else "verified"}
    write_json(partial / "VERIFIED.json", record)
    # Removes only empty staging directories belonging to this run.
    remove_empty_staging(staging)
    if final.exists():
        raise core.GuardError(f"snapshot already exists: {final}")
    os.rename(partial, final)
    descriptor = os.open(backup, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    write_json(run_catalog / "VERIFIED.json", record)
    write_json(catalog / "LATEST.json", record)
    emit(event="root-complete", root=catalog.name, **record)
    return record


def run(config, execute=False):
    for root in config["roots"]:
        source = Path(root["source"])
        if source.is_symlink() or not source.is_dir():
            raise core.GuardError(f"source unavailable: {source}")
    if not execute:
        total = 0
        for root in config["roots"]:
            entries = selected_entries(Path(root["source"]), root.get("exclude_subtrees", ()))
            size = sum(e.size_bytes for e in entries if e.entry_type == "file")
            total += size
            emit(event="dry-run", root=root["id"], entries=len(entries), bytes=size,
                 target=str(Path(config["backup_root"]) / root["id"]),
                 symlinks=sum(e.entry_type == "symlink" for e in entries),
                 exclude_subtrees=root.get("exclude_subtrees", []))
        emit(event="dry-run-total", bytes=total, execute=False)
        return 0
    catalog = Path(config["catalog_root"])
    catalog.mkdir(parents=True, exist_ok=True)
    # flock is released by the OS on normal exit, failure, cancellation or crash.
    with (catalog / ".monthly.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise core.GuardError("another monthly backup is running") from exc
        run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
        run_dir = catalog / "runs" / run_id
        run_dir.mkdir(parents=True)
        write_json(run_dir / "config.json", config)
        write_json(catalog / "LAST_ATTEMPT.json", {"run_id": run_id, "status": "running",
                   "job_id": os.environ.get("SLURM_JOB_ID"), "run_dir": str(run_dir)})
        results, errors = [], []
        for root in config["roots"]:
            try:
                results.append(backup_root(Path(root["source"]),
                               Path(config["backup_root"]) / root["id"],
                               catalog / root["id"], run_id, config["workers"],
                               exclude_subtrees=root.get("exclude_subtrees", ())))
            except Exception as exc:
                errors.append({"root": root["id"], "error": str(exc)})
                emit(event="root-failed", **errors[-1])
        degraded = any(r["source_removed_paths"] for r in results)
        record = {"run_id": run_id, "results": results, "errors": errors,
                  "job_id": os.environ.get("SLURM_JOB_ID"), "run_dir": str(run_dir),
                  "status": "failed" if errors else ("attention-required" if degraded else "verified")}
        # A success marker is written only when all roots verify without removals.
        write_json(run_dir / ("SUCCESS.json" if record["status"] == "verified" else "ATTENTION.json"), record)
        write_json(catalog / "LAST_ATTEMPT.json", record)
        if record["status"] == "verified":
            write_json(catalog / "LAST_SUCCESS.json", record)
        emit(event="run-complete", **record)
        return 2 if errors else (3 if degraded else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--execute", action="store_true", help="copy and publish; default is read-only dry-run")
    args = parser.parse_args()
    try:
        os.umask(0o077)
        return run(load_config(args.config), args.execute)
    except Exception as exc:
        emit(event="fatal", error=str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
