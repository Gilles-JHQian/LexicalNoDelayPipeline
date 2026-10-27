"""Restore a verified monthly snapshot; read-only unless --execute is supplied.

Existing destinations require an exact --replace-original-root pin. A complete
tree is staged and hash-checked before the old root (including extra files) is
renamed to quarantine. No existing payload is deleted. Keep writers stopped
until restoration and the final audit finish.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import json
import os
from pathlib import Path
import re
import shutil
import stat
import time
import uuid

from ops.storage_guard import core, monthly


def checked_path(value: Path) -> Path:
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts or path == Path("/"):
        raise core.GuardError(f"unsafe absolute path: {path}")
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        if os.path.lexists(current) and current.is_symlink():
            raise core.GuardError(f"symlink in path ancestry: {current}")
    return path


def require_file(path: Path) -> None:
    checked_path(path)
    if not path.is_file():
        raise core.GuardError(f"required regular file is absent: {path}")


def audit(manifest: Path, root: Path, entries) -> None:
    checked_path(root)
    for entry in entries:
        core._assert_no_symlink_ancestors(root, Path(entry.relative_path).parent)
    result = core.audit_manifest(manifest, root, verify_hashes=True)
    if not result.ok or result.extra:
        raise core.GuardError(
            f"full inventory/hash audit failed for {root}: "
            f"missing={len(result.missing)}, mismatched={len(result.mismatched)}, "
            f"extra={len(result.extra)}")


def load_snapshot(snapshot: Path):
    snapshot = checked_path(snapshot)
    retained = not (snapshot / "VERIFIED.json").exists() and (snapshot / "RETAINED.json").exists()
    manifest = snapshot / ("retained-completed.jsonl" if retained else "source-completed.jsonl")
    certificate = snapshot / ("RETAINED.json" if retained else "VERIFIED.json")
    for path in (manifest, manifest.with_suffix(".jsonl.sha256"), certificate):
        require_file(path)
    header, entries, _ = core.read_manifest(manifest, require_sidecar=True)
    verified = json.loads(certificate.read_text())
    digest = core.sha256_file(manifest)
    allowed = {"retained-inventory-checked"} if retained else {"verified", "verified-with-source-removals"}
    if verified.get("status") not in allowed:
        raise core.GuardError("snapshot has no verified publication status")
    if verified.get("manifest_sha256") != digest or verified.get("snapshot") != str(snapshot):
        raise core.GuardError("snapshot certificate identity/digest mismatch")
    tree = checked_path(snapshot / "tree")
    if header.get("target_root") != str(tree) or not tree.is_dir():
        raise core.GuardError("manifest target_root does not identify this snapshot tree")
    recorded_original = Path(header["root"])
    if (not recorded_original.is_absolute() or ".." in recorded_original.parts
            or recorded_original == Path("/") or recorded_original.is_symlink()):
        raise core.GuardError("unsafe recorded original root")
    # Monthly snapshots can record a legitimate workspace alias ancestor.
    # Resolve only this certified source identity. Actual restore destinations
    # and explicit replacement pins must be canonical and reject all symlinks.
    original = checked_path(recorded_original.resolve(strict=False))
    for entry in entries:
        if entry.entry_type == "file" and not re.fullmatch(r"[0-9a-f]{64}", entry.content_sha256 or ""):
            raise core.GuardError(f"missing/invalid SHA-256: {entry.relative_path}")
    before = core.scan_tree(tree)
    audit(manifest, tree, entries)
    monthly.check_source(tree, before)
    return manifest, entries, tree, original, digest, before, recorded_original


def _portable_directory_rename(source: Path, target: Path) -> str:
    """Reserve target exclusively, then replace that empty dir while quiescent.

    This fallback requires stopped external writers and one restore at a time.
    POSIX lacks a portable atomic no-replace rename for directories: unlike
    renameat2, the final check/rename interval is not kernel protected.
    """
    if source.is_symlink() or not source.is_dir():
        raise core.GuardError(f"portable rename requires a real directory: {source}")
    os.mkdir(target, mode=0o700)  # Never touch an existing target.
    reserved = target.lstat()
    identity = reserved.st_dev, reserved.st_ino
    try:
        if any(target.iterdir()):
            raise core.GuardError(f"reserved destination became nonempty: {target}")
        current = target.lstat()
        if (not stat.S_ISDIR(current.st_mode)
                or (current.st_dev, current.st_ino) != identity):
            raise core.GuardError(f"reserved destination identity changed: {target}")
        os.rename(source, target)
        return "portable-reserved-directory-rename-requires-quiescence"
    except BaseException:
        # Remove only this call's own still-empty reservation, allowing rollback.
        # A replaced or populated path belongs to an external writer and stays.
        if os.path.lexists(target):
            current = target.lstat()
            if (stat.S_ISDIR(current.st_mode)
                    and (current.st_dev, current.st_ino) == identity
                    and not any(target.iterdir())):
                os.rmdir(target)
        raise


def rename_new(source: Path, target: Path) -> str:
    """Prefer kernel no-replace; use reserved-dir fallback only if unsupported."""
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        rename = libc.renameat2
    except AttributeError:
        return _portable_directory_rename(source, target)
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1):
        code = ctypes.get_errno()
        if code in {errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP}:
            return _portable_directory_rename(source, target)
        raise OSError(code, os.strerror(code), str(target))
    return "kernel-rename-noreplace"


def root_identity(path: Path):
    if not os.path.lexists(path):
        return None
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise core.GuardError(f"destination is not a real directory: {path}")
    return info.st_dev, info.st_ino, stat.S_IMODE(info.st_mode)


def restore(snapshot: Path, destination: Path, *, replace_original_root=None, execute=False):
    destination = checked_path(destination)
    manifest, entries, tree, original, digest, source_before, recorded_original = load_snapshot(snapshot)
    if (destination.is_relative_to(snapshot) or snapshot.is_relative_to(destination)):
        raise core.GuardError("restore destination and snapshot must not overlap")
    if not destination.parent.is_dir():
        raise core.GuardError("destination parent must already exist")
    replacing = replace_original_root is not None
    if replacing:
        header, _, _ = core.read_manifest(manifest, require_sidecar=True)
        if (manifest.name == "retained-completed.jsonl" or header.get("exclude_subtrees")
                or header.get("retention_pruned")):
            raise core.GuardError("selected/retained snapshot permits fresh restore only; cannot replace original root")
        pinned = checked_path(Path(replace_original_root))
        if pinned != original or destination != original:
            raise core.GuardError("destination identity differs from recorded original root")
    identity = root_identity(destination)
    if identity is not None and not replacing:
        raise core.GuardError("fresh restore requires an absent destination; pin original root to replace")
    target_before = core.scan_tree(destination) if identity is not None else None
    if identity is not None and identity[0] != destination.parent.stat().st_dev:
        raise core.GuardError("cannot atomically quarantine a mount-point destination")
    size = sum(entry.size_bytes for entry in entries if entry.entry_type == "file")
    if shutil.disk_usage(destination.parent).free < size + max(1024**2, size // 100):
        raise core.GuardError("insufficient free space for full staged restore")
    report = {"status": "dry-run", "execute": execute, "snapshot": str(snapshot),
              "manifest_sha256": digest, "original_root": str(original),
              "recorded_original_root": str(recorded_original),
              "destination": str(destination), "replace_original": replacing,
              "entries": len(entries), "bytes": size, "originally_present": identity is not None,
              "policy": "stage and verify complete tree; quarantine old root including extras"}
    if not execute:
        return report
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    prefix = destination.parent / ("." + destination.name + ".restore-" + run_id)
    stage = Path(str(prefix) + ".staging")
    quarantine = Path(str(prefix) + ".quarantine")
    evidence = Path(str(prefix) + ".json")
    report.update(stage=str(stage), quarantine=str(quarantine), evidence=str(evidence),
                  status="staging", publication_mode={})
    monthly.write_json(evidence, report)
    stage.mkdir(mode=0o700)
    quarantined = promoted = False
    try:
        for entry in entries:
            if entry.entry_type == "directory":
                (stage / entry.relative_path).mkdir(parents=True, exist_ok=True)
        for entry in entries:
            if entry.entry_type != "directory":
                observed = core.Entry.from_path(tree, tree / entry.relative_path)
                if entry.entry_type == "file":
                    observed = observed.with_hash(entry.content_sha256)
                core._copy_and_verify(tree, stage, observed)
                core._restore_metadata(stage / entry.relative_path, entry, "source-times")
        for entry in reversed(entries):
            if entry.entry_type == "directory":
                os.chmod(stage / entry.relative_path, entry.mode)
        audit(manifest, stage, entries)
        monthly.check_source(tree, source_before)
        if core.sha256_file(manifest) != digest:
            raise core.GuardError("snapshot manifest changed during staging")
        # Revalidate metadata identity immediately before any live-root mutation.
        checked_path(destination)
        if root_identity(destination) != identity:
            raise core.GuardError("destination root changed during staging")
        if target_before is not None:
            monthly.check_source(destination, target_before)
        report["status"] = "staged-verified"
        monthly.write_json(evidence, report)
        if identity is not None:
            os.chmod(stage, identity[2])
            report["publication_mode"]["quarantine"] = rename_new(destination, quarantine)
            quarantined = True
            monthly.check_source(quarantine, target_before)
            report["status"] = "original-quarantined"
            monthly.write_json(evidence, report)
        report["publication_mode"]["publish"] = rename_new(stage, destination)
        promoted = True
        audit(manifest, destination, entries)
        report["status"] = "restored-verified"
        monthly.write_json(evidence, report)
        return report
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        # Preserve every staged/published file; rollback uses renames only.
        if quarantined:
            try:
                if promoted:
                    failed = Path(str(prefix) + ".failed")
                    report["publication_mode"]["preserve_failed"] = rename_new(destination, failed)
                    report["failed_tree"] = str(failed)
                report["publication_mode"]["rollback"] = rename_new(quarantine, destination)
                report["rollback"] = "original-root-restored"
            except BaseException as rollback_error:
                report["rollback_error"] = str(rollback_error)
        monthly.write_json(evidence, report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--replace-original-root", type=Path,
                        help="exact original root recorded in snapshot; permits quarantined replacement")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        result = restore(args.snapshot, args.destination,
                         replace_original_root=args.replace_original_root, execute=args.execute)
        print(json.dumps(result, sort_keys=True, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
