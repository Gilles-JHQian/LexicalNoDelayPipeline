"""Relocate quiescent result bundles using storage_guard's verified copy engine.

Callers must stop writers. Copy and hash audits precede source retirement; the
old root becomes a compatibility symlink. No existing target is overwritten.
The journal and full manifests live outside the source filesystem. A failure
leaves evidence and any remaining quarantine for explicit recovery, never an
automatic recursive deletion on resume.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import uuid

from . import core
from .restore import audit, checked_path, rename_new, root_identity


def _write(path, report):
    core._atomic_text(path, json.dumps(report, indent=2, sort_keys=True) + "\n")


def retire_verified(source: Path, target: Path, manifest: Path, *, bootstrap_full_disk=False):
    source, target = checked_path(source), checked_path(target)
    header, entries, _ = core.read_manifest(manifest, require_sidecar=True)
    if header['root'] != str(source) or header.get('target_root') != str(target):
        raise core.GuardError('manifest does not identify the requested relocation')
    if source == target or source.is_relative_to(target) or target.is_relative_to(source):
        raise core.GuardError('overlapping relocation roots')
    if any(e.entry_type == 'file' and not e.content_sha256 for e in entries):
        raise core.GuardError('every regular file requires a verified content hash')
    for e in entries:
        if e.entry_type == 'symlink' and not os.path.isabs(e.symlink_target):
            # Moving an internal relative link is safe; an escaping link needs
            # a separately reviewed rebase and new link manifest.
            resolved = Path(os.path.normpath(source / e.relative_path / '..' / e.symlink_target))
            if not resolved.is_relative_to(source):
                raise core.GuardError('external relative symlink requires explicit rebase')
    evidence = manifest.parent / 'relocation.json'
    if evidence.exists():
        raise core.GuardError(f'relocation journal already exists; inspect before recovery: {evidence}')
    identity = root_identity(source)
    core._assert_snapshot_unchanged(source, entries, label='source before retirement')
    audit(manifest, source, entries)
    audit(manifest, target, entries)
    core._assert_snapshot_unchanged(source, entries, label='source after hash audit')
    target_before = core.scan_tree(target)
    quarantine = source.with_name('.' + source.name + '.relocated-' + uuid.uuid4().hex[:10])
    report = dict(source=str(source), target=str(target), manifest=str(manifest),
                  manifest_sha256=core.sha256_file(manifest), quarantine=str(quarantine),
                  files=sum(e.entry_type == 'file' for e in entries),
                  bytes=sum(e.size_bytes for e in entries if e.entry_type == 'file'),
                  status='verified', requires_quiescent_writers=True)
    _write(evidence, report)
    if bootstrap_full_disk:
        # Only for a full source filesystem which cannot allocate even a link.
        # Retire one already-hash-verified file, then immediately install its
        # alias. Evidence pins the file/hash before unlink; the full target
        # bundle is already durable. Readers must be quiescent for this gap.
        largest = max((e for e in entries if e.entry_type == 'file'), key=lambda e:e.size_bytes)
        file = source / largest.relative_path
        report['bootstrap'] = dict(path=largest.relative_path, sha256=largest.content_sha256,
                                   status='intent')
        _write(evidence, report)
        if core.sha256_file(file) != largest.content_sha256 or core.sha256_file(target/largest.relative_path) != largest.content_sha256:
            raise core.GuardError('bootstrap file changed')
        file.unlink()
        os.symlink(target / largest.relative_path, file)
        report['bootstrap']['status'] = 'aliased'
        _write(evidence, report)
        current = core.scan_tree(source)
        original = {e.relative_path:e for e in entries}
        if set(original) != {e.relative_path for e in current}:
            raise core.GuardError('source inventory changed during bootstrap')
        for e in current:
            if e.relative_path == largest.relative_path or e.entry_type == 'directory':
                continue
            if not core._same_source(original[e.relative_path], e):
                raise core.GuardError('source changed during bootstrap')
        entries = current
    core._assert_snapshot_unchanged(source, entries, label='source before switch')
    core._assert_snapshot_unchanged(target, target_before, label='target before switch')
    if root_identity(source) != identity:
        raise core.GuardError('source root identity changed')
    report['status'] = 'switch-intent'
    _write(evidence, report)
    report['rename_mode'] = rename_new(source, quarantine)
    try:
        os.symlink(target, source)
    except BaseException:
        if not os.path.lexists(source):
            rename_new(quarantine, source)
        raise
    report['status'] = 'aliased'
    _write(evidence, report)
    core._assert_snapshot_unchanged(quarantine, entries, label='quarantine before retirement')
    core._assert_snapshot_unchanged(target, target_before, label='target before retirement')
    if not source.is_symlink() or source.resolve() != target:
        raise core.GuardError('compatibility alias changed')
    shutil.rmtree(quarantine)
    report['status'] = 'complete'
    _write(evidence, report)
    return report


def relocate(source: Path, target: Path, catalog: Path, *, workers=4):
    source, target = checked_path(source), checked_path(target)
    if os.path.lexists(target):
        raise core.GuardError(f'new relocation requires absent target: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    plan = core.plan_missing(source, target, existing_policy='require-match',
                             verify_existing_hashes=True, allow_missing_target=True)
    for item in plan.entries:
        e = item.source
        if e.entry_type == 'symlink' and not os.path.isabs(e.symlink_target):
            resolved = Path(os.path.normpath(source / e.relative_path / '..' / e.symlink_target))
            if not resolved.is_relative_to(source):
                raise core.GuardError('external relative symlink requires explicit rebase')
    result = core.execute_missing_plan(plan, catalog_root=catalog, root_id=source.name,
                                       workers=workers, metadata_policy='source-times')
    return retire_verified(source, target, result.manifest_path)


def relocate_file(source: Path, target: Path, catalog: Path):
    """Relocate one quiescent sidecar without moving adjacent figure metadata."""
    source, target = checked_path(source), checked_path(target)
    if not source.is_file() or source.name != target.name or os.path.lexists(target):
        raise core.GuardError('file relocation requires a regular source, identical basename and absent target')
    if source == target:
        raise core.GuardError('source and target must differ')
    target.parent.mkdir(parents=True, exist_ok=True)
    entry = core.Entry.from_path(source.parent, source)
    plan = core.plan_missing(source.parent, target.parent, entries=[entry],
                             existing_policy='require-match', verify_existing_hashes=True,
                             require_complete_source=False)
    import hashlib
    root_id = 'sidecar-' + hashlib.sha256(os.fsencode(source)).hexdigest()[:16]
    result = core.execute_missing_plan(plan, catalog_root=catalog, root_id=root_id,
                                       workers=1, metadata_policy='source-times')
    _, entries, _ = core.read_manifest(result.manifest_path, require_sidecar=True)
    verified = entries[0]
    target_before = core.Entry.from_path(target.parent, target)
    if (not core._same_source(entry, core.Entry.from_path(source.parent, source))
            or core.sha256_file(source) != verified.content_sha256
            or core.sha256_file(target) != verified.content_sha256):
        raise core.GuardError('sidecar changed before retirement')
    evidence = result.manifest_path.parent / 'relocation.json'
    report = dict(source=str(source), target=str(target), source_type='file',
                  manifest=str(result.manifest_path), manifest_sha256=result.manifest_sha256,
                  files=1, bytes=entry.size_bytes, status='verified', requires_quiescent_writers=True)
    _write(evidence, report)
    alias = source.with_name('.' + source.name + '.relocation-' + uuid.uuid4().hex[:10])
    os.symlink(target, alias)
    try:
        if (not core._same_source(entry, core.Entry.from_path(source.parent, source))
                or not core._same_source(target_before, core.Entry.from_path(target.parent, target))):
            raise core.GuardError('sidecar changed before alias switch')
        report['status'] = 'switch-intent'
        _write(evidence, report)
        os.replace(alias, source)
    finally:
        if alias.is_symlink():
            alias.unlink()
    report['status'] = 'complete'
    _write(evidence, report)
    return report
