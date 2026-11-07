"""Verified archival of explicitly selected result trees, with compatibility aliases.

Adapted from Avalon's established migrate_roi_stats copy/hash/rename protocol.
Dataset callers must apply lexical_pipeline.storage before invoking this helper.
Never discovers candidates or touches raw data on its own.
"""
from __future__ import annotations
import errno
import time
import hashlib
import json
import os
from pathlib import Path
import shutil
from datetime import datetime, timezone


def snapshot(root):
    records = {}
    for path in sorted(Path(root).rglob('*')):
        rel = str(path.relative_to(root))
        if path.is_symlink():
            records[rel] = dict(type='symlink', target=os.readlink(path))
        elif path.is_file():
            before = path.stat()
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                    h.update(chunk)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise RuntimeError(f'Source changed while hashing: {path}')
            records[rel] = dict(type='file', size=after.st_size, sha256=h.hexdigest())
    return records


def verify_tree(root, expected):
    if snapshot(root) != expected:
        raise RuntimeError(f'Changed files or links: {root}')


def require_idle(root):
    """Refuse both readers and writers on this host; callers also check scheduler jobs."""
    root = Path(root).resolve()
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            for fd in (proc/'fd').iterdir():
                try:
                    target = os.readlink(fd)
                    if target.startswith(str(root) + '/'):
                        raise RuntimeError(f'Open result file: pid={proc.name} {target}')
                except OSError:
                    continue
        except OSError:
            continue


def archive_tree(source, destination, receipt, *, allowed_root):
    """Verify an independent copy, rename original bytes, retain the old path.

Exclusive destinations and a persisted receipt permit safe continuation after an
interruption. No frozen metadata is rewritten. Temporary copies are removed only
when their full content still matches the recorded source inventory.
"""
    source, destination, receipt = [Path(p).absolute() for p in (source, destination, receipt)]
    owner = Path(allowed_root).resolve()
    for path in (source, destination, receipt):
        if not path.resolve().is_relative_to(owner) or path.resolve() == owner:
            raise ValueError(f'Archive path outside allowed result collection: {path}')
    if destination.is_relative_to(source) or receipt.is_relative_to(source):
        raise ValueError('Archive destination/receipt cannot be inside source')
    if destination.is_symlink() or receipt.is_symlink():
        raise ValueError('Archive destination/receipt cannot be an alias')
    copy = destination.with_name(destination.name + '.verified-copy')
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if record['source'] != str(source) or record['destination'] != str(destination):
            raise ValueError('Archive receipt belongs to another operation')
        expected = record['files']
    else:
        if source.is_symlink() or not source.is_dir():
            raise ValueError('Source must be an original result directory')
        if destination.exists() or copy.exists():
            raise FileExistsError(destination)
        require_idle(source)
        expected = snapshot(source)
        for rel, item in expected.items():
            if item['type'] == 'symlink' and not Path(item['target']).is_absolute():
                resolved = (source/rel).resolve()
                if not resolved.is_relative_to(source.resolve()):
                    raise ValueError(f'External relative link would change meaning: {rel}')
        record = dict(schema='verified-result-archive-v1', source=str(source), destination=str(destination),
                      timestamp=datetime.now(timezone.utc).isoformat(), status='SNAPSHOT', files=expected)
        receipt.parent.mkdir(parents=True, exist_ok=True)
        with receipt.open('x') as stream:
            json.dump(record, stream, indent=2)
    def save(status):
        record['status'] = status
        temp = receipt.with_name(receipt.name + '.tmp')
        temp.write_text(json.dumps(record, indent=2) + '\n')
        temp.replace(receipt)
    if destination.exists():
        if source.exists() and not source.is_symlink():
            raise FileExistsError('Destination and original source both exist')
        verify_tree(destination, expected)
    else:
        if source.is_symlink():
            raise ValueError('Unexpected source alias')
        require_idle(source)
        verify_tree(source, expected)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not copy.exists():
            shutil.copytree(source, copy, symlinks=True)
        verify_tree(copy, expected)
        verify_tree(source, expected)
        require_idle(source)
        save('COPY_VERIFIED')
        if destination.exists():
            raise FileExistsError(destination)
        source.rename(destination)
        save('PUBLISHED')
    if not source.is_symlink():
        if source.exists():
            raise FileExistsError(source)
        source.symlink_to(destination, target_is_directory=True)
    if source.resolve() != destination.resolve():
        raise ValueError('Source alias points elsewhere')
    verify_tree(source, expected)
    # A previous NFS cleanup can have removed only part of this redundant copy.
    # The published destination and source alias have just been fully verified.
    for attempt in range(5):
        if not copy.exists():
            break
        remaining = snapshot(copy)
        if any(expected.get(name) != item for name, item in remaining.items()):
            raise RuntimeError(f'Changed temporary archive copy: {copy}')
        require_idle(copy)
        try:
            shutil.rmtree(copy)
            break
        except OSError as exc:
            if exc.errno not in {errno.ENOTEMPTY, errno.ENOENT} or attempt == 4:
                raise
            time.sleep(.2 * (attempt + 1))
    save('PASS')
    return dict(source=str(source), destination=str(destination), receipt=str(receipt), status='PASS',
                files=len(expected), bytes=sum(r.get('size', 0) for r in expected.values()))
