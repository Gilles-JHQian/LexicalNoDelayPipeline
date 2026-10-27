# Verified checkpoint restore

This command consumes existing `ops.storage_guard.monthly` snapshots. Use the
checkpoint's pinned kernel code (`PYTHONPATH` includes the repository root).
No scientific package or site-package edits are required.

```bash
python -m ops.storage_guard.restore --snapshot /work/checkpoint/backup/root/run \
    --destination /work/checkpoint/drills/root
```

The default performs a full read-only manifest, SHA-256, certificate, path and
capacity check. Add `--execute` for an isolated restore drill to an absent
directory. Its parent must already exist. Require `restored-verified` and retain
the emitted JSON evidence.

To replace a modified original root after stopping all writers/readers and
ensuring only one restore runs at a time:

```bash
python -m ops.storage_guard.restore --snapshot /work/checkpoint/backup/root/run \
    --destination /exact/original/root --replace-original-root /exact/original/root
# Review the dry-run report, then repeat with --execute.
```

The destination and explicit replacement pin must both match the snapshot's
recorded original root. The command builds a new complete tree beside the target,
hash-validates it, checks backup and live-target stability, renames the entire
old root into a dated `.root.restore-*.quarantine` directory, and publishes the
staged tree. It first attempts Linux `renameat2(RENAME_NOREPLACE)`. If the
filesystem reports ENOSYS/EINVAL/EOPNOTSUPP, it exclusively reserves an absent
destination with `mkdir`, checks that reserved directory's identity and emptiness,
then atomically renames over its own empty reservation. This portable fallback
depends on the stopped-writers/readers and single-restore requirement: its final
check/rename interval is not kernel protected against external mutation. Other
errors, including EEXIST, never trigger fallback. `publication_mode` records the
mode used for every rename. Thus files absent
from the checkpoint disappear from the restored root but remain in quarantine.
It performs a final complete hash audit. Failure attempts rollback using renames;
all staged, failed or quarantined files remain for inspection. No payload is
deleted. The adjacent `.root.restore-*.json` records progress and rollback.

Snapshot/target roots and their ancestors cannot be symlinks. A legacy snapshot
may record a source through a workspace alias ancestor; that recorded identity
is resolved and reported, but the actual destination and replacement pin must
both explicitly use the canonical path. Rebinding the alias makes the old
canonical pin fail. A recorded source root that is itself a symlink is refused.
Symlink entries
inside a snapshot are reproduced as links without traversing their targets.
Hashes must exist for every regular file. Source mutation, certificate mismatch,
unsafe paths, unsupported atomic rename, insufficient capacity or conflicting
destination identity stop restoration. Fresh drills retain private root mode
0700; replacement keeps the current root's mode, while children recover recorded
file modes and timestamps. Owner/group restoration is not attempted.

Limitations: stop external writers through the entire operation; this tool does
not freeze a filesystem or database. Current snapshot format represents present
directory roots only. Restoring an explicitly absent whole-root checkpoint needs
a separate reviewed allow-list and is not supported here. Large full-tree staging needs free
capacity in the original filesystem. Successful quarantine is retained until a
separate explicit cleanup decision.


Selected monthly snapshots (`exclude_subtrees`) and explicitly retired
snapshots (`retained-completed.jsonl` + `RETAINED.json`) require a fresh restore
destination. They cannot use `--replace-original-root`. Retained-inventory
certificates document a metadata audit only; the restore command still checks
all recorded payload SHA-256 values before any destination mutation.
