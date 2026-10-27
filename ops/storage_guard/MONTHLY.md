# JIA-84 monthly backups

User schedule: **00:00 on day 9 of every month, America/New_York**, starting
2026-09-09. Native Slurm `scrontab` holds the schedule on the controller, so the
user's computer and interactive session can be offline. The specified time is
eligibility time; cluster queue delays can postpone the actual start.

## Scope and storage

`monthly.json` explicitly selects all files (including hidden files and
gitignored `code/data_temp`) under ECoG_Recon, NoDelay BIDS, and UP BIDS.
As of 2026-10-27, ND/UP exclude only the four `exclude_subtrees` patterns in
monthly.json for `epoch(raw)` and `epoch(band)(raw)` under production
`derivatives/epoch(car)` and `derivatives/epoch(bipolar)` subject trees.
Other epochs, original BIDS recordings and clean derivatives remain included.
Patterns match path components separately and all descendants of that prefix;
absolute paths, empty/`.`/`..` components and recursive `**` are rejected.
No cohort list is used. External symlinks are recorded
and recreated without traversing their targets. The 2026-09-08 dry run found
50,806 regular files / 3,631,480,022,427 bytes, with no symlinks.
Home/group scientific result trees outside these three roots are outside scope.

Payload:

```
/work/jq81/cogan_lab_box/CoganLab/JIA-84-backup/snapshots/
  <root-id>/<UTC-run-id>/tree/<original relative paths>
  <root-id>/<UTC-run-id>/source-completed.jsonl[.sha256]
  <root-id>/<UTC-run-id>/VERIFIED.json
```

Persistent state (outside code repositories):

```
/hpc/home/jq81/repos/.jia84-backup-state/
  releases/<git-commit>/       frozen code/config, RELEASE.sha256
  logs/                       Slurm %A/%a logs + unique per-invocation logs
  catalog/<root-id>/<run-id>/  source plan, completed manifest, removal list
  catalog/<root-id>/LATEST.json
  catalog/runs/<run-id>/      config and SUCCESS.json or ATTENTION.json
  catalog/LAST_ATTEMPT.json
  catalog/LAST_SUCCESS.json
  monthly.scrontab            installed schedule text
```

This is a secondary working copy. `/work` and `/cwork` are both purgeable and
have no storage-service backup. Keep Box or another persistent authority for
irreplaceable data. The script never touches existing files to refresh their
timestamps, prunes historical snapshots, or propagates source deletion.
Sources: [DCC storage](https://dcc.duke.edu/storage/),
[DCC storage policy](https://dcc.duke.edu/about/#cluster-shared-storage-resources-cwork-work-and-scratch).

## Snapshot contract

- First run captures the **currently observed tree**, not a claim that historical
  purge losses have all been recovered. It needs no manual baseline bootstrap.
- Every new file is staged, fsynced and SHA-256 checked against the bytes read
  from its source. A later run hashes source and previous backup before reusing
  unchanged bytes via a hardlink. Changed content or permissions gets a new
  inode. Existing backup bytes and mtime are never rewritten; link count/ctime
  naturally change when hardlinks are added.
- Original timestamps, uid/gid, mode, inode, type, size, symlink target and SHA-256
  remain in immutable source manifests. Payload uses copy-time timestamps and
  current ownership, with original file/directory mode. ACLs/xattrs, uid/gid
  replay and atomic dataset-wide application snapshots are not implemented.
- The entire source path inventory and file identity metadata must still match
  after copying. Active writers cause failure; copied partial data is retained
  under `.partial-<run-id>` and is never advertised as a complete snapshot.
- A complete root is atomically renamed into place after verification. Its
  manifest is stored in both home and the payload. Each root is independent:
  failure in one does not stop the other roots being attempted.
- Before publication, empty staging directories are removed with at most 10
  fresh bottom-up scans, one second apart (at most nine seconds waiting).
  Transient file listings and `rmdir(ENOTEMPTY)` are retried; retry logs include
  the observed filenames or syscall error. Files are never unlinked by cleanup.
  Persistent residue fails with its names intact; symlinks and permission/I/O
  errors fail immediately. A `.nfs*` name is not permission to delete it. Failed
  snapshots remain partial and require review. Deploy this change as a new
  frozen release; never modify a release already used by a recorded backup.
- Source removals relative to the previous manifest are recorded in
  `removed-since-previous.json`; prior snapshots retain those files. The new
  snapshot is preserved, but the aggregate job exits **3** to flag inspection.
  Copy/integrity failures exit **2**. All roots verified with no removals exits
  **0** and publishes `SUCCESS.json`. A killed process may leave LAST_ATTEMPT
  as `running`; absence of a matching success marker means incomplete.
- A persistent `flock` prevents overlapping runs and releases automatically on
  process termination. Interrupted partial trees are not automatically resumed
  or deleted; inspect them before manual cleanup/retry. No retention pruning is
  enabled, so monitor capacity. Each run conservatively requires space for one
  full selected root, even when hardlink reuse would need less.
- Scratch purge/corruption can damage an older snapshot after verification.
  Missing or corrupt old bytes are recopied into the new snapshot when source
  is available; verify the specific historical snapshot before restoring it.

## Run and schedule

From the repository or frozen release root (Python 3.11+; no package install):

```bash
python3 -m ops.storage_guard.monthly --config ops/storage_guard/monthly.json
# Execute only when a real copy is intended:
python3 -m ops.storage_guard.monthly --config ops/storage_guard/monthly.json --execute
```

Deployment exports the committed `ops/` tree to a new `releases/<commit>`
directory, generates RELEASE.sha256, and uses that absolute path in the
`monthly.scrontab.in` template. The runtime verifies this checksum list before
starting. Replace `@RELEASE@` and `@STATE@` with deployment paths. Preserve any
other existing `scrontab -l` entries when installing the rendered file with
`scrontab FILE`. The job requests common/coganlab, 2 CPUs, 8 GB, 72 hours.

Check schedule and next eligibility after installation:

```bash
scrontab -l
squeue -u jq81 -n jia84-monthly-backup
scontrol show job JOB_ID
cat /hpc/home/jq81/repos/.jia84-backup-state/catalog/LAST_ATTEMPT.json
```

`scrontab` reuses its job ID: Slurm logs use append mode, while the shell wrapper
creates a new UTC/PID log per invocation. Check manifests/success markers as well
as Slurm state. [Slurm scrontab documentation](https://slurm.schedmd.com/scrontab.html).
To disable only this recurring job, use `scancel JOB_ID`; Slurm comments out its
cron definition and cancels future runs. Do not remove unrelated cron entries.

Restore into a **new, empty staging directory**, never over production data.
The snapshot `tree` is a normal directory; copy it with symlink preservation,
then use `core.audit_manifest(manifest, restored_tree, verify_hashes=True)` and
require `ok` with no `extra`. Replay source metadata only if required. The
automated fixture performs this isolated copy-and-full-hash restore drill.

Validation covers historical version retention, hardlink reuse, source deletion,
same-size corruption, missing previous payload, mode changes, concurrent writes,
symlink handling, dry-run, per-root failure isolation, and manifest corruption.

## Authorized historical retirement

Exclusions affect new snapshots only. The 2026-10-27 user-approved cleanup
removes these waveform copies from the two existing ND/UP snapshot dates.
Original source manifests and the former VERIFIED certificate are retained as
historical evidence, with the latter renamed `VERIFIED.pre-retention.json`.
The current scope is `retained-completed.jsonl[.sha256]` and `RETAINED.json`
(status `retained-inventory-checked`): inventory/type/size and unchanged file
identity were checked; original recorded hashes are carried forward, not
claimed to have been recomputed. The operations journal lives in Avalon
`storage_guard_catalog/jia84-epoch-cleanup-20261027/`.

The restore CLI recognizes the retained pair, verifies every retained payload
hash before staging, and permits only a fresh destination. The same fresh-only
rule applies to new monthly snapshots with exclusions. Never use a selected
snapshot as a complete replacement for the original BIDS tree. A `.monthly.lock`
must be held for manual retirement; update LATEST to the retained manifest and
preserve the old full manifest, rather than claiming the old full scope is valid.
