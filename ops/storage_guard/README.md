# JIA-84 storage guard

**For the monthly scheduled backup, use [MONTHLY.md](MONTHLY.md).** The versioned
snapshot runner supports normal file updates and preserves older versions.
The missing-only incident recovery CLI documented below remains unchanged.

This directory contains the dependency-free inventory, missing-only backup,
audit, and restore tooling for the JIA-84 purge incident.  It protects three
Lexical data roots on `/cwork` with secondary copies and an authoritative
metadata catalog under:

```text
/work/jq81/cogan_lab_box/CoganLab/JIA-84-backup/
  data/       missing-only copies, one tree per configured root
  catalog/    immutable source manifests and run records
```

`/work` is purgeable scratch storage, not an archival tier.  This guard reduces
the chance that a single purge immediately removes the only working copy, but it
does not replace a persistent copy on `/hpc/group`, Data Commons, or Data Attic.

## Safety contract

- Every write-capable CLI defaults to a dry run and requires `--execute`.
- Backup and restore are **missing-only**.  Existing paths are never opened for
  writing, even when their size or content differs from the manifest.
- There is no delete, mirror, overwrite, or `rsync --delete` mode.  Extra paths
  are reported by audit and retained.
- A new regular file is copied into hidden staging on the target filesystem,
  checksummed, and published only after the source is rechecked.  Failed and
  changing-source copies never become a final target path.
- Symlinks are recorded and recreated without following them.  Unsupported
  special files and path/type conflicts fail closed.
- Each completed run writes an immutable JSONL source-truth manifest.  The
  manifest records the relative path, type, size, mode, uid/gid, nanosecond
  atime/mtime/ctime, inode/link count, symlink target, and available SHA-256.
  Backup-copy timestamps are deliberately not treated as source metadata.
- Restore verifies bytes before publishing and always reapplies mode.  Its safe
  default keeps copy-time atime/mtime; explicit `source-mtime` or `source-times`
  can restore the recorded mtime or both recorded times. `ctime` cannot be set
  by POSIX, and restoring uid/gid can require privileges; those fields remain
  evidence even when they cannot be reapplied.

The tool does **not** implement or schedule `touch` or periodic metadata refresh.
New files copied with `metadata_policy = "safe-scratch"` naturally have their
copy-time timestamp on `/work`, while the original timestamp remains in the
manifest.  Once a backup path exists, repeated runs leave both its content and
timestamps unchanged.  Any future refresh mechanism needs separate DCC policy
approval, implementation, and review.

## Configuration schema

[`storage_guard.toml`](storage_guard.toml) is schema version 1:

```toml
schema_version = 1

[defaults]
catalog_root = "/absolute/path"
workers = 2
metadata_policy = "safe-scratch"

[[roots]]
id = "stable-cli-id"
source_root = "/absolute/cwork/root"
backup_root = "/absolute/work/root"
```

`roots` order is the execution order for `--all`.  Root IDs must be unique;
every path must be absolute; source and backup roots must differ.  Version 1
accepts only `safe-scratch` and positive `workers`.  Delete, overwrite, execute,
and refresh switches are intentionally absent from the file: configuration
cannot weaken those invariants, and execution must be opted into on each CLI
invocation.

The catalog layout is:

```text
catalog/<root-id>/<run-id>/source-plan.jsonl
catalog/<root-id>/<run-id>/source-plan.jsonl.sha256
catalog/<root-id>/<run-id>/source-completed.jsonl
catalog/<root-id>/<run-id>/source-completed.jsonl.sha256
```

The first JSONL record is the manifest header; remaining records are sorted
filesystem entries.  A completed manifest is valid only when its SHA-256
sidecar agrees.  The CLI's atomic `catalog/LATEST.json` index is the aggregate
inventory: it maps each root ID to its latest completed manifest and digest.
Older run directories are never replaced or pruned automatically.

## First-run workflow

Create only the configured container directories before the first dry run; do
not pre-populate data paths from an unverified source:

```bash
install -d \
  /work/jq81/cogan_lab_box/CoganLab/JIA-84-backup/catalog \
  /work/jq81/cogan_lab_box/CoganLab/JIA-84-backup/data/ECoG_Recon \
  /work/jq81/cogan_lab_box/CoganLab/JIA-84-backup/data/BIDS-1.0_LexicalDecRepNoDelay/BIDS \
  /work/jq81/cogan_lab_box/CoganLab/JIA-84-backup/data/BIDS-1.2_Uniqueness_point/BIDS
```

From the repository root, inspect the complete plan without writing data:

```bash
python -m ops.storage_guard \
  --config ops/storage_guard/storage_guard.toml \
  backup --all
```

Review the totals and all conflicts. The first completed run has no older
source inventory to compare against, so a boolean approval is deliberately not
enough. After incident recovery has established a trusted root, freeze and
review a full SHA-256 source manifest, then approve that exact file one root at
a time. For example, for NoDelay:

```bash
python -m ops.storage_guard \
  snapshot \
  --root /cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS \
  --root-id nodelay-bids \
  --output /hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/storage_guard_catalog/baselines/nodelay-bids.jsonl \
  --hash --workers 2

python -m ops.storage_guard \
  --config ops/storage_guard/storage_guard.toml \
  backup --root nodelay-bids --execute \
  --accept-baseline-manifest /hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/storage_guard_catalog/baselines/nodelay-bids.jsonl
```

Repeat that approval independently for the other recovered roots. `backup
--all --execute` is accepted only after every selected root already has a
completed baseline in `LATEST.json`.

Quick audit checks presence, type, size, and symlink target.  Request full
SHA-256 verification explicitly when the additional read load is appropriate.
A later backup refuses to advance `LATEST.json` if a path in the previous
source manifest has disappeared (`SOURCE_DEGRADED`). Existing content changes
also stop the run; v1 preserves the earlier copy and requires explicit incident
review instead of silently overwriting or inventing a versioning policy.
A non-zero exit means the run is incomplete or unsafe; it must not be converted
into a success by a shell wrapper.

Restore is also a dry run by default and is pinned to an immutable completed
manifest:

```bash
python -m ops.storage_guard \
  --config ops/storage_guard/storage_guard.toml \
  restore --root nodelay-bids \
  --manifest /work/jq81/cogan_lab_box/CoganLab/JIA-84-backup/catalog/nodelay-bids/<run-id>/source-completed.jsonl
```

The restore plan must contain only absent source paths.  Existing mismatches are
conflicts and remain untouched.  Add `--execute` only after reviewing that plan.
Use `--metadata-policy source-mtime` or `source-times` only when exact source
times are operationally required; on purgeable storage, old timestamps may make
a restored file immediately eligible again, so the default is `safe-scratch`.

## Slurm wrapper

[`run_storage_guard.sbatch`](run_storage_guard.sbatch) runs all configured roots
serially.  It defaults to the same dry run as the CLI:

```bash
sbatch --test-only ops/storage_guard/run_storage_guard.sbatch
sbatch ops/storage_guard/run_storage_guard.sbatch
```

After reviewing the dry run, opt into one real submission explicitly:

```bash
sbatch --export=ALL,EXECUTE=1 ops/storage_guard/run_storage_guard.sbatch
```

The wrapper is for later runs only; it cannot approve a first baseline. Each
first generation must use the exact-manifest CLI workflow above.

The wrapper neither installs nor edits a recurring schedule.  Scheduling is a
separate operational step after a successful dry run, one controlled execution,
manifest validation, and review of the resulting Slurm logs.  No scheduled path
invokes metadata refresh.
