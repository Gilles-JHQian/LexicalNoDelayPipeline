## Production storage contract — 2026-10-29 (JIA-267)

User mandate: Avalon stores only small summaries and visualization deliverables/caches.
All dataset production outputs and intermediates — HGA normalization, epochs,
statistical staging/audits, prepared decoding arrays, decoding/decomposition models,
trial coefficients and batch-run logs — belong inside the corresponding cwork
BIDS workspace. Use `BIDS/derivatives` for canonical published derivatives and
`BIDS/results/<run>` for isolated runs/staging; cross-dataset projections belong to
the target dataset while source models remain with the source dataset.

This supersedes older instructions that send bulk analysis results to Avalon.
Do not copy or download intermediate datasets into Avalon, including through a
new cache or a worktree. Production entry points must call the shared
`lexical_pipeline.storage` destination guard before creating output. A CLI override
must not bypass it. Old Avalon symlinks are compatibility readers, not production
output destinations. Never rewrite frozen provenance just to change a path.
Migration requires verified copies, SHA-256 manifests, no overwrite of existing
results, source-change checks and preserved running jobs; never move raw upstream
data. Code repositories contain reusable code and small configuration only.

The `result_root` configuration is the owning BIDS root, because legacy writers
append `results/<task>(<reference>)` themselves. Output overrides may select a
subdirectory of BIDS/results or BIDS/derivatives, but may not select Avalon, raw
BIDS subjects, a code checkout, another dataset, or a symlink escaping BIDS.

`ops.storage_guard.relocate` reuses the copy engine and requires stopped writers.
The complete copied inventory and content hashes are checked on both sides before
switching the old directory to a symlink and retiring the verified quarantine.
Every switch has an external journal; failures require journal inspection before
resuming. An explicit full-disk bootstrap can retire one already verified file
and immediately alias it, only with quiescent readers. No existing destination
is overwritten. Scientific files and frozen manifests are never rewritten.

Fresh outputs must use the current driver/core pair. Historical pinned checkouts
remain preserved and are not retroactively patched; do not use them to launch new
runs into Avalon. Supported entry points enforce the policy, while filesystem
permissions alone do not prevent arbitrary shell copies by the account owner.
