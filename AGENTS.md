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

# Kernel repository

Follow /hpc/home/jq81/repos/AGENTS.md and this repository's ARCHITECTURE.md.
This repository owns reusable computation shared by dataset drivers. Keep
dataset-specific orchestration and generated analysis outputs outside it.
For coordinated changes, commit and integrate the kernel before updating drivers,
and record the exact kernel commit in each dependent driver commit.
