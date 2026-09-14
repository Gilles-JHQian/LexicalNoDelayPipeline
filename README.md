# lexical_pipeline

Reusable, dataset-agnostic iEEG preprocessing/analysis core for the **Lexical
paradigm family** (LexicalDecRep NoDelay, the upcoming Uniqueness Point
experiment, …). Task-specific drivers, stimulus metadata, subject lists and
sbatch launchers live in each dataset's own repo (e.g. `lexical_nodelay`) and
import from here.

## Install (offline, on the HPC conda env)

Runtime dependencies (numpy/pandas/scipy/scikit-learn/mne/mne-bids/h5py/tqdm/
tensorly + CoganLab `ieeg`) are already provided by the per-dataset conda env,
so install editable with **no dependency resolution / no build isolation**:

```bash
conda activate Lexical_NoDelay
pip install -e /hpc/home/jq81/repos/LexicalNoDelayPipeline --no-deps --no-build-isolation
```

## Layout

```
src/lexical_pipeline/
  preprocess/    denoise / apply_muscle / apply_eeg / save_bipolar_derivative / parcellation / epoching engine
  lexicon/       uniqueness-point (UP/DP) computation + landmark-aligned epoching
  stats/         permutation-cluster HGA machinery + result packaging
  decoding/      decoder / cross_decoder / parc_utils + decoding engines
  decomposition/ NMF / Semi-NMF / TCA / dPCA math
  data/          packaged atlas resources (FreeSurferColorLUT.txt, a2009s.csv)
ops/storage_guard/ stdlib-only JIA-84 inventory / missing-only backup / audit / restore
```

The operational storage guard is intentionally outside the scientific package.
See [`ops/storage_guard/README.md`](ops/storage_guard/README.md) for its safety
contract, configured `/cwork` → `/work` roots, manifests, and dry-run-first Slurm
workflow. It never deletes or overwrites data, and metadata refresh is not
implemented or scheduled.

For unattended, version-retaining snapshots on day 9 of each month, see
[`ops/storage_guard/MONTHLY.md`](ops/storage_guard/MONTHLY.md). The monthly runner
is separate from the missing-only recovery CLI and uses native Slurm scheduling.

## Status

Migrated out of `BIDS-1.0_LexicalDecRepNoDelay/BIDS/code` incrementally. See that
repo's `REFACTOR_PROPOSAL.md` / `REFACTOR_MANIFEST.md` for the file-by-file plan.

Phase 1 (agnostic leaf modules): `decoding.decoder`, `decoding.cross_decoder`,
`decoding.parc_utils`, `preprocess.save_bipolar_derivative`.

## Decoding D1 validation (JIA-112)

Pin `PYTHONPATH` to this checkout's `src` when testing a feature worktree; do not
globally reinstall it. Run `python -m unittest discover -s tests -v` in the
Lexical_NoDelay environment. Binary pattern inference requires permutation
refits; preserve returned null draws and back up standard products before
replacing them. See `ARCHITECTURE.md` for the revised pattern estimand/family.
