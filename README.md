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
  stats/         HGA and TFR permutation-cluster inference + result packaging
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

## Parcellation contract (JIA-158)

JIA-257 adds `--roi_method gaussian --fwhm_mm 3.5 --truncate_sigma 4`
with consecutive physical bipolar contacts by default. Use `--output_root`
to stage an isolated variant and pin `gauss3p5mm` in
readers. See [the Gaussian contract](docs/parcellation.md) for weighted voting,
excluded-pair audits and the inherited coordinate-frame caveat.

`python -m lexical_pipeline.preprocess.parcellation --subject D0139` writes
historical `proc-3mm` by default (`sphere`, radius 3 mm). `center` remains
available only with `--roi_method center`; `load_parcellation` also defaults
to reading `proc-3mm`. The writer reads the matching `coordsystem.json` for
coordinate units and uses the atlas header's `inv(vox2ras_tkr)` to index voxels.
The BIDS `space-ACPC` token in these historical derivatives does not by itself
prove scanner-RAS geometry; their native tkRAS provenance must be verified for
new datasets.

Configure split FreeSurfer IDs in each dataset's `dataset.toml`:

```toml
[preproc.recon_subject_overrides]
D0139 = "D139A"
```

The preferred ID is used only if its atlas exists. An existing unsuffixed
`D139` atlas is an allowed storage fallback; `D139B` is never guessed. Add
future split subjects explicitly. No atlas or derivative is rewritten by the
resolver itself.

## Multiple generalized-decoding targets (JIA-144)

```python
from lexical_pipeline.decoding.generalization import (
    GeneralizationTarget,
    direct_cross_domain_generalized_multi_target_scores,
)

result = direct_cross_domain_generalized_multi_target_scores(
    X_repeat, y_repeat,
    {"Repeat": GeneralizationTarget(X_repeat, y_repeat, "source-heldout"),
     "Decision": GeneralizationTarget(X_decision, y_decision)},
    cv, cross_decoder, source_id="Repeat", fs=fs,
    window=.2, step=.05, n_permutations=200, n_jobs=1,
)
```

Inputs are trial × channel × time, already cropped with identical channel order
and class meanings. Cross-task targets may have different trial/time counts;
they must represent independent trials. Targets are sampled to the source
held-out fold size, capped by availability, with their own class proportions.
Keep source/task IDs stable for replay. Save per-target results and all shared
sampling/null metadata in a new variant; scores can differ from historical
positional/truncated runs. See `ARCHITECTURE.md` for shapes and inference scope.

## Decoding D1 validation (JIA-112)

Pin `PYTHONPATH` to this checkout's `src` when testing a feature worktree; do not
globally reinstall it. Run `python -m unittest discover -s tests -v` in the
Lexical_NoDelay environment. Binary pattern inference requires permutation
refits; preserve returned null draws and back up standard products before
replacing them. See `ARCHITECTURE.md` for the revised pattern estimand/family.

## Last-phone onset / generic alignment (JIA-151)

```python
from lexical_pipeline.lexicon.up_alignment import (
    load_last_phone_onsets, cut_landmark_aligned_epochs,
)
offsets = load_last_phone_onsets(stim_csv, ann_dir, wav_durations=durations)
epochs = cut_landmark_aligned_epochs(
    raw, events, event_id, condition, -1., 1.5, offsets, landmark="LP",
)
```

`durations` is an optional token-to-measured-WAV-duration map supplied by the
driver. The loader requires complete, unique CSV tokens and valid ordered phone
intervals; the last **start**, not last end, is LP. New alignment calls reject
missing offsets or dropped epochs. To share existing raw/power baselines without
rewriting them, pass `save_baseline=False` to `save_epochs_and_bands`.
Test with `python -m unittest tests.test_landmark_alignment` under a pinned
`PYTHONPATH=<kernel-worktree>/src`.


For bounded continuous rERP extraction, pass `n_jobs` to
`rerp.io.load_continuous_hg`. To archive the exact group-test null, call
`rerp.group.group_target_test(..., return_null=True)` and persist its
`null_max` array alongside the results. Defaults preserve existing callers.

Optional dataset/task subject exclusions: [subject policy](docs/subject_selection.md).

## Behavioral QC

See [NOISY_BSL policy](docs/noisy_baseline_policy.md) for task/reference masks,
metadata requirements and cache migration (JIA-224).

### Semi-NMF target projection

Use `project_trials(X, W, method="least_squares")` for signed target signals.
`X` is trials × channels × time; `W` is channels × components. The result may
be negative. Rank-deficient bases receive the minimum-norm solution; inspect
`info["identifiability"]` before interpreting individual coefficients.

Strict endpoint alternative (JIA-257): `roi_method="strict"`, default contact
Gaussian FWHM 3.5 mm, processing `strict3p5mm`. Keep matching GM endpoints or
GM-WM pairs using the GM label; use `contact_method="center"` or provide alternate
contact tables to `strict_parcellation.combine_pairs`. See docs/parcellation.md.
