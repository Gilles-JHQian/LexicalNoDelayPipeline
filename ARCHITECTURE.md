## 2026-11-12 — Source filter margin and pairing provenance (JIA-286)

Extend only the new source variant to [-2,5.0] (897 samples), retaining full
post-response FIR support for the longest valid observed trial. Preserve raw
candidate response times and exact pairing-failure reasons, reject reused cue
identity, and expose inverse coordinates relative to the native stimulus onset.
Pilot runtime snapshots remain unchanged. See docs/timewarp.md.

## 2026-11-12 — Event-warped HGA sources and reader (JIA-286)

Add reusable strict native-event binding, supported long HGA source adapter,
monotonic piecewise mappings, anti-alias reverse resampling, immutable HDF5
artifacts, explicit phase-coordinate reader and independent validator.
Reuse existing HGA/long epoch/baseline kernels; legacy producers unchanged.
See docs/timewarp.md; branch feat/jia-286-event-timewarp.

## 2026-11-07 — Optional coarse ROI unions (JIA-227)

Add validated, disjoint label grouping and an additive catalog grouping axis.
Fine membership, WM admission and legacy analysis IDs remain unchanged.
Branch feat/jia227-coarse-roi; see docs/roi_grouping.md.

## 2026-11-07 — Verified result archives (JIA-227)

Add result_archive.archive_tree for explicitly selected result directories: verify
an independent copy and unchanged source hashes, refuse open files/overwrites,
rename the original tree, preserve a compatibility alias, and record a resumable
receipt. Dataset drivers apply the existing storage guard before calling it.
No statistical implementation or frozen provenance is changed.

## 2026-11-06 — ROI stats catalog/schema (JIA-227)

Add immutable result inventory, explicit design/statistic identities, source hash
verification, exact duplicate aliases and a normalized complete-hypothesis table.
Historical pooled/incomplete runs remain traceable but are excluded by the reader.
No neural statistics change. See docs/roi_stats_catalog.md; branch feat/jia227-roi-catalog.

## 2026-11-04 — Cross-task resolved and whole-window modes (JIA-268)

The existing shared multi-target engine accepts evaluation=resolved/windowed.
Resolved scores only identical relative windows with 1D per-target cluster-mass
inference; windowed fits all cropped channel x sample features with an empirical
one-sided tail. Both retain source-only preprocessing, independent target draws,
permutation-local imputation and full nulls. Optional observed source pattern
callback defaults to None; no pattern inference is implied. Drivers must check
absolute origins, channel identity and named-window support. Legacy generalized
defaults are unchanged. See docs/cross_task_decoding.md.

## 2026-11-03 — Fixed continuous-W combination (JIA-227)

`fixed_member_weights` freezes direct_W (column-normalized W) or subject_equal_W
coefficients and reports electrode/subject weight concentration. `combine_weighted_statistics`
reuses the existing method evidence, coverage, invalidity and conservative empirical
tail. Zero-weight members are excluded before NaN arithmetic; positive-weight
members never change per permutation. All-zero support is explicit; negative,
nonfinite or overflowing weights fail closed. No W fitting or label-invariance
claim is made here. Legacy ROI calls remain unchanged.

## 2026-11-03 — Shared statistic adapters and signed Welch sum (JIA-227)

`combine_statistics` selects method1, method3 and/or `sum_t`, preserving legacy
`combine_roi` defaults. All share fixed-member aggregation, coverage and empirical
tails; sum_t directly sums +t (NwWd) or -t (WdNw), including cancellation.
Any nonfinite member on any row invalidates the whole sum_t ROI; aggregation
overflow also fails closed. No clipping or changing members per permutation.
Artifact methods are explicit, with historical method1/method3 fallback.

## 2026-11-01 — Gaussian WM-majority gate (JIA-227/JIA-257)

Add opt-in white_matter_policy="majority50" to midpoint Gaussian parcellation.
Full-kernel WM strictly >0.5 takes priority over eligible-ROI assignment; at
<=0.5 WM stays out of the existing 20% support / 80% competitor ranking.
Processing gauss3p5mmwm50 and assignment midpoint-gaussian-wmmajority-v1
isolate this policy. Fractions, kernel and physical-pair selection are unchanged;
WM rows expose total WM support and strongest WM fine label, while roi_votes
and eligible_winner_fraction retain the eligible-ROI evidence. Default methods
remain unchanged. Branch feat/jia227-wm-majority; see docs/parcellation.md.

## 2026-11-01 — Explicit direct Fisher combination (JIA-227)

`combine_roi(..., fisher_weighting="electrode_equal")` sums -2 log(p) over
all fixed ROI members for the observed and every synchronized permutation row.
Per-subject contributions become sums; larger implants supply more terms.
The default `subject_equal` and method1 are unchanged. Invalidity, coverage,
empirical tails and conservative ties remain shared. No chi-square inference.
The artifact config accepts only these explicit weighting identifiers.
Branch: feat/jia227-direct-fisher. See docs/roi_contrast.md.

## 2026-10-29 — Shared ROI artifact contract (JIA-227)

`stats.roi_contrast_io` defines the dataset-independent pooled/hemisphere schema,
required artifact layout and token/group/family identity checks. ND and UP drivers
share this contract; historical schemas remain readable without rewriting frozen
provenance. Existing Welch, ranks, ROI aggregation and BH are unchanged.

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

## 2026-10-27 — Strict endpoint parcellation (JIA-257)

`preprocess.strict_parcellation` separates per-contact tissue/ROI assignment from
classifier-independent `combine_pairs`. The existing parcellation producer exposes
`roi_method=strict`, default Gaussian contact FWHM3.5mm (`strict3p5mm`) or center.
Same gross ROI+hemisphere GM-GM and resolved GM-WM survive; physical gaps and
unresolved/WM-only anatomy are excluded. Contact and full-decision audit tables
accompany valid-only CSVs. Existing midpoint methods/defaults are unchanged.
See docs/parcellation.md for the explicit tissue policy and interface contract.

## 2026-10-27 — Compact Gaussian processing label (JIA-257)

`gaussian_processing()` emits `gauss3p5mm` for FWHM 3.5 mm with the established
4-sigma/consecutive policy. Other widths use `gauss<W>mm`; nondefault truncation
or pair policy retains explicit expanded IDs. Metadata carries the full policy;
numerical computation and exact-ID reading of older tables are unchanged.

## 2026-10-27 — Midpoint Gaussian parcellation (JIA-257)

`preprocess.parcellation` adds opt-in continuous-midpoint Gaussian voxel-center
sampling (FWHM 3.5 mm, truncation 4 sigma), reusing gross-ROI weighted plurality
and existing candidate/threshold policy. `shaft.physical_pair_indices` derives
adjacency from authoritative physical shaft metadata, including composite names.
Gaussian bipolar defaults to consecutive pairs and writes exclusions separately;
signals and legacy sphere/center membership are unchanged. Explicit output_root
supports staging; parameterized processing entities isolate methods. See
docs/parcellation.md for geometry, provenance, selection and reader contracts.

## 2026-10-24 — Synchronized ROI contrasts (JIA-227)

`stats.window_mean.assigned_welch` exposes explicit canonical label assignments
using the existing stable Welch kernel. `stats.roi_contrast` aligns missing
units, creates shared plans, computes symmetric directional ranks and combines
fixed ROI members as subject-equal threshold fractions or Fisher-NPC. No I/O,
dataset defaults or existing inference changes. Invalid partial tests retain
ROI rows as NA. See docs/roi_contrast.md for exchangeability and output contracts.

## 2026-10-22 — Signed fixed-W projection (JIA-174)

`project_trials(method="least_squares")` adds unconstrained, minimum-norm
coefficients for semi-NMF W≥0 / signed H, preserving the existing finite-channel
policy and diagnostics. Existing soft/hard/NNLS behavior is unchanged.

## 2026-10-21 — JIA-246 gross-ROI sphere plurality

Sphere now pools fine labels by gross ROI and hemisphere before ranking; no
center preference. Whole-sphere fractions, >=20% support, runner-up >80% winner
for Intersection. WM/Unknown/hypointensity are excluded candidates but remain
in the denominator. No eligible group yields Unknown. Version/radius/pooled
ranking are recorded; representative fine label supports downstream INS split.
3mm means radius 3 mm. Center-voxel-v2 is unchanged. See docs/parcellation.md.

## 2026-10-21 — JIA-246 midpoint-only center parcellation

Center assignment uses the contact voxel (CAR) or stored pair midpoint voxel
(bipolar), with assignment_method=center-voxel-v2. Endpoint fields remain QC;
ROI/hemisphere cannot be rescued or mixed by endpoints. Historical center tables
and frozen models require explicit regeneration; default 3mm sphere is unchanged.

## JIA-248 activation adapter

`stats.activation_cluster.activation_cluster_permutation` retains pre-Cue sample trajectories with historical time-axis padding and delegates unequal-n, fixed support, ranks, background handling and plus-one cluster inference to `temporal_cluster`. No baseline averaging or cross-channel correction. HGA normalization accepts `error_tags` for Delay metadata.

## 2026-10-19 — JIA-246 canonical anatomical ROI map

`preprocess.parcellation.load_roi_mapping()` owns validated a2009s fine-to-gross
mapping. Version a2009s-gross-v2 separates ITS/STS/ITG, adds current aseg aliases,
and stamps new CSVs; hemisphere derives directly from fine-label prefixes.
`decoding.parc_utils` retains ITS and drops subcortical/callosal aliases consistently
in coarse mode. No implicit old-result relabeling or sphere policy change.
See `docs/parcellation.md` for full contracts and known audit findings.

## 2026-10-18 — JIA-235 directional mean inference

`stats.window_mean` owns opt-in separate-direction inference using one shared permutation ensemble. `window_mean_io` selects the appropriate directional view and records signed maximum-statistic nulls. Dataset drivers own method selection, snapshots and publication; visualization owns downstream refresh.

## 2026-10-18 — JIA-7 single-class response errors

`rerp.design.reduce_response_error_nuisance(events, event_id, covariates, windows)` returns a non-mutating reduced covariate table and an auditable exact-alias report. Only Resp_err/resp_lex_err with equal windows and constant nonzero error weights are reduced; no target or generic rank pruning is performed.

## 2026-10-18 — JIA-235 BH post-analysis primitive

`stats.multiple_comparisons` owns one-family BH adjustment and numerical validation. Caller-owned adapters define families, eligibility, identity, I/O and figures. No dataset policy in core; see docs/multiple_comparisons.md.

## 2026-10-18 — JIA-213 directional temporal inference

`directional_temporal_cluster_permutation` shares the existing batched numerical computation between positive and negative one-sided tests. Directional audit IO stores common support/maps once and separate p-values, masks and maximum-cluster nulls. Drivers own migration/publication; the old two-sided API remains available.

## 2026-10-18 — JIA-7 configurable rERP lexical anchors

Add opt-in anchor selection, onset/response lexical contrasts and frequency-anchor
placement to the existing event assembler. Defaults retain historical arrays.
`filter_trials(require_up=False)` permits an explicitly UP-free design.
`fit_rerp(solver="sparse_cholesky")` reuses the sparse FIR builder and preserves
simultaneous events; finite active support and Cholesky validity are required.
`design_vif_report(strict=True)` checks effective rank and active target columns;
legacy gate behavior remains available. Word/nonword reconstruction includes
Stim/Resp pairs. No default model, inference method or product is replaced.
See `docs/rerp_anchor_profiles.md`.

## 2026-10-18 — JIA-235 exact 125 ms sliding support

Rectangular windows now accept even sample counts. At 128 Hz, 16 samples
represent 125 ms of sample bins (117.1875 ms first-to-last sample separation).
Centers are exact support midpoints. For even kernels the full H5 mask `times`
axis shifts by half a sample, with original epoch `source_times` retained;
`window_times` and `support_seconds` remain authoritative. Odd/whole contracts
are unchanged. No interpolation, padding or support dilation is introduced.

## 2026-10-15 — JIA-213 shared temporal sample support

`stats.temporal_cluster.apply_temporal_trial_support` owns the fixed trial/channel
and complete outside-sample masking shared by inference, dataset selected-epoch
writers and visualization. It accepts the audited boolean formal trial support
and returns masked sample values without changing identity or labels. Drivers
and figures must call it before selecting groups or averaging; validators may
rebuild the rule independently. See docs/temporal_cluster.md.

## 2026-10-15 — JIA-213 repair without historical support migration

`stats.hga.zscore_preserving_support` owns the reusable numerical repair gate
for existing canonical normalized epochs. It verifies identity and baseline
normalization, preserves historical samples/support, and records only allowed
baseline/infinity repairs; retained MAD0 deviations require review. Drivers own
verified source file hashes, serialization and selecting canonical or staged
files. The kernel never infers historical outlier policy from NaNs and writes
no files. See docs/hga_qc.md.

## 2026-10-15 — JIA-213 temporal inference and normalization provenance

`stats.temporal_cluster` owns reusable fixed-support temporal cluster-size
inference; `stats.temporal_cluster_io` owns the compatible five-dataset
per-direction H5 view and separate shared replay audit. A single two-sided
ensemble supplies both directions. Dataset drivers own cohort, response policy,
normalization source paths, per-cell provenance and checkpoint-bound publication.
The existing `stats.hga.windowed_cluster_with_extent` remains a historical API.

`stats.hga` adds opt-in JSON QC to outlier removal and baseline normalization,
without file I/O. It records axis identity, support, actual baseline references,
new versus pre-existing exclusions, validity reasons and array fingerprints.
Invalid baseline channels become NaN; the established ddof=1 scaling remains.
See docs/hga_qc.md, docs/temporal_cluster.md and docs/temporal_cluster_io.md.

## 2026-10-15 — JIA-235 temporal mean permutation inference

`stats.window_mean` composes existing window and permutation primitives with
token/unit aggregation, batched unequal-n Welch inference and two-sided max-|t|
over sliding centers. `stats.window_mean_io` writes compatible directional HGA
selection fields plus complete mappings/null/QC audit. Dataset policy and paths
remain driver-owned. Existing time-perm defaults do not change. See
`docs/window_mean.md` for support, missingness and multiplicity contracts.

## 2026-10-11 — JIA-227 window-response primitives

Add stats.window_response for finite whole-window trial means, subject t summaries
and Hotelling task-contrast inference. No dataset policy or existing defaults change.
See docs/window_response.md; UP/Avalon orchestration owns selection and FDR families.

## 2026-10-11 — JIA-224 baseline-only NOISY_BSL policy

`behavior` centralizes annotation parsing, task response validity and pre-Cue
baseline selection. Task masks and token counts retain NOISY_BSL-only trials;
independent response errors still exclude them. HGA z-score and TFR baseline
inference select clean references and require annotation metadata. rERP keeps
noisy-baseline task trials by default; legacy dropping requires an explicit
diagnostic flag. Cache policy is `noisy_bsl_precue_only_v2`.
See `docs/noisy_baseline_policy.md`. No production products are regenerated.

## JIA-94 subject selection (2026-10-11)

`subject_selection` owns optional dataset/condition subject rules, frame/list
selection, provenance and frozen-plan compatibility. Drivers call it before
behavior filtering/I/O; no task-specific cohort is hardcoded in the kernel.
`rerp.design.filter_trials` adds keyword-only subject/dataset; token counts
filter by `task_type`. Defaults and trial labels are unchanged. See
`docs/subject_selection.md`.

# `lexical_pipeline` — Architecture & Module Reference

JIA-174: `stats.effect_size` provides `sample_moments`,
`dprime_from_moments`, and `dprime` for signed trial-distribution contrasts.
Sample variances use ddof=1; undefined variance remains NaN. No row scaling,
selection, inference or I/O is performed. See `docs/dprime.md`.

JIA-149: `stats.hga.windowed_cluster_with_extent(..., null_callback=None)`
optionally retains temporal cluster-null draws via `stats.permutation_audit`.
Existing callers are unchanged. See `docs/hga_permutation_audit.md`.

JIA-80 additions: `decomposition.component_groups` validates named fixed NMF
groups; `decoding.preparation` aligns pseudo-populations and applies joint QC.
See `docs/nmf_component_decoding.md`. Windowed decoding now also returns the
empirical null and optional iteration-limit diagnostics; prior defaults remain.

`lexical_pipeline` is the reusable, **dataset-agnostic iEEG core** ("the kernel")
for the Lexical paradigm family (LexicalDecRep NoDelay, the Uniqueness-Point
experiment, …). It holds the algorithms and data contracts; the two **driver**
repos (one per BIDS dataset) hold the dataset-specific scripts, stimulus
metadata, subject lists, `dataset.toml`, and sbatch launchers, and import from
here. The kernel is therefore documented below as a **library** — modules,
public functions/classes, their inputs/outputs, and how they compose along the
pipeline **preprocess → epoch → HG(A)/TFR → rERP / decoding / decomposition →
stats** — not as a set of runnable scripts. (Several modules do expose an
argparse `main()` so a driver can shell out to them, but the reusable surface is
the functions.)

Install is editable and offline on the HPC conda env: runtime deps
(numpy/pandas/scipy/scikit-learn/mne/mne-bids/h5py/tqdm/tensorly + CoganLab
`ieeg`) come from the per-dataset env, so
`pip install -e . --no-deps --no-build-isolation`. Optional heavy deps
(`dPCA`, `torch`/`geotorch`/`sca`, `torch`/`lightning`/`numba`/`slicetca`) are
imported **lazily** inside their one module so importing the package in the
normal env stays cheap.

> **Branch note (read-only).** This doc describes the union of the current
> `feat/sca` branch **plus** three unmerged topic branches whose additions are
> called out inline: the mass-based 2D cluster test in
> `decoding/cross_decoder.py` (`fix/cross-decoding-cluster`),
> `rerp/readout.word_nonword_kernels` (`feat/rerp-word-nonword`), and the new
> `stim/` package + lexicon confound-audit toolkit
> (`lexicon/arpabet_features.py`, `lexicon/token_sets.py`, `stim/acoustics.py`,
> `stim/confound.py`, on `feat/stim-confound-audit`). Where a feature exists only
> on a branch it is tagged **[branch]**.

## Module map

```
src/lexical_pipeline/
  config.py                         Per-dataset config loader (dataset.toml -> typed accessors)
  __init__.py                       Package docstring + __version__

  preprocess/                       Raw -> clean -> referenced -> epoched HG power / TFR
    denoise.py                      Raw -> derivatives/clean (drop EEG/Trigger, line-noise, outlier marks)
    apply_eeg.py                    Contract A: drop late-found EEG channels from clean
    apply_muscle.py                 Contract B: mark manually-flagged muscle channels in clean
    shaft.py                        The kernel's only contact-name parser; 3D shaft segmentation + bipolar pairing
    save_bipolar_derivative.py      Build a desc-bipolar derivative (shaft-aware pairs + QC + pair sidecar)
    parcellation.py                 Electrode coords -> a2009s atlas ROI labels (tkRAS->voxel; center or sphere vote)
    preproc_utils.py                Shared tsv/outlier/eeg/muscle helpers for the above
    epoching.py                     Generic epoching + high-gamma-power engine (referencing, save epochs+bands)
    long_epoch.py                   Cut long windows out of continuous HG (exact grid, drop decoding, splice check, relock)
    tfr.py                          Wavelet scaleogram engine (full freq axis) from epoch(raw) derivatives

  lexicon/                          Word/nonword landmark + phonetics utilities
    up_alignment.py                 Uniqueness/Deviation-Point aligned epoching (phoneme index -> time offset)
    arpabet_features.py    [branch] ARPAbet phone -> articulatory feature vectors
    token_sets.py          [branch] Resolve which tokens an analysis should run on (designed vs presented)

  stim/                    [branch] Stimulus-audio + confound-audit toolkit
    acoustics.py           [branch] Log-mel / envelope on the neural time grid; onset decoding
    confound.py            [branch] "Is a contrast confounded by its own phonetics?" tests

  stats/                            Group/permutation statistics
    hga.py                          Trial outlier removal + baseline z-score + windowed perm-cluster w/ extent growth
    tfr.py                          Per-channel frequency×time cluster test vs separate baseline TFR
    timing.py                       Duration / equivalent width / decay / peak readout of a time series
    timeresolved.py                 Per-timepoint partial correlation + permutation null (FWL, vectorized)
    permutation.py                  Within-group shuffle indices, (r+1)/(B+1) p-values, BH-FDR

  rerp/                             Overlap-corrected regression-ERP (rERP / "unfold") GLM
    io.py                           Continuous HG extraction + pooled pre-Cue baseline z-score
    design.py                       Trial table, anchors, events/covariates, FIR design, VIF gate
    fit.py                          linear_regression_raw deconvolution (+ ridge fallback)
    readout.py                      Per-channel kernel metrics (+ word/nonword reconstruction [branch])
    sig.py                          Per-electrode kernel significance via label-permutation refits
    group.py                        Group sign-flip cluster test on the target kernels

  decoding/                         Task-agnostic decoders + prep helpers
    decoder.py                      Within-domain CV permutation decoding, patterns, 1D cluster/sign-flip
    cross_decoder.py                Direct cross-domain (train X1 / test X2) decoding + 2D cluster [branch]
    parc_utils.py                   Collapse a2009s labels into decoding ROIs; hemisphere grouping

  decomposition/                    Latent-factor math (dataset-agnostic, raw-numpy-in/out)
    nmf.py                          Classical NMF + non-negativity handling (incl. split-sign)
    projection.py                   Project single trials onto a FIXED basis (soft / hard / NNLS)
    matching.py                     Hungarian component correspondence between two decompositions
    semi_nmf.py                     Semi-NMF (W>=0, H real) + its own multi-start / model-selection layer
    sca.py                          Sparse Component Analysis (glaserlab/sca; torch, lazy)
    slice_tca.py                    sliceTCA on (trial,elec,time) tensors (Richardson fork; torch+lightning, lazy)
    tca.py                          Tensor CP/PARAFAC (tensorly)
    dpca.py                         demixed PCA (dPCA package, lazy)

  data/                             Packaged atlas resources
    FreeSurferColorLUT.txt, a2009s.csv

ops/storage_guard/                  JIA-84 operational storage guard (stdlib only; outside kernel)
  __main__.py                       argparse CLI: backup / audit / restore
  core.py                           manifest, missing-only copy, verification, recovery primitives
  storage_guard.toml                three explicit /cwork -> /work root mappings
  run_storage_guard.sbatch          dry-run-first one-shot Slurm wrapper; no schedule installation
```

---

## `config` — per-dataset configuration

`config.py` is the single source of truth for everything the pipeline used to
hardcode: paths, task names, and per-dataset preprocessing tables. Each driver
repo ships a `dataset.toml`; the kernel's CLIs read it as argparse defaults.

- **`find_config(explicit=None) -> str`** resolves the toml by precedence:
  explicit `--config` path → `$LEXPIPE_DATASET_CONFIG` env var → nearest
  `dataset.toml` walking up from cwd.
- **`load(path=None) -> DatasetConfig`** parses it with `tomllib`.
- **`DatasetConfig`** exposes typed accessors. Relative paths in the toml resolve
  against the **toml's own directory** (`_resolve`), so config is independent of
  cwd or where the code lives.
  - `[paths]`: `bids_root`, `raw_root` (falls back to `bids_root`), `recon_dir`,
    `result_root`, `eeg_dir`, `muscle_dir`.
  - `[task]`: `input_task` (BIDS acquisition task in raw filenames) and
    `output_task` (**load-bearing** derivative task tag written into output
    BIDSPaths).
  - `[preproc]` policy methods: `should_drop_trigger(subject)`,
    `needs_crop(subject)` (crop_empty set), `recon_id(subject)` (preferred BIDS
    id → recon id, via `recon_id_format` plus per-subject override) and
    `resolve_recon_id(subject, recon_dir)` (verify preferred atlas, then safe
    unsuffixed fallback; never guess another A/B variant).
  - `table(name)` gives raw dict access for other per-dataset tables.

**Driver contract:** drivers inject dataset-specific paths/subject-sets purely
through this toml; every kernel function that needs them takes them as explicit
arguments (or a `cfg`/`config` param) so no dataset constant is baked into the
kernel.

---

## `preprocess` — raw → clean → referenced → epoched HG / TFR

The lab pipeline was refactored out of a monolithic `batch_preproc.py`; this
subpackage is the reusable engine.

### `denoise.py` — generate `derivatives/clean`
The "generate clean" half of preprocessing (extracted from the original
`linernoise` + `outlierchs` stages). Per subject:
- **`linenoise(subject, task, raw_root, bids_root, eeg_dir, cfg)`** — read raw
  iEEG from a BIDS layout, drop EEG + Trigger/marker channels (per-subject EEG
  list from `<eeg_dir>/<subject>_eeg_chans.csv` + the Trigger-drop rule),
  line-noise filter twice (`ieeg.mt_filter.line_filter`, notch 60/120/180/240 Hz),
  optionally `crop_empty_data`, then `save_derivative` as `derivatives/clean`
  (**EDF, no CAR** — bad channels keep their signal, only `channels.tsv` is
  annotated) and strip run-boundary rows from `events.tsv`.
- **`outlierchs(subject, task, bids_root, cfg)`** — re-read clean, mark outlier
  channels via `ieeg.navigate.channel_outlier_marker`, write `bad/outlier` into
  `channels.tsv`. Idempotent (skipped if already marked).
- `main(...)` wires config → both stages.

### `apply_eeg.py` — Contract A (late EEG drop)
Companion for EEG channels only spotted after clean was written. Re-does the same
**physical drop** starting from the already-written clean derivative, so clean
stays consistent with "EEG channels are simply not present" (rather than
annotated). Snapshots existing `status`/`status_description` (outlier/muscle
marks) before re-save, since `save_derivative` rewrites `channels.tsv` from
`info['bads']` and would lose descriptions; then restores them.
`apply_one(...)`, `main(...)`, `--subject all` walks every `*_eeg_chans.csv`.

### `apply_muscle.py` — Contract B (muscle marks)
Muscle channels are identified outside the pipeline (sister Muscle GUI) and
exported one CSV per subject. Writes `status=bad, status_description=muscle` into
each run's clean `channels.tsv`. Idempotent. `--subject all` walks every
`*_muscle_chans.csv`.

### `shaft.py` — contact-name parsing, shaft geometry, bipolar pairing
The kernel's **only** contact-name regex (`SHAFT_RE = ^(?P<prefix>.+?)(?P<num>\d+)$`).
`save_bipolar_derivative` and `epoching.set_laplacian_reference` both call in here.
- **`parse_contact` / `group_by_prefix`** — name → `(prefix, index)`; grouped and sorted.
- **`coord_map_from_raw(raw, units='auto')`** — `{channel: xyz_mm}` with **non-finite
  positions removed**. `mne_bids` leaves NaN in `ch_pos` for unlocalized contacts, and
  `NaN > threshold` is `False`, so without this strip every geometry gate below is
  unreachable and uncoordinated contacts get paired. Units are decided once over the
  whole cloud, never per 3-vector, then sanity-checked against shaft spacing.
- **`reparse_composite(groups, coord_map)`** — two physical shafts can share a regex
  prefix (`LTH11..LTH114` + `LTH21..LTH213` are `LTH1` and `LTH2`). The name is genuinely
  ambiguous, so the split is chosen by coordinates: absorb leading digits into the prefix,
  keep the split only if every subgroup becomes collinear. Segmentation alone cannot
  substitute — numeric sort interleaves the two shafts, so the distance gate removes the
  wrong pairs but cannot restore the correct ones.
- **`detect_planar(groups, ch_types, coord_map)`** — 2D subdural grids, identified from
  the `ecog` channel type (not a geometry threshold) plus a contact count, so 4-contact
  strips are kept. Grids are skipped whole; `planar_allow` reopens named prefixes.
- **`segment_shafts(...)`** — break a shaft wherever inter-contact distance
  > `max_dist_mm` (20), turning angle > `max_turn_deg` (60), or a coordinate is missing.
- **`bipolar_channel_name(...)` → `(label, scheme)`** — `<subject>_<shank><n1>-<n2>`,
  EDF-16-safe. Defaults to `on_overflow='raise'`: a shortened label cannot be parsed back
  into its endpoints, and nothing in either dataset overflows today.
- **`build_bipolar_pairs(...)` → `BipolarBuildResult`** — the whole chain. Labels always
  use the **naive** parse, so re-parsing only ever *adds* rescued pairs and leaves every
  other channel name byte-identical.
- **`write_qc_reports` / `write_pair_sidecar` / `read_pair_sidecar`**.

### `save_bipolar_derivative.py` — bipolar reference derivative
- **`preproc(bids_layout, subject, source_pipeline, gates, qc_dir, dry_run)`** pairs via
  `shaft`, forms **A−B**, builds a new Raw of bipolar channels, derives coordinates as
  montage midpoints **in the montage's native units** (metres — `make_dig_montage` expects
  metres and the resulting `electrodes.tsv` is what `parcellation` reads), preserves
  annotations, aligns timing via `meas_date`. **Raises** if no pair was built (it used to
  save the unmodified monopolar recording as `desc-bipolar`).
- **`main(subject, bids_root=None, config=None, ...)`** saves with `desc="bipolar"`.
  Gates come from `dataset.toml` `[preproc.bipolar]`; any CLI flag overrides. `--dry_run`
  computes the pairing and writes QC + sidecar without touching the derivative, and
  returns before `load_data()` so a whole cohort can be reviewed on the login node.
- Writes `sub-<S>[_acq-<A>]_desc-bipolar_pairs.tsv` + `.json` — the authoritative
  bipolar-name → endpoint-contact mapping — beside `electrodes.tsv`. It is a separate file
  because `mne_bids` rebuilds `electrodes.tsv` from a fixed column set on every write, so
  extra columns there are silently wiped.
- QC: `derivatives/qc/bipolar_pairing/sub-<S>_{segments,pairs,skipped,orphans,
  skipped_prefixes,reparse}.tsv`.

### `parcellation.py` — electrodes → atlas ROI
Assigns each electrode an a2009s (Destrieux) atlas label. Two ROI-assignment
methods, selected by `roi_method`.
- **`tkr_ras_to_voxel(tkr_ras_mm, image)`** — exact FreeSurfer surface-RAS (tkRAS,
  mm) → continuous voxel IJK via the volume header's `inv(vox2ras_tkr)` (no
  hardcoded conform constants).
- **`consensus_roi(labels, atlas_to_gross)` → `(roi, mix)`** — legacy helper; current center passes one label only. Merge spatially
  ordered a2009s labels into one gross ROI. White matter / Unknown /
  hypointensity labels never win; ≥2 distinct tissue ROIs give a joined
  `"A–B"` name with `mix=True`; all-WM gives `WM`, otherwise `Unknown`.
- **`main(bids_root, recon_dir, subject, ref, roi_method, radius_mm, config)`**
  — join to `data/a2009s.csv` / `FreeSurferColorLUT.txt`, write per-electrode
  labels. Uses `config.resolve_recon_id` to select a verified atlas: explicit
  `[preproc.recon_subject_overrides]` identity first, then unsuffixed `D{n}`;
  no blind A/B substitution. Electrode units come from the matching
  `coordsystem.json` (`m`/`mm`) rather than per-contact magnitude guesses.
  - **`roi_method='center'` (explicit opt-in)** — sample the atlas at the electrode
    location only: one contact voxel for CAR, stored midpoint voxel for bipolar.
    ROI and hemisphere use that voxel alone; WM/Unknown stay WM/Unknown and
    mix=False. Bipolar endpoints from the clean derivative are labelled only
    for QC (stored midpoint validated against endpoints to 1e-9 mm).
    Extra columns: assignment_method=center-voxel-v2, `mix`, `contact_1`,
    `contact_1_label`, `contact_2`, `contact_2_label`, `endpoint_source`.
    Which endpoints belong to a bipolar channel comes from the **pair sidecar**
    written by `save_bipolar_derivative`, falling back to parsing the channel
    name for derivatives built before it existed. A sidecar that disagrees with
    `electrodes.tsv` is an error, never a silent fallback; a name that is not
    `<subject>_<shank><n1>-<n2>` is an error rather than a guess.
  - **`roi_method='sphere'` (default, `radius_mm=3.0`)** — pool eligible fine
    labels by gross ROI and hemisphere, choose the highest whole-sphere share
    (>=20%), and mark Intersection if runner-up >80% of winner. Center has no
    priority. fraction is pooled; raw 2nd/3rd label columns remain diagnostic.
    Version sphere-gross-majority-v3; radius is in mm, not diameter.
    **No bipolar branch**: it takes no `ref`/`subject`/`bids_root`, votes around
    the stored midpoint only, and emits none of the endpoint columns. Under
    `ref='bipolar'` it runs, but produces a structurally different table from
    `center` — not the same data at another radius.
- Both write `center` / `label` / `roi` / `hemi`, so `decoding.parc_utils`
  (which keys off `roi` plus the a2009s sub-label in `label`) is unchanged.
  Outputs are separated on disk by the `processing` entity — `proc-center`
  vs `proc-<N>mm`. The reader always pins `processing`, so both can coexist;
  unpinned ad hoc globs remain unsafe.
- `load_parcellation(bids_root, reference, *, processing='3mm', atlas,
  subjects)` — the reader for those files, beside the writer. Replaces four
  hand-copied driver-side copies. `processing` has **no `None` escape hatch**
  (it raises), and `name` uniqueness is asserted after the concat: pinning is a
  convention, but the uniqueness check is what actually catches duplicate
  selected files (and also catches two subjects
  sharing a contact name). Returns a DataFrame with coordinates still in
  **metres** — callers that want mm must scale. It does not call `process_parc`;
  ROI-scheme collapsing stays in `decoding.parc_utils`.

### `preproc_utils.py` — shared helpers
Parameterized re-implementations of what the original `utils.batch` provided:
`bids_task_tag` (BIDS `task-` label = tag minus underscores), `channels_tsv_dir`,
`ensure_dir`, `load_eeg_chs`, `load_muscle_chs`, `update_tsv` (drop boundary rows
from each run's clean `events.tsv`), `detect_outlier` (idempotency check),
`update_muscle_chs`. Dataset-specific directories/tables are now passed in, not
module constants.

### `epoching.py` — generic epoching + high-gamma-power engine
Reusable helpers extracted from the NoDelay `extract_ieeg_epochs`. The
task-specific orchestration (which conditions/phases exist, the event grammar,
per-phase offsets, UP/Delay landmarks) lives in each **driver**, which imports
these and passes its own `output_task` / `bands` / `global_event_id` /
`hierarchy_key`.
- **`pick_event_name(epochs, level, hierarchy_key)`** — pick one level from the
  hierarchical event names (`Phase/Condition/Lexicality/token/Accuracy`), move the
  rest into `epochs.metadata` as a DataFrame.
- **`align_event_mapping(epochs, global_event_id)`** — remap `event_id` to the
  dataset-global id dict and rewrite the events matrix.
- **`interpolate(epochs, min_trials_per_class)`** — fill per-channel/per-class
  NaNs using class/global mean & std.
- **`set_laplacian_reference(raw)`** — 1-D Laplacian/bipolar re-reference along
  each electrode shaft.
- **`set_white_matter_reference(raw)`** — WM reference from channels labeled white
  matter.
- **`save_epochs_and_bands(task_epochs, baseline_epoch, condition_, phase_, tmin,
  tmax, t_offset, fs, bids_layout, ref, subject, global_event_id, output_task,
  bands)`** — for one phase×condition pair, save raw, band-pass, and **power**
  epochs (this is where `gamma.extract`-style HG power is produced on short
  per-phase epochs). Referencing scheme `ref` ∈ CAR / wm / lap / bipolar.

### `tfr.py` — wavelet scaleogram engine
Companion to `epoching`: where `save_epochs_and_bands` gives HG/band *power*,
this gives a **full frequency axis** per trial from the already-saved
`epoch(raw)` derivatives.
- **`compute_tfr(epochs, f_low, f_high, k0, decim, fs, n_jobs)`** — continuous
  wavelet scaleogram of one Epochs. Raw epochs carry a ±0.5 s wavelet edge pad
  that is `crop_pad`-ed off afterward, so the TFR spans exactly the window of
  interest and matches the `epoch(band)(power)` time axis. No `global_event_id`
  remap / `t_offset` needed (raw epochs were already aligned when written).
- **`tfr_power_path(...)` / `save_tfr_power(...)`** — write each `EpochsTFR` under
  `derivatives/tfr(<ref>)/`, datatype `tfr(power)`, suffix `tfr`,
  `task-<output_task>`, `proc-<phase|baseline>`, `desc-<condition>`, `.hdf5`
  (via `EpochsTFR.save`, read back with `mne.time_frequency.read_tfrs`).

---

## `lexicon` — landmarks + phonetics

### `up_alignment.py` — UP/DP and generic landmark epoching

JIA-151 adds `load_last_phone_onsets(stim_csv, ann_dir, *, wav_durations=None)`:
strict complete-token loading, ordered nonoverlapping intervals, optional measured
audio bounds. It returns the last phone start. `cut_landmark_aligned_epochs`
uses the existing `round(offset * sfreq)` sample shift and ±0.5 s padding, but
fails on missing offsets, event-count mismatches or boundary drops and reports
source events. `cut_up_aligned_epochs` delegates with `strict=False`, preserving
historical UP behavior. `preprocess.epoching.save_epochs_and_bands` accepts
`save_baseline=False` for opt-in phases sharing existing raw/power baselines;
it checks their presence before saving task epochs and leaves them untouched.

Stimuli are spoken words/nonwords with forced-alignment phoneme timing in
`<annotations_dir>/<token>_phones.txt`. Each token has a **uniqueness point (UP,
words) / deviation point (DP, nonwords)** — a 1-indexed phoneme position in the
stimulus-properties CSV (`uniqueness_point` column). This module turns that
phoneme index into a per-trial time offset (seconds from auditory-stim onset) and
cuts `Auditory_stim` epochs re-aligned to that moment (time-locked to lexical
identifiability), mirroring the per-trial event-shifting the epoching engine uses
for the Delay phase.
- **`read_phone_timings(token, ann_dir)`** — forced-alignment phoneme timings.
- **`load_up_offsets(stim_csv, ann_dir) -> dict[token -> offset_seconds]`**.
- **`cut_up_aligned_epochs(raw, events, event_id, condition, tmin, tmax,
  up_offsets, logger)`** — cut re-aligned epochs.
- `_token_from_description` extracts the token from the hierarchical annotation.
- Dataset-agnostic: all stimulus paths passed in by the driver.

### `arpabet_features.py` **[branch: stim-confound-audit]**
ARPAbet phone → articulatory feature vectors (place/manner/voicing, vowel
height/backness, etc.), motivated by auditory cortex encoding articulatory
features (Mesgarani et al. 2014) and by identity being too sparse for a valid
per-position chi-square (features are dense). The 39-symbol table is hardcoded
(auditable, citable, avoids perturbing the conda env). Handles the two datasets'
stress-digit disagreement (`AH` vs `AH0`) by stripping stress internally.
`strip_stress`, `stress_level`, `is_vowel`, `feature_names(include_stress)`,
`feature_vector(phone, include_stress)`, `parse_phonemes(s)`.

### `token_sets.py` **[branch: stim-confound-audit]**
Resolves which stimulus tokens an analysis should run on. The designed set (the
stimulus CSV) is **not** the presented set: in NoDelay, `stim_properties.csv` has
168 tokens but the retained cohort only heard 84 (excluded subjects ran a
different list), and lexicality decoding reads AUC 0.867 on all 168 vs 0.736 on
the presented 84 — a different stimulus distribution, not a subset. "Presented"
is read from `derivatives/behav/` (via `retained_trial_counts`), not raw events.
- **`retained_trial_counts(bids_root, excluded_subj, require_correct)`**.
- **`resolve_token_set(mode, stim_csv, bids_root, excluded_subj, match_csv,
  min_trials, require_correct)`** — returns the stimulus table restricted to the
  tokens the analysis should use.
- **`describe_token_set(d, label)`** — log the lexicality×neighborhood balance.
- Dataset-agnostic: assumes no token count, phoneme count, or optional columns.

---

## `stim` — stimulus-audio & confound audit **[branch: stim-confound-audit]**

Answers whether a stimulus contrast (e.g. word vs nonword) is confounded by its
own **acoustics/phonetics** before any neural claim is attributed to the stimuli.

### `acoustics.py`
Per-token log-mel spectrograms + amplitude envelopes resampled onto the **same
frame rate as the HG analysis** (`time_grid(fs, t_max)`), so acoustic and neural
time courses overlay without resampling at comparison time.
- Alignment `align='file'` (t=0 at wav start) vs `align='speech'` (re-zero to
  detected speech onset) is **not interchangeable**: NoDelay Words carry
  systematically more leading silence than Nonwords (speech onset 2.06 vs 0.09 ms,
  d=1.18), making lexicality decodable from onset timing alone at AUC 0.83 — a
  stimulus-prep artefact, so file-aligned acoustic results need the speech-aligned
  version beside them.
- **`speech_onset(path, thresh_db)`** (aligner-independent, read off the waveform
  so it means the same thing cross-dataset), **`leading_zero_samples(path)`**,
  **`token_features(...)`** (log-mel, RMS envelope, audio coverage on the grid),
  **`load_token_stack(...)`** → `(mel[n,n_mels,T], env[n,T], covered[n,T])`,
  **`coverage_fraction(covered)`**, **`auc_over_time(stack, y, …)`** and
  **`auc_over_time_perm(...)`** (per-frame CV ROC-AUC + token-level permutation
  null).

### `confound.py`
Tests the **falsifiable** claim (not the vacuous "lexicality is decodable from the
phoneme string"): *would a purely sublexical, positional/additive, linear encoder,
cross-validated on held-out tokens, already show a class difference?* — i.e.
whether the classes' positional-marginal phonetic distributions are exchangeable.
Always pair a null with a positive control and report the permutation null's 95th
percentile as the minimum detectable AUC.
- **`prefix_decoding(...)`** — class decodability from the first *k* phonemes, for
  every *k* (identity or feature design; `identity_design`/`feature_design`,
  `pad_phonemes`).
- **`positional_chi2(...)`** — Monte-Carlo chi-square per phoneme position,
  family-corrected across positions.
- **`time_resolved_auc(...)`** — decodability from *what has been heard by time t*
  (`heard_mask`), with `count_only_auc` as a "number of phonemes heard" control.
- **`onset_decoding(...)`** — decodability from onset-timing scalars alone (no
  spectral content).
- **`prefix_matched_pairs(...)`** — greedy 1:1 opposite-class pairs sharing their
  first *k* phones.
- Dataset-agnostic: unequal-length tokens are padded, so 5-phoneme and 7–8-phoneme
  designs both work.

---

## `stats` — permutation-cluster inference

### `hga.py`
Reusable machinery shared by the per-dataset HGA drivers (`time_perm_bands` and
the `diff_*` contrast scripts).
- **`trial_level_outlier_removal(epochs, thresh, sustained_thresh, copy)`** —
  robust per-channel outlier removal to NaN. Per (trial,channel) it robust-z's a
  transient stat (`max|x|` over time) and a sustained stat (`mean x`) against the
  channel's median/MAD (`MAD_TO_SIGMA`), NaN-ing the whole time series of any cell
  above threshold. Flat/dead channels (MAD=0) flag nothing.
- **`windowed_cluster_with_extent(win_act, win_bsl, full_act, full_bsl,
  n_channels, n_times, w0, p_thresh, n_perm, tails, ignore_adjacency, n_jobs)`** —
  the window-restricted permutation cluster test the drivers used to duplicate
  inline. The **significance decision** is a `ieeg.stats.time_perm_cluster` test
  over the **window only** (so the cluster-size null is built from exactly that
  window); the window mask/pvals are embedded onto the full epoch axis at
  `[w0 : w0+win_len]`. Then, **only if a cluster reaches a window edge**, the mask
  is grown outward in both directions through contiguous pointwise-suprathreshold
  (`pvals_full < p_thresh`) samples of a full-epoch permutation, restoring full
  temporal extent **without changing which channels/clusters are significant**.
  Returns full-axis `(mask, pvals)` plus window-only `(mask_w, pvals_w)` for the
  caller's sig-channel selection. *(Per MEMORY: the backward extent growth here is
  the source of some pre-stim significance leakage — the growth walks left out of
  the window edge whenever the edge sample is significant.)*

### `tfr.py`
**`cluster_tfr_against_baseline(task_tfr, baseline_tfr, window, *, p_thresh,
tails, n_perm, n_jobs, seed)`** accepts unnormalized per-trial `EpochsTFR` power,
crops the task to the inclusive window, then calls the installed
`ieeg.calc.stats.time_perm_cluster` with `ignore_adjacency=1`. This connects
frequency and time bins within each channel, with no channel adjacency. It
checks channel order and frequency alignment, returns `(mask, pvals, times)` on
the cropped axis, and retries a failed parallel call once serially. A second
failure raises; it is not interpreted as no significant channels. `mask` has
within-channel cluster correction; `pvals` are pointwise. There is no
correction across channels, phases, conditions or frequency-band selections.
The dataset driver owns phase windows, path conventions, z-scoring, significant
channel selection and writing the TFR/statistics derivatives.

### `timing.py`
How long a response lasts, as opposed to where it peaks. `rerp/readout.py` gives
peak amplitude, peak latency, a *rising* 50 %-of-peak latency and an area, but has
no falling edge and no width; three modules grow contiguous suprathreshold runs
internally (`decoding/decoder.py`, `rerp/sig.py`, `rerp/group.py`) but all convert
them straight to cluster mass. Everything here vectorizes over arbitrary leading
axes — pass `(n_trials, n_times)` or `(n_trials, k, n_times)`.
- **`smooth_gaussian(y, fs, sigma_s)`** — kernel width in seconds. Smooth the
  *whole* trace, not a pre-cropped window: a truncated kernel biases the first and
  last ~3σ of the segment, which is where an onset-locked response lives.
- **`contiguous_runs(mask, min_len)`** — the public run finder the three private
  ones above never exposed. Returns per-run `row/start/stop/length` plus a
  `run_at` sample→run map, all vectorized (no per-row Python loop).
- **`reference_level(y, times, window)`** — median level and a *successive-
  difference* MAD scale, so slow drift or a task-driven DC offset in the reference
  segment does not inflate the scale. Deliberately not named "baseline": in a
  landmark-locked epoch the pre-landmark segment is usually still task-driven.
- **`peak_metrics(y, times, peak_stat)`** — amplitude (`'p95'` default, `'max'`
  optional), argmax latency, and a fractional-area latency that is stable where
  the argmax is not.
- **`threshold_duration(...)`** — the suprathreshold segment. `reference=` /
  `reference_sd=` accept a level and scale measured **outside** this epoch,
  overriding `reference_window`; use them whenever the pre-landmark segment is
  not a resting period (an epoch locked to a mid-trial landmark, where those
  samples are still task-driven), since a contaminated reference does not merely
  bias the threshold — it can collapse it onto the signal and make the row
  degenerate. `mode='fraction'`
  (θ = ref + f·(peak − ref)) is scale-free and therefore comparable across
  signals whose units differ; `mode='sd'` and `mode='absolute'` are also
  available. `min_len_s` drops slivers, `pick='peak'` selects the run holding the
  argmax. Returns `censored_left/right` when a run touches a window edge — such a
  duration is a **lower bound, not a measurement** — and `degenerate` when the
  threshold rule itself has no meaning (a trace whose peak does not exceed its
  reference; a collapsed scale). Degenerate rows return NaN: without that guard
  `y >= θ` is True everywhere the moment θ collapses onto the reference, and a
  flat trace is reported as the *longest possible* duration.
- **`equivalent_width`**, **`decay_time`**, **`timing_readout`** (all of the
  above at once). `decay_time ≡ onset + duration` — never model it beside
  `duration`.
- Missing is always NaN, never 0. "No suprathreshold segment" is a measurement
  failure, not a zero-length response, and zero-coding it puts a spike of exact
  zeros at the bottom of a predictor precisely on the lowest-SNR trials.

### `permutation.py`
Trial-level designs with a subject/session/block factor need a different
exchangeability unit from the fold-level sign flips in `decoding/decoder.py` and
`rerp/group.py`. Index generation and p-value assembly only; fitting belongs to
whoever owns the model.
- **`within_group_permutation_indices(groups, n_perm)`** — permutations that stay
  inside each group level, optionally excluding the identity.
- **`permutation_pvalue(obs, null, alternative)`** — the `(r+1)/(B+1)` form
  (Phipson & Smyth 2010), so the estimator can never return exactly 0. Non-finite
  null draws (failed refits) are dropped and counted.
- **`benjamini_hochberg(pvalues, alpha)`** — step-up FDR, monotone q-values.

---

## `rerp` — overlap-corrected regression-ERP (rERP / "unfold") GLM

Estimates, from the **continuous** HG envelope, one coefficient time course
(kernel) per event anchor and per covariate, with overlap deconvolution. The two
scientific **target kernels** are `up_lex` (UP-locked Nonword−Word lexical
kernel) and `off_lex` (offset-locked). Anchors: **Stim onset / UP / Offset /
Response**.

### `io.py` — continuous HG + baseline z-score
The fit needs HG as ONE CONTINUOUS `Raw` on the full (concatenated-run) timeline
(unlike the epoched HGA engine, which runs `gamma.extract` on short epochs).
- **`load_continuous_hg(bids_layout, subject, ref, band, fs, pre_gamma_fs,
  drop_trigger)`** — clean/bipolar EDF → Raw → reference (CAR/wm/lap/bipolar,
  mirroring `extract_ieeg_epochs`) → resample to `pre_gamma_fs` (default 512 Hz,
  ~4× cheaper filter-bank-Hilbert vs native 2048 Hz) → `gamma.extract` (BaseRaw
  overload; band 70–200 Hz) → resample to `fs` (default 128 Hz).
- **`pooled_baseline_stats(raw_hg, onset_samples, tmin, tmax)`** — per-channel
  mean/SD pooled over the `[tmin,tmax]` span before each onset.
- **`baseline_normalize(raw_hg, onset_samples, tmin, tmax, log10, highpass)`** —
  z-score each channel by a **single** pooled per-channel (μ,σ) over all good
  pre-Cue spans, applied to the whole continuous trace. Same z-units as the
  epoched pipeline (`stats.rescale(mode='zscore')`); keeps continuity (required
  for overlap regression) and, being a per-channel affine rescale, changes kernel
  units not shapes. Per-trial baseline *subtraction* is intentionally not done.

### `design.py` — trial table, anchors, events/covariates, FIR design, VIF gate
Builds, from the hierarchical annotations, the whole GLM design.
- **`build_trial_table(raw, up_offsets, stim_phase, cue_phase, resp_phase)`** —
  group annotations into trials, compute anchor sample indices (Stim/UP/Offset/
  Response). `_parse_desc` reuses the 5-field grammar
  `Phase/Condition/Lexicality/token/Accuracy`.
- **`filter_trials(tt, condition, keep_response_errors, keep_noisy_baseline,
  noisy_tag, resp_error_tags)`** — task trial selection mirroring
  `remove_response_error` / `drop_bad_trials`.
- **`good_baseline_onsets(tt, noisy_tag)`** — Cue onsets of non-`NOISY_BSL` trials
  (the baseline pool for `io.baseline_normalize`).
- **`assemble_rerp_events(df, log_freq_map, include_resp, split_resp, split_lex,
  nonword_sign)`** → `(events, event_id, covariates)` for
  `mne.stats.linear_regression_raw`. Kernels `{Stim, UP, Offset, Resp[,Resp_err]}`
  = mean anchor responses; contrast covariates `up_lex` (Nonword +0.5 / Word −0.5,
  UP rows → TARGET 1), `off_lex` (same contrast, Offset rows → TARGET 2); nuisance
  covariates `up_logfreq` (centered Zipf, UP rows) and `stim_dur` (centered
  duration, Stim rows).
- **`build_design_matrix(events, event_id, covariates, windows, sfreq, n_times)`**
  — sparse **time-expanded (Toeplitz/FIR)** design, one block per predictor
  (`_predictor_impulses`).
- **`design_vif_report(X, col_slices, targets, vif_threshold, cond_threshold)`** —
  per-predictor max VIF + condition number + a **go/no-go gate** on the target
  blocks. The UP and Offset FIR blocks are only separable when the UP→offset gap
  varies enough across trials (early group), so estimability must be **checked,
  not assumed**, before fitting.

### `fit.py` — the deconvolution step
- **`fit_rerp(raw_hg, events, event_id, covariates, windows, solver, reject,
  decim)`** — OLS overlap-corrected rERP via `mne.stats.linear_regression_raw`.
  Targets read out directly as `evokeds['up_lex']` / `evokeds['off_lex']`, each on
  its own per-anchor window (`_windows_to_dicts`; `_drop_zero_covariates` prunes
  all-zero columns like `up_logfreq` with no frequency map).
- **`fit_rerp_ridge(raw_hg, events, event_id, covariates, windows, alphas)`** —
  regularized fallback for VIF-flagged subjects: builds the same
  `design.build_design_matrix` and solves with sklearn `RidgeCV`, returning
  kernels in the same dict form.

### `readout.py` — per-channel kernel quantification
- **`kernel_readout(evokeds, ch_names, targets, window, dominance_ratio)`** — per
  channel, peak amplitude, peak latency, rising 50%-of-peak latency, signed area
  of `up_lex`/`off_lex` (`_latency_metrics`), plus a **provisional** per-channel
  dominance label (QC only — authoritative UP-vs-offset dissociation is decided at
  the group level, not per subject). `save_readout(df, path)` → CSV.
- **`word_nonword_kernels(evokeds, nonword_sign=+0.5)`** **[branch:
  rerp-word-nonword]** — reconstruct per-condition responses from anchor+contrast:
  `<anchor>_word = anchor − nonword_sign·lex`,
  `<anchor>_nonword = anchor + nonword_sign·lex`, so
  `nonword − word == 2·nonword_sign·lex` and `(nonword+word)/2 == anchor`. These
  are **anchor-level** responses in continuous-HG z units (0 = pooled pre-Cue
  baseline), unlike the ~zero-centred contrast kernels. Caveats: with
  `split_lex=True` (Decision) the lexical kernel comes from correct trials only,
  and `up_logfreq` is mean-centred (response at mean word frequency). Iterates a
  `WORD_NONWORD_PAIRS` table; skips pairs whose anchor/contrast is absent or
  window-mismatched. Returns `name -> (data (n_ch,n_lags), times)` ready for the
  derivative writer.

### `sig.py` — per-electrode kernel significance
Analogue of the lab's per-channel cluster-permutation (`time_perm_diff`) but on a
GLM coefficient: lexicality labels are permuted, the rERP refit, each permutation
yielding a null kernel (refit loop lives in the **driver**; this module holds the
dataset-agnostic statistic).
- **`cluster_vs_null(obs, null, times, p_thresh, cluster_alpha)`** — per-channel
  cluster test of an observed target kernel vs the refit null (two-sided;
  `_channel_clusters` = contiguous supra-threshold |z| runs, mass = Σ|z|).
- **`cluster_vs_null_directional(obs, null, times, p_thresh, cluster_alpha)`** —
  one-sided version (`_dir_channel_clusters` keyed by `sign`). Returns per-channel
  mask + cluster p-value + list of significant electrodes.

### `group.py` — group-level target-kernel test
Pools per-subject target kernels across channels (or across subjects after
per-subject channel averaging) and runs a **one-sample sign-flip
cluster-permutation test vs 0** over the lag axis — the correct exchangeability
for a vs-0 test. Cluster mass = Σ|t| over contiguous supra-threshold lags; cluster
p compares observed mass to the permuted max-cluster-mass null (family-wise over
lags).
- **`pool_channels(kernels_by_subject)`** → `(n_total_ch, n_lags)`;
  **`average_subjects(...)`** → `(n_subjects, n_lags)`;
  **`sign_flip_cluster(data, times, n_perm, p_thresh, seed)`**;
  **`group_target_test(kernels_by_subject, times, level)`** dispatches by
  `level` ∈ channel/subject.

---

## `decoding` — task-agnostic decoders

### `decoder.py` and `patterns.py` — within-domain CV permutation decoding

D1 (JIA-112, final policy clarified 2026-09-16): `sample_fold` imputes training
NaNs within each class using fold-local donors; test noise uses a fixed seed.
Every label-permutation draw rebuilds the raw training fold and imputes using
that draw's shuffled classes before fitting. Production patterns use the
original MNE `LinearModel.patterns_` and
`get_coef(..., inverse_transform=True)` contract. The score-normalized
covariance helper is retained only for archived diagnostics. `fit_checked`
raises on observed ConvergenceWarning; permutation-only warning tolerance is
handled by the permutation entry points without increasing `max_iter`.

`decode_windowed_permutation` returns observed accuracy/pattern arrays, masks
and corrected p-values, plus `perm_accuracy` and `perm_pattern`. Drivers must
preserve those draws, preferably in a centralized metadata sidecar. Signed
temporal clusters never join electrodes, windows or opposite signs. A single
max-mass null corrects ALL windows/channels in the call. Production pattern
inference uses whole-label permutations with CV rebuilt for each shuffle;
fold sign-flipping is rejected because training folds overlap.

`parc_utils.decoding_channel_indices` validates exact names against a pinned
parcellation, excludes only Unknown/WM/Left- or Right-Cerebral-White-Matter,
and preserves input order. `process_parc` removes those rows before ROI
collapsing. Dataset drivers decide whether to apply that guard; compatibility
defaults may keep the historical all-channel behavior, while D1-specific runs
opt in explicitly. Trial policies are unchanged.

### `cross_decoder.py` — direct cross-domain decoding
For source/target domains that **share the same electrode channels** (e.g.
perception vs production of one electrode group) — **no CCA alignment**.
- **`DirectCrossDecoder(estimator, random_state)`** — `fit(X1,y1,X2,y2)` trains on
  source, `predict(X2)` / `score(X,y)` evaluate on target.
- **`load_roi_pair_with_intersection(...)`** — load two ROIs/phases and align by
  **intersecting channel names**.
- **`direct_cross_domain_permutation_scores(...)`** — whole-window cross-domain
  permutation test.
- **`direct_cross_domain_resolved_permutation_scores(...)`** — time-resolved
  (sliding-window) cross-domain decoding with permutation testing + **FDR**.
- **`direct_cross_domain_generalized_permutation_scores(...)`** — temporal
  generalization (train-time × test-time grid). On `feat/sca` this uses FDR; on
  **[branch: fix/cross-decoding-cluster]** it is replaced by a **2D
  cluster-permutation test with a MASS statistic**:
  - Per (t_train,t_test) cell, standardise the observed mean accuracy against its
    empirical permutation null → `z_obs` (robust to the exact chance level under
    class imbalance); same for each permutation → `z_perm`.
  - Cluster-forming: cells with `z > z_crit` where
    `z_crit = norm.ppf(1 − cluster_forming_p)` (one-sided, greater-is-better);
    contiguous cells grouped via `scipy.ndimage.label`; **mass = Σ z** over the
    cluster.
  - Cluster p = rank of observed cluster mass in the **null max-cluster-mass**
    distribution `(Σ[null_max ≥ mass] + 1)/(P+1)`; cells not in a suprathreshold
    cluster get p=1.0. NaN (out-of-bounds train/test) cells excluded via a `valid`
    mask.
  - **Why mass not extent:** the sliding windows overlap heavily (strongly
    autocorrelated map), so weak-above-chance cells form large blobs; an extent
    (cell-count) statistic flags the whole blob, whereas mass weights each cell by
    effect strength. Params `cluster_forming_p` (default 0.05; lower → more focal)
    and `cluster_alpha` (default 0.05). Returns `obs_scores (Ttr,Tte,folds)`,
    `perm_scores (Ttr,Tte,perm,folds)`, `pvals_corrected (Ttr,Tte)` — cluster-level
    (whole-cluster) p-values, which do **not** license per-cell/extent claims
    (Sassenhagen & Draschkow 2019). Permutation estimators are pre-fit once per
    train-time and reused across test-times for speed.

### `generalization.py` — shared multi-target temporal generalization (JIA-144)

JIA-268 (2026-11-05): optional `row-aligned` targets supply unique stable
`row_ids`, with source IDs passed as `source_row_ids`. Every available source
held-out identity is matched first; missing rows use unused same-class target
rows, then other classes only on shortage, capped at target size. Matching
validates class agreement and survives target reorder/deletion. Per-fold
matched/same-class/other-class fallback counts accompany saved indices. The
policy is `row-aligned-fallback-v1`; historical independent behavior is unchanged.
IDs refer to stimuli/occurrences across independent recordings, not identical
real trials or unseen tokens. `window_grid` retains rounded requested time
nodes: a .02 s step at 128 Hz alternates 2/3 samples, not a fixed truncated 2.

`direct_cross_domain_generalized_multi_target_scores(X1, y1, targets, cv,
cross_decoder, ...)` accepts a mapping of stable task names to
`GeneralizationTarget(X, y, sampling, duration, test_indices)`. Source folds use
the complete source population. Each source fold/train window fits one observed
model and one model per permutation, reused for every target/test window. Only
the current window's null models are retained. The positional single-target API
above remains available unchanged for historical replay.

`independent` targets assert disjoint real trials and use their own label
proportions: largest-remainder class quotas, seeded tie breaks, no replacement
within a fold, requested size = source held-out size, capped at target size.
Rare classes may receive zero samples; folds may reuse target trials. Seeds
derive from SHA256(base seed, source ID, target ID, fold); order or addition of
targets cannot change existing fits/draws. Sampling is fixed across windows and
observed/null scores. `source-heldout` requires identical ordered source data
and uses the actual source held-out indices. Optional per-fold replay indices
must have the capped size (and match source held-out indices for the diagonal).
Callers must validate channel identity/order, label meanings, and independent
trial provenance: matching dimensions/codes alone cannot establish these.

Returns per-target `scores (Ttr,Tte,F)`, `baseline (Ttr,Tte,P,F)`, `p_values
(Ttr,Tte)`, sampled indices/seeds, requested/actual/class counts and inclusion
counts. Shared fields include source splits, permutation seeds, train times,
`perm_nonconverged (Ttr,P,F)`, fit counts and timings. Drivers own all I/O and
absolute time origins; arrays must be cropped and all requested windows valid.
Class-wise fold-local training imputation, permutation-local rebuilding from
raw source folds, fixed test noise, source permutation seeds and observed/null
convergence policy are shared with the legacy decoder. Per-target empirical
2D max-cluster-mass inference preserves null draws; it does not correct across
targets. Independent sampling is versioned `independent-stratified-v1` and must
be stored as a distinct result variant, never overwrite legacy H5s.

### `parc_utils.py` — decoding ROI construction
Collapses a2009s `gross_label` rows into decoding ROIs.
- **`process_parc(parc, y_threshold, scheme)`** — `scheme='fine'` (default:
  SMC = PrG+PoG+Subcentral; INS split into AIC/PIC by coordinate + sub-label via
  `_apply_aic_pic_split`) or `scheme='coarse_lobe'` (lobe-level; temporal labels
  stay individual STG/HG/STS/MTG/ITG/TP, rest collapse to Frontal/Parietal/
  Occipital/SMC/INS/Cingulate, non-cortical/MTL → `DROP`).
- **`hemi_groups(roi, hemi_mode)`** / **`hemi_label(roi, hemi)`** — hemisphere
  groups + the BIDS subject token for a `(roi,hemi)` group.

---

## `decomposition` — latent-factor math

All modules follow the same **"`run_*` returns raw numpy + a diagnostics dict, no
I/O"** shape and are dataset-agnostic; drivers own loading/saving. Non-linear
deps are imported lazily.

- **`nmf.py`** — classical NMF. `run_nmf(V, k, max_iter, random_state, init, *,
  solver='mu', tol=1e-4)` plus non-negativity handling: `normalize_channels`
  (per-channel z-score across time), `truncate_negatives`,
  `shift_to_nonneg(V, percentile, …)`, and `compute_reconstruction_error`
  (relative Frobenius). Canonical copies of helpers that had drifted across
  several driver scripts (numerically identical). `solver`/`tol` are
  keyword-only so no existing positional call can bind to them; the defaults
  reproduce the previously hardcoded `'mu'` bit-for-bit.

  `split_sign_expand(V, block_slices)` is the third negative-handling option
  and the only information-preserving one: each block becomes
  `[clip(b, 0) | clip(-b, 0)]`, halves kept ADJACENT per block so per-block `H`
  slicing still works, and the feature axis doubles. Because the halves
  partition the entries, `||split(V)||_F == ||V||_F` holds **row-wise
  exactly** — so a row-L2 applied after it sees the row's full signed energy,
  where the same step after `truncate_negatives` renormalizes only what survived
  rectification. That is the mechanism by which a suppression-dominant row's
  residue reaches unit length; measured on gaussian input, truncate leaves a
  median 0.689 of row energy and split-sign 1.000. NaN passes to both halves
  (as `truncate_negatives` leaves it in place) — neither is a missing-data
  strategy.

  A second layer serves the concat-phase pipeline, same raw-numpy-in/out shape:
  `l2_normalize_rows` (+ `positive_energy_fraction`, a rectification
  diagnostic), `normalize_nmf_factors` (unit-norm H rows, scale into W — this is
  load-bearing, since `argmax(W)` is otherwise decided by H row norms),
  `run_nmf_multistart` (n seeds, best by reconstruction error),
  `nmf_model_selection` (per-k explained energy / cosine silhouette /
  stability ARI / cluster counts / `error_spread`), `nmf_bootstrap_stability`
  (row-resampling co-assignment: mean pairwise ARI, consensus matrix, PAC),
  `name_components_by_segment_energy` (a-priori cross-block naming by
  late/early energy ratio), `name_components_by_early_late` (faithful port of
  the reference rule, defects included, for comparison runs), and
  `assign_leave_one_group_out` (refit per held-out group, project via
  `NMF.transform` onto that fold's H).

  > **Do not select k with `stability_ari`.** It varies only the seed, but
  > `init='nndsvdar'` is a deterministic SVD initialization and `solver='cd'` is
  > deterministic given it. Measured `error_spread` is 1e-16…1e-11 on both
  > synthetic and real data, and `stability_ari` reads 1.000 at every k — on the
  > 27-subject cohort *and* on pure random noise. Use `nmf_bootstrap_stability`,
  > which resamples the data instead (planted 1.000 vs noise 0.168).
- **`projection.py`** — read out what each component did on an *individual trial*,
  with `W` held **fixed**. A different problem from fitting, and one `nmf.py` does
  not cover: `NMF.transform` solves `x_row ≈ w_row · H` for a new *electrode*, whereas
  a trial readout is the transpose problem `x(t) ≈ W · h(t)` for a new *time point*.
  `project_trials(X, W, method=…)` takes `(n_trials, n_channels, n_times)` and
  returns `(n_trials, k, n_times)`:
  - `'soft'` — weighted channel mean, weights `W[:, c]`. Stays in the data's own
    units, but carries whatever variance the components share: when
    `cos(W[:,a], W[:,b])` is large, component *a*'s trace contains a lot of *b*.
  - `'hard'` — equal-weight mean over the channels component *c* wins (optionally
    gated on a per-channel dominance).
  - `'nnls'` — the strict projection `argmin_{h≥0} ‖x(t) − W h‖²`, the only one of
    the three that removes the shared variance and the only one whose estimand is
    defined by the model that produced `W`.

  None is "the" right answer; run all three and report the disagreement. NaN is
  treated as **missing, never as zero** — the weights are renormalized over the
  channels present on that trial. Whole trial-channel NaN cells (the usual output
  of `stats.hga.trial_level_outlier_removal`) make the valid channel set constant
  in time within a trial, so one design matrix per trial suffices; that is checked,
  not assumed, and a channel whose NaN pattern varies within a trial is dropped and
  reported.

  For `k ≤ 6` the NNLS path enumerates the `2^k` candidate supports and selects the
  one satisfying primal (`h_S ≥ 0`) and KKT-dual feasibility, in batched solves
  rather than an iterative loop per row. The empty support is a genuine candidate
  (the solution whenever `Wᵀx ≤ 0`), not an edge case. Measured against
  `scipy.optimize.nnls` on the 22-subject UP workload: agreement **≤ 1.9e-15**,
  speed **~9×** (0.25 s vs 2.2 s for 3×40 960 solves). *Note the speed argument is
  modest — `scipy.optimize.nnls` is compiled Lawson–Hanson. The real reasons are
  exactness, determinism under ties, and that it stays free across the ~50× rerun
  multiplier of robustness and frame-swap arms.*

  Two basis diagnostics live here because they decide whether a projection is a
  measurement at all: `component_purity(W)` (the share of a component's weight held
  by the channels it wins — near 0 means a `'soft'` trace for that component is
  built entirely out of the *other* components' channels, which is invisible in the
  trace itself) and `component_identifiability(W)` (`‖P⊥w_c‖²`, the inverse-variance
  of the least-squares estimate of that component, plus the column cosines and
  condition number). `row_l2_scale(V_raw)` inverts
  `l2_normalize_rows(rectify(V_raw))` to recover the per-electrode amplitudes a
  row-normalized fit discarded, which makes an amplitude-restored basis available
  as a robustness arm.
- **`matching.py`** — put two decompositions' components into correspondence, so a
  per-subject fit can be compared to a group template. `match_components(H_query,
  H_reference)` uses `scipy.optimize.linear_sum_assignment` for the globally optimal
  one-to-one assignment. Greedy matching (the pre-existing convention in the analysis
  repo) is not merely suboptimal: taking the best available pair each round lets one
  strong-but-wrong pairing force a later swap — measured on a constructed 3×3 case,
  greedy totals 1.900 where Hungarian totals 2.570. The greedy result is returned
  alongside, and `greedy_agrees` is a free ambiguity diagnostic.

  **Match the temporal factors, not the spatial ones**: two subjects' loadings live on
  different electrodes and are not comparable, and even on shared rows their agreement
  is a consequence of temporal agreement rather than independent evidence for it.
  NMF is non-negative, so there is no sign ambiguity and no sign flipping is applied;
  after `normalize_nmf_factors` the H rows are unit-L2, so the cosine is a plain inner
  product (rows are renormalized defensively anyway). Per-block similarities are
  reported as a diagnostic — they localize *where* a subject diverges — but the
  **assignment always uses the full feature vector**, since assigning per block would
  let different blocks pick different correspondences, which is the ambiguity a
  concatenated design exists to remove.

  `similarity_null_pvalue` turns a null distribution into a per-component p-value:
  any two smooth non-negative curves have a high cosine, and what counts as high
  depends on how many rows the fit had, so a fixed threshold is not defensible on its
  own. It also documents the resolution constraint — with B draws the smallest
  attainable p is 1/(B+1), so B=50 cannot clear Benjamini-Hochberg at q=0.05 across
  21 subjects no matter what the data say.
- **`semi_nmf.py`** — Semi-NMF (Ding, Li & Jordan 2010): `V ≈ WH` with `W ≥ 0` and
  **H real-valued** (represents below-baseline deflections without NMF's
  negative-handling). `run_semi_nmf(V, k, max_iter, tol, random_state, eps,
  verbose)` via k-means init of W (`_init_W_kmeans`) + closed-form ridge H-solve
  (`_solve_H`, `_split_pos_neg`).

  `run_semi_nmf_multistart`, `semi_nmf_bootstrap_stability` and
  `semi_nmf_model_selection` mirror the `nmf.py` layer **one-for-one** — same
  arguments, same return shape, same metrics key names — so a driver's k sweep
  and its `/model_selection` writer need no branch on which factorization is
  running. Factor normalization re-exports `nmf.normalize_nmf_factors` (it
  divides by the strictly positive `‖H_r‖`, so `W ≥ 0` and every sign in `H`
  survive), rather than being reimplemented.

  > **Seed stability means something here — the opposite of the NMF warning
  > above.** `init='nndsvdar'` makes the NMF fit deterministic given the data,
  > so its `stability_ari` is uninformative; Semi-NMF seeds k-means, so a
  > different seed is a genuinely different starting point. Measured on planted
  > signed motifs vs matched gaussian noise (N=300, T=60, n_init=8):
  > `stability_ari` 1.000/1.000/0.994/0.801 at k=2..5 on planted vs
  > 0.891/0.397/0.313/0.242 on noise. Do not "fix" this to match `nmf.py`.

  Two divergences from the NMF layer, both deliberate: `info["error"]` is the
  **absolute** Frobenius residual (matching sklearn's `reconstruction_err_`, so
  the two arms' `reconstruction_error` mean the same thing), with
  `run_semi_nmf`'s native relative residual kept as `error_relative`; and a seed
  that leaves an all-zero `H` row is counted in `degenerate_runs` and excluded
  rather than repaired (all-degenerate raises).
- **`sca.py`** — Sparse Component Analysis, thin wrapper over glaserlab/sca (Zimnik
  et al., *Neuron* 2026). Factorizes time-major `X (n_time,n_neurons)` as
  `X ≈ (XU+b_u)V + b_v` with an L1 penalty on the latent `Z=XU+b_u` (temporal
  sparsity), an orthogonality **penalty** on loadings `V` (`orth=False`), each row
  of `V` unit-norm. **Signed input accepted natively** — no pos/neg split or
  shift-to-nonneg, unlike NMF. `run_sca(X, k, lam_sparse, lam_orthog, n_epochs, lr,
  orth, init, random_state, sample_weight, verbose)`. `torch`/`geotorch`/`sca` are
  imported lazily (dedicated `sca_test` env, not in pyproject).
- **`slice_tca.py`** — sliceTCA (Pellegrino, Stein & Cayco-Gajic, *Nat Neuro* 2024),
  thin wrapper over the **Aaronearlerichardson fork** of `arthur-pe/slicetca` (the
  fork is a PyTorch-Lightning rewrite; its README/`documentation.md`/`tests/` are
  stale). Decomposes a trial-resolved tensor `X (n_trial,n_elec,n_time)` into three
  families of terms — trial-slicing `a_r[t]·A_r[n,k]`, electrode-slicing
  `b_r[n]·B_r[t,k]`, time-slicing `c_r[k]·C_r[t,n]` — where `ranks[i]` counts the
  components whose **leading vector** lives on axis `i`. `ranks=(0,R,0)` reduces
  **exactly** to a rank-R factorization of the electrode-major unfolding, i.e. the
  trial-resolved generalization of `nmf`/`sca`; CP/PARAFAC (`tca.py`) is the case
  where every slice is itself rank-1.
  `run_slice_tca(data, ranks, positive, initialization, learning_rate, max_iter,
  min_iter, n_folds, blocklength, weight_decay, batch_prop, min_std, invariance_L2,
  invariance_L3, invariance_max_iter, invariance_lr, device, deterministic,
  trainer_kwargs, random_state, mask, verbose)` → `(vectors, slices, info)`, two
  axis-indexed lists plus masked R² and per-component diagnostics.
  `run_slice_tca_grid_search(data, max_ranks, min_ranks, ...)` →
  `(loss_grid, seed_grid, info)` wraps upstream's block-held-out rank grid
  (`max_ranks` is **inclusive**). Upstream hazards absorbed here: **a mask is
  always synthesized and passed** (with `mask=None` upstream silently disables ALL
  masking, including its own CV split, so `val_loss` becomes `train_loss`);
  `logger=False` is forced into the Lightning `Trainer` (it would otherwise write
  `lightning_logs/` into the CWD); `min_iter` defaults to 200 and `n_folds` to 10
  (upstream's 10/5 stop almost immediately / discard ~75% of training entries);
  and the model's `explained_variance` is **not** used (it is misnamed and returns
  the *unexplained* fraction). `torch`/`lightning`/`numba`/`slicetca` are imported
  lazily (dedicated `slicetca_test` env, not in pyproject).
- **`tca.py`** — Tensor CP/PARAFAC via tensorly. `run_tca(tensor, rank, n_iter_max,
  random_state, normalize_factors)` on a 3-way tensor.
- **`dpca.py`** — demixed PCA (`dPCA` package, lazy). `run_dpca(X, trialX,
  n_components, labels, regularizer)` (default `labels='cdt'`) and
  `compute_explained_variance(dpca_model, X)` (total + per-marginalization).

---

## `data` — packaged atlas resources
`FreeSurferColorLUT.txt` and `a2009s.csv` (Destrieux label ↔ gross-label table),
declared as package data in `pyproject.toml` and read via `importlib.resources`
by `parcellation.py` / `decoding.parc_utils`.

---

## `ops/storage_guard` — JIA-84 storage incident tooling

This top-level package is operational tooling, not part of the scientific
`lexical_pipeline` import surface.  It uses only the Python standard library so
inventory and recovery remain available when dataset conda environments are
unavailable.  Its safety boundary is missing-only and never-delete: existing
destination paths are not rewritten, mismatches fail closed, and new files are
checksummed in staging before atomic publication.

Each completed run writes an immutable JSONL source-truth manifest under the
configured `/work` catalog.  Original mode and nanosecond timestamps live in
that manifest independently of the backup copy and drive later metadata
restoration.  The Slurm wrapper is dry-run-first and one-shot; it does not install
a schedule or invoke a metadata-refresh/touch operation.  See
`ops/storage_guard/README.md` for the complete contract and configuration schema.

---

## Pipeline flow (how it composes)

```
raw iEEG (BIDS)
  └─ preprocess.denoise ─────────────► derivatives/clean  (EDF, channels.tsv marks)
       ├─ preprocess.apply_eeg        (Contract A: late EEG drop)
       └─ preprocess.apply_muscle     (Contract B: muscle marks)
  └─ preprocess.save_bipolar_derivative ► desc-bipolar derivative
  └─ preprocess.parcellation ────────► per-electrode a2009s ROI labels ─┐
                                                                        │ (decoding.parc_utils
                                                                        │  builds ROI groups)
clean/bipolar
  ├─ EPOCHED path
  │    └─ preprocess.epoching.save_epochs_and_bands ► epoch(raw)/(band)/(power)
  │         ├─ lexicon.up_alignment.cut_up_aligned_epochs   (UP/DP re-alignment)
  │         └─ preprocess.tfr ► tfr(power)  (full-freq scaleogram)
  │    └─► stats.hga (trial outlier removal + windowed cluster w/ extent)  ► HGA maps
  │    └─► decoding.decoder / cross_decoder                                ► decoding maps
  │    └─► decomposition.{nmf,semi_nmf,sca,slice_tca,tca,dpca}             ► latent factors
  └─ CONTINUOUS path (rERP)
       rerp.io.load_continuous_hg + baseline_normalize
       └─ rerp.design (trial table, anchors, events/covariates, FIR, VIF gate)
       └─ rerp.fit.fit_rerp[_ridge]  ► up_lex / off_lex kernels
       └─ rerp.readout  (per-channel metrics; word/nonword reconstruction [branch])
       └─ rerp.sig      (per-electrode significance vs refit null)
       └─ rerp.group    (group sign-flip cluster test on target kernels)

stim.* / lexicon.{arpabet_features,token_sets}  [branch]  ── confound audit that
    gates any lexicality claim before it is attributed to the neural signal.
```

**Config injection:** every dataset-specific value (paths, `input_task` vs
`output_task`, subject sets, referencing choice, bands, stimulus CSVs, annotation
dirs) flows in through `dataset.toml` → `config.DatasetConfig` in the driver, and
is handed to kernel functions as explicit arguments. No dataset constant lives in
the kernel.


## JIA-84 recurring versioned snapshots

`ops/storage_guard/monthly.py` is a second, independent orchestration layer over
`core` inventory/copy/hash/manifest primitives. It leaves the incident CLI's
missing-only policy intact. `monthly.json` supplies three source roots, a scratch
snapshot destination and a persistent home catalog. Every run builds a new tree,
hardlinking only reverified unchanged files; changed files get new inodes. Old
snapshots remain intact on source deletion. Atomic directory publication plus
per-root VERIFIED.json and aggregate SUCCESS.json define completion, not Slurm
COMPLETED alone. Original source metadata is separate from payload timestamps.

Before monthly snapshot publication, staging cleanup retries a fresh bottom-up
directory inventory up to 10 times, one second apart. It only removes empty
directories: transient file listings and ENOTEMPTY may settle, while persistent
residue blocks publication with filenames in diagnostics. Symlinks and other
I/O errors fail immediately. Copy/hash primitives and snapshot certificates are
unchanged; deploy cleanup fixes in a new frozen release (JIA-213/235).

`run_monthly.sh` runs a checksummed frozen release with stock Python 3.11+.
`monthly.scrontab.in` requests native controller scheduling at 00:00 on day 9;
resources are 2 CPUs / 8 GB / 72 h on common. Monthly runtime uses flock and
preserves nonzero exits; invocation logs are unique even when scrontab reuses its
job ID. No scientific package installation, driver dependency or H5 format change
is needed. See `ops/storage_guard/MONTHLY.md` for limits, deployment and restore.


### rERP batch resource and audit options (JIA-91, 2026-09-22)

`rerp.io.load_continuous_hg(..., n_jobs=-1)` forwards the worker count to per-run resampling and gamma extraction. Drivers should set it to their Slurm allocation. `rerp.group.sign_flip_cluster(..., return_null=False)` and `group_target_test` accept opt-in exact `null_max` retention without changing the existing statistic or default return contract.


## Named HGA statistical windows (JIA-149)

`stats.phase_windows.resolve_phase_windows` normalizes legacy
`{phase: (start, stop)}` and explicit
`{output_phase: {"input_phase": source, "window": [start, stop]}}`
configurations into immutable `PhaseWindow` records. Input/output filters
preserve requested order and allow resuming one of several windows sharing an
epoch. It performs no realignment or inference; dataset presets belong to the
driver. Existing HGA numerical functions and defaults are unchanged.
See `docs/phase_windows.md`.


## JIA-213/235 checkpoint rollback

`ops.storage_guard.restore` consumes certified monthly snapshots without changing
the incident recovery CLI. Fresh destinations support isolated recovery drills;
replacement requires an explicit canonical original-root pin. Complete staged
trees are hash-verified before original-root quarantine and final audit.
Publication uses kernel no-replace rename when available, with an exclusive
directory-reservation fallback for NFS that requires quiescent writers/readers. The original tree, including files absent from the checkpoint,
remains recoverable in quarantine. Writers must stay stopped during restore;
this is not a multi-root filesystem transaction. See ops/storage_guard/RESTORE.md.


### JIA-84 selected monthly retention (2026-10-27)

Monthly roots optionally declare `exclude_subtrees`: root-relative subtree
prefixes with fnmatch globbing in individual components (no recursive `**`).
The same selection governs inventory, stability checks, removal detection and
dry-run/copy. The configured ND/UP exclusions match only
`derivatives/epoch(car|bipolar)/sub-*/epoch(raw|band-raw)` (four explicit patterns
in monthly.json); root BIDS raw, clean, power/zscore/sig/diff and historical
zscore variants remain selected. No scientific producer or H5 API changes.

An authorized manual retirement preserves original manifests/certificates and
publishes `retained-completed.jsonl` plus `RETAINED.json` with status
`retained-inventory-checked`, never a new full-payload verification claim.
Restore accepts this inventory only after the existing full SHA-256 audit;
selected or retired inventories restore to a fresh destination and cannot
replace an original dataset root. The monthly copier does not delete history.

Recording-edge recovery (JIA-286): a fixed long window extending beyond recording bounds no longer discards an otherwise supported trial. Reuse the production cutter on its available grid-aligned span, retain only full polyphase support, pad storage with NaN, and preserve initial drop reasons plus source_epoch_partial. D0137 Repeat exposed this case during full-cohort coverage validation.
