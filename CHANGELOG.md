# Changelog

All notable changes to the `lexical_pipeline` kernel. Newest first.

## 2026-07-25 — unified windowed permutation engine (`feat/unify-windowed-permutation`)

### Added
- **`decoding.decoder.decode_windowed_permutation`** — one entry point shared by the
  whole-window and sliding-window drivers (whole-window = a single full-width window,
  `win_starts=[0]`, `window_samples=n_times`). It runs one observed CV pass and one
  label-permutation batch, then derives both kinds of significance from them:
  - **accuracy**: always permutation (whole-label shuffle + full-CV re-run). Global
    permutation p-value for any window count; 1-D time cluster (`permutation_cluster_1d`,
    forming p 0.05 / alpha 0.05 / one-tailed) when > 1 window.
  - **pattern**: `pattern_inference="permutation"` (default) reuses the **same** shuffled
    labels as accuracy, so the accuracy and pattern nulls come from the same re-fits — no
    second permutation pass — then channel×time cluster-corrects the cross-fold mean
    pattern. `pattern_inference="signflip"` falls back to the old cross-fold sign-flip
    test on the observed per-fold patterns.
  - Returns a dict (`accuracies`, `acc_p_value`, `acc_mask`/`acc_p_corrected` when > 1
    window, `pattern_obs`/`pattern_pvalue`/`pattern_mask` when `use_pattern`).
  Additive: `decode_cv`, `cv_accuracy_resolved` and the `sign_flip_*` family are
  unchanged, so both BIDS drivers keep working. The permutation label sequence
  (`RandomState(42).permutation(y)` × n) matches the drivers' previous accuracy null, so
  accuracy results reproduce the pre-refactor runs.

  Verified: engine whole-window accuracy folds == `decode_cv`; planted-signal pattern
  recovered under permutation; both pattern modes and the accuracy-only path produce the
  right keys/shapes.

## 2026-07-22 — permutation-based pattern significance (`feat/pattern-permutation-inference`)

### Added
- **Label-permutation + channel×time cluster inference for spatial patterns**, replacing
  the anti-conservative cross-fold sign-flip test at the method level while reusing the
  existing pipeline machinery (`sample_fold` feature-mixup NaN imputation, `clone`,
  `get_coef` Haufe extraction). All functions are additive:
  - `_cv_fold_patterns` — per-fold Haufe patterns; mirrors `decode_cv`'s observed pass
    (verified identical to `decode_cv(...).mean(0)`).
  - `cv_mean_pattern` — cross-fold mean observed pattern.
  - `wholewindow_pattern_null` — whole-window label-permutation null, shape `(P, C, T)`.
  - `cv_pattern_resolved` — per-window cv-mean pattern for one label vector (the
    time-resolved analogue of `cv_accuracy_resolved`).
  - `pattern_ct_cluster_correction` — channel×time cluster correction against the
    permutation null, **mass**-based (same convention as `permutation_cluster_1d` and the
    2-D `cross_decoder` test). Clusters form **along time only** — pooled cross-subject
    channels have no spatial adjacency — but the channel axis still enters FWER control
    through the global max-mass null. Two-tailed by default (pattern sign is arbitrary
    under H0).

  Why: label permutation tests the correct null (X ⟂ y) and re-runs the *whole* pipeline
  under it; the cross-fold sign-flip test treats overlapping CV folds as independent
  replicates (variance underestimated → inflated FPR) and had no channel×time FWER
  control.

### Known cost
- `pattern_ct_cluster_correction` is single-threaded and its cluster loop is O(n_clusters ×
  n_points): ≈10 s per window at C=1179, win=25, P=200, i.e. ≈26 min per 148-window
  time-resolved file on top of the permutation batch. Acceptable at current sizes; the
  obvious speed-up is `scipy.ndimage.sum_labels` instead of the per-label boolean mask.

## 2026-07-19

### Added
- **Sublexical acoustic/phonetic confound-audit toolkit** (`feat/stim-confound-audit`):
  - `lexicon.arpabet_features` — ARPAbet phone → articulatory feature vectors.
  - `lexicon.token_sets` — resolve the presented-vs-designed stimulus token set.
  - `stim.acoustics` — per-token log-mel / amplitude envelope on the neural analysis
    grid; file- vs speech-onset alignment.
  - `stim.confound` — token-permutation test of positional-marginal phonetic
    exchangeability (is a Word/Nonword contrast confounded by sublexical phonetics?).
- **rERP word/nonword reconstruction** (`feat/rerp-word-nonword`):
  `rerp.readout.word_nonword_kernels()` reconstructs the per-condition responses
  `anchor ∓ 0.5·lex` → `up_word` / `up_nonword` / `off_word` / `off_nonword`
  (anchor-level, same z units as continuous HG). Pure arithmetic on fitted kernels,
  so already-fitted cohorts can be backfilled without a refit.

### Changed
- **Generalized cross-decoding cluster test** (`fix/cross-decoding-cluster`):
  `decoding.cross_decoder.direct_cross_domain_generalized_permutation_scores` now uses a
  mass-based 2D cluster permutation test (`cluster_forming_p` → z-critical threshold;
  `cluster_alpha` on the cluster-mass p-value) instead of FDR/extent correction. Mass
  weighting stops a large blob of weakly-suprathreshold cells on the autocorrelated
  train×test grid from being flagged significant by area alone.

### Docs
- Added `ARCHITECTURE.md` — full technical reference for the library (module map +
  per-subpackage documentation of the preprocess → epoch → HGA/TFR →
  rERP/decoding/decomposition → stats flow).

### Downstream note
- The two driver repos (`Lexical_NoDelay_Code`, UP `uniqueness_point`) call the new
  `lexicon.token_sets` and `word_nonword_kernels` — push this kernel before/with them
  so the imports resolve on GitHub.
