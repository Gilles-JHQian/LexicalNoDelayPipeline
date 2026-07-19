# Changelog

All notable changes to the `lexical_pipeline` kernel. Newest first.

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
