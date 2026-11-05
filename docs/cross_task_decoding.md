# Cross-task decoding (JIA-268)

Use `direct_cross_domain_resolved_multi_target_scores` or
`direct_cross_domain_windowed_multi_target_scores` from `decoding.generalization`.
These dispatch into the established generalized engine; they share source folds,
seeded independent target sampling, fold/class-local imputation, preprocessing
and observed/null fits. Existing generalized calls retain their default behavior.

Resolved requires identical relative grids; drivers must enforce matching
absolute origins, sampling rates, channels and class meanings. Scores are
(time, fold), baseline (time, permutation, fold), p_values (time,). Correction is
one-dimensional max cluster mass within each target curve, with the empirical
null center/scale. Windowed takes a pre-cropped array, flattens channel x sample
through the caller estimator (no time averaging), and returns the same axes with
one window. Its p-value is (1 + null >= observed count)/(P + 1), no cross-window,
cross-task or cross-ROI correction. Do not interpret source CV folds as independent
subjects or token-heldout evaluation.

`pattern_callback=None` avoids all extraction/allocation by default. An opt-in
callback receives only the fitted observed source estimator and its training
window, once per fold/window; returns a finite numeric array. MNE LinearModel
and inverse-transformed get_coef(patterns_) preserve the established convention.
Shared `patterns` has (window, fold, ...pattern axes); no null patterns or pattern
significance is computed. Drivers own saving and source-class/feature metadata.

Each independent target must contain disjoint real trials. Self-task controls
use source-heldout. Full empirical null, split indices, class counts, sampling
coverage and convergence audit are retained. Drivers define ROI admission using
existing prepared union/intersection pools and explicit pinned anatomical filters;
the kernel never selects features from test labels.


## Matching held-out stimulus rows (JIA-268, 2026-11-05)

Opt in with `GeneralizationTarget(..., sampling="row-aligned", row_ids=ids)`
and pass `source_row_ids=source_ids` to the shared engine. IDs must be unique,
nonempty strings retained before preparation QC; do not reconstruct occurrence
numbers after dropping rows. Exact source held-out identities are reserved first.
Missing identities draw unused same-class target rows, then other classes only
if that pool is exhausted. All sampling is fixed across windows/null draws.
The result includes matched and fallback counts; drivers must persist the row
IDs, selected indices and `row-aligned-fallback-v1` policy. Same-task controls
continue to use source-heldout. This matches stimulus occurrences across tasks,
not real recordings, and does not impose token-disjoint train/test splits.

A requested 20 ms grid at 128 Hz uses rounded time nodes (2/3 sample increments),
not the fixed two-sample truncation in some historical resolved drivers.
