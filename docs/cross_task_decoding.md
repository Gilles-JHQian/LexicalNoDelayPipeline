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
