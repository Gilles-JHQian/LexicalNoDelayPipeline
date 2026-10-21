## Activation compatibility (JIA-248)

`activation_cluster_permutation(task, baseline, times, window, ...)` keeps the legacy IEEG reflected time padding, with actual baseline trial counts. It rejects windows shorter than baseline, records source sample indices and actual permutation maps, and delegates one-sided inference to the repaired kernel. No baseline means, trial matching, or corrected extent is introduced. The legacy baseline-axis convention remains a scientific limitation; this adapter does not establish exchangeability for activation.

## 2026-10-18 — Separate one-sided tests with shared computation

The opt-in `directional_temporal_cluster_permutation` entry point returns `temporal_cluster_directional_v2`, with `directions[NwWd/WdNw]` containing the established one-sided result contracts. It computes fixed support, actual maps and Welch trajectories once per batch. Each direction independently ranks T or -T, forms same-sign clusters, and compares against its own maximum-cluster null. Defaults are point alpha=.05 and cluster alpha=.05 per direction. It does not claim joint two-direction alpha=.05 control. In asymmetric empirical nulls this differs from thresholding absolute-T two-sided p at .1. Prior unequal-n, support, tie, invalid-null, plus-one p-value and descriptive-extent contracts remain unchanged. This is equivalent to two calls of the repaired single-sided API with identical maps, not to historical resampling bugs. No full T tensor is persisted.

# Temporal cluster-size inference (JIA-213)

`stats.temporal_cluster.temporal_cluster_permutation` implements
`temporal_cluster_v1`. It takes trial × channel × time data, a finite increasing
uniform time grid, binary labels (1 minus 0), and an inclusive sampled formal
window. The public parameters are `unit_ids`, `blocks`, `n_perm=5000`,
`min_units=2`, `alpha=.05`, `cluster_forming_alpha=.05`, `extent_alpha=None`,
`tails=2`, `permutation_indices=None`, `permutation_batch=128`,
`channel_batch=8`, and `descriptive_extent=False`. `extent_alpha=None` resolves
to the forming alpha. Tails are 1 (positive), -1 (negative), or 2 (both).
No dataset policy, production paths, seed API, or I/O belongs in this function.

## Fixed support and unequal groups

The existing `window_response.window_trial_means` validates the window and
identifies complete finite trial-channel support. A missing or infinite sample
anywhere in the formal window excludes that trial-channel throughout the test,
before any labels or permutations are used. No balancing, duplication,
resampling, or imputation occurs. Counts remain unequal when the data are unequal.

`apply_temporal_trial_support(data, trial_valid)` is the public sample-space
adapter shared by inference, selected-epoch writers and figures. It returns a
copy of trial × channel × time values, masks every excluded trial/channel over
the whole supplied axis, and masks an entire channel/time point if any retained
trial is nonfinite there. It requires a boolean trial × channel mask, normally
`result['trial_valid']`; it does not infer a new population, read labels, scale
values or modify its inputs. Apply it before group selection and averaging so
partly missing trials cannot re-enter plotted traces outside their missing
points. It preserves the original formal-window population at outside points;
this is not a new inference window or a claim of outside significance.

Without unit IDs, trials are independent units. With IDs, the existing
`window_mean.aggregate_units` averages the eligible repetitions of each unit,
then assigns equal weight to units. Every unit must have exactly one label and
one exchangeability block. A unit crossing labels or blocks is rejected.
Missing units remain explicit in the maps and support diagnostics. Inference
requires at least `min_units` eligible units in each label group. Empty trials,
one-trial data, missing groups, and entirely missing channels return shape-stable
invalid results, including a `(B, 0)` map when there are no trials.

Finite data first receive a label-blind feature translation (the minimum eligible
value), then division by a positive feature maximum before unit aggregation.
Only features whose subtraction would overflow are halved before translation,
with that factor restored in effects. This preserves small representable changes
around a large common offset. Unit values are pooled-centered before the stable
`window_mean._welch` computation. Effects are restored to input units. This
prevents overflow from large input offsets and aggregation. Nonzero values
that underflow to zero, or distinct original values that collide after this
transformation, invalidate that feature rather than create false constant
evidence. Support and counts remain unchanged. Truly flat groups produce T=0 and p=1; genuinely
constant separated groups produce signed infinite T. Nonconstant infinite or
otherwise failed T values are invalid. Original-unit effects or finite-null
standard deviations can exceed float64 range even when scaled T is well defined;
these descriptive values can be infinite and are not evidence of significance.

## One Monte Carlo ensemble and symmetric ranks

`within_group_permutation_indices(..., exclude_identity=False)` supplies B
independent draws with replacement. One actual map is used across all channels,
times, and directions. Supplied integer maps must be complete permutations that
stay inside blocks. They replay this Monte Carlo convention even if the supplied
collection happens to enumerate all permutations; they do not switch to an exact
enumeration denominator.

For E=B+1 rows (observed plus all B draws), use U=T, -T, or |T| according to
tail. Each row's point p-value is its inclusive rank among all E rows:

`count(U_reference >= U_row - 100*eps*abs(U_row)) / E`.

Finite targets use the stated relative tie tolerance; signed infinities use
explicit exact ties. Sorting/searching is O(E log E) per point. Failed reference
values count as conservative extreme values; their own raw p-values stay NaN.
No failed draw is removed and no denominator shrinks. These row-symmetric ranks
also form the clusters of every null row; the observed trajectory does not have
a different thresholding rule from null trajectories.

Only contiguous threshold-passing points of the same sign form a cluster.
Opposite signs never join. Zero/background is not a cluster. Each null draw
contributes the largest size over both signs within the formal window (one sign
for a one-sided test), or zero when there is no cluster. A failed null
channel-row contributes the full formal length L, conservatively. All maxima
therefore lie in [0, L]. An invalid observed channel has no selected mask.

An observed cluster of size s receives
`(1 + count(null_max_size >= s)) / (B + 1)`; inclusive ties and `p <= alpha`
apply. Background has cluster p=1 on valid formal channels. Cluster labels use
positive IDs, with 0 for background; sign comes from T. Raw invalid p-values
remain NaN. This controls the temporal search per channel and formal window
under an exchangeable-label null. It makes no correction claim across channels,
tasks, windows, references, subjects, or analysis families. Unequal-n Welch
studentization does not make labels exactly exchangeable under a heteroscedastic
equal-mean weak null; that regime requires separate calibration and is reported
as a stress test, not an exact-null guarantee.

## Descriptive extent

`strict_mask` is always false outside the formal window. Only an accepted
cluster touching a formal edge can grow outside, through contiguous samples
with the same T sign and point p <= `extent_alpha`. It uses the same retained
trial-channel population, unit weights, and actual permutation maps. If any
retained trial is missing at an outside sample, that entire channel/sample is
invalid and growth stops there. A trial already excluded by formal support
cannot re-enter. There are no new draws and no renormalized token weights.

`extent_mask` contains only additional outside-window points. It is descriptive,
does not change formal clusters or null maxima, and is not a larger corrected
search window. The companion IO layer may write `strict_mask | extent_mask` as
the legacy full display mask while retaining both masks in its audit sidecar.

## Return and replay contract

All time-resolved fields use `(C, T)`: `statistic`, `effect`, `point_pvalues`,
`cluster_pvalues`, `strict_mask`, `extent_mask`, `cluster_labels`, `n_positive`,
`n_negative`, `null_t_mean`, `null_t_sd`, `null_t_count`, `null_invalid_count`,
`null_posinf_count`, and `null_neginf_count`. Without extent, uncomputed outside
statistics/p-values are NaN and counts are zero. Null moments use finite draws
only, with ddof=1 for SD; finite, invalid, +inf, and -inf counts sum to B at
computed samples. Infinite valid statistics are distinguished from failed draws.

The result also includes `window_indices (L)`, `null_max_size (B,C)`,
`null_valid (B,C)`, `permutation_indices (B,U)`, `unit_ids/unit_labels/unit_blocks
(U)`, `trial_to_unit (N)`, `trial_valid (N,C)`, `unit_valid (U,C)`,
`observed_valid (C)`, `invalid_reason (C strings)`, and all resolved method
parameters. Compact maps, maxima, moments and support diagnostics permit replay;
the full T-null tensor is temporary within channel batches, not returned or
written. Permutation batching controls statistic computation, while channel
batching bounds the E × channel-batch × computed-time temporary array.

`stats.temporal_cluster_io` owns the audit sidecar and legacy directional writer.
It preserves raw invalid values in the audit and handles compatibility fields;
drivers own dataset scope and provenance. This module neither modifies the
legacy HGA cluster wrapper nor resolves activation baseline-axis conventions.

## Validation

`python -m unittest tests.test_temporal_cluster -v` compares against independent
SciPy Welch and brute-force small-ensemble rank/cluster calculations. It covers
unequal counts, replay, row equivariance, inclusive boundary ties, sign reversal,
same-sign adjacency, empty/missing inputs, constants and infinities, blocks and
unit collisions, extreme scaling, batching, and fixed-support descriptive extent.
Synthetic AR(1) diagnostics are stored outside the code repository and report
per-channel familywise false-positive counts and exact binomial intervals for
balanced and 4:1 exchangeable-null data, including label-blind missingness.
Heteroscedastic weak-null stress and sustained/brief/biphasic alternative power
are reported separately. Simulation confidence intervals measure finite
diagnostic precision; they do not certify every production distribution.
