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

# Synchronized directional ROI contrasts (JIA-227)

`stats.window_mean.assigned_welch(values, assignments)` is the public explicit
label API over the existing stable Welch calculation. `values` is canonical
unit × feature (NaN for missing); assignments is observed then IID permutations
of one global label vector. No local reshuffling or zero imputation is allowed.
Use `stats.roi_contrast.canonical_token_values` after `temporal_means` and
`aggregate_units`. Persist canonical IDs, actual assignments and their hashes.

`directional_ranks` computes conservative max-rank upper/lower empirical p for
EVERY assignment, including the observed row. `combine_roi` calculates method1
(p < .05 fraction) and method3 (-2 log p), equally weighting electrodes within
subject and subjects within ROI. Both directions/methods use identical frozen
anatomical members. The observed statistic is compared with the synchronized
combined null using (1 + exceedances)/(B + 1), with conservative ties. Return
values include null draws and subject contributions. No independent Fisher
chi-square approximation or activation/sign gate is used.

An insufficient-support t in any row invalidates the whole partial-test column;
any such member makes its ROI non-testable, with NA p and a reason. Coverage
thresholds also retain rows with NA. No changing null denominators. Signed
infinite t from a nonzero zero-variance difference is valid; zero/zero is t=0.
These numerical conventions do not certify the scientific validity of tiny n.

Drivers save both complete raw tables before independent BH derivatives;
family = method × reference × task × window × direction, across eligible ROIs.
Never combine methods as an any-method decision. BH requires valid marginal p
and independence/appropriate positive dependence, not arbitrary dependence.

Inference is conditional on pooled-token exchangeability, fixed support and
the all-null label model. Label-dependent behavior/missingness, lexicality
confounds and a general directional composite null are NOT resolved by Welch
studentization, synchronized maps or subject weighting. Real-data p/q may be
reported as explicitly preliminary model-conditional diagnostics pending that
audit, not as calibrated scientific discoveries or population prevalence.
Both tails may respond in a mixed-direction ROI. Count excess is not prevalence.
Reference: https://fsl.fmrib.ox.ac.uk/fsl/docs/statistics/palm/joint_inference.html

## Shared driver contract

New runs use `directional-roi-v1` / `directional-roi-hemispheres-v1` and an explicit
`dataset` field. `roi_contrast_io.validate_config` checks unique canonical identity,
complete subject/reference/task groups and the unchanged BH family.
`expected_artifacts` lists cache, signed-null H5, raw/BH tables, audits and validation
products independent of dataset size. Historical `up-`/`nd-` schemas are accepted
for reading. Drivers retain source acceptance and must call the shared storage
guard before every production write; all products/logs remain in dataset BIDS.

## Direct Fisher option (2026-11-01)

`combine_roi(..., fisher_weighting="electrode_equal")` implements
T = sum_e[-2 log(p_e)] over all ROI members. It transforms every assignment row
identically and compares with that synchronized empirical null. It does not use
an independent Fisher chi-square distribution. `subject_statistic` contains each
subject's **sum**, and these sums add to the ROI statistic (up to rounding).
Default `subject_equal` retains both averaging levels; method1 always retains
subject-equal threshold fractions. Empty/invalid ROIs retain the existing NA rule.

Removing a fixed normalization changes scale only. Removing within-subject
normalization changes relative contributions when electrode counts differ and
can change p/q. Neither rule guarantees greater power or population inference.
Drivers must name the weighting in config/results, retain subject counts and
contributions, recompute null/raw/BH together, and preserve the old version.
No any-weighting significance decision is defined; scientific limitations above
remain. Historical configs without this key mean subject_equal.
