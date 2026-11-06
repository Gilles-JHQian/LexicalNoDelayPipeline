# ROI stats catalog v1 — JIA-227

The common reader is `lexical_pipeline.stats.roi_stats_catalog.load_catalog_table`.
It validates the catalog table hash and by default returns only fully verified,
hemisphere-separated, nonduplicate variants. Pass `eligible_only=False` for the
complete inventory. Missing/insufficient coverage stays NA; it is never coded as
no effect. Source inputs, original config, delivery, memberships and nulls remain
immutable in their dataset. This is an indexed collection, not a relocation.

## Schema

`roi-stats-catalog-v1` separates a physical run (config SHA, original path,
runtime commits, lineage, acceptance and all artifact hashes) from a scientific
variant (dataset/reference, cohort/source identity, anatomy/WM, activation,
hemisphere, statistic/weighting, window/trial/token policy, permutation plan,
coverage and correction family). `analysis_id` binds the full normalized design.
`equivalence_id` requires the same source/design and exact full numerical table,
excluding serialization/provenance columns. An alias never counts as independent
support. Source/run provenance is retained for every alias. No rounding is used.

Table schema `roi-stats-table-v1` adds dataset, run_id, analysis_id,
statistic_name, weighting, parcellation, white_matter_policy, activation_profile,
cohort_sha256, n_assignments and source_table_sha256 to the existing full BH table.
Hypothesis key within a run: method × reference × task × window × direction ×
roi × hemi. Raw p, BH q, correction family size, NA reason, subject/electrode
coverage, statistic and null summaries are retained. Catalog tables additionally
record integrity, comparison_eligible and duplicate_variant.

- method1 = threshold_fraction / subject_equal: mean over subjects of the
  proportion of their electrodes with directional empirical p < threshold.
  raw_count is descriptive and is not the tested statistic.
- method3 = fisher_npc / subject_equal (historical default), or electrode_equal
  (direct sum). Both use the synchronized empirical null, not chi-square.
- sum_t = signed_welch_sum / electrode_equal: direct sum, allowing cancellation.
- Old budget: n_perm=1999, n_assignments=2000. New budget: 4000 / 4001.
- strict3p5mm has endpoint tissue rules; it is not the Gaussian majority50 gate.
  Gaussian WM50 means WM fraction strictly greater than 0.5 is excluded.
- Hemisphere sides share the original per-method/reference/task/window/direction
  BH family. No cross-variant or cross-family discovery correction is implied.

Historical defaults are accepted only for documented schemas; unknown anatomy,
methods or ambiguous identity fail. Parcellation comes from configuration or
bound input entities, never a result directory name. Source sidecar hashes retain
mapping/coordinate metadata; do not infer that numerical acceptance certifies
registration. Component-W and historical trial-response analyses have different
estimands and remain separately indexed.

## Layout and production

Dataset CLI: `python hga_analysis/catalog_roi_stats.py --out
<BIDS>/results/roi-stats-catalog/<audit-id>` with the intended kernel on PYTHONPATH.
The driver calls the storage guard before any write. The output must not exist.

- `meta/catalog.json`: hash-bound collection manifest and verification counts.
- `meta/results.csv.gz`: all normalized hypotheses including non-testable rows.
- `meta/variants.csv`: one row per run/reference/statistic; exact aliases marked.
- `meta/inventory.json`: execution/preflight/other estimands.
- `runs/<original-run>.json`: all source hashes, provenance and audit errors.
- `by-variant/<dimensions-and-unique-id>/manifest.json` and `source` symlink:
  browsable parameter index to original bytes. Pooled/failed rows remain visible.

New ROI production finalization automatically writes
`meta/roi-stats-manifest.json` and deterministic `meta/roi-stats.csv.gz` before
creating delivery.json, so both are covered by delivery hashes. Config and old
method paths stay compatible. Use a new output root for reruns; never retroactively
finalize a frozen historical run. Historical adaptation writes only to the new
catalog. A complete catalog rehashes every declared delivery file and checks for
source changes during the audit. An incomplete catalog has no catalog.json.

## Interpretation

This is retrospective descriptive sensitivity analysis. Versions share data and
permutation draws and are not replications. Compare one changed design axis when
possible, condition on tested coverage, report unavailable combinations, and do
not equate differing significance with a significant difference. Fisher/count and
signed sums have different sensitivity to mixed directions. Never interpret
count excess as prevalence or omnibus evidence as HGA amplitude effect size.

## Historical metadata conflict found in this audit

UP `jia227-up-car-bipolar-20261029-contract-v2-hemispheres` inherits a top-level
`anatomy_processing=3mm`, but its bound variant, inputs and anatomy snapshot are
Gaussian 3.5mm. The adapter uses the specific variant, records both values in
`metadata_warnings`, and retains the frozen original config unchanged. New
production export rejects conflicting explicit anatomy fields. October delivery
certificates embed their validation object; newer ones bind its file SHA. Both
forms must match the actual validation and declared artifact hashes.
