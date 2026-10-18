## 2026-10-18 — Directional audit v2

`write_directional_temporal_cluster_audit` writes common maps/support/moments once at root and direction-dependent point/cluster p, masks, labels and maxima in `NwWd`/`WdNw` groups. Method `temporal_cluster_directional_v2` and audit `hga_temporal_directional_audit_v2` distinguish the new inference. `write_directional_temporal_cluster_stats` preserves the five legacy datasets but stores the corresponding one-sided point p-values, tails=+1/-1, and audit_group. Each direction has time correction only; no correction across directions is asserted. Consumers must explicitly support this method before production migration.

# Temporal-cluster H5 contract (JIA-213)

`stats.temporal_cluster_io` serializes the result of
`temporal_cluster.temporal_cluster_permutation`. Drivers own paths, source
fingerprints, cohort/trial policy, publication and independent validation.

Write one `write_temporal_cluster_audit(handle, result, times, ch_names)` file,
close it and compute its SHA256. Then write both directional views with
`write_temporal_cluster_stats(handle, result, times, ch_names, direction,
audit_path=..., audit_sha256=...)`, where direction is `NwWd` or `WdNw`.
The views share one two-sided test and its actual permutation mappings. Audit
paths must resolve after publication; the driver must validate that linkage.

Each directional file retains exactly the established five root datasets:
`mask`, `pvals`, `times`, `ch_names`, `sig_ch_names`. A channel is selected only
by a directional strict-window cluster sample with pointwise p below the
explicit selection threshold (default .05). Descriptive outside-window extent
never selects a channel. Biphasic channels may appear in both directional
lists, but the two directional masks are pointwise disjoint.

Attributes declare `method_version=temporal_cluster_v1`, `tails=2`, all
thresholds, requested/actual inclusive window, sampling and missingness
conventions, and the linked audit hash. These attributes must not be replaced
by historical single-sided method claims. Raw undefined or untested pointwise
p values remain NaN in the audit; the compatible view fills them with 1 and
records the fill count explicitly. The audit also separates strict inference
and descriptive extent, and retains statistic/effect, cluster p values, actual
maps, null maxima, finite null moments, infinity/invalid counts, eligible
trial/unit support, labels/blocks and invalid reasons.

All files require aligned unique channel names, a finite uniform time grid,
and exact formal-window indices. The serializer checks shapes and selected
sample validity; downstream validation must additionally check source identity,
audit digest, replayed masks/p values and selected epoch provenance. Existing
legacy cluster entry points and historical audit formats remain available.
