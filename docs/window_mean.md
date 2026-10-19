## Separate-direction inference (JIA-235, 2026-10-18)

Set `inference="separate-directions"` to obtain `directions[NwWd|WdNw]` with `pvalues`, `significant`, `null_max_t` and `tails` (+1/-1). The upper null is max(t) across centers; the lower null is max(-t). Whole-window tests have one center. Both reuse the same Welch evaluations and saved mappings. Each direction controls centers within an electrode at alpha; there is no joint sign/electrode/task/window-family correction. Fixed support, token weights, conservative invalid draws and plus-one/tie conventions are unchanged.

For backward compatibility the top-level pvalues/significant/null_max_abs_t retain the two-sided diagnostic. Directional consumers must use `directions`; the H5 writer does so automatically. H5 `method_version=window_mean_directional_v2`, `inference=separate-directions`, signed `tails` and `permutation_audit/null_max_t` identify the formal inference. Existing `null_max_abs_t` is explicitly diagnostic. Old default behavior remains unchanged.

## 2026-10-18 — JIA-235 exact 125 ms sliding support

Rectangular windows now accept even sample counts. At 128 Hz, 16 samples
represent 125 ms of sample bins (117.1875 ms first-to-last sample separation).
Centers are exact support midpoints. For even kernels the full H5 mask `times`
axis shifts by half a sample, with original epoch `source_times` retained;
`window_times` and `support_seconds` remain authoritative. Odd/whole contracts
are unchanged. No interpolation, padding or support dilation is introduced.

# HGA whole-window and sliding-window mean permutation tests (JIA-235)

`stats.window_mean.window_mean_permutation(data, times, labels, window, ...)`
accepts trial × channel × time data and binary labels (1 minus 0). It reuses
`window_response.window_trial_means` for inclusive sample bounds. It returns a
dictionary of effects, Welch statistics, two-sided p-values, significance, counts,
exact support indices, unit identities, QC masks, mappings and null maxima.

`width_samples=None` tests a single mean per trial/channel. A positive width
selects valid rectangular sliding means; `step_samples` selects center spacing.
The width and step are sample counts, not seconds. Support endpoints and center
coordinates are returned explicitly; kernel duration is width/sampling-frequency,
while the distance between first and last support samples is (width-1)/frequency.
The sampled grid must be uniform. No padding, boundary extension or extrapolation
is used. Temporal transformations are performed once before permutations, with
float64 cumulative sums. Permutations and channels are processed in bounded chunks.
Near-canceling sums-of-squares use a direct centered second pass to preserve very
small within-group variances when groups are strongly separated.

Any missing sample in the requested analysis window excludes that trial/channel
at all centers, before aggregation. This label-blind complete-window rule ensures
the same retained trials contribute throughout the tested trajectory. Inf is an
input error. `trial_valid` and `trial_to_unit` preserve exclusion identities.
Passing `unit_ids` aggregates repeated observations into equal-weight unit means;
the driver uses token IDs for repeated stimuli. Each unit must have one label and
one optional exchangeability block. With no IDs, trials are independent units:
the caller must justify independence and cannot silently treat repeated tokens
as independent. Counts are valid units per channel/center, not nominal trial n.

The statistic is unequal-n Welch t; no duplication, balancing or deletion is used
to equalize groups. Both signs use one absolute-statistic null. Each sliding draw
takes max(abs(t)) across centers within each channel (B1). Whole-window inference
is the one-center special case. The signs of the original effects split direction
sets only after the shared two-sided test. A biphasic channel can enter both
sliding directional sets while failing the whole-window test.

Mappings use the existing within-block permutation generator with identity
allowed. Sampling is Monte Carlo with replacement and p=(exceedances+1)/(B+1),
including near-equal numerical ties. The seed interface remains deferred; actual
maps are always returned. Explicit `permutation_indices` replay the Monte Carlo
calculation and do not switch to exact enumeration. At least `min_units=2` valid
units per group are required. Undefined observed tests have NaN p and cannot be
significant. Invalid null draws count as infinite maxima (conservative), with
`null_valid` and valid-draw counts retained; they are never silently dropped.
Zero-variance equal groups have t=0; zero-variance separated groups have signed
infinite t. Signed finite null t moments/counts allow standardized diagnostic
checks. Max-absolute nulls are nonnegative and must not be tested for zero mean.

Correction is only over centers and signs within each electrode. There is no
cross-electrode, task, window or bandwidth correction. No q-value is invented
without an explicit external family. Token exchangeability, nuisance composition,
small-n calibration and selection bias remain scientific limitations. B2 cluster
inference and full-family production calibration are not implemented here.

`stats.window_mean_io.write_window_mean_stats` writes one directional view into
an open HDF5 handle. Names and `sig_ch_names` use UTF-8 even for empty sets. Whole
files contain channel-level `pvals`, effect and counts, with no temporal mask.
Sliding files preserve legacy `mask/pvals/times/ch_names/sig_ch_names` fields on
a full-length center-aligned axis, plus `window_mask/window_pvals/window_times` on tested
centers. Untested p-values are NaN and masks false. `sig_window_indices` contains
(channel index, center index); `support_seconds` gives each center's support.
These are significant local averages, not instantaneous samples or exact onsets.
`permutation_audit` stores full mappings, max nulls and QC identities. The caller
owns BIDS naming, dataset policies, provenance, isolated staging and publication.

Validation: `python -m pytest -q tests/test_window_mean.py tests/test_window_response.py`.
