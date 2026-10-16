# HGA normalization and QC contract (JIA-213)

`lexical_pipeline.stats.hga` retains its default call/return forms:

```python
cleaned = trial_level_outlier_removal(epochs, copy=True)
zscore, legacy_mask = zscore_against_baseline(task, precue, copy=True)

cleaned, qc = trial_level_outlier_removal(epochs, copy=True, return_qc=True)
zscore, legacy_mask, qc = zscore_against_baseline(
    task, precue, copy=True, outlier_window=(-0.5, 2.0), return_qc=True)
```

`copy=False` updates task samples in place. Baseline input is always protected.
Normalization retains the installed IEEG `rescale(mode='zscore')` implementation:
NaN-omitting baseline moments pooled across trials and time, sample SD (`ddof=1`).
No epsilon scale floor or alternative variance estimator is introduced. Baseline
and task time axes are independent. Existing `clean_baseline_epochs` excludes
`NOISY_BSL` references only; task trial selection does not change. Missing
baseline metadata or no clean baseline trials still raises `ValueError`.

The existing MNE `pick('data')` behavior is retained, including marked-bad data
channels and removal of non-data channels. Before task mutation, the same MNE
pick resolver checks that selected task/baseline channel names and their order
match. A mismatch raises `ValueError` even when shapes match; there is no implicit
channel reorder. The resolver is the one imported by MNE's channel-pick mixin.
Baseline channels with fewer than two finite samples, nonfinite mean/SD, or zero
SD produce all-NaN task output. A baseline infinity remains invalid rather than
being silently omitted as though it were NaN.

Outlier detection compares max absolute amplitude and mean amplitude across
trials, separately for each channel. Thresholds remain 10 and 8, respectively;
MAD is multiplied by 1.4826. A zero MAD gives robust z=0 for exact median values
and infinity for nonzero deviations. Thus a truly flat channel is retained,
while 19 identical cells plus one extreme cell no longer hides that extreme.
This is an exact-zero rule; no tolerance or fallback spread is applied.

An `outlier_window` uses MNE's existing inclusive crop behavior. Statistics use
that window and a detected cell is masked over the entire task epoch. The
legacy return mask retains its historical meaning: when removal is enabled it
includes detection-window cells that were already all NaN; when disabled it is
always false, even for a newly invalid baseline. Use QC reasons and support to
interpret missingness, not the legacy mask alone.

## Versioned JSON payload

QC is opt-in to avoid hashing and serializing arrays for existing callers. It
contains only JSON primitives: `json.dumps(qc, allow_nan=False)` succeeds.
Undefined diagnostic numbers are `null`. Let N/C/T be the returned task trial,
channel and time dimensions, and B the original baseline trial count.

| Field | Shape or meaning |
| --- | --- |
| `qc_version` | `hga_qc_v1` |
| `operation` | Function name |
| `algorithm_version` | `pooled_ddof1_mad_zero_deviation_v1` |
| `shape` | `[N, C, T]` |
| `axes` | `channel_names[C]`, `original_channel_names`, `picked_channel_indices[C]`, `times_s[T]`, `selection[N]`, `events[N,3]`, `event_id` |
| `fingerprints` | Input/output numerical array SHA256, axes SHA256, complete output finite-support bitmap SHA256 |
| `support.input_cell_finite_n` | `[N,C]`, before normalization and masking, projected to returned channels |
| `support.output_cell_finite_n` | `[N,C]`, after normalization and masking |
| `support.output_finite_n` | `[C,T]`, finite trial count at each output sample |
| `new_outlier_mask` | `[N,C]`, actual transient or sustained detector flags |
| `legacy_return_mask` | `[N,C]` for normalization; `null` for standalone removal |
| `reason_bits` | `[N,C]`, bitwise OR of the definitions below |
| `outlier` | Enabled state, thresholds, MAD scale, requested window, actual task time indices, separate masks and statistic summaries |
| `baseline` | Normalization-only baseline record; `null` for standalone removal |

`outlier.transient_mask`, `sustained_mask` and `window_all_nan_mask` are `[N,C]`.
`transient` and `sustained` each contain per-channel `median`, `scaled_mad`, and
`finite_trial_n`, describing the statistics *before* outlier masking. For
removal disabled, these summaries are `null`, masks are false, and `time_indices`
is empty. `window_all_nan_mask` records pre-detection all-NaN support, not a new
outlier decision. Standalone removal records it without changing other samples.

| Bit | `reason_definitions` name | Interpretation |
| --- | --- | --- |
| 1 | `input_nonfinite` | At least one input sample is NaN or infinity |
| 2 | `input_no_finite_support` | No finite input sample in the full cell |
| 4 | `invalid_baseline` | Channel reference moments cannot normalize |
| 8 | `transient_outlier` | Max-absolute statistic crosses its robust threshold |
| 16 | `sustained_outlier` | Mean statistic crosses its robust threshold |
| 32 | `detection_window_all_nan` | Window was entirely NaN before detection |

Reasons may coexist and are not an exclusive classification. Finite input cells
can become unavailable because of their baseline or a detection-window decision.
The payload does not silently convert arbitrary nonfinite task samples to zero.

`baseline` contains `policy_version`, `original_trial_n`, `retained_trial_n`,
`keep_mask[B]`, `original_axes`, retained/picked `axes`, `ddof=1`,
`reduce_axes=[0,2]`, and channel-wise `mean`, `sd`, `finite_n`, `valid_channel`,
and `reason` (a list of reason strings per channel). Possible reasons are
`insufficient_finite_samples`, `nonfinite_mean`, `nonfinite_sd`, and `zero_sd`.
Its `fingerprints` contains array, axes, and complete finite-support SHA256 for
both the original baseline and the actually used clean/picked reference.

Numeric array fingerprints use a version-1 JSON header with shape and
little-endian dtype, a NUL separator, and contiguous C-order bytes. Floating NaN
payloads are canonicalized; finite-support arrays use boolean bytes. Axes hashes
use strict JSON with sorted keys and compact separators. Task input fingerprints
refer to the original data projected onto output channels. Output sample values
and all axis identities must match before downstream consumers reuse the same
normalization/masking record. Support counts alone cannot establish identity;
the bitmap hash binds the full N×C×T finite map. Hashes identify content, not
scientific validity or filesystem artifacts.

Drivers add dataset/family/path identity, file SHA256, kernel commit, publication
locations and any baseline/task selection performed before calling this API.
The kernel writes no files. Store the QC record in a sidecar or compatible
attributes so readers that require an exact historical H5 dataset-key set keep
working. Both statistics and figures should consume the same normalized samples
and bind their saved support/axes identities; do not recompute a divergent mask.
