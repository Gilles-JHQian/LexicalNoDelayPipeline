# NOISY_BSL: pre-Cue reference quality (JIA-224)

Effective 2026-10-11, `noisy_bsl_precue_only_v2` replaces the historical strict
CORRECT / non-NOISY task masks catalogued in `behavioral_filter_audit.md`.

| Boundary | NOISY_BSL-only | NOISY_BSL + response error |
| --- | --- | --- |
| Task response-valid selection / behavior correctness | retain | reject for response error |
| Task phase exempt from response filtering | retain | retain under existing phase rule |
| Pre-Cue epoch / pooled baseline statistics / z-score reference | reject reference | reject reference |
| Per-trial measurement relative to own pre-Cue reference | unavailable without clean reference | unavailable without clean reference |
| Task measurement with no pre-Cue reference | retain | existing response rule |

Use `response_valid_mask(values)` on task metadata. `response_valid(value)` is
its scalar form. Parsers accept lists, serialized lists and slash/comma/space
separated tags. Unknown/empty/missing annotations raise instead of silently
recovering unscored trials. All three response errors (RESP_ERR, EARLY_RESP,
LATE_RESP) dominate CORRECT and NOISY_BSL. Preserve caller-specific response
exemptions and dataset/condition subject selection separately.

Use `clean_baseline_mask(values)` to select pre-Cue references, independent of
response validity. `clean_baseline_epochs(epochs)` requires resp_annotation
metadata and a nonempty clean pool; it never mutates its input. HGA
`zscore_against_baseline` and TFR `cluster_tfr_against_baseline` enforce this
boundary. Pooled normalization does **not** require each retained task trial to
have its own baseline. A matched per-trial baseline measure does.

rERP `filter_trials` now defaults keep_noisy_baseline=True; `resp_correct` uses
response validity. `good_baseline_onsets` independently excludes NOISY_BSL.
Explicit keep_noisy_baseline=False is restricted to historical sensitivity
comparisons with legacy_noisy_diagnostic=True; production callers cannot use it.

Derived caches with changed membership/flags must record NOISY_BASELINE_POLICY
and pass `require_trial_policy` before reuse. Old products are historical, not
retroactively updated. Rebuild task decoding/decomposition, behavior summaries,
rERP fits and timing features when adopting this policy. Fixed historical NMF
bases may still be deliberately projected onto new trials, with that provenance
retained. This change does not rescore raw annotations or change signal QC.

Validation: task/reference truth table, mixed tags, malformed annotations,
rERP fit/reference independence, subject exclusions, numeric z-score against a
contaminated reference pool (existing ieeg sample SD), TFR reference-only
selection, and cache version rejection. No full production rerun is implied.

`response_errors(dataset)` exposes the existing Delay error vocabulary for
cross-dataset visualization. Delay REP_MIS spoken-token payloads remain errors;
NOISY_BSL remains an independent baseline flag. Baseline helpers accept the
same explicit error_tags vocabulary. ND/UP defaults are unchanged.
