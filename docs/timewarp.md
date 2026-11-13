# JIA-286: event-warped HGA z-scores

The build retains complete stimulus identities and all channels, with explicit
missing/behavioral flags. It performs no significance or analysis-cohort selection.
Use `preprocess/build_warp_zscore.py`; reusable computation lives in the kernel.

## Frozen first variant

- Bipolar, 70–200 Hz continuous HGA via the existing per-run loader; cut at
  512 Hz and polyphase-resample to 128 Hz using the existing long-epoch helper.
- Extended source: stimulus-relative nominal `[-2,5.0] s`, 897 samples. This is
  a new masked source variant, not a change to historical 609-sample products.
  Record the epoch-zero rounding relative to the original native stimulus onset.
- Mask BAD/EDGE/run boundaries and subsequent Cue, including a conservative
  0.1 s source-polyphase halo. Preserve all stimulus IDs, even dropped epochs.
- Keep original pre-Cue `[-0.5,0)` baseline observations, exclude NOISY_BSL
  only from baseline, pool clean baseline trials/time per channel (sample SD).
  Retain the canonical-window/full-supported-window union outlier policy.
- Active tasks: onset=0, offset=1, response=2; 128 intervals per phase. Passive:
  onset=0, offset=1, no real response anchor. Include 1 real second before
  stimulus and .5 real seconds after terminal anchor with unit-slope flanks.
  Active grid `[-1,2.5]` has 449 samples; Passive `[-1,1.5]` has 321.
  Axis unit is **event_phase**, never Hz/seconds. Flank conversion is explicit.
- Minimum source segment is 2/128 s (two source sampling intervals); shorter,
  zero/negative or missing intervals are flagged, not stretched with epsilon.
  All channels in a trial share knots and inverse map. Invalid rows remain NaN.
- Compression uses one source-clock Kaiser FIR per trial, selected from its
  largest local compression: cutoff=.9 times the lowest output-source Nyquist,
  taps=2*ceil(10*compression)+1, beta=5. Require full finite filter support.
  Then linear reverse sampling, no extrapolation or NaN bridging; no Jacobian.
  This adaptive smoothing is recorded and is not evidence of removing RT effects.

## Inputs, artifacts and reader

Each subject/task yields two custom HDF5 files: supported source (power,
zscore, real-time axis, baseline, normalization moments and QC masks), and
warp (zscore, phase axis, native trial/event metadata, source/target knots,
inverse source coordinates, slopes, filter parameters and finite masks).
These are **not MNE Epochs files**. No `epoch(sig)` or `epoch(diff)` is emitted.

`trial_id` includes subject, original run entities and stimulus ordinal.
Native response/Cue identities are independently checked against the existing
core trial parser; wrong/missing responses remain unavailable. Source TSV
seconds and native samples are both retained. Other event positions use the
same map; outside-domain/missing/invalid statuses remain explicit. Passive
Resp markers are recorded but never interpreted as a real response anchor.

Read via `lexical_pipeline.preprocess.timewarp_io.read_warp_zscore(path,
channels=..., trial_ids=..., window=(0,2), expected_coordinate_id=...,
expected_sha256=...)`. Selection preserves requested identity order and rejects
unknown IDs, inconsistent units and unsupported windows. It does not select
behavior/significance or fill missing values. Later inference must distinguish
formal support, significance and descriptive extent, and define multiplicity.

## Commands

Pin imports to a clean committed kernel, without reinstalling the environment:

```bash
export PYTHONPATH=/absolute/kernel/worktree/src
python preprocess/build_warp_zscore.py prepare --run-root BIDS/results/RUN
python preprocess/build_warp_zscore.py build --run-root BIDS/results/RUN --subject D0028
python preprocess/build_warp_zscore.py validate --run-root BIDS/results/RUN
python preprocess/build_warp_zscore.py publish --run-root BIDS/results/RUN
```

`prepare --subjects ...` creates an explicit pilot subset. Every run freezes
config, cohort and code versions. Use the shipped Slurm launcher with RUN as
its sole argument and an appropriate 0-based array range; logs must use %A/%a.
Each subject builds three task pairs and validates before writing complete.json.
Partial failures are preserved; recovery uses a fresh run, never overwrites.

The independent validator checks every identity/map/finite mask, recomputes
normalization from actual baseline observations for all source samples, and
replays two most-supported channels per mapping-valid trial using a separate
convolution implementation. Numerical acceptance is not scientific efficacy.

`publish` requires whole-plan validation, verifies copies and unchanged sources,
and creates a new `BIDS/derivatives/epoch(bipolar)(warp)/phase128-v1` collection
without replacing any existing result. Products and logs remain dataset-local.
Source/warp links use product-relative paths so copied collections stay coherent.
Historical products and their provenance remain untouched.

Final source window adds 0.5 s beyond the first pilot to cover the anti-alias FIR support after the longest observed response plus the requested post-response flank. Native candidate response times and explicit pairing-failure reasons are retained; inverse_stimulus_seconds is independent of the rounded epoch origin.

Recording-edge recovery (JIA-286): a fixed long window extending beyond recording bounds no longer discards an otherwise supported trial. Reuse the production cutter on its available grid-aligned span, retain only full polyphase support, pad storage with NaN, and preserve initial drop reasons plus source_epoch_partial. D0137 Repeat exposed this case during full-cohort coverage validation.
