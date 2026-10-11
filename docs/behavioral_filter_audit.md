> Historical pre-JIA-224 audit. Current policy is in [noisy_baseline_policy.md](noisy_baseline_policy.md).

# JIA-94: behavioral selection and NOISY_BSL audit

Audit date: 2026-10-11. Scope: current kernel master, UP uniqueness_point,
ND master and Avalon master; active entry points and their shared loaders.
This change adds subject selection, **not a change to trial-quality definitions**.
Historical notebooks/archives are evidence, not production entry points.

## Findings

| Pipeline | Current NOISY_BSL behavior | Decision implications |
|---|---|---|
| UP/ND canonical epoch extraction; UP long-onset extraction | Removes noisy **pre-Cue baseline** epochs. Task epochs retain these annotations/trials. | Missing baseline does not by itself mean missing task epoch. |
| UP/ND HGA activation (`time_perm_bands`); ND TFR activation | Uses upstream baseline rejection; no additional correct-only task-trial gate. | Baseline and task trial counts can differ by design. |
| UP/ND HGA lexicality (`time_perm_diff_stimType`, frozen lexicality runners) | Response-valid policy excludes union of RESP_ERR, EARLY_RESP, LATE_RESP; retains NOISY_BSL-only. | Current implementation no longer uses literal CORRECT membership. |
| UP other HGA contrasts | Reuse response_policy.filter_task_epochs; retain NOISY_BSL-only. | Subject eligibility applies to both tasks for condition contrasts. |
| ND condition and neighborhood contrasts | Optional `filter_correct=True` requires CORRECT and excludes NOISY_BSL; default False. ND neighborhoodNonword has no response-quality gate. | Check the submitted option, not just the function's existence. |
| UP regular/upBin decoding | CORRECT and not NOISY_BSL, except Decision Stimulus/UP/UPShuffle/LP, which retain all. | Decision Delay/Response are still filtered. |
| UP channelGroup decoding | Same strict mask except Decision Stimulus/Delay/UP/UPShuffle/LP. | Unlike regular builder, Delay is exempt. |
| UP match/intersect decoding | Same strict mask except Decision Stimulus/Delay/UP/LP. | UPShuffle is not an exception here. |
| ND regular/TFR decoding | Same strict mask except Decision Stimulus/UP. | TFR contains a second fallback mask with the same policy. |
| ND channelGroup/match/intersect decoding | Same strict mask except Decision Stimulus/Delay/UP. | Delay behavior differs from regular/TFR. |
| Token matching in both drivers | Kernel retained_trial_counts counts CORRECT and not NOISY_BSL. | A stricter token pool can affect a later builder even when its phase is exempt. UP now delegates to the existing kernel implementation. |
| Legacy NMF, concat, diff, dPCA, TCA in both drivers | CORRECT and not NOISY_BSL, except Decision Stimulus/UP. concat_all/concat_phase/SemiNMF/SCA reuse these loaders. | Decision Delay/Response are filtered. Multitask models use a common subject cohort. |
| ND fixed-NMF decoding (JIA-80) | Repeat CORRECT and not NOISY_BSL. | Existing fixed basis is retained; subject selection restricts projected trials/channels, not historical basis fitting. |
| Modern UP contrast-phase/direct-HGA NMF and ND dual-condition HGA NMF | Response-valid trial policy retains NOISY_BSL-only; downstream fits consume the matrix. | Rebuild the matrix for a new subject policy; old matrices fail provenance matching. |
| UP rERP fitting/null estimation | Kernel filter_trials defaults keep_noisy_baseline=False; production calls keep this default. | Even Decision's split-error model excludes NOISY_BSL. good_baseline_onsets independently needs clean baseline. Diagnostic drop/keep scripts intentionally compare both arms. |
| Avalon behavior table | mark_correctness tests CORRECT membership; get_task_df(correct_only=True) excludes NOISY-only. add_answer_column uses the same correctness tag to infer answer. | NOISY-only can be represented as Incorrect; answer inference requires separate scientific review. No relabeling in this task. |
| Avalon NMF source-HGA projection | Mirrors legacy NMF CORRECT / not NOISY_BSL and Decision Stimulus/UP exemption. | Old basis inputs do not undo trial selection or refit themselves. |
| Avalon NMF timing/features | Explicit correct/valid/all policies; `correct` is exact CORRECT and removes NOISY-only, `valid` retains it absent response errors. Baseline-relative amplitude additionally requires measurable clean baseline. | Inspect the requested correctness and baseline availability separately. |
| Avalon HGA plotter | Excludes RESP_ERR and LATE_RESP in its existing correct filter, retains NOISY-only; EARLY_RESP is not excluded there. | Semantic mismatch with the response-valid driver policy remains an audit finding. |
| UP phase0 matched-baseline diagnostic | Requires response-valid trials plus an available good pre-Cue baseline and matching/QC. | NOISY-only trials can be lost through baseline matching, unlike the main lexicality task policy. |

NOISY_BSL alone is not a response error. Do not add overlapping tag counts together.
An explicit `not NOISY_BSL` and a CORRECT-only predicate can produce the same
loss when the annotation contains NOISY_BSL instead of CORRECT. This audit does
not infer that every trial absent from Decision was removed by this flag:
raw missing events, incomplete-trial handling, epoch boundaries, trial identity
matching, RT/finite-data gates, token intersections and phase exceptions also matter.
The historical stride-3/index grouping assumption in behavioral consolidation
is a separate issue; it was not rewritten here.

## Census and evidence

The completed per-subject × task census is outside code repositories:
`/hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/results/behavioral-audits/jia94-bad-trial-census-20261010/subject_task_counts.csv`.
It includes tag overlaps and `noisy_only`, not just one summed bad-trial column.
Primary cohort is current CAR raw-epoch availability: UP 22, ND 27 subjects.
Six ND subjects have no clean events (D0121, D0128, D0133, D0134, D0140, D0142);
epoch metadata was used. ND D0137 already has 131/121/133 Decision/Repeat/Passive
trials before response filtering. UP D0147 and ND D0148 are recorded separately
outside the CAR epoch cohort. The census is not a claim about every downstream
phase's final sample size.

| Dataset | Decision response-error union | Repeat union | Passive union | Decision NOISY-only |
|---|---:|---:|---:|---:|
| UP | 994 / 3520 | 597 | 75 | 332 |
| ND | 1234 / 4499 | 715 | 121 | 157 |

Response-error union = RESP_ERR ∪ EARLY_RESP ∪ LATE_RESP. The NOISY-only column
is separate from that union.

## Subject switch and boundaries

See [subject_selection.md](subject_selection.md) for JSON schema and CLI preview.
`LEXPIPE_SUBJECT_POLICY` is the common opt-in switch. Dataset `*` excludes a
subject everywhere; Decision/Repeat/Passive exclusions are task-specific.
A required common-task model takes the union of exclusions across its tasks;
independent single-task analyses retain unaffected tasks. Existing legacy exclude
arguments are unioned with the new policy. No real exclusion is activated by this
change. Cohorts are discovered through each existing entry point, not rebuilt
from an unrelated subjects.txt.

Driver adapters cover behavioral table creation, canonical/long epoch selection,
HGA/TFR analysis, decoding builders and token matching, decomposition loaders,
and UP rERP fitting/null/group stages and diagnostics. Frozen HGA/rERP plans
record the policy and reject a changed policy; expected task/output counts follow
selection. Direct requests for excluded cells fail before analysis I/O. Batch
loops omit those cells; a fully excluded smoke task fails explicitly.

Avalon adapters cover behavior table loading/views, shared HGA and NMF source
loaders, timing table/trace builders, gate0, and the paper draft data cache.
Timing-derived cache/figure paths gain a policy-hash subdirectory; fixed basis
paths are unchanged. Trace cache readers reject different or missing policies
when a policy is enabled. NMF in-memory caches also reject a policy switch.
Use a new plotter/process after changing policies.

Selecting subjects from source data does **not** retroactively refit an existing
NMF basis, decoding model, group statistic or completed paper figure. Pure renderers
of precomputed aggregate results are not trial-selection steps: regenerate their
upstream products. For driver production runs use a new designated analysis/result
root and retain the policy JSON alongside the run. Do not resume an old run with a
new list. No production inputs/results were overwritten and no Slurm jobs were
submitted for this implementation.

## Source index

The paths below identify the audited implementation. Line numbers are a snapshot;
function names and the branch commits in JIA-94 are the durable references.

### kernel

- [src/lexical_pipeline/lexicon/token_sets.py](/hpc/home/jq81/repos/LexicalNoDelayPipeline/src/lexical_pipeline/lexicon/token_sets.py:55)
- [src/lexical_pipeline/rerp/design.py](/hpc/home/jq81/repos/LexicalNoDelayPipeline/src/lexical_pipeline/rerp/design.py:61)
- [src/lexical_pipeline/rerp/io.py](/hpc/home/jq81/repos/LexicalNoDelayPipeline/src/lexical_pipeline/rerp/io.py:29)

### up

- [decoding/prepare_decoding_dataset.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/decoding/prepare_decoding_dataset.py:88)
- [decoding/prepare_decoding_dataset_channelGroup.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/decoding/prepare_decoding_dataset_channelGroup.py:90)
- [decoding/prepare_decoding_dataset_match.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/decoding/prepare_decoding_dataset_match.py:91)
- [decoding/prepare_decoding_dataset_match_intersect.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/decoding/prepare_decoding_dataset_match_intersect.py:95)
- [decoding/prepare_decoding_dataset_upBin.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/decoding/prepare_decoding_dataset_upBin.py:82)
- [decomposition/dpca_decomposition.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/decomposition/dpca_decomposition.py:75)
- [decomposition/nmf_decomposition.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/decomposition/nmf_decomposition.py:60)
- [decomposition/nmf_decomposition_concat.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/decomposition/nmf_decomposition_concat.py:75)
- [decomposition/nmf_decomposition_diff.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/decomposition/nmf_decomposition_diff.py:60)
- [decomposition/tca_decomposition.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/decomposition/tca_decomposition.py:68)
- [hga_analysis/response_policy.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/hga_analysis/response_policy.py:14)
- [hga_analysis/run_lexicality_phase0.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/hga_analysis/run_lexicality_phase0.py:115)
- [hga_analysis/time_perm_bands.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/hga_analysis/time_perm_bands.py:245)
- [preprocess/extract_ieeg_epochs.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/preprocess/extract_ieeg_epochs.py:182)
- [preprocess/extract_long_onset_epochs.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/preprocess/extract_long_onset_epochs.py:86)
- [rerp/run_bipolar.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/rerp/run_bipolar.py:146)
- [rerp/validate_noisy_baseline.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.2_Uniqueness_point/BIDS/code/rerp/validate_noisy_baseline.py:1)

### nd

- [decoding/prepare_decoding_dataset.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/decoding/prepare_decoding_dataset.py:81)
- [decoding/prepare_decoding_dataset_channelGroup.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/decoding/prepare_decoding_dataset_channelGroup.py:82)
- [decoding/prepare_decoding_dataset_match.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/decoding/prepare_decoding_dataset_match.py:88)
- [decoding/prepare_decoding_dataset_match_intersect.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/decoding/prepare_decoding_dataset_match_intersect.py:92)
- [decoding/prepare_decoding_dataset_nmf.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/decoding/prepare_decoding_dataset_nmf.py:60)
- [decoding/prepare_tfr_decoding_dataset.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/decoding/prepare_tfr_decoding_dataset.py:97)
- [decomposition/dpca_decomposition.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/decomposition/dpca_decomposition.py:75)
- [decomposition/nmf_decomposition.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/decomposition/nmf_decomposition.py:60)
- [decomposition/nmf_decomposition_concat.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/decomposition/nmf_decomposition_concat.py:75)
- [decomposition/nmf_decomposition_diff.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/decomposition/nmf_decomposition_diff.py:60)
- [decomposition/nmf_hga_dual_condition.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/decomposition/nmf_hga_dual_condition.py:77)
- [decomposition/tca_decomposition.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/decomposition/tca_decomposition.py:68)
- [hga_analysis/response_policy.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/hga_analysis/response_policy.py:14)
- [hga_analysis/time_perm_bands.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/hga_analysis/time_perm_bands.py:241)
- [hga_analysis/time_perm_diff_condition.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/hga_analysis/time_perm_diff_condition.py:66)
- [hga_analysis/time_perm_diff_neighborhood.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/hga_analysis/time_perm_diff_neighborhood.py:65)
- [preprocess/extract_ieeg_epochs.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/preprocess/extract_ieeg_epochs.py:159)
- [tfr_analysis/tfr_perm.py](/cwork/jq81/cogan_lab_box/CoganLab/BIDS-1.0_LexicalDecRepNoDelay/BIDS/code/tfr_analysis/tfr_perm.py:22)

### viz

- [behavior/behav_plotter.py](/hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/code.worktrees/jia-184-master-integration/behavior/behav_plotter.py:2410)
- [post_analysis/nmf_concat_phase/build_trial_features.py](/hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/code.worktrees/jia-184-master-integration/post_analysis/nmf_concat_phase/build_trial_features.py:302)
- [post_analysis/nmf_concat_phase/nmf_timing/features.py](/hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/code.worktrees/jia-184-master-integration/post_analysis/nmf_concat_phase/nmf_timing/features.py:104)
- [post_analysis/nmf_concat_phase/nmf_timing/paths.py](/hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/code.worktrees/jia-184-master-integration/post_analysis/nmf_concat_phase/nmf_timing/paths.py:532)
- [post_analysis/nmf_concat_phase/nmf_timing/plotter.py](/hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/code.worktrees/jia-184-master-integration/post_analysis/nmf_concat_phase/nmf_timing/plotter.py:103)
- [post_analysis/nmf_concat_phase/nmf_timing/projection.py](/hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/code.worktrees/jia-184-master-integration/post_analysis/nmf_concat_phase/nmf_timing/projection.py:78)
- [post_analysis/nmf_concat_phase/nmf_timing/timecourse.py](/hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/code.worktrees/jia-184-master-integration/post_analysis/nmf_concat_phase/nmf_timing/timecourse.py:88)
- [post_analysis/nmf_concat_phase/nmf_timing/trials.py](/hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/code.worktrees/jia-184-master-integration/post_analysis/nmf_concat_phase/nmf_timing/trials.py:55)
- [post_analysis/nmf_concat_phase/plot_amplitude_figures.py](/hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/code.worktrees/jia-184-master-integration/post_analysis/nmf_concat_phase/plot_amplitude_figures.py:46)
- [post_analysis/nmf_concat_phase/validate_amplitude.py](/hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/code.worktrees/jia-184-master-integration/post_analysis/nmf_concat_phase/validate_amplitude.py:220)
- [post_analysis/nmf_hga_nodelay/render.py](/hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/code.worktrees/jia-184-master-integration/post_analysis/nmf_hga_nodelay/render.py:286)
- [viz/plotters/decomposition_plotter.py](/hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/code.worktrees/jia-184-master-integration/viz/plotters/decomposition_plotter.py:3545)
- [viz/plotters/hga_plotter.py](/hpc/home/jq81/cogan_lab/jq81/avalon/lexical_access/code.worktrees/jia-184-master-integration/viz/plotters/hga_plotter.py:634)

## Validation

41 focused checks passed: kernel policy API (9), UP driver/rERP plus existing HGA
response-policy regressions (22), ND adapters (4), Avalon behavior/NMF/cache (6).
The UP run emits 24 existing MNE filename warnings for FIF payloads with historical
`.h5` suffixes. All changed Python sources compile and `git diff --check` passes.
Tests use synthetic trials/temporary files; no production fit or Slurm rerun was
performed. Visualization changes are loading/cache adapters, not rendering changes.
