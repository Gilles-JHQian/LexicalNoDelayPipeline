## 2026-11-12 — Partial source support at recording edges

Recording-edge recovery (JIA-286): a fixed long window extending beyond recording bounds no longer discards an otherwise supported trial. Reuse the production cutter on its available grid-aligned span, retain only full polyphase support, pad storage with NaN, and preserve initial drop reasons plus source_epoch_partial. D0137 Repeat exposed this case during full-cohort coverage validation.

## 2026-11-12 — Source filter margin and pairing provenance (JIA-286)

Extend only the new source variant to [-2,5.0] (897 samples), retaining full
post-response FIR support for the longest valid observed trial. Preserve raw
candidate response times and exact pairing-failure reasons, reject reused cue
identity, and expose inverse coordinates relative to the native stimulus onset.
Pilot runtime snapshots remain unchanged. See docs/timewarp.md.

## 2026-11-12 — Event-warped HGA sources and reader (JIA-286)

Add reusable strict native-event binding, supported long HGA source adapter,
monotonic piecewise mappings, anti-alias reverse resampling, immutable HDF5
artifacts, explicit phase-coordinate reader and independent validator.
Reuse existing HGA/long epoch/baseline kernels; legacy producers unchanged.
See docs/timewarp.md; branch feat/jia-286-event-timewarp.

## 2026-11-07 — Optional coarse ROI unions (JIA-227)

Add validated, disjoint label grouping and an additive catalog grouping axis.
Fine membership, WM admission and legacy analysis IDs remain unchanged.
Branch feat/jia227-coarse-roi; see docs/roi_grouping.md.

## 2026-11-07 — Verified result archives (JIA-227)

Add result_archive.archive_tree for explicitly selected result directories: verify
an independent copy and unchanged source hashes, refuse open files/overwrites,
rename the original tree, preserve a compatibility alias, and record a resumable
receipt. Dataset drivers apply the existing storage guard before calling it.
No statistical implementation or frozen provenance is changed.

2026-11-06 follow-up: recognize embedded October validation certificates; resolve
the inherited 3mm/Gaussian metadata conflict with an explicit warning, and reject
new conflicting publications. Preserve both audit attempts and original results.

## 2026-11-06 — ROI stats catalog/schema (JIA-227)

Add immutable result inventory, explicit design/statistic identities, source hash
verification, exact duplicate aliases and a normalized complete-hypothesis table.
Historical pooled/incomplete runs remain traceable but are excluded by the reader.
No neural statistics change. See docs/roi_stats_catalog.md; branch feat/jia227-roi-catalog.

## 2026-11-05 — Prefer matching held-out row identities for cross targets (JIA-268)

- Branch `feat/jia268-sdr1-aligned-resolved`: add opt-in `row-aligned` target
  sampling, preserving all available held-out stimulus/occurrence identities
  before seeded same-class/random fallback without replacement. Reject duplicate
  IDs and conflicting labels; expose matching/fallback audit counts.
- Preserve independent/diagonal defaults and observed/null fitting. Requires
  downstream callers to retain row IDs through preparation and save audit fields.
  No change to historical results. See `ARCHITECTURE.md` generalization API.

## 2026-11-04 — Cross-task resolved and whole-window modes (JIA-268)

The existing shared multi-target engine accepts evaluation=resolved/windowed.
Resolved scores only identical relative windows with 1D per-target cluster-mass
inference; windowed fits all cropped channel x sample features with an empirical
one-sided tail. Both retain source-only preprocessing, independent target draws,
permutation-local imputation and full nulls. Optional observed source pattern
callback defaults to None; no pattern inference is implied. Drivers must check
absolute origins, channel identity and named-window support. Legacy generalized
defaults are unchanged. See docs/cross_task_decoding.md.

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

## 2026-11-01 — Gaussian WM-majority gate (JIA-227/JIA-257)

Add opt-in white_matter_policy="majority50" to midpoint Gaussian parcellation.
Full-kernel WM strictly >0.5 takes priority over eligible-ROI assignment; at
<=0.5 WM stays out of the existing 20% support / 80% competitor ranking.
Processing gauss3p5mmwm50 and assignment midpoint-gaussian-wmmajority-v1
isolate this policy. Fractions, kernel and physical-pair selection are unchanged;
WM rows expose total WM support and strongest WM fine label, while roi_votes
and eligible_winner_fraction retain the eligible-ROI evidence. Default methods
remain unchanged. Branch feat/jia227-wm-majority; see docs/parcellation.md.

## 2026-11-01 — Explicit direct Fisher combination (JIA-227)

`combine_roi(..., fisher_weighting="electrode_equal")` sums -2 log(p) over
all fixed ROI members for the observed and every synchronized permutation row.
Per-subject contributions become sums; larger implants supply more terms.
The default `subject_equal` and method1 are unchanged. Invalidity, coverage,
empirical tails and conservative ties remain shared. No chi-square inference.
The artifact config accepts only these explicit weighting identifiers.
Branch: feat/jia227-direct-fisher. See docs/roi_contrast.md.

## 2026-10-29 — Shared ROI artifact contract (JIA-227)

`stats.roi_contrast_io` defines the dataset-independent pooled/hemisphere schema,
required artifact layout and token/group/family identity checks. ND and UP drivers
share this contract; historical schemas remain readable without rewriting frozen
provenance. Existing Welch, ranks, ROI aggregation and BH are unchanged.

## 2026-10-27 — JIA-257 strict endpoint parcellation

Branch `feat/jia257-strict-endpoints`: assign each real contact with replaceable
Gaussian/center classification, then retain same-ROI/hemisphere GM-GM or GM-WM
using the GM endpoint. Default `strict3p5mm`; preserve adjacency filtering and
all old methods. Add explicit GM/WM/other tissue plurality and audit tables for
contacts/all pairs/exclusions. Custom contact tables feed the pure combination
API. Existing acquisition/endpoint/midpoint checks and Gaussian sampler/ROI vote
are reused. Synthetic tests cover tissue ambiguity, non-GM safety, symmetric pair
rules, alternate classifiers, all-excluded output and public-reader round trips.

## 2026-10-27 — JIA-257 short Gaussian label

Branch `fix/jia257-short-label`: shorten the default Gaussian processing entity
to `gauss3p5mm`; preserve full parameters in sidecars and distinct expanded names
for nondefault truncation/pair policy. No voting or pair-selection changes.
Existing long-name tables remain readable; the accepted trial gains short-name
aliases without rewriting its frozen output hashes. Fix missing-file guidance
so the compact Gaussian name is not mistaken for a sphere radius.

## 2026-10-27 — JIA-257 midpoint Gaussian parcellation

Branch `feat/jia257-midpoint-gaussian`: opt-in physical-mm Gaussian voting at
continuous true bipolar midpoints, FWHM 3.5 mm and separate 4-sigma truncation.
Reuse pooled gross ROI/hemisphere decisions and candidate exclusions; record
weighted support, excluded mass and method parameters. Select consecutive
physical contact indices from authoritative pair sidecars, with composite-name
validation and separate excluded-pair tables. Add staging output_root and
parameterized processing names. Legacy sphere/center behavior and production
signals/defaults remain unchanged. Kernel tests cover independent full-volume
sampling, anisotropic geometry, boundaries, pooled thresholds, physical gaps,
empty retained subjects and public output readers. Dataset drivers own batch
execution and the explicit trial cohort. See docs/parcellation.md.

## 2026-10-27 — JIA-84 epoch waveform backup retention

Branch `feat/jia84-epoch-retention`: monthly root-relative subtree exclusions
omit ND/UP raw and bandpass epoch waveforms while retaining other derivatives.
Selection is recorded in manifests/certificates and applied to source-change and
source-removal checks. Restore supports explicitly retained inventories only
after full hash validation; selected snapshots cannot replace the original root.
Historical cleanup is an explicitly authorized operation, not automatic pruning.

## 2026-10-24 — JIA-227 synchronized directional ROI contrast

Branch `feat/jia227-directional-roi-contrast`: public assigned-label Welch,
canonical token alignment/plans, conservative two-tail ranks and independent
ROI threshold-enrichment/Fisher-NPC statistics with fixed subject weights.
Preserve invalid/low-coverage ROI status and null draws; no legacy output changes.
UP driver owns source loading, manifests and raw/BH products. See docs/roi_contrast.md.

## 2026-10-22 — Signed fixed-W projection (JIA-174)

`project_trials(method="least_squares")` adds unconstrained, minimum-norm
coefficients for semi-NMF W≥0 / signed H, preserving the existing finite-channel
policy and diagnostics. Existing soft/hard/NNLS behavior is unchanged.

## 2026-10-21 — JIA-246 gross-ROI sphere plurality

Replace center-prioritized fine-label selection with pooled (gross ROI, hemisphere)
plurality, keeping WM/Unknown/hypointensity out of candidates and all voxels in
the denominator. Retain >=20% support and >80% runner-up Intersection threshold;
empty eligibility yields Unknown. Record sphere-gross-majority-v3, selected ROI,
representative fine label, pooled ranking and radius_mm. Raw fine ranks remain
QC fields. Radius is 3 mm (6 mm diameter); non-1mm geometry now fails explicitly
and decimal radius filenames no longer truncate. Center behavior is unchanged.
Historical tables/models require explicit regeneration; no implicit relabeling.
Branch fix/jia246-sphere-gross.

## 2026-10-21 — JIA-246 midpoint-only center assignment

User-requested center change: choose ROI and hemisphere from the stored bipolar
midpoint only; retain WM/Unknown and emit no mixed ROI. Preserve endpoint labels
and midpoint consistency as QC. Stamp center-voxel-v2 independently of anatomical
mapping version. CAR assignments and sphere behavior remain unchanged; existing
CSV/model files are not automatically relabelled. Branch fix/jia246-center-midpoint.

## 2026-10-21 — JIA-248 Delay activation compatibility

Add activation adapter preserving legacy baseline time padding while reusing repaired temporal inference without trial-count resampling. HGA normalization accepts explicit dataset response-error vocabulary; default behavior unchanged.

## 2026-10-19 — JIA-246 anatomical parcellation mapping audit

Separate inferior temporal sulcus ITS from STS; retain ITG for inferior temporal
gyrus. Complete current thalamus/pallidum/callosal aliases, remove nonexistent
inferior-occipital entries, derive hemisphere independently of mapping, validate
mapping rows, and stamp newly written tables with a2009s-gross-v2. Coarse decoding
drops bilateral pallidum/callosal aliases consistently and retains ITS. Legacy
sphere thresholds, coordinates and published tables are unchanged. See
docs/parcellation.md for migration and unresolved strategy limitations.

## 2026-10-18 — JIA-235 separate-direction mean inference

Opt-in `inference="separate-directions"` shares temporal transforms, token aggregation and all Welch evaluations; each sign has its own max-t null and plus-one p-values. Compatible H5 views explicitly identify signed inference; the absolute null remains a diagnostic. Independent SciPy replay, shared-computation count, reversed labels, missingness and H5 tests pass (19 mean tests). No production products regenerated by this commit.

## 2026-10-18 — JIA-7 exact error-response alias reduction

`fix/jia7-single-class-errors`: add opt-in `reduce_response_error_nuisance` to remove only a constant error lexical predictor with the same FIR support as Resp_err. Preserves fitted signal and main lexical contrasts; legacy assembly and other rank failures stay unchanged. Driver must invoke it for both observed and permuted designs. Tests recover known main coefficients for either single error class and reject unequal windows.

## 2026-10-18 — JIA-235 BH adjustment

Add validated single-family Benjamini–Hochberg API backed by SciPy; no production defaults or H5 changes. See docs/multiple_comparisons.md.

## 2026-10-18 — Shared computation for separate directional cluster tests

Topic `fix/jia213-directional-clusters`: add opt-in directional temporal inference and H5 audit/views. Both one-sided tests reuse support, maps and Welch trajectories; each has its own point ranks, maximum-cluster null and alpha. Existing two-sided/default outputs remain unchanged. No production rerun in this kernel change.

## 2026-10-18 — JIA-7 configurable rERP lexical anchors

Add opt-in anchor selection, onset/response lexical contrasts and frequency-anchor
placement to the existing event assembler. Defaults retain historical arrays.
`filter_trials(require_up=False)` permits an explicitly UP-free design.
`fit_rerp(solver="sparse_cholesky")` reuses the sparse FIR builder and preserves
simultaneous events; finite active support and Cholesky validity are required.
`design_vif_report(strict=True)` checks effective rank and active target columns;
legacy gate behavior remains available. Word/nonword reconstruction includes
Stim/Resp pairs. No default model, inference method or product is replaced.
See `docs/rerp_anchor_profiles.md`.

## 2026-10-18 — JIA-235 exact 125 ms sliding support

Rectangular windows now accept even sample counts. At 128 Hz, 16 samples
represent 125 ms of sample bins (117.1875 ms first-to-last sample separation).
Centers are exact support midpoints. For even kernels the full H5 mask `times`
axis shifts by half a sample, with original epoch `source_times` retained;
`window_times` and `support_seconds` remain authoritative. Odd/whole contracts
are unchanged. No interpolation, padding or support dilation is introduced.

## 2026-10-15 — JIA-213 share fixed temporal trial support

Extract `apply_temporal_trial_support` from temporal inference for reuse when
writing selected epochs or plotting traces. Formal-window excluded cells remain
missing throughout the axis; a missing outside sample in a retained trial masks
that whole channel/sample. Inference reuses the helper with unchanged behavior.
See docs/temporal_cluster.md.

## 2026-10-15 — JIA-213 preserve historical normalization support

Add `zscore_preserving_support` for repairing existing normalized products
without migrating their historical outlier policy. It preserves canonical
values/NaNs after strict identity and float32 value checks; only invalid
baseline channels and canonical infinities become newly NaN. Retained MAD0
deviations require review rather than silently applying a different detector.
QC separates raw normalization, historical source support and actual repairs.
See docs/hga_qc.md. Existing normalization defaults are unchanged.

## 2026-10-15 — JIA-213 replayable temporal inference and HGA QC

Add a shared two-sided, unequal-n temporal cluster-size test with fixed
label-blind support, recorded Monte Carlo maps, inclusive row-symmetric point
ranks and plus-one cluster p values. Same-sign clusters exclude background;
invalid draws remain conservative, and descriptive extent cannot alter formal
selection. Numerical centering preserves high-offset contrasts. Directional H5
views retain the five legacy root datasets and link a complete separate audit.

HGA normalization now checks channel identity and invalid baseline support;
zero-MAD outliers retain only exact median values. Opt-in strict-JSON QC records
support, reasons and baseline/input/output fingerprints while preserving default
returns and valid baseline scaling. Historical cluster wrappers remain intact.
See docs/hga_qc.md, docs/temporal_cluster.md and docs/temporal_cluster_io.md.

## 2026-10-15 — JIA-213/235 bounded staging cleanup retries

Retry fresh staging directory listings for transient NFS visibility after file
promotion, with at most 10 attempts one second apart. Cleanup only removes empty
directories; persistent files remain untouched and named in errors. Symlinks and
permission/I/O failures stop publication. Existing copy/hash verification and
frozen checkpoint releases are unchanged. See ops/storage_guard/MONTHLY.md.

## 2026-10-15 — JIA-213/235 verified checkpoint restore

Add a separate verified-snapshot restore command using the established storage
guard. It defaults to read-only planning, stages and hashes complete trees,
quarantines the original root (including extra files), and publishes through
no-replace rename or a quiescent NFS reservation with rollback evidence. Existing missing-only incident recovery is
unchanged. See ops/storage_guard/RESTORE.md for scope and metadata limitations.

## 2026-10-11 — JIA-227 window-response primitives

Add stats.window_response for finite whole-window trial means, subject t summaries
and Hotelling task-contrast inference. No dataset policy or existing defaults change.
See docs/window_response.md; UP/Avalon orchestration owns selection and FDR families.

## 2026-10-11 — JIA-224 baseline-only NOISY_BSL policy

`behavior` centralizes annotation parsing, task response validity and pre-Cue
baseline selection. Task masks and token counts retain NOISY_BSL-only trials;
independent response errors still exclude them. HGA z-score and TFR baseline
inference select clean references and require annotation metadata. rERP keeps
noisy-baseline task trials by default; legacy dropping requires an explicit
diagnostic flag. Cache policy is `noisy_bsl_precue_only_v2`.
Delay visualization uses its established error vocabulary via `response_errors`;
REP_MIS spoken-token payloads remain errors. See `docs/noisy_baseline_policy.md`.
No production products are regenerated.

## 2026-10-11 — JIA-94 optional behavioral subject policy

- Document the cross-workspace NOISY_BSL audit, Decision phase exceptions, and census provenance in `docs/behavioral_filter_audit.md`.
Added dataset/condition-specific opt-in subject exclusions, legacy-list union,
policy provenance and frozen-plan checks. Token counts and rERP trial selection
accept the policy; default cohorts and all trial-quality rules are unchanged.
Branch: `feat/jia94-behavior-subject-filter`. See `docs/subject_selection.md`.

## 2026-10-08 — Trial-distribution d′ for contrast NMF (JIA-174)

- Branch `feat/jia-174-dprime-split6-nmf`: add dataset-neutral sample moments
  and signed d′ with ddof=1, equal-class variance weighting and explicit NaN
  for undefined variance. Match JIA-215/216/217; no row L2 or Hedges correction.
- UP contrast drivers consume this API; existing permutation tests are unchanged.
  See `docs/dprime.md`. No generated results or environment reinstall.

## 2026-10-04 — Explicit input/output HGA phase windows (JIA-149)

- Branch `feat/jia-149-split-phase-windows`: add validated dataset-neutral
  statistical window mapping and output filtering; one extraction phase can
  supply multiple named tests. Legacy phase-to-window mappings retain order
  and identity; no change to permutation inference/defaults.
- UP driver consumes this optional mapping; no ND changes or generated results.

# Changelog

All notable changes to the `lexical_pipeline` kernel. Newest first.

## 2026-10-03 — TFR cluster significance kernel (JIA-195)

Branch `feat/tfr-cluster-significance` moves the NoDelay task-vs-baseline
frequency×time permutation-cluster call into `stats.tfr`. The API accepts
per-trial power TFRs, checks channel/frequency alignment, crops the requested
task window, and returns the within-channel corrected mask, pointwise p-values
and sampled time axis. It retains `ieeg`'s `ignore_adjacency=1` behavior and
retries a failed parallel call serially. A second failure now raises instead of
being silently saved as an empty significance mask. Dataset windows, output
paths and product schema stay in the driver; no production results are rewritten.

## 2026-09-28 — Verified recon identity, declared units and 3 mm defaults (JIA-158)

`fix/jia-158-preproc-health`: parcellation now resolves a per-dataset split-recon
override against the actual atlas, falling back only to an existing unsuffixed
`D{n}` directory. It never silently selects another A/B variant. The production
writer converts electrode coordinates using each matching BIDS coordsystem
sidecar's declared `m`/`mm` units, avoiding a 1000× error for millimetre
coordinates near the origin. The writer, CLI and reader default to the
historical 3 mm sphere method; `center` is still available explicitly.
No existing atlas, coordinates, parcellation CSV or downstream result was
rewritten. JIA-21's read-only audit found 14,902 existing `proc-3mm` rows
reproduce the header-based transform, not an uncorrected global 2 mm offset.

## 2026-09-22 — Bounded rERP extraction and optional group null audit (JIA-91)

`feat/rerp-bipolar`: `load_continuous_hg(n_jobs=...)` bounds extraction/resampling workers for Slurm; historical default stays -1. `sign_flip_cluster(return_null=True)` optionally returns the exact maximum-cluster null; default keys and statistics are unchanged. UP driver uses these for bipolar production and audit. No output files changed by this commit.

## 2026-09-22 — Preserve HGA cluster nulls without changing inference (JIA-149)

Branch `feat/jia-149-win3-p05`: optional `null_callback` on
`windowed_cluster_with_extent` captures all installed-ieeg maximum-cluster null
draws and permutation-statistic summaries for the window and optional extent
test. The audited adapter uses private function globals, with no installed
module mutation. Default callers and thresholds are unchanged. Serial seeded
regression matches upstream exactly at 0.1 and 0.05; saved draws reconstruct
the masks, and a threaded test verifies channel attribution. See
`docs/hga_permutation_audit.md` for retained data and multiplicity limits.

## 2026-09-17 — Opt-in last-phone onset alignment (JIA-151)

Branch `feat/lp-alignment`: add strict `load_last_phone_onsets` and generic
`cut_landmark_aligned_epochs`; keep `cut_up_aligned_epochs` as a compatibility
wrapper with unchanged rounding, padding and warn/drop behavior. New landmarks
fail on invalid mappings, event mismatches and boundary drops. Optional measured
WAV durations validate the audio bounds without coupling the kernel to a dataset.
`save_epochs_and_bands(save_baseline=False)` requires existing shared baselines
and never overwrites them. The default remains unchanged for existing drivers.
No generated results or production reruns are included.

## 2026-09-16 — Restore original MNE patterns (JIA-112)

Restore production pattern extraction to the pre-JIA-112 MNE contract:
`get_coef(..., "patterns_", inverse_transform=True)`. The temporary
score-normalized covariance implementation remains only as an archived
diagnostic helper. Keep the final class-wise, fold-local training mixup;
permutation draws still rebuild the raw fold and impute within shuffled
classes. Also keep the unchanged `max_iter` and the policy that observed
nonconvergence is fatal while permutation nonconvergence is retained and
audited.

## 2026-09-16 — Final restoration of class-wise mixup (JIA-112)

Correct the interpretation of the 2026-09-15 review decision: the requested
final state is the historical class-wise, fold-local training mixup, not the
temporary pooled D1 implementation. Observed fits impute from true-label class
donors; every label-permutation draw rebuilds the raw training fold and imputes
from that draw's shuffled classes before fitting. Apply the same rule to within,
legacy cross and shared multi-target generalization paths while retaining fixed
test noise, `Cov(X, score)/SD(score)` patterns, convergence auditing and all
estimator/inference parameters. The three pooled acceptance products are
superseded and must not be treated as the requested final acceptance.

## 2026-09-15 — Shared multi-target generalization (JIA-144)

Branch `feat/generalized-multi-test` adds `decoding.generalization`: fit each
full-source CV fold/train window once for observed and permutation models,
score multiple independently stratified target subsets, and retain diagonal
source-heldout CV. Unequal target trial counts no longer truncate training.
Stable task/fold seeds, replay indices, per-class counts, target coverage,
shared null convergence audit, fit counts and timings are returned without I/O.
The old positional API stays unchanged. New drivers must use a distinct
`independent-stratified-v1` output variant and preserve all null draws.
Validation covers exact separate/joint/order/replay equality, diagonal parity
including NaNs, fit counts, parallel null equality, small/rare classes, bounds,
label/channel validation and leakage rejection; existing D1 tests also apply.

## 2026-09-15 — Revert class-wise mixup trial (JIA-112)

User observation: restoring the original class-wise training mixup did not
appear to improve time-resolved pattern significance in acceptance review.
This is an observation, not an independently verified significance comparison.
Revert only the 2026-09-15 class-wise mixup change and return to the D1 pooled,
label-blind, fold-local imputation. Keep the score-normalized Haufe-style
pattern, signed permutation family, null convergence tolerance, and unchanged
iteration caps. Acceptance recomputation is limited to three time-resolved
decoding cells; cross-domain decoding is not rerun.

## 2026-09-14 — Cross-decoder permutation convergence audit (JIA-112)

Extend the existing permutation-only convergence policy to direct whole-window,
resolved and temporal-generalization cross decoders. Observed fits still fail on
`ConvergenceWarning`; null fits are retained at the caller's unchanged iteration
cap and counted without per-fit warning floods. Optional audit returns preserve
the existing three-value APIs. Generalization counts one fitted null model per
train-time/permutation/fold rather than duplicating it across test times.

## 2026-09-14 — repository protocol cleanup (JIA-136)

Replace the temporary JIA-80-only agent note with the persistent kernel role and
cross-repository integration contract. Workspace-wide branch, worktree, non-FF
merge and Linear tracking rules now live in the parent and global AGENTS files.
During integration, retire JIA-80's pre-JIA-112 exact decoder regression because
JIA-112 intentionally changed imputation and pattern semantics; the current D1
suite remains the decoder regression authority.

## 2026-09-13 — Permutation-only convergence tolerance (JIA-132)

Keep observed decoding fits strict: a `ConvergenceWarning` still aborts the
cell. Label-permutation fits may reach the estimator iteration cap because they
only construct the empirical null; retain those draws at the requested
`max_iter`, suppress per-fit log flooding, and return a
`perm_nonconverged[permutation, window]` fold-count matrix for audit. The driver
saves that matrix beside `perm_accuracy`/`perm_pattern` and records the aggregate
count in the result H5. No estimator, iteration cap, CV, seed or inference
parameter changes.

## 2026-09-11 — Decoding D1 (JIA-112)

训练内缺失值以 pooled、label-blind feature mixup 填补，cross/within 共用同一实现和固定 test-noise seed。`patterns.score_pattern` 直接计算 Cov(X, score)/SD(score)，移除 affine offset 和任意 score scale；正方向为 class 1。所有窗口/电极共用 signed temporal-cluster max-mass null，不连接相反符号；拒绝以重叠 CV folds 做 sign-flip 推断。windowed API 返回 `perm_accuracy`/`perm_pattern` 供 driver 集中保存原始 null，标准产品不增加平行版本。收敛警告视为失败。

`parc_utils.decoding_channel_indices` 用真实 contact/pair 严格映射并保持顺序；`process_parc` 排除 WM/Unknown。driver 的 all-ROI 和 train guard 必须调用对应规则。行为筛选仍由 driver 决定，D1 不改变响应/NOISY_BSL 政策。

## 2026-09-08 — JIA-84 monthly verified snapshots (`feat/jia84-monthly-backup`)

- Slurm `/work` smoke 首次仅在测试目录清理时遇到 NFS `ENOTEMPTY`。测试清理加入
  有限重试；生产 staging 只删除空目录并对同类可见性延迟有限重试，不递归删除文件。
  旧 deterministic-scan 测试排除 mount-dependent atime，仍比较其余 metadata 与路径顺序。
- 接入原 storage-guard 的三个独立提交，保留已有 incident recovery CLI。
- 新增 `monthly.py` / `monthly.json`：三棵完整数据树按运行生成快照；新文件 staging +
  SHA-256 校验，未变文件重新校验后 hardlink 复用，更新保留旧版本，删除保留旧快照并报警。
- Source manifest 持久保存到 home；记录原始 metadata；只通过完整校验的 root 才发布。
  全局 flock 防重入；失败返回非零；逐 root 继续尝试；成功需 SUCCESS.json。
- 新增 frozen-release wrapper 和 Slurm scrontab 模板：每月 9 日 00:00 ET，首轮
  2026-09-09；common / coganlab / 2 CPU / 8 GB / 72 h。运行不依赖本机或会话。
- 30 个 storage 测试通过，含隔离目录完整 hash restore drill；三源只读 dry-run 通过。
- 不改变 kernel scientific API、driver、H5 协议、生产输入；无 editable install。
  本次交付 operational backup，跟踪 JIA-84；JIA-80 仅记录关联保障，不标记分析完成。
- 限制：/work 易失；首次快照仅代表当前可见树；不刷新时间戳；不自动清理历史/失败
   staging；运行时写入使 root 失败；未恢复历史 raw 损失，不提供 ACL/xattr 或原 uid/gid 回放。

## 2026-09-05 — fixed-network P1 preparation (`feat/nmf-component-decoding`, JIA-80)

Add name-validated NMF argmax groups, identity-aligned pseudo-population assembly,
joint phase/network QC, and exclusive atomic H5 publication. Windowed decoding
records its empirical null with an exact pre-feature numerical regression test.
The later JIA-112/JIA-132 API and convergence policy remain authoritative after
integration. ND driver depends on this feature; UP production inputs and jobs
are untouched.

## 2026-09-02 — split-sign NMF：把负半边留下来 (`feat/split-sign-nmf`)

`nmf.py` 原本只有两种负值处理，两种都是有损或有偏的：`truncate_negatives`
把负半边整个丢掉；`shift_to_nonneg` 加一个**全矩阵常数**，等于不管每一行自己的基线
就把所有行同量平移，还把「处在基线」变成一个成分必须去解释的正量
（JIA-86 明令禁止这种做法）。

新增 `split_sign_expand(V, block_slices=None) -> (V_split, split_slices, info)`：
把每个 block 拆成 `[clip(b,0), clip(-b,0)]` 两组非负特征，标准 NMF 照跑，
成分可以通过 `<block>_neg` 那组列描述低于基线的偏转。

* 两个半边**相邻**（`b1_pos, b1_neg, b2_pos, b2_neg, …`），不是「全部正」再「全部负」
  两个超级块 —— 这样逐 block 的 `H` 切片与 block 能量记账都不用改。
* 正负两部分是 `V` 元素的一个划分，所以 `‖split(V)‖_F == ‖V‖_F` **逐行精确成立**。
  这正是它作为 benchmark 的意义：**接在后面的 row-L2 看到的是该行完整的有符号能量**，
  而 `truncate_negatives` 之后的同一步归一化，归的是整流后残存的部分 ——
  这就是抑制主导行的残渣被放大到单位长度的机制。
  合成数据上：truncate 后行能量中位只剩 0.689，split-sign 是 1.000。
* `info` 逐 block 给 `positive_energy_share` / `negative_energy_share`。
* NaN **原样传给两个半边**，和 `truncate_negatives` 把 NaN 留在原地一样 ——
  两者都不是缺失值策略。带 NaN 的调用方必须先自己解决，否则同一个缺失格会被数两次。
  docstring 里点名了这一条。

代价：特征轴翻倍，一个成分要跨每个 block 的两组列去读。所以它是 benchmark，
不是默认主模型。

## 2026-09-02 — Semi-NMF 的 multi-start / model selection / bootstrap (`feat/semi-nmf-model-selection`)

`semi_nmf.py` 一直只有 `run_semi_nmf` 一个单次拟合。NMF 那边有整套
multistart + 选 k + bootstrap，Semi-NMF 没有，所以任何要在 signed 数据上扫 k 的分析
（JIA-86 的 lexical arm）都无从下手。

补三个函数，**逐字镜像 `nmf.py` 里对应的三个**（同样的参数、同样的返回结构、
同样的 metrics 键名），好让 driver 的 k sweep 与 `/model_selection` 写盘代码
在两种分解之间不用分支：

* `run_semi_nmf_multistart(V, k, *, n_init=20, random_state=42, **semi_kwargs)`
* `semi_nmf_bootstrap_stability(...)`
* `semi_nmf_model_selection(V, k_values, *, n_boot=0, subsample=0.8, **kw)`

因子归一化**复用** `nmf.normalize_nmf_factors`（按 `‖H_r‖` 除，除数恒正，
所以 `W ≥ 0` 与 `H` 的符号都保住），re-export 而不是复制，免得两边漂移。

### 和 NMF 相反：这里的 seed 稳定性是有信息量的

`nmf.py` 明确警告不要用 `stability_ari` 选 k —— `init='nndsvdar'` 是确定性 SVD 初始化，
换 seed 只在量优化器噪声，实测 `error_spread` 1e-16…1e-11、`stability_ari` 在
planted 与纯噪声上都读 1.000。Semi-NMF 用 k-means 初始化 W，换 seed 是真的换起点。

合成数据实测（planted 3 个 signed motif / N=300 / T=60，对照同尺寸纯高斯噪声，
`n_init=8`）：

```
k                 2      3      4      5
planted ARI    1.000  1.000  0.994  0.801
noise   ARI    0.891  0.397  0.313  0.242
planted spread  0.0   1.2e-14 2.1e-4 2.6e-3
```

`nmf_bootstrap_stability` 的同类指标也照样区分（planted ARI 0.692 / PAC 0.350
vs 噪声 0.137 / 0.758）。所以 Semi-NMF 这条线上**两个稳定性指标都能用**。
这个反转写进了模块 docstring，免得以后被当成疏漏「修正」成和 NMF 一致。

### 两处与 NMF 不同的记账

* **`error` 是绝对 Frobenius 残差** `‖V − WH‖_F`，和 `nmf.run_nmf_multistart`
  从 sklearn `reconstruction_err_` 读到的量同义 —— 这是对 `run_semi_nmf` 原生返回
  （相对残差）的刻意换算，原生量保留为 `error_relative`。不这样两条 arm 的
  `reconstruction_error` attr 会是两个不同的东西。
* **degenerate seed 不静默修复**：某个 seed 拟合出全零 H 行时，
  `normalize_nmf_factors` 无法缩放、它的 `argmax(W)` 分区也不可比。这类 seed 计入
  `degenerate_runs` 并排除出最优选择与 `labels_per_seed`；全部 seed 都 degenerate 才
  raise。会产生 degenerate 成分的 k 本身就是一个结论。

`explained_energy` 仍然单调爬升、**不能**用来选 k；`silhouette_cosine` 在原始
mixed-sign `V` 上算，描述的是 `argmax(W)` 分区而非分解本身。
## 2026-09-01 — JIA-84 purge inventory and missing-only storage guard (`fix/jia-84-storage-guard`)

`/cwork` purge 已造成 recon 与 NoDelay clean 数据缺失。本次新增一个与科学 kernel 隔离、
只依赖 Python stdlib 的 operational storage guard，负责三套 Lexical 数据树的完整清单、
`/work` secondary copy、审计与 missing-only 恢复。

### Added

- `ops/storage_guard`：原子 JSONL source-truth manifest、SHA-256 sidecar、staging 后发布、
  audit 与 restore primitives。原始 mode/uid/gid/atime/mtime/ctime 等 metadata 存在
  immutable manifest，不依赖 `/work` 副本的当前时间戳。
- `storage_guard.toml`：显式列出 ECoG_Recon、NoDelay BIDS 与 Uniqueness Point BIDS 的
  `/cwork` source 和 `/work/.../JIA-84-backup/data` target。
- `run_storage_guard.sbatch`：默认 dry-run；只有显式 `EXECUTE=1` 才复制 missing paths，
  随后 audit。wrapper 不安装 recurring schedule。

### Safety boundary

- 没有 delete、mirror 或 overwrite 路径；existing mismatch 只报 conflict。
- 没有实现或启用 metadata refresh/touch。新复制文件使用 copy-time metadata，原 metadata
  由 manifest 保存；任何后续 refresh 需要单独确认 DCC policy 并另行实现、review。
- `/work` 仍是 purgeable scratch，因此这里只称 secondary copy，不声明为 archival backup。

## 2026-08-18 — name components by which block their energy is in (`feat/block-profile-naming`)

`name_components_by_segment_energy`（现有的 `naming=crossphase`）按单一的
`Response/Stimulus` 能量比排序后顺序取名。它只读两个块，中间那个名字是**残余定义**的
——排第二的就叫 `intermediate`，从不要求它真的活在两者之间的那个块里。

新增的规则给每个名字**指定一个块**（`sensory`↔Stimulus、`intermediate`↔Delay、
`motor`↔Response），在「成分 × 名字」的块能量份额矩阵上用 Hungarian 求双射。每个名字
都是正面定义的，用满三个块，且**不依赖任何群体 template** —— 后者正是逐被试 refit 需要
的性质：用汇池 template 匹配出来的成分名，不能再拿去检验那个汇池 template 是否可迁移。

在 UP / NoDelay × car / bipolar **四个群体拟合上逐个复现存盘的 `component_names`**
（指派边距 1.63–1.85，满分 3；每个成分 84–99% 的能量落在单一块里），所以它对现有产物
是 no-op。

### Added

- `decomposition/nmf.py`
  - `BLOCK_OWNER` —— 名字与块的对应，一处定义。
  - `block_energy_shares()` —— 逐成分的块能量份额（块内 mean-square，行内归一化）。
    归一化是必须的：NMF 只定死 `W @ H`，不归一化就是在读尺度拆分而不是时间轮廓。
  - `name_components_by_block_profile()` —— 返回 `(names, margin, shares, blocks)`。
    `margin` 是最优指派与次优排列的总分差，即命名的置信度：接近 0 说明轮廓根本没定死
    名字，调用方应当如实报告而不是引用一个标签。缺块 raise，不做静默回退。

### Unchanged

`name_components_by_segment_energy` 一字未动，两个 driver 当前的 `naming=crossphase`
行为不变。让 driver 在写盘时改用新规则是单独一步。

## 2026-08-15 — halve peak memory when building the bipolar Raw (`fix/bipolar-memory`)

全量重建时暴露的问题，不是新引入的。50 个被试里 9 个在 64G 上 OOM
（UP D0086；NoDelay D0065 D0086 D0121 D0128 D0133 D0134 D0140 D0148），
而且**跑成功的里面也有峰值 60–63G 的**，离上限只差 1–3G——说明是实现本身的
内存曲线不行，不是个别被试太大。

### Fixed

- `save_bipolar_derivative`：原本 `data_list.append(...)` 逐对累积再
  `np.vstack`，`data_list` 与 vstack 结果会**同时**各持有一份完整输出，叠在源
  记录上面（216 道源 + 180 道 × 2 份 ≈ 576 道当量）。改为预分配 + 原地填充、
  每次只 `get_data` 两道：

  ```python
  data = np.empty((len(pairs), raw.n_times), dtype=np.float64)
  for row, (ch1, ch2) in enumerate(pairs):
      pair_data = raw.get_data(picks=[ch1, ch2])
      np.subtract(pair_data[0], pair_data[1], out=data[row])
  ```

  峰值降到 ≈398 道当量（**−31%**）。实测最差的 63.9G → 约 44G。
  数值与旧写法**逐位相同**（随机数据 `np.array_equal` 断言）。
- 顺带删掉 `if data_list:` 守卫——上面已在无配对时 raise，这是死代码。

### Notes

重跑后 8 个 OOM 被试里 7 个直接通过。剩下的 NoDelay **D0065**（5.9 GB EDF /
4 个 run）连 96G 都不够，单独用 256G 跑过。**这个被试以后重跑要记得给够内存。**
driver 侧 `run_bipolar.sh` 的 `--mem` 已从 64G 提到 96G。

## 2026-08-15 — shaft-aware bipolar re-referencing (`feat/shaft-aware-bipolar`)

适配 `/hpc/home/jq81/repos/seeg-preprocessing`（`shinanlin/seeg-preprocessing`，
commits `01fdfe8` / `999ae34`）的 shaft-aware 配对。上游那个文件本来就是本内核
`save_bipolar_derivative.py` 的下游演化版。**两个 driver 都要跟着改**（同名分支）。

### Added

- **`preprocess/shaft.py`** — 内核里唯一的触点名正则（`SHAFT_RE`）。此前三套并存：
  bipolar 的 `^(.+?)(\d+)$`、laplacian 的 `([a-zA-Z]+)(\d+)`、parcellation 的
  `^(.*?)(\d+)$`。提供 `parse_contact` / `group_by_prefix` / `coord_map_from_raw` /
  `reparse_composite` / `detect_planar` / `segment_shafts` / `linearity_metrics` /
  `bipolar_channel_name` / `build_bipolar_pairs` / `write_qc_reports` /
  `write_pair_sidecar` / `read_pair_sidecar`，以及 `BipolarGates`、`BipolarBuildResult`。
- **配对 sidecar**（产物协议变化）：
  `derivatives/bipolar/sub-<S>/ieeg/sub-<S>[_acq-<A>]_desc-bipolar_pairs.tsv` + `.json`，
  记录 bipolar 名 → 两个端点触点的权威映射，以及闸值与 `gates_version`。
- **QC 表**：`derivatives/qc/bipolar_pairing/sub-<S>_{segments,pairs,skipped,orphans,
  skipped_prefixes,reparse}.tsv`。
- `dataset.toml` 新增 `[preproc.bipolar]` 子表；`save_bipolar_derivative` 新增
  `--config` / `--dry_run` / `--source_pipeline` / `--qc_dir` 及各闸值 CLI。

### Changed

- 配对不再只看名字。流程是：按前缀分组 → 坐标引导的**复合前缀重解析** →
  **2D 栅格整组跳过** → 距离(20 mm)/转角(60°)/缺坐标**分段** → 段内相邻配对。
- `parcellation._assign_center` 的端点解析优先读 sidecar，回退才用正则；
  输出新增 `endpoint_source` 列。sidecar 与 `electrodes.tsv` 不一致 → raise。
- `epoching.set_laplacian_reference` 改用共享解析器（纯重构，见 Notes）。
- `save_bipolar_derivative` 无配对时 raise；删掉写死的 `--bids_root` 默认值；
  `dataset_description.json` 的 `GeneratedBy` 每次刷新并带 `Version`。

### Fixed

- **NaN 坐标绕过所有几何闸门。** `mne_bids/dig.py::_read_dig_bids` 在把 `x` 列转成
  float 之后才与字符串 `"n/a"` 比较，条件恒真，无定位触点带着 NaN 进 `ch_pos`。
  于是 `NaN > max_dist_mm` 恒为 False，上游的 `missing_coordinate` 分支是死代码。
  已落盘的证据：UP D0103 的 `D0103_A1-2`（辅助道，x/y/z 全 NaN）存在于 EDF 与
  `epoch(bipolar)`，但 parcellation 的 `.dropna()` 把它悄悄删掉——**信号里有、
  解剖里没有**。现在 `coord_map_from_raw` 在构造时就滤掉。
- 上游 `build_bipolar_pairs` 里全无坐标的段会让 `np.vstack` 抛
  `ValueError: need at least one array to concatenate`，而其自身的分段保证这种段存在。
- 此前无配对时 `raw` 不被替换，**未修改的单极数据被当作 `desc-bipolar` 存盘**且无报错。
- 米/毫米判定改为整个点云一次决定。上游逐 3-vector 判（`max|xyz| < 10`），
  会把靠近中线的真实毫米坐标（如 `(2,1,-3)` mm）误乘 1000。

### Notes

**这是真实的解剖学修正，不是重构。** 实测（复现旧算法，8 个已建 UP 被试的通道数
逐一对上：172/178/179/108/173/98/101/174）：

| | UP（22 被试） | NoDelay（28 被试） |
| -- | -- | -- |
| 旧配对数 | 2567 | 3250 |
| 新配对数 | **2555**（−12） | **3145**（−105） |

已落盘的错误通道举例：`D0130_LTH19-21`（`LTH1` 第 9 触点配 `LTH2` 第 1 触点，
**34.4 mm**）、`D0130_RHT17-21`（36.7 mm）、`D0024_LTG16-17`（栅格换行，**76.5 mm**）。

**复合前缀重解析是我们相对上游的增量。** 光靠分段修不好：按解析整数排序会让
`LTH1`/`LTH2` 交错（11..19, 21..29, 110..114, 210..213），`LTH1` 被 `LTH2` 从中间
劈开，分段只能砍掉错的、无法恢复合法的 `LTH19–LTH110`。坐标重解析后
`LTH`(PC1=0.624) → `LTH1`(PC1=1.000) + `LTH2`(PC1=1.000)，D0130 因此**新增** 4 个
物理正确的配对（`LTH19-110` 3.20 mm、`LTH29-210` 3.50 mm、`RHT17-111`、`RHT29-210`）。
命名沿用**朴素**解析，所以重解析只会新增配对，其余通道名逐字节不变。

**栅格用 `channels.tsv` 的 `type` 列识别，不用几何阈值。** `type == "ECOG"` 且
触点数 > 8 恰好选中 D0024 `LTG`(32)、D0026 `RTG`(24)/`RPG`(22) 三个真栅格，
排除 4 触点条状电极和全部深部电极（ECoG 间距中位数 9.55 mm vs sEEG 3.74 mm，无重叠）。
**代价**：D0026 从 41 个配对降到 **2** 个、D0024 从 21 降到 **9**——这两个被试
几乎全是栅格加坏道，bipolar 上基本不可用。`planar_allow` 白名单可随时放开。

**无坐标整根跳过**：UP D0103 `A`(2)；NoDelay D0026 `RPF`(2)、D0128 `LAI`(15)/
`RAI`(18)/`RTMAS`(10)。这些通道本来在 parcellation 里也会被 `.dropna()` 丢掉。

**EDF 16 字符溢出实测为 0**，最长标签恰好 16（`D0130_RHT114-210`、`D0144_LPLes11-12`、
`D0134_RTEMP11-13`）。曾以为 NoDelay D0134 会溢出——错了，`RSFMEG` 只有 10 个触点，
`RSFMEG10` 还是坏道，那个 17 字符的名字不可达。所以 `on_name_overflow` 默认 `raise`。

**`set_laplacian_reference` 的重构没有产物可回归验证**：两个 driver 的 `--ref` 都是
`choices=["car","bipolar"]`，磁盘上不存在 `epoch(lap)`/`epoch(wm)`。对裸触点名新旧
解析结果逐一相同；旧正则真正的问题是在 `D0024_LTA1` 上匹配出 `("D","0024")`，
把所有通道并成一根假 shaft。

**坏道信息仍未传进 bipolar derivative**（`channels.tsv` 全是 `status=good`），
所以 `rerp/io.py` 的 `drop_channels(bads)` 对 bipolar 是空操作、对 CAR 是真删。
这不是本次引入的，但重建后容易被算到这次头上，记在这里。

**未处理**：`consensus_roi` 产出的 en-dash 跨 ROI 名（如 `STG–MTG`）在
`decoding/parc_utils.COARSE_LOBE_MAP` 里没有条目，跨 ROI 的 bipolar 对会从所有
ROI 分析里静默消失。全量 bipolar 分析一定会踩，另开分支处理。

## 2026-08-09 — cross-bin shuffled UP landmark, for the UPShuffle null control (`feat/up-shuffle-alignment`)

Linear **JIA-44**. Pairs with the UP driver's branch of the same name, which does
the epoching and the runs (merge this first).

### Added

- `lexicon/up_alignment.py`: `load_up_bins`, `load_up_indices`,
  `shuffle_up_indices(stim_csv, *, seed)`, `read_up_offset_map(csv_path)`.
  `shuffle_up_indices` pairs the early-bin and late-bin tokens by one random
  bijection and exchanges their `uniqueness_point` indices, returning the new
  `token -> index` map plus a per-token audit record (`up_index_true`,
  `up_index_new`, `donor_token`).

### Changed

- `lexicon/up_alignment.py`: `load_up_offsets` takes a keyword-only `up_index`
  overriding the CSV's index per token. `up_index=None` is the existing path,
  byte-for-byte (asserted in the driver's generator).

### Notes

**Shuffling the index, not the offset in seconds, is what makes the null usable.**
The borrowed index is still resolved through the token's OWN forced-alignment
file, so the wrong landmark lands on one of that token's real phoneme onsets --
verified for all 80 UP tokens. Shuffling seconds directly would drop landmarks
mid-phoneme or outside the word, which is why the alternatives considered in
JIA-44 were rejected.

**A bijection, not sampling with replacement**, so each bin receives the other
bin's index pool exactly, with no resampling drift. Measured at `seed=0` on the
UP stimulus set: `early` gets `{4:3, 5:1, 6:5, 7:28, 8:2, 9:1}` and `late` gets
`{4:33, 5:5, 6:1, 7:1}` -- an exact exchange. Group landmark means swap (early
0.312 -> 0.566 s, late 0.587 -> 0.323 s), so the early/late separation goes from
+0.274 s to -0.242 s.

This is a CROSS-group exchange. `stats/permutation.within_group_permutation_indices`
permutes *inside* each block and would leave every index in its own bin -- the
docstring says so, because it is the obvious wrong thing to reuse.

`cut_up_aligned_epochs` is untouched: it consumes a `token -> offset` dict, so the
null is just a different dict. `read_up_offset_map` exists so a job can read a
frozen, committed map instead of recomputing -- the UP landmark used to be resolved
from the git working tree mid-run, and a branch checkout during a job silently
changed it (JIA-43 lost a run that way).

## 2026-08-07 — per-timepoint partial correlation with a permutation null (`feat/time-resolved-regression`)

### Added

- `stats/timeresolved.py`: `residual_maker`, `partial_corr_over_time`,
  `partial_corr_over_time_perm`, `group_t_curve`, `accumulate_group_t`. Given
  `(n_trials, n_times)` data and a per-trial behavioural scalar, returns the
  partial correlation between them at every time point, controlling for per-trial
  covariates, plus a permutation null shaped for a cluster test over time.
- `preprocess/long_epoch.py`: `relock_to_landmark`. Re-aligns each trial to its
  own landmark by an integer sample shift. Out-of-range samples are NaN, never 0,
  and the returned `coverage` says where the trial set is still complete.

### Notes

**Frisch-Waugh-Lovell is what makes this cheap, and it is exact.** The
residual-maker depends on neither the time point nor the permutation, so it is
built once and the whole `n_times x n_perm` grid of correlations becomes two
matrix products. Measured on the UP cohort at realistic scale (22 subjects x 3
components x 3 projection methods = 186 cells, B = 10000): **21.8 s total, 49 MB
peak**. The naive route — one small OLS per (time point, permutation) — is about
1.2e9 solves. This is a formulation difference, not an approximation: verified
against an independent full-OLS fit at 12 random time points, max |delta| =
5.6e-16.

The identity breaks under any regularization, a missing intercept, residualizing
only one side (that gives the semi-partial correlation), or mismatched row sets.
All four are asserted or refused rather than documented.

**The masked route exists because a time-varying valid set has no single
projection.** Blanking each trial after its own response, or gating on a
predictor that is zero for part of the window, makes the surviving trial set move
with `t`. That case goes through a closed-form partial correlation built from
masked second moments instead, which is a few times slower and agrees with the
fast route to 1.5e-15 when the mask is all-True.

**The permutation permutes once and recomputes the whole time course.** `Y` is
never touched, so each null curve inherits the observed curve's temporal
autocorrelation exactly (measured lag-1 autocorrelation of the null curves 0.951
on a smooth synthetic predictor) — which is what makes it a legal input to a
cluster-mass test. Permuting independently per time point would whiten the null
and make everything significant.

**`accumulate_group_t` exists for a memory reason with a correctness rider.**
Materializing `(n_subjects, n_perm, n_times)` costs about 1 GB at
22 x 10000 x 609; the group t needs only the sum and sum of squares across
subjects, both of which accumulate, so subjects are processed one at a time and
discarded (~97 MB). It **raises** if a subject is finite for some permutations
and not others at the same time point: the validity mask is a property of the
neural data, which permutation does not touch, so that pattern means the caller
has let the mask depend on the response.

`relock_to_landmark` refuses an off-grid `out_window`, matching
`cut_epochs_at_rate`. This was caught by the synthetic checks: a window edge that
is not a multiple of `1/fs` silently produced an axis whose last sample was
3.1 ms from where it was asked for, and nothing downstream could see it.

33 synthetic checks pass, covering the FWL identity against independent OLS, the
two routes against each other, NaN and time-varying masks, null centring and
uniformity under a true null (mean z = -0.0005, fraction p<0.05 = 0.055), the
streaming accumulator against a materialized stack (7.1e-15), and the relock
grid.

`ieeg.calc.stats.ridge_nd` is deliberately **not** used: it is absent from the
installed `ieeg` 0.7.0 (it exists only in a source checkout), its `alpha`
defaults to 1.0 and is added to unnormalized sums of squares, its `score='r2'`
returns the full-model R-squared rather than the partial one, and with two or
more features `score='corr'` gives the multiple correlation, not the partial
correlation of the term of interest.

## 2026-08-05 — cut long epochs from continuous high-gamma (`feat/long-onset-epoch`)

### Added

- `preprocess/long_epoch.py`: `cut_epochs_at_rate`, `condition_drop_table`,
  `expand_to_full_trials`, `assert_no_boundary_crossing`. Support for cutting a
  whole-trial window out of continuous HG (`rerp.io.load_continuous_hg`) instead
  of re-epoching, which would need Hilbert padding on both sides and — because
  `save_epochs_and_bands` writes with `overwrite=True` and does not encode the
  window in the filename — would overwrite the canonical products.
- `stats/hga.py`: `zscore_against_baseline(task, baseline, *, outlier_removal,
  outlier_window, ...)`. The canonical `rescale(mode='zscore')` +
  `trial_level_outlier_removal` block, lifted out of the driver's
  `time_perm_bands` so it can be reached without also running that script's
  unconditional 5000-permutation cluster test. `outlier_window=` restricts the
  outlier *statistics* to a sub-window (the mask still applies to the whole
  epoch), so a long product can inherit the canonical window's semantics rather
  than inventing its own.

### Notes

**`Epochs.resample` is input-length sensitive and it is not a small effect.**
The default is `method='fft', npad='auto'`, which picks its zero-pad length from
the input length; FFT resampling is global, so an unlucky pad leaks edge artifact
through the whole epoch. Scoring three nominally identical 4:1 decimations of one
subject's high-gamma against the canonical epochs on their shared window:

| `n_in` | `npad='auto'`, FFT | `npad=0` | polyphase |
|---|---|---|---|
| 2432 | r = 0.99975 | 0.99975 | 0.99975 |
| 2434 | r = 0.98702 | — | 0.99868 |
| 2436 | r = 0.99453 | 0.99975 | 0.99975 |

`cut_epochs_at_rate` therefore uses `method='polyphase'`, the correct tool for an
integer ratio. Every other reasonable decimation (`scipy.signal.decimate`,
`resample_poly`, a bare `[::4]` slice of an already-lowpassed envelope) agrees to
r = 0.99975. This was found the hard way: it presented as the new route failing
validation against the canonical one, and cost a round of wrong diagnoses (a
suspected anti-alias transition band at `pre_gamma_fs=512`, then a suspected
time-stretch) before the resampler itself was the answer.

Two further rules are enforced rather than documented, because both are silent
when wrong: the cut must be padded by `decim - 1` input samples for the output to
land on `tmin + k/fs_out` (3 samples is right at 512 Hz and wrong at 1024 Hz), and
the cut must happen at the native rate, not at `fs_out` — `events_from_annotations`
rounds each onset to the current sample grid, so cutting at 128 Hz would add
±3.9 ms of per-trial jitter versus ±0.24 ms on the canonical path.

`condition_drop_table` decodes the drop log rather than using `epochs.selection`,
which indexes the *full* event array (values up to 1413 for a 160-trial condition
in the UP dataset) and silently mis-joins when used as a trial index.

Validated on D0028 against the canonical `epoch(band)(power)` + `proc-baseline`
over their shared window `[−1.0, +1.4921875]`: per-channel r = 0.99975 (p5
0.99969) on the envelope; component traces across 3 projection methods × 3
components all at trial-averaged r ≥ 0.99977 with residual/signal ≤ 0.023 and
single-trial 5th-percentile r ≥ 0.9980; and the downstream timing readout
unchanged — median |Δduration| and |Δpeak latency| of 0.0 ms in all 9 cells, with
missingness identical. 26 synthetic checks cover the grid rule at four input
rates, both refusal paths, drop decoding, NaN re-expansion, splice detection, and
`zscore_against_baseline` reproducing the canonical block bit-for-bit
(max|Δ| = 0).

## 2026-08-05 — timing readout accepts an external reference level and scale (`feat/timing-external-reference`)

### Changed

- `stats/timing.py`: `threshold_duration` and `timing_readout` gain `reference=`
  and `reference_sd=`. When given they override the within-epoch
  `reference_window` estimate.

### Notes

The within-epoch reference silently fails whenever the pre-landmark segment is
not a resting period -- which is the normal case for an epoch locked to a
mid-trial landmark. Demonstrated on a synthetic square pulse riding on a
per-trial DC offset that only the pre-landmark samples carry: the within-epoch
reference returns the wrong width for two trials and **degenerate/NaN** for the
third (its threshold collapses onto the elevated reference), while an external
reference recovers the analytic 0.4 s width for all three.

This is not hypothetical for the UP dataset it was added for: the offset-locked
`Delay` epoch's pre-landmark samples are still inside the stimulus for the median
trial (token duration median 0.82 s), so a reference taken there measures the
stimulus response rather than a resting level. The separately recorded pre-Cue
baseline epoch gives an uncontaminated level on the same scale.

Backward compatible: without the new arguments the behaviour is unchanged
(12/12 regression checks pass, including the analytic square-pulse and triangle
widths, the degenerate-threshold guard, censoring, and `min_len` selection).

## 2026-08-04 — Hungarian component matching (`feat/nmf-component-matching`)

### Added

- `decomposition/matching.py`: `match_components`, `cosine_similarity_matrix`,
  `apply_assignment`, `similarity_null_pvalue`. Globally optimal one-to-one
  correspondence between two decompositions' temporal factors, for comparing a
  per-subject fit against a group template.

### Notes

- **Greedy matching is not just suboptimal here, it can be wrong.** Taking the
  best remaining pair each round lets one strong-but-wrong pairing force a later
  swap. Measured on a constructed 3x3 similarity matrix: greedy assigns
  `[0,1,2]` for a total of 1.900, Hungarian assigns `[1,0,2]` for 2.570. The
  greedy result is returned alongside and `greedy_agrees` is a free ambiguity
  diagnostic -- the two differ exactly when a subject's components are ambiguous.
- **Match the temporal factors, not the spatial ones.** Two subjects' loadings
  live on different electrodes and are not comparable at all; even restricted to
  shared rows, their agreement follows from temporal agreement rather than being
  independent evidence for it.
- **The assignment uses the full feature vector, never per block.** Per-block
  similarities are reported as a diagnostic (they localize where a subject
  diverges), but assigning per block would let different blocks choose different
  correspondences -- the exact ambiguity a concatenated design exists to remove.
- **A fixed similarity threshold is not defensible.** Any two smooth non-negative
  curves have a high cosine, and what counts as high depends on the number of
  rows in the fit. `similarity_null_pvalue` scores against a null and documents
  the resolution constraint: with B draws the smallest attainable p is 1/(B+1),
  so B=50 cannot clear BH at q=0.05 over 21 subjects whatever the data say.
- NMF is non-negative: no sign ambiguity, no sign flipping. After
  `normalize_nmf_factors` the H rows are unit-L2 so the cosine is an inner
  product; rows are renormalized defensively regardless.

Verified: 12/12 checks, including the constructed greedy-vs-Hungarian trap, a
pure-permutation recovery, the runner-up gap on near-degenerate components, and
the B=50 resolution bound.

## 2026-08-04 — fixed-basis single-trial projection, timing readout, within-group permutation (`feat/nmf-single-trial-timing`)

### Added

- `decomposition/projection.py`: `project_trials(X, W, method='soft'|'hard'|'nnls')`
  reads out what each component did on an individual trial with `W` held fixed —
  the transpose of what `NMF.transform` solves (`x(t) ≈ W h(t)` for a new time
  point, not `x_row ≈ w_row H` for a new electrode). Plus `row_l2_scale` (inverts
  `l2_normalize_rows(truncate_negatives(V_raw))` to recover the per-electrode
  amplitudes a row-normalized fit discarded), `component_purity` and
  `component_identifiability`.
  All NaN-aware: NaN is **missing, not zero**, and the weights are renormalized
  over the channels present on that trial. Verified the difference matters —
  zero-filling and renormalizing disagree by far more than tolerance on a trial
  with 25 % of channels NaN.
- `stats/timing.py`: `smooth_gaussian`, `contiguous_runs`, `reference_level`,
  `peak_metrics`, `threshold_duration`, `equivalent_width`, `decay_time`,
  `timing_readout`. All vectorized over arbitrary leading axes.
- `stats/permutation.py`: `within_group_permutation_indices`,
  `permutation_pvalue` (the `(r+1)/(B+1)` form, so it can never return exactly 0),
  `benjamini_hochberg`.

### Notes

1. **A degenerate threshold silently inverts the measurement, and the guard is
   not optional.** With `theta = ref + f·(peak − ref)`, a trace whose peak does
   not exceed its reference level collapses `theta` onto `ref`, and `y >= theta`
   is then True at *every* sample — so a flat trial is reported as the **longest
   possible** duration rather than as no response. `threshold_duration` returns a
   `degenerate` flag and NaN for those rows (and likewise where `mode='sd'` meets
   a collapsed scale). Found by the synthetic flat-trace control, not by
   inspection; a real dataset would have propagated it into a regression as a
   plausible-looking number.
2. **Missing is NaN, never 0.** "No suprathreshold segment" is a measurement
   failure, not a zero-length response. Coding it 0 puts a spike of exact zeros at
   the bottom of the predictor on precisely the lowest-SNR trials.
3. **Right-censoring is a returned value, not a footnote.** A run touching a
   window edge has a duration that is a lower bound; `censored_left/right` say so.
4. **The NNLS speed claim is ~9×, not "orders of magnitude".** Measured on the
   22-subject UP Repeat workload (3 × 40 960 solves, k=3, 78–184 channels): exact
   `2^k` active-set enumeration 0.25 s vs `scipy.optimize.nnls` 2.2 s, agreement
   ≤ 1.9e-15. `scipy.optimize.nnls` is compiled Lawson–Hanson, so the honest
   arguments for the enumeration are exactness, determinism under ties (strict
   `<` with a fixed subset order), and staying free across rerun multipliers.
   `nnls_backend='scipy'` keeps the reference solver reachable for cross-checks.
5. **No statsmodels dependency is introduced.** The trial-level LMM that consumes
   these outputs lives in the analysis repo: its formula is paradigm-specific, and
   the crossed subject × token fit needs statsmodels' `vc_formula` +
   constant-group workaround, which is a library limitation rather than
   mathematics. The kernel is installed `--no-deps`, so a missing import here
   fails mid-job rather than at install time.
6. Three private contiguous-run finders already exist (`decoding/decoder.py:452`,
   `rerp/sig.py:22`, `rerp/group.py:53`), all via `scipy.ndimage.label`. This
   branch does **not** migrate them onto `stats.timing.contiguous_runs` — that
   would change existing decoding/rERP outputs. Separate `chore/` if wanted.
   `rerp/readout.py::_latency_metrics` likewise stays put: it is bound to the
   rERP `evokeds` contract, and `stats.timing.peak_metrics` is the array-level
   equivalent, not a replacement.

### Downstream note

The UP analysis `code/post_analysis/nmf_concat_phase/` (analysis repo, branch
`feature/nmf-single-trial-timing`) imports all three modules — merge this first.

Verified: 52/52 checks, including 9 negative controls (empty-support NNLS branch,
zero-filling vs NaN-renormalization, time-varying NaN pattern, rank-deficient
basis, flat-trace degenerate threshold, collapsed-scale `sd` mode, p95 rule on a
brief pulse, `min_len` sliver at 50 vs 10 ms, `pick='longest'` vs `'peak'`), the
analytic square-pulse and triangle widths, and `row_l2_scale` reproducing the
shipped `X` from `V_raw` to 2.9e-08.

## 2026-08-01 — multi-start NMF + model selection + component naming (`feat/concat-phase-nmf`)

### Added

- `decomposition/nmf.py`: `l2_normalize_rows`, `positive_energy_fraction`,
  `normalize_nmf_factors`, `run_nmf_multistart`, `nmf_model_selection`,
  `nmf_bootstrap_stability`, `name_components_by_segment_energy`,
  `name_components_by_early_late`, `assign_leave_one_group_out`. All raw-numpy
  in / numpy + diagnostics dict out, no I/O.
- `preprocess/parcellation.py`: `load_parcellation` — the reader for the CSVs
  that module writes, replacing four hand-copied driver-side copies
  (`prepare_decoding_dataset_channelGroup.py:250`, `_match.py:183`,
  `_match_intersect.py:241`, `cross_decoding_generalized.py:137`).
  `processing=None` raises instead of globbing, and `name` uniqueness is
  asserted after concat.

### Changed

- `run_nmf` gains keyword-only `solver=` and `tol=`. Defaults reproduce the
  previously hardcoded `solver='mu'` and sklearn's own `tol=1e-4`; the
  keyword-only marker means no existing positional call can bind to them. All 8
  call sites across both drivers pass only `max_iter=`, and W/H are **bitwise
  identical** before/after.

### Notes

Two measured findings that change how k should be selected:

1. **`stability_ari` is uninformative and must not select k.** It varies only
   the seed, but `init='nndsvdar'` is a deterministic SVD initialization whose
   only random part fills the entries NNDSVD sets to zero, and `solver='cd'` is
   deterministic given its initialization. Measured `error_spread` is 1e-16 …
   1e-11 on synthetic *and* real data, and `stability_ari` reads **1.000 at
   every k** — on cleanly planted clusters, on the 27-subject cohort, and on
   pure random noise (0.832). A 0.168 gap cannot select k.
   `nmf_bootstrap_stability` resamples the *data* instead and separates the same
   two synthetic cases 1.000 vs 0.168 (PAC 0.000 vs 0.815). On the real cohort
   it peaks at k=3 (ari 0.989, PAC 0.013) where silhouette peaks at k=2.
2. **The reference pipeline's component naming is inverted, not merely
   fallback-prone.** Its `late` mask (`0.50 <= t <= 0.90`) is always empty under
   the `t < 0.5` crop, so it silently uses positional thirds; the sign
   convention then labels the early-heavy component last in the order. On an
   auditory onset transient it returns `'motor'` where the cross-block rule
   returns `'sensory'`. Both rules ship: `name_components_by_segment_energy` is
   the a-priori default, `name_components_by_early_late` reproduces the
   reference for comparison runs.

Verified: **18/18** checks (10 negative controls), including a bitwise
back-compatibility check on `run_nmf` and a negative control proving the new
`solver=` kwarg is actually wired through.

### Downstream note

Both BIDS drivers gain `decomposition/nmf_decomposition_concat_phase.py`, which
imports all of the above — push the kernel before/with them.

## 2026-07-25 — center-based ROI assignment (`feat/parcellation-center-roi`)

### Added
- **`preprocess.parcellation` `roi_method`** — chooses how an electrode's ROI is
  decided. `'center'` is the **new default**: sample the a2009s volume at the
  electrode location only, with no spherical neighborhood. This makes the kernel
  agree label-for-label with the standalone `reference/parcellation.py`
  (verified: 0/218 mismatches on D0092 `car`, comparing `center`, `roi`, `mix`
  and `hemi` against the reference module's own functions).

  Under `ref='bipolar'` "center" follows the reference exactly and is *three*
  point samples, not one: the two endpoint contacts are read from the `clean`
  derivative (`_split_bipolar_name` recovers `LTMS6`/`LTMS7` from
  `D0103_LTMS6-7`), labelled alongside the stored midpoint, and merged by the
  new public **`consensus_roi(labels, atlas_to_gross)`**. White matter, Unknown
  and hypointensity labels never win the ROI decision; two or more distinct
  tissue ROIs along the pair give a joined `"A–B"` ROI (en dash) with
  `mix=True`; all-WM gives `WM`, otherwise `Unknown`. The stored bipolar
  midpoint is checked against its endpoints to 1e-9 mm and the run fails loudly
  if they disagree (observed error on D0103: 1.1e-13 mm).
- Center mode adds the reference's `mix`, `contact_1`, `contact_1_label`,
  `contact_2`, `contact_2_label` columns.

### Changed
- `roi_method='sphere'` preserves the previous behavior **byte for byte**
  (re-ran D0092 at `--radius_mm 3.0`; output diffed clean against the committed
  `proc-3mm` CSV). It keeps `fraction` / `2nd`–`3rd label` / `'Intersection'`;
  center mode does not emit those, since there is no neighborhood to count.
- Output filenames now carry the method: `proc-center` vs `proc-<N>mm`.
  Downstream readers glob `derivatives/parcellation` by subject/ref **without**
  pinning `processing`, so a stale `proc-3mm` CSV left next to a new
  `proc-center` one silently doubles every row. Driver readers now pass
  `processing=` explicitly; clear old CSVs when switching methods.

### Notes
- This is a real anatomical change, not a refactor. On D0092 the ROI differs for
  **124/218 electrodes** between `sphere` (3 mm) and `center` — almost all of
  them contacts sitting in white matter or outside the parcellation that the
  sphere vote used to pull into a neighboring cortical ROI. Expect ROI channel
  counts to shrink, and re-run any decoding prep that consumed the old CSVs.
- `x`/`y`/`z` are still written in the units of the source `electrodes.tsv`
  (meters, in these datasets), unlike the reference, which normalizes to mm.
  `parc_utils`' AIC/PIC split only tests the sign of `y`, so it is unaffected.

## 2026-07-25 — sliceTCA grid search: resolve `initialization=None` (`fix/slicetca-grid-initialization`)

### Fixed
- **`decomposition.slice_tca.run_slice_tca_grid_search`** forwarded
  `initialization=None` verbatim into upstream's `decompose`. Upstream has no
  `None` branch — it compares the value against three string literals and raises
  `Exception('Undefined initialization, select one of : normal, uniform,
  uniform-positive')` otherwise (`slicetca/core/decompositions.py:166`) — so
  **every grid point died on the documented default**, roughly 20 s into the job.
  `run_slice_tca` had always resolved it (`slice_tca.py:311`); the grid path
  simply never did, which made `--grid_search` unusable end to end: ranks could
  only ever be passed explicitly, never selected by held-out loss.

  Now resolved in `gs_kwargs` with the same `'uniform-positive' if positive else
  'uniform'` rule, and the resolved string is recorded in `info['initialization']`
  so the driver's h5 carries the provenance. An explicitly-passed value is left
  untouched.

  Found by the first-ever real run of the trial-resolved sliceTCA driver
  (BIDS-1.2 Uniqueness_point, UP phase, `(316, 748, 161)` tensor). No effect on
  `run_slice_tca`, on already-saved results, or on any output path.

## 2026-07-25 — sliceTCA decomposition (`feat/slicetca`)

### Added
- **`decomposition.slice_tca`** — sliceTCA (Pellegrino, Stein & Cayco-Gajic, *Nat Neuro*
  2024) over the **Aaronearlerichardson fork** of `arthur-pe/slicetca`, pinned at
  `73c5561` (the fork is a PyTorch-Lightning rewrite; its README, `documentation.md`
  and `tests/` are stale — they document a `.fit()` method that no longer exists).
  `run_slice_tca(data, ranks, ...) -> (vectors, slices, info)` and
  `run_slice_tca_grid_search(data, max_ranks, ...) -> (loss_grid, seed_grid, info)`.
  `vectors[i]` is `(ranks[i], data.shape[i])`, `slices[i]` is `(ranks[i], *other axes)`;
  `ranks[i]` counts the components whose **leading vector** lives on axis `i`.

  This is the first decomposition in the kernel that models a **trial axis**: every
  other one factorizes a trial-averaged `(electrode, time)` matrix. `ranks=(0,R,0)` is
  exactly a rank-R factorization of the electrode-major unfolding, so the electrode-
  slicing family is the trial-resolved generalization of `nmf`/`semi_nmf`/`sca`, while
  the trial- and time-slicing families capture covariability a subspace cannot represent.

  Seven upstream hazards are handled inside the wrapper rather than left to callers:
  - **`mask=None` disables ALL masking**, including upstream's own block-CV split:
    `model.set_loss` only tests `mask is not None`, and the `None` branch's
    `loss_fn_no_mask` ignores its mask argument, so `val_loss` silently becomes
    `train_loss` and early stopping monitors a quantity that is not held out. We always
    synthesize `np.isfinite(data)` and pass an explicit tensor.
  - `Trainer` receives no `logger=` from upstream, so a `lightning_logs/` tree gets
    written into the CWD (= the BIDS root under sbatch `--chdir`). We force `logger=False`.
  - `min_iter` is BOTH `min_epochs` and the `EarlyStopping` patience; upstream's default
    of 10 stops on the first short plateau. Default raised to 200.
  - The block-CV buffer zones drop ~75% of entries from the training mask at upstream's
    `n_folds=5`; default raised to 10 (~50%).
  - `model.explained_variance` returns the UNEXPLAINED fraction and clamps `out>1` to
    `1/out`; masked R² (centered and uncentered), per-partition R² and leave-one-out
    per-component R² drops are computed here instead.
  - `get_components(detach=...)` has inverted semantics, so `numpy=True` is always used.
    `invariance()` forwards one `**kwargs` to two functions, one of which has no
    catch-all, so only the safe kwarg intersection is passed — and it is rejected
    outright under `positive=True`, where the linear transforms do not commute with the
    `torch.abs` positivity map.
  - `max_ranks` is INCLUSIVE upstream; that semantics is preserved and documented rather
    than silently normalized. An all-zero `min_ranks` grid is rejected (upstream raises
    `UnboundLocalError` at the all-zero point), and `processes_sample` is not exposed
    (upstream's "parallel" sample loop is a serial `map`). Reserved keywords that upstream
    already supplies to `decompose`/`Trainer` are rejected with an actionable message
    instead of an opaque duplicate-keyword `TypeError` from deep inside Lightning —
    `progress_bar` was a live instance of this (`decompose_mp` already passes it).
  - **The returned model is the LAST iterate, not the best.** Upstream sets
    `enable_checkpointing=False` and Lightning's `EarlyStopping` does not restore best
    weights, so with patience `min_iter` the fit stops `min_iter` epochs *after* the
    optimum and keeps the worse weights. Measured on a real (120, 60, 60) block with
    `positive=False`: at `learning_rate=5e-3` the returned model is ~7.7% worse than its
    own best epoch. Documented, and `info['losses']` is returned so callers can check for
    a rising tail. (The `positive=True` fit on the full (332, 795, 161) tensor was
    monotone-decreasing at the same rate, so this bites the unconstrained regime.)
  - **The unconstrained objective can diverge at the upstream default rate.** It is
    scale-degenerate; on that same block `learning_rate=3e-2` ends at `r2 = -38`. A
    diverged fit then killed `invariance` inside `torch.linalg.svd` with a misleading
    "input matrix contained non-finite values". The wrapper now checks the fitted factors
    are finite both before and after the invariance step and raises a message naming the
    real cause.
  - **A zero-rank family makes the normalizing L2 invariance objectives produce NaN on
    the FIRST step.** `construct_per_type` emits an all-zero tensor for a rank-0 family
    (its component list is a truthy 2-element list, but the rank loop never runs), and
    `orthogonality_component_type_wise` divides by `sqrt(sum(T**2))` per family — so
    0/0 → NaN → every parameter NaN after one optimizer step, surfacing later as that same
    opaque `LinAlgError`. Verified: `ranks=(2,2,0)` is NaN after one iteration at every
    learning rate, `ranks=(2,2,1)` is fine. This matters because the natural production
    setting `ranks=(3,3,0)` has a zero-rank family. `run_slice_tca` now rejects
    `invariance_L2 in {orthogonality, orthogonality_along_dim,
    l2_orthogonality_along_dim}` when any rank is 0 and points at `'L2'`, which is
    verified to preserve the reconstruction (components move by ~9.5 while R² is
    unchanged to 1e-10).
  - **Upstream's early-convergence break crashes when `progress_bar=False`.** Both
    `sgd_invariance` and `within_invariance` call `iterator.set_description(...)` on the
    convergence branch without guarding on `progress_bar`, and with `progress_bar=False`
    `iterator` is a plain `range` → `AttributeError`. We pass `min_std=0.0` so the branch
    is unreachable (std is never < 0); the cost is that the invariance loop always runs
    its full `invariance_max_iter`.

### Fixed
- `run_slice_tca` returned **live views** into the fitted model's parameters, not copies:
  `get_components(numpy=True)` ends in `Tensor.numpy()`, which shares storage. The
  `info['components_preinvariance']` "snapshot" therefore mutated in lockstep with the
  invariance step and always compared equal to the post-invariance components, making the
  "invariance preserves the reconstruction" property untestable (it read 0 == 0). Both the
  snapshot and the returned `vectors`/`slices` are now real copies.
  Data is cast to float32 (upstream inherits `data.dtype`, defaults the model to float64,
  and switches to a Poisson likelihood on integer input); size-1 axes are rejected
  (`_batch_loss` calls `.squeeze()`). All argument validation runs *before* the lazy
  import, so shape/rank mistakes are diagnosable outside the `slicetca_test` env.

### Dependencies
- `torch` + `lightning` + `numba` + `slicetca` are imported lazily and are NOT added to
  pyproject (ARCHITECTURE.md §install). They live only in the `slicetca_test` conda env
  (clone of `sca_test` + `lightning==2.6.5` + editable `slicetca` at `73c5561`).
  `numba` is a hard import-time dependency of `slicetca` that its `setup.py` does not
  declare: `slicetca/run/__init__.py` lists `'dtw'` in `__all__` without importing it,
  so `from .run import *` force-imports `slicetca.run.dtw` → `from numba import cuda`.
  The lazy import is therefore REQUIRED, not stylistic — `import slicetca` also drags in
  matplotlib and lightning.

## 2026-07-25 — unified windowed permutation engine (`feat/unify-windowed-permutation`)

### Added
- **`decoding.decoder.decode_windowed_permutation`** — one entry point shared by the
  whole-window and sliding-window drivers (whole-window = a single full-width window,
  `win_starts=[0]`, `window_samples=n_times`). It runs one observed CV pass and one
  label-permutation batch, then derives both kinds of significance from them:
  - **accuracy**: always permutation (whole-label shuffle + full-CV re-run). Global
    permutation p-value for any window count; 1-D time cluster (`permutation_cluster_1d`,
    forming p 0.05 / alpha 0.05 / one-tailed) when > 1 window.
  - **pattern**: `pattern_inference="permutation"` (default) reuses the **same** shuffled
    labels as accuracy, so the accuracy and pattern nulls come from the same re-fits — no
    second permutation pass — then channel×time cluster-corrects the cross-fold mean
    pattern. `pattern_inference="signflip"` falls back to the old cross-fold sign-flip
    test on the observed per-fold patterns.
  - Returns a dict (`accuracies`, `acc_p_value`, `acc_mask`/`acc_p_corrected` when > 1
    window, `pattern_obs`/`pattern_pvalue`/`pattern_mask` when `use_pattern`).
  Additive: `decode_cv`, `cv_accuracy_resolved` and the `sign_flip_*` family are
  unchanged, so both BIDS drivers keep working. The permutation label sequence
  (`RandomState(42).permutation(y)` × n) matches the drivers' previous accuracy null, so
  accuracy results reproduce the pre-refactor runs.

  Verified: engine whole-window accuracy folds == `decode_cv`; planted-signal pattern
  recovered under permutation; both pattern modes and the accuracy-only path produce the
  right keys/shapes.

## 2026-07-22 — permutation-based pattern significance (`feat/pattern-permutation-inference`)

### Added
- **Label-permutation + channel×time cluster inference for spatial patterns**, replacing
  the anti-conservative cross-fold sign-flip test at the method level while reusing the
  existing pipeline machinery (`sample_fold` feature-mixup NaN imputation, `clone`,
  `get_coef` Haufe extraction). All functions are additive:
  - `_cv_fold_patterns` — per-fold Haufe patterns; mirrors `decode_cv`'s observed pass
    (verified identical to `decode_cv(...).mean(0)`).
  - `cv_mean_pattern` — cross-fold mean observed pattern.
  - `wholewindow_pattern_null` — whole-window label-permutation null, shape `(P, C, T)`.
  - `cv_pattern_resolved` — per-window cv-mean pattern for one label vector (the
    time-resolved analogue of `cv_accuracy_resolved`).
  - `pattern_ct_cluster_correction` — channel×time cluster correction against the
    permutation null, **mass**-based (same convention as `permutation_cluster_1d` and the
    2-D `cross_decoder` test). Clusters form **along time only** — pooled cross-subject
    channels have no spatial adjacency — but the channel axis still enters FWER control
    through the global max-mass null. Two-tailed by default (pattern sign is arbitrary
    under H0).

  Why: label permutation tests the correct null (X ⟂ y) and re-runs the *whole* pipeline
  under it; the cross-fold sign-flip test treats overlapping CV folds as independent
  replicates (variance underestimated → inflated FPR) and had no channel×time FWER
  control.

### Known cost
- `pattern_ct_cluster_correction` is single-threaded and its cluster loop is O(n_clusters ×
  n_points): ≈10 s per window at C=1179, win=25, P=200, i.e. ≈26 min per 148-window
  time-resolved file on top of the permutation batch. Acceptable at current sizes; the
  obvious speed-up is `scipy.ndimage.sum_labels` instead of the per-label boolean mask.

## 2026-07-19

### Added
- **Sublexical acoustic/phonetic confound-audit toolkit** (`feat/stim-confound-audit`):
  - `lexicon.arpabet_features` — ARPAbet phone → articulatory feature vectors.
  - `lexicon.token_sets` — resolve the presented-vs-designed stimulus token set.
  - `stim.acoustics` — per-token log-mel / amplitude envelope on the neural analysis
    grid; file- vs speech-onset alignment.
  - `stim.confound` — token-permutation test of positional-marginal phonetic
    exchangeability (is a Word/Nonword contrast confounded by sublexical phonetics?).
- **rERP word/nonword reconstruction** (`feat/rerp-word-nonword`):
  `rerp.readout.word_nonword_kernels()` reconstructs the per-condition responses
  `anchor ∓ 0.5·lex` → `up_word` / `up_nonword` / `off_word` / `off_nonword`
  (anchor-level, same z units as continuous HG). Pure arithmetic on fitted kernels,
  so already-fitted cohorts can be backfilled without a refit.

### Changed
- **Generalized cross-decoding cluster test** (`fix/cross-decoding-cluster`):
  `decoding.cross_decoder.direct_cross_domain_generalized_permutation_scores` now uses a
  mass-based 2D cluster permutation test (`cluster_forming_p` → z-critical threshold;
  `cluster_alpha` on the cluster-mass p-value) instead of FDR/extent correction. Mass
  weighting stops a large blob of weakly-suprathreshold cells on the autocorrelated
  train×test grid from being flagged significant by area alone.

### Docs
- Added `ARCHITECTURE.md` — full technical reference for the library (module map +
  per-subpackage documentation of the preprocess → epoch → HGA/TFR →
  rERP/decoding/decomposition → stats flow).

### Downstream note
- The two driver repos (`Lexical_NoDelay_Code`, UP `uniqueness_point`) call the new
  `lexicon.token_sets` and `word_nonword_kernels` — push this kernel before/with them
  so the imports resolve on GitHub.
## 2026-10-15 — JIA-235 whole/sliding mean permutation tests

- Branch `feat/jia235-window-mean`: add reusable temporal means, equal-weight
  token aggregation, unequal-n two-sided Welch permutations and sliding max-|t|.
- Retain mappings, nulls, support and valid-unit counts; serialize directional
  HGA selection fields with explicit whole/sliding schemas. No legacy defaults
  or products change; dataset drivers must use isolated method-tagged outputs.
- Validate against SciPy Welch, direct/FFT means, frozen mappings, missing/empty
  cases, biphasic effects and a known-null simulation. See docs/window_mean.md.
- Driver roundtrip testing additionally exposed near-canceling variance moments;
  use a direct centered fallback and cover extreme-separation accuracy.
