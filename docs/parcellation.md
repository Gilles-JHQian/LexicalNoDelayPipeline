# Midpoint Gaussian with a WM-majority gate

Use `roi_method="gaussian", white_matter_policy="majority50"` (CLI
`--white_matter_policy majority50`) with the existing FWHM3.5mm, 4-sigma,
consecutive-pair settings. Output processing is `gauss3p5mmwm50`.
The full-kernel white-matter fraction strictly greater than 0.5 produces ROI
`WM`, before the usual eligible-ROI thresholds. At exactly 0.5 or below,
WM never participates in ranking; Unknown and support/Intersection rules
retain their previous behavior. The denominator is never renormalized to gray
matter. Existing WM tissue definitions and coordinates are unchanged.

On WM rows, fraction/selected_roi/selected_label describe WM and label_fraction
its strongest fine label. Hemisphere follows that fine label. roi_votes,
winner_runnerup_margin and eligible_winner_fraction retain the strongest
eligible ROI diagnostics; they do not include WM candidates. Non-WM values
remain identical to the original Gaussian rule. Unknown still uses existing
semantics. JSON records the policy/threshold/comparison and new assignment ID.
No historical table or model is implicitly relabeled.

# Parcellation contracts and audit limitations (JIA-246)

## JIA-257 strict endpoint variant

Use `roi_method='strict'`, `ref='bipolar'`, `contact_method='gaussian'` (default),
FWHM 3.5 mm and 4-sigma support: processing **`strict3p5mm`**. Existing midpoint
`gauss3p5mm` and all historical defaults remain separate. `contact_method='center'`
produces `strictcenter`. Nondefault Gaussian truncation/pair policy has an explicit
longer entity, so different policies cannot overwrite the default variant.

1. Validate real endpoints, all acquisitions, units, physical shaft indices and
   stored midpoint using the existing Gaussian pair preparation. Classify each
   unique contact used by any source pair once, including endpoints of excluded
   gap pairs for a complete audit; this is not an inventory of unused contacts.
2. At each contact, sample the same continuous physical Gaussian. Sum weights in
   **GM / WM / other** and select the largest tissue class; a tie within 1e-12 of
   total weight is ambiguous. This is plurality, not a >50% or optimized tissue
   confidence threshold. Center mode uses one rounded voxel without edge clipping.
   GM is mapped cortical anatomy except Unknown, plus explicit aseg hippocampus,
   amygdala, thalamus, caudate, putamen, pallidum, accumbens and cerebellar cortex.
   Normal white-matter labels and CC subdivisions are WM. CSF, unknown, mixed
   brainstem/ventralDC, choroid plexus, hypointensities and unsupported labels are
   other. This conservative explicit tissue policy is recorded in the sidecar;
   the old sphere's broad eligible category is not assumed to mean gray matter.
3. For GM contacts, reuse pooled gross-ROI/hemisphere voting with >=20% support
   of the FULL kernel and the existing >80% runner-up Intersection gate. Non-GM
   labels cannot win a GM ROI, but remain in the denominator. WM contacts are WM;
   other/ambiguous contacts are Unknown. Unknown is never treated as white matter.
4. Keep GM-GM only when both resolve to the same gross ROI AND hemisphere. Keep
   GM-WM using the resolved GM endpoint. Different ROIs/hemispheres, GM-Unknown,
   Intersection, WM-WM and unresolved endpoints are excluded. Physical index gaps
   are excluded independently, even if their endpoint anatomy agrees. D0024/D0026
   remain included; neither signals nor epoch channel arrays are rewritten.

`strict_parcellation.assign_contacts(...)` owns built-in contact sampling and
assignment. `strict_parcellation.combine_pairs(pairs, contacts, pair_policy=...)`
is independent of the classifier and accepts alternate contact tables with
`name, tissue, roi, label, hemi, fraction`; tissue values are `gray_matter`,
`white_matter`, `other`, `ambiguous`. Names must be unique; all endpoints and
finite [0,1] fractions are required. Callers are responsible for documenting
alternate classifier provenance. `parcellation.main(..., contact_method=...)`
selects the built-in producer; no dynamic imports or dataset-specific science.

Outputs per subject: valid-only `*_aparc2009s.csv`, method JSON, `*_contacts.tsv`,
`*_pairdecisions.tsv` (all source pairs), and `*_excludedpairs.tsv`. Decisions
carry both endpoint assignments, tissue fractions, votes, relation, validity and
all exclusion reasons. Pair coordinates stay at the true midpoint. Pair `fraction`
is the minimum ROI support for same-ROI GM-GM, or the GM support for GM-WM;
it is not a combined-kernel probability. The representative fine label comes
from the GM endpoint, or the stronger endpoint for GM-GM with contact-name tie
break. Both fine labels remain available: same gross ROI does not imply equal
fine labels or downstream fine-label-derived groups (e.g. INS subregions).

```python
parcellation.main(..., ref='bipolar', roi_method='strict',
                  contact_method='gaussian', fwhm_mm=3.5,
                  output_root='/analysis/strict-trial/ND')
parcellation.load_parcellation('/analysis/strict-trial/ND', 'bipolar',
                              processing='strict3p5mm')
```

The tissue rule and inherited ROI thresholds are explicit trial choices. Numerical
validation does not certify the inherited ACPC/tkRAS registration discrepancy.

## JIA-257 trial: midpoint Gaussian, FWHM 3.5 mm

`roi_method='gaussian'` is an explicit alternative. The default FWHM is 3.5 mm,
sigma = FWHM / sqrt(8 ln 2) = 1.4863131505 mm. `truncate_sigma=4` gives a
5.9452526020 mm spherical support. Both parameters are recorded separately.
Sample weights exp(-distance_mm²/(2 sigma²)) at atlas voxel centers around the
continuous midpoint recomputed from true clean endpoints; do not round the
midpoint or scale the width with pair distance. The atlas header's tkRAS transform
sets physical distances, including anisotropic geometry. Sampling is a voxel-center
approximation, not partial-volume integration. Out-of-volume centers contribute
Unknown weight; the kernel is neither shifted nor clipped to an edge voxel.

Gaussian voting reuses the sphere's fine-to-gross map, hemisphere separation,
candidate exclusions and decision rules: support >=20% of ALL kernel weight;
runner-up >80% of the winner gives Intersection. WM/Unknown/hypointensity remain
in the denominator. Weighted threshold comparisons tolerate 1e-12 of total
weight for floating-point equality. These inherited thresholds are a controlled
first comparison, not independently optimized Gaussian thresholds.

For bipolar, `pair_policy='consecutive'` requires an authoritative pair sidecar
with physical `shaft`. `shaft.physical_pair_indices()` strips that exact prefix
from endpoint names; it never uses the display n1/n2 fields. RHT19--RHT110 on
RHT1 is consecutive (9--10). Missing shaft metadata, duplicate names, inconsistent
acquisitions/units, missing endpoints or midpoint disagreement >1e-9 mm fail
closed. Retain only absolute physical index difference 1. Existing signal files
are not rebuilt or filtered; this trial selects rows in its own parcellation.
An explicit `pair_policy='all'` remains available for sensitivity comparisons.
No whole-subject exclusion is applied to D0024/D0026.

The default variant is `proc-gauss3p5mm`: `gauss<W>mm` means FWHM W mm,
4-sigma truncation and consecutive physical pairs. Parameters remain explicit
in the JSON sidecar. `gaussian_processing()` retains expanded IDs for nondefault
truncation or pair policy, avoiding collisions. Earlier
`proc-gaussfwhm3p5mmtrunc4sigmaadjacent` tables remain readable by that exact ID;
the accepted JIA-257 trial also provides short-name aliases with unchanged CSVs.
`output_root` directs
all products to a separate BIDS-like root while reading inputs from `bids_root`:

```bash
python -m lexical_pipeline.preprocess.parcellation \
  --config /dataset/BIDS/code/dataset.toml --subject D0134 --ref bipolar \
  --roi_method gaussian --fwhm_mm 3.5 --truncate_sigma 4 \
  --pair_policy consecutive --output_root /analysis/gaussian-trial/ND
```

Each subject writes the usual `*_aparc2009s.csv`, a matching JSON method
sidecar and `*_excludedpairs.tsv`. CSV rows contain retained pairs only; excluded
rows retain endpoints, physical indices, distance and reason. Gaussian CSVs use
metres explicitly, carry `assignment_method=midpoint-gaussian-gross-v1`, parameters,
pooled ROI weights/fractions, selected and representative fine labels, runner-up
margin, WM/Unknown/eligible fractions and outside-atlas weight. Fractions describe
anatomical support, not signal contribution. The public reader accepts the exact
new processing ID; downstream users must pin both this root and processing ID.
Legacy sphere/center tables, defaults, epochs and frozen models are unchanged.

The inherited tkRAS versus ACPC sidecar discrepancy below remains unresolved:
this implementation verifies numeric geometry and midpoint consistency, not
independent anatomical registration. The JSON sidecar records that limitation.

`preprocess.parcellation.load_roi_mapping()` is the canonical mapping loader.
It rejects missing columns, empty cells and duplicate fine labels and ignores
CSV comments. `ROI_MAPPING_VERSION = "a2009s-gross-v2"` is recorded in newly
written CSVs as `mapping_version`; old CSVs are read unchanged. The public
`main()` and `load_parcellation()` defaults remain sphere / 3 mm.

## Anatomical mapping v2

- `S_temporal_sup` -> STS; `S_temporal_inf` -> ITS; `G_temporal_inf` -> ITG,
  symmetrically in both hemispheres. A sulcus must not be renamed as a gyrus.
- Current `Left/Right-Thalamus` names -> Thal; old Thalamus-Proper names remain
  explicit compatibility aliases. Pallidum and all five CC subdivisions are
  mapped. Remove nonexistent `ctx_*_G_occipital_inf` entries: the Destrieux
  label is `G_and_S_occipital_inf`, already mapped to iOccGs.
- Hemisphere is derived from atlas-label prefixes independently of gross-map
  coverage, including both `ctx_lh_` and `ctx-lh-` spellings. Midline labels
  intentionally remain unknown. The sphere keeps the chosen label's hemisphere
  for Unknown/Intersection, as before.
- Coarse decoding retains ITS as an individual temporal ROI. It drops bilateral
  pallidum and all CC aliases consistently, including historical raw names.

Anatomical authority: Destrieux et al. (2010), table of the 74 cortical regions:
https://surfer.nmr.mgh.harvard.edu/ftp/articles/2010/2010_-_Destrieux_et_al._-_NeuroImage.pdf
The packaged FreeSurferColorLUT names are regression checked, including bilateral
coverage and symmetry. Medial-wall/high-myelin special labels are not ordinary
cortical parcels and remain outside the gross map.

## Sphere gross-ROI selection (2026-10-21)

New sphere tables use assignment_method=sphere-gross-majority-v3. The 3mm entity
means RADIUS 3 mm (diameter 6 mm). On a 1 mm isotropic atlas, an interior sphere
contains 123 voxel centers satisfying dx²+dy²+dz² <= 9. The center is rounded to
a voxel as before; this is not a continuously centered or partial-volume sphere.

Pool fine atlas labels by (gross ROI, hemisphere), then choose the eligible group
with the most voxels. The center label has no priority. WM, Unknown and
hypointensity are excluded from candidates, but included in the denominator.
No eligible group, or a winning share <20% of ALL sphere voxels, yields Unknown.
A runner-up share strictly >80% of the winner yields Intersection; comparison
is now between distinct pooled groups, never raw fine-label ranks. Exact 80%
is retained, and a tie between eligible groups yields Intersection. Integer
count comparisons avoid threshold rounding errors. The previous >5% candidate
filter is redundant with the retained 20% final gate and is no longer needed.
A sphere without eligible anatomy now yields Unknown rather than falling back
to its excluded center label. This preserves exclusion by downstream WM/Unknown
gates while making the no-candidate outcome explicit.

fraction is the selected GROSS ROI share. selected_roi and selected_label retain
the winner even when final roi/label becomes Unknown or Intersection. A pure
winner's label is its most common constituent fine atlas label (ties use atlas
ID); center remains a diagnostic field. Downstream INS AIC/PIC splitting thus
uses that representative fine label plus coordinates, not the center label.
Raw 2nd/3rd label and fraction columns remain fine-label diagnostics only.
Explicit 2nd/3rd roi/roi hemi/roi fraction and roi_votes record the pooled ranking.
Hemisphere is never pooled across sides; deterministic gross ties use ROI/hemi
lexical order only for diagnostic winner metadata. New tables record radius_mm.

This replaces the legacy center-prioritized, fine-label fraction policy and fixes
the omission of a raw rank-1 competitor. Old saved CSVs and fitted models are not
implicitly relabelled; versioned generation and explicit migration are required.

## Remaining policies requiring separate scientific decisions

The bad-label list excludes Unknown, hypointensities and White-Matter. It is not
a grey-matter mask: ventricle/CSF/plexus/callosal labels can survive. A WM center
can be reassigned to nearby cortex. Fine decoding excludes four specific gross
ROI values, not all non-neural tissue. Do not interpret its no-WM gate as a
center-grey-matter criterion. Coarse dropping and anatomical labeling are
separate policies.

Bipolar sphere uses the stored midpoint plus its neighborhood. Opt-in center
mode now assigns only the stored midpoint voxel (assignment_method=center-voxel-v2).
Endpoint labels and midpoint consistency checks are retained as QC, but cannot
change ROI or hemisphere. WM remains WM; Unknown/hypointensity remains Unknown;
mix is always False. CAR keeps its single-contact rule. The prior center mode
used three-point consensus and could emit mixed ROI strings: historical files
and frozen models are not silently migrated. Regenerate center tables in an
explicit result root and pin assignment_method before reusing them for analysis.
Switching sphere to center changes the estimand; it is not a radius change. Native y=0 insula splitting in decoding
is a subject-space heuristic, not a registered common anatomical boundary.

Coordinates are interpreted as native FreeSurfer tkRAS; production sidecars
currently say ACPC, so the frame contract needs upstream reconciliation. A
successful replay validates implementation consistency, not physical placement.
The sphere uses rounded voxel centers and clips out-of-volume coordinates.
Non-1mm atlases are now rejected rather than treating voxel distances as mm;
noninteger radii are retained in output processing names rather than truncated.
All 99 audited 3 mm tables use 256^3 / 1 mm atlases and finite in-bounds metre
coordinates; these geometric risks are latent for that inventory. Multiple
acquisition coordinate tables currently agree in all six observed cases, but
`_load_electrodes()` still selects the first table and needs a consistency guard.

## Migration and downstream use

Do not apply a new map to old saved ROI columns implicitly. Stage full tables
with the corrected map, compare membership and input hashes, then migrate
consumers coherently. ROI-based statistics, ROI window summaries, and STG/STS
ablation fits need re-selection/re-estimation as applicable. A renamed figure
cannot repair a model fitted with the wrong excluded electrodes. Contact-level
signals/statistics that do not use ROI selection do not require blanket reruns.

The historical viewer exporter has a dataset-local copy of a2009s.csv; static
roi_atlas.json files also contain the old STS merge. Update those alongside any
published table migration. Figure-specific temporal lists and caches must include
ITS or explicitly document a restricted subset. Generic readers do not migrate
historical data; `mapping_version` is an explicit identifier, not an automatic
cache invalidation system. No production results are overwritten by this change.

Audit evidence is outside the repository in Avalon
`results/parcellation-audit/jia246-20261019/`, including original hashes, complete
legacy replay, proposed v2 tables, endpoint comparisons and synthetic failures.
