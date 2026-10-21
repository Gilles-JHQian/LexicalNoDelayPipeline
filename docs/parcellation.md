# Parcellation contracts and audit limitations (JIA-246)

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
