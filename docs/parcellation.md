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

## Existing policies requiring separate scientific decisions

Sphere is center-prioritized, not a pure majority vote. A non-excluded center
wins regardless of vote rank. If the center is excluded, the first acceptable
raw atlas label above 5% support is chosen; final support below 20% becomes
Unknown. Intersection compares only raw ranks 2 and 3 against 80% of the chosen
label's fraction. This omits a dominant rank-1 competitor when the chosen center
is not rank 1. Fractions are fine-label counts, not pooled gross-ROI support.
These thresholds and ranking behavior are unchanged in v2.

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
The sphere uses rounded voxel centers and voxel distances, clips out-of-volume
coordinates, and main truncates noninteger radius in output processing names.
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
