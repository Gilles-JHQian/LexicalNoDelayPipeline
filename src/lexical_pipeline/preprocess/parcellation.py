"""Assign each iEEG electrode an a2009s (Destrieux) atlas ROI.

ROI-assignment methods are available via ``roi_method``:

``'center'`` (explicit opt-in)
    Assign the sampled center voxel: contact location for CAR, stored pair
    midpoint for bipolar. Endpoint labels are retained only for localization QC;
    they never affect ROI or hemisphere. White matter stays WM and Unknown /
    hypointensity stays Unknown. No mixed ROI is emitted. New center tables carry
    assignment_method="center-voxel-v2" to distinguish historical three-point
    consensus tables, which must be regenerated explicitly.

``'sphere'`` (default: 3 mm)
    Pool fine labels by gross ROI and hemisphere within radius_mm, then choose
    the largest eligible share. Fractions use all sphere voxels. Minimum share
    is 20%; a runner-up >80% of the winner yields Intersection. WM/Unknown/
    hypointensity cannot compete. The center label is diagnostic only.

``'gaussian'`` (explicit opt-in, FWHM 3.5 mm)
    Weight atlas voxel centers by physical distance from the continuous contact
    location / true bipolar midpoint. Pool and decide with the sphere's gross
    ROI policy. Bipolar pairs require consecutive physical indices by default.

``'strict'`` (explicit opt-in)
    Classify actual contacts, then retain same-ROI/same-hemisphere GM pairs or
    GM-WM pairs using the GM endpoint. See strict_parcellation for the replaceable
    contact assignment interface; default contact_method is Gaussian 3.5 mm.

These methods write the same key columns -- ``center``, ``label``, ``roi``,
``hemi`` -- so ``decoding.parc_utils`` (which keys off ``roi`` and the a2009s
sub-label in ``label``) works unchanged either way. Outputs are separated on
disk by the BIDS ``processing`` entity: ``proc-center`` vs ``proc-<N>mm``.
"""

import argparse
import json
import logging
import re
import sys
import os
from pathlib import Path
from mne_bids import BIDSPath
import nibabel as nib
import numpy as np
import pandas as pd
from importlib.resources import files as _pkg_files

from lexical_pipeline import config as _config
from lexical_pipeline.preprocess import shaft

# Simple logging: everything INFO and above to stdout
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


ROI_MAPPING_VERSION = 'a2009s-gross-v2'
CENTER_ASSIGNMENT_METHOD = 'center-voxel-v2'
SPHERE_ASSIGNMENT_METHOD = 'sphere-gross-majority-v3'
GAUSSIAN_ASSIGNMENT_METHOD = 'midpoint-gaussian-gross-v1'
GAUSSIAN_WM_MAJORITY_METHOD = 'midpoint-gaussian-wmmajority-v1'


def load_roi_mapping(path=None):
    """Load the canonical fine-to-gross map, rejecting missing/duplicate rows.

    v2 separates inferior temporal sulcus (ITS) from superior temporal sulcus
    (STS), and recognizes current aseg thalamus/pallidum/callosal names.
    Existing parcellation CSVs are never relabelled by this loader.
    """
    path = path or (_pkg_files("lexical_pipeline.data") / "a2009s.csv")
    table = pd.read_csv(path, comment='#', dtype=str)
    required = ['atlas_label', 'gross_label']
    if not set(required).issubset(table.columns):
        raise ValueError(f"ROI mapping lacks required columns: {path}")
    if table[required].isna().any().any():
        raise ValueError(f"ROI mapping contains empty labels: {path}")
    for column in required:
        table[column] = table[column].str.strip()
        if table[column].eq('').any():
            raise ValueError(f"ROI mapping contains empty labels: {path}")
    if table['atlas_label'].duplicated().any():
        raise ValueError(f"ROI mapping contains duplicate atlas labels: {path}")
    return dict(zip(table['atlas_label'], table['gross_label']))


def load_parcellation(bids_root, reference, *, processing='3mm',
                      atlas='aparc2009s', subjects=None):
    """Read the parcellation CSVs this module writes, for one ROI method.

    Parameters
    ----------
    bids_root : str
    reference : str
        Referencing scheme, e.g. ``'car'`` -- this is the ``datatype`` folder.
    processing : str
        ROI method to pin: ``'center'``, ``'<N>mm'`` or ``'gauss3p5mm'``. Defaults to the
        historical ``'3mm'``; there is deliberately no ``None`` escape hatch.
    atlas : str
        File ``suffix``, default ``'aparc2009s'``.
    subjects : list[str] or None
        Restrict to these subject ids; ``None`` reads every subject found.

    Returns
    -------
    pd.DataFrame
        Concatenated rows, one per electrode. Columns depend on the ROI method;
        both emit ``subject, name, x, y, z, label, roi, hemi``. Coordinates are
        native subject space **in metres** (multiply by 1000 for mm).

    Raises
    ------
    ValueError
        If ``processing`` is None/empty, or if ``name`` is not unique after
        concatenation.
    FileNotFoundError
        If no CSVs match.

    Notes
    -----
    ``main()`` writes ``proc-center`` and ``proc-<N>mm`` side by side, so an
    unpinned glob would concatenate both and silently double every electrode.
    Pinning is a convention; the ``name``-uniqueness check below is the check
    that actually catches a stale file (and also catches two subjects sharing a
    contact name).

    This reader does not call ``process_parc`` -- ROI-scheme collapsing stays in
    the drivers' ``decoding/parc_utils.py``.
    """
    if not processing:
        raise ValueError(
            "processing must pin a ROI method ('center' or '<N>mm'); "
            "an unpinned read would concatenate proc-center with proc-<N>mm "
            "and silently double every electrode"
        )

    parc_path = BIDSPath(
        root=os.path.join(bids_root, 'derivatives', 'parcellation'),
        suffix=atlas,
        datatype=reference,
        processing=processing,
        extension='.csv',
        check=False,
    )
    files = list(parc_path.match())
    if subjects is not None:
        wanted = {str(s) for s in subjects}
        files = [f for f in files if f.subject in wanted]
    if not files:
        method_hint = ("--roi_method center" if processing == 'center' else
                       f"--roi_method sphere --radius_mm {processing[:-2]}"
                       if processing.endswith('mm') and not processing.startswith(('gauss', 'strict')) else
                       f"the matching processing={processing!r} method")
        raise FileNotFoundError(
            f"No parcellation CSVs for proc-{processing} under "
            f"{parc_path.root}/sub-*/{reference}/. Run preprocess/parcellation.py "
            f"with {method_hint}, or pass a method that exists on "
            f"disk (e.g. 3mm)."
        )

    parc = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    duplicated = parc['name'][parc['name'].duplicated()].unique()
    if len(duplicated):
        raise ValueError(
            f"Parcellation 'name' is not unique across {len(files)} file(s) for "
            f"proc-{processing}: {len(duplicated)} duplicate(s), e.g. "
            f"{sorted(duplicated)[:5]}. A stale parcellation file beside the "
            f"pinned one is the usual cause."
        )

    logger.info(
        f"Loaded {len(parc)} electrodes from {len(files)} proc-{processing} "
        f"parcellation file(s)"
    )
    return parc


def tkr_ras_to_voxel(tkr_ras_mm, image):
    """Convert FreeSurfer surface RAS (tkRAS, mm) to continuous voxel IJK.

    Uses the volume's own header transform ``inv(vox2ras_tkr)``, so it is exact
    for any FreeSurfer volume geometry (no hardcoded conform constants). Returns
    a length-3 float array of continuous voxel indices, in the volume's native
    (i, j, k) axis order; round before indexing.
    """
    tkr_ras_mm = np.asarray(tkr_ras_mm, dtype=float)
    if tkr_ras_mm.shape != (3,):
        raise ValueError(
            f"Expected one tkRAS coordinate with shape (3,), got {tkr_ras_mm.shape}"
        )
    homogeneous = np.r_[tkr_ras_mm, 1.0]
    return (np.linalg.inv(image.header.get_vox2ras_tkr()) @ homogeneous)[:3]


def _to_mm(xyz, units='auto'):
    """Convert a coordinate to millimetres using declared BIDS units.

    ``auto`` is retained only for direct legacy callers. Production main()
    always supplies the matching coordsystem.json units, avoiding an incorrect
    1000x conversion for small millimetre coordinates near the origin.
    """
    xyz = np.asarray(xyz, dtype=float)
    if units == 'm':
        return xyz * 1000.0
    if units == 'mm':
        return xyz
    if units != 'auto':
        raise ValueError(f"Unsupported iEEG coordinate units: {units!r}")
    return xyz * 1000.0 if np.max(np.abs(xyz)) < 10 else xyz


def _electrode_units(elec_path):
    """Read the coordsystem sidecar paired with one electrodes.tsv."""
    path = str(elec_path)
    if not path.endswith('_electrodes.tsv'):
        raise ValueError(f"Not an electrodes.tsv path: {path}")
    sidecar = path[:-len('_electrodes.tsv')] + '_coordsystem.json'
    with open(sidecar, encoding='utf-8') as handle:
        units = json.load(handle).get('iEEGCoordinateUnits')
    if units not in ('m', 'mm'):
        raise ValueError(f"Unsupported or missing iEEGCoordinateUnits in {sidecar}: {units!r}")
    return units


def _label_at(xyz_mm, atlas_img, atlas_data, id_to_name, what=''):
    """Atlas label name at one native tkRAS coordinate given in millimeters.

    Coordinates that round outside the volume are clipped to the nearest voxel
    (with a warning) rather than raising, matching the long-standing tolerance
    of this pipeline for contacts sitting just past the conform boundary.
    """
    ijk = np.rint(tkr_ras_to_voxel(xyz_mm, atlas_img)).astype(int)
    shape = np.asarray(atlas_data.shape)
    if np.any(ijk < 0) or np.any(ijk >= shape):
        logger.warning(
            f"{what}: coordinate {xyz_mm} maps outside atlas bounds (IJK={ijk}); "
            f"clipping to volume"
        )
        ijk = np.clip(ijk, 0, shape - 1)
    label_id = int(atlas_data[tuple(ijk)])
    return id_to_name.get(label_id, str(label_id)) if id_to_name else str(label_id)


def _strip_subject_prefix(name, subject):
    name = str(name)
    prefix = f"{subject}_"
    return name[len(prefix):] if name.startswith(prefix) else name


def _split_bipolar_name(name, subject):
    """Return the two monopolar contact names encoded by a bipolar channel name.

    ``save_bipolar_derivative`` names pairs ``<subject>_<shank><n1>-<n2>``
    (e.g. ``D0024_LTA1-2``), so the right-hand side is usually a bare contact
    index that must inherit the shank prefix from the left-hand side.
    """
    bare = _strip_subject_prefix(name, subject)
    if "-" not in bare:
        raise ValueError(f"Cannot identify bipolar contacts from {name!r}")
    left, right = bare.rsplit("-", 1)
    if right.isdigit():
        match = re.match(r"^(.*?)(\d+)$", left)
        if match is None:
            raise ValueError(f"Cannot identify bipolar contacts from {name!r}")
        return left, f"{match.group(1)}{right}"
    return left, right


def _gross_roi(label, atlas_to_gross):
    """Map one a2009s label to its gross ROI, dropping the ``(L)``/``(R)`` tag."""
    roi = atlas_to_gross.get(label, label)
    return roi.split("(")[0].strip() if "(" in roi else roi


def _roi_kind(roi, label):
    text = f"{roi} {label}".lower()
    if "white-matter" in text or roi == "WM":
        return "white_matter"
    if "unknown" in text or "hypointens" in text or roi in {"0", "Unknown"}:
        return "unknown"
    return "tissue"


def consensus_roi(labels, atlas_to_gross):
    """Legacy consensus helper; current center assignment passes one label only.

    ``labels`` must be in spatial order -- for a bipolar pair, Contact 1,
    midpoint, Contact 2 -- so cross-ROI names are deterministic. White matter,
    Unknown, and hypointensity labels do not participate in the anatomical ROI
    decision. One remaining tissue ROI is a pure assignment; multiple tissue
    ROIs are joined in spatial order and marked as mixed.
    """
    rois = [_gross_roi(label, atlas_to_gross) for label in labels]
    tissue = []
    for roi, label in zip(rois, labels):
        if _roi_kind(roi, label) == "tissue" and roi not in tissue:
            tissue.append(roi)

    if len(tissue) == 1:
        return tissue[0], False
    if len(tissue) > 1:
        return "–".join(tissue), True

    # Only White Matter and/or Unknown remain. White Matter is more
    # informative than Unknown when both occur.
    kinds = [_roi_kind(roi, label) for roi, label in zip(rois, labels)]
    if "white_matter" in kinds:
        return "WM", False
    return "Unknown", False


def _hemisphere(labels):
    """Hemisphere token from the a2009s label prefixes (``L`` / ``R``)."""
    hemis = set()
    for label in labels:
        lower = str(label).lower()
        if lower.startswith(("ctx_lh_", "ctx-lh-", "left-")):
            hemis.add("L")
        elif lower.startswith(("ctx_rh_", "ctx-rh-", "right-")):
            hemis.add("R")
    if len(hemis) == 1:
        return next(iter(hemis))
    return "Mixed" if len(hemis) > 1 else "unknown"


def _load_electrodes(bids_root, subject, description, *, validate_acquisitions=False):
    """Read one derivative's electrodes.tsv for a subject."""
    paths = BIDSPath(
        root=os.path.join(bids_root, 'derivatives', description),
        subject=subject,
        suffix='electrodes',
        extension='.tsv',
        datatype='ieeg'
    ).match()
    if not paths:
        raise FileNotFoundError(
            f"Electrodes.tsv not found for subject {subject} in derivatives/{description}"
        )
    if len(paths) > 1:
        logger.warning(
            f"Found {len(paths)} electrodes.tsv files in derivatives/{description} "
            f"for {subject}; using {paths[0]}"
        )
    table = pd.read_csv(paths[0], sep='\t')
    if validate_acquisitions:
        if table['name'].duplicated().any():
            raise ValueError(f'Duplicate electrode names in {paths[0]}')
        reference = table.set_index('name')[['x', 'y', 'z']].sort_index()
        reference = reference * {'m': 1000., 'mm': 1.}[_electrode_units(paths[0])]
        for other_path in paths[1:]:
            other = pd.read_csv(other_path, sep='\t')
            if other['name'].duplicated().any():
                raise ValueError(f'Duplicate electrode names in {other_path}')
            other = other.set_index('name')[['x', 'y', 'z']].sort_index()
            other = other * {'m': 1000., 'mm': 1.}[_electrode_units(other_path)]
            if not reference.index.equals(other.index) or not np.allclose(
                reference.to_numpy(), other.to_numpy(), rtol=0, atol=1e-9, equal_nan=True
            ):
                raise ValueError(f'Electrode acquisitions disagree: {paths[0]} vs {other_path}')
        if description == 'bipolar' and not np.isfinite(reference.to_numpy()).all():
            raise ValueError(f'Nonfinite electrode coordinates in {paths[0]}')
    return table.dropna(subset=['x', 'y', 'z']).reset_index(drop=True), paths


def _bipolar_endpoints(bids_root, subject, names):
    """Return ``({bipolar_name: (contact_1, contact_2)}, source)`` for a subject.

    Prefers the pair sidecar written by ``save_bipolar_derivative``, which records the
    mapping the pairing actually used. Falls back to parsing it back out of the channel
    name, which is how derivatives built before the sidecar existed have to be read.

    The fallback is only safe for ``<subject>_<shank><n1>-<n2>`` labels. A label shortened
    to fit EDF's 16-character limit -- especially one with a truncated prefix -- cannot be
    parsed back, so rather than guess we refuse and say what to do about it.
    """
    sidecar = shaft.read_pair_sidecar(bids_root, subject)
    if sidecar is not None:
        mapping = {
            str(r['name']): (str(r['contact_1']), str(r['contact_2']))
            for _, r in sidecar.iterrows()
        }
        missing = sorted(set(names) - set(mapping))
        extra = sorted(set(mapping) - set(names))
        if missing or extra:
            # A stale sidecar is worse than none: it would silently label the wrong
            # endpoints. Fail instead of falling back.
            raise ValueError(
                f"Bipolar pair sidecar for {subject} does not match its electrodes.tsv: "
                f"{len(missing)} channel(s) absent from the sidecar (e.g. {missing[:3]}), "
                f"{len(extra)} extra (e.g. {extra[:3]}). Rebuild derivatives/bipolar."
            )
        logger.info(f"Resolved {len(mapping)} bipolar endpoints from the pair sidecar")
        return mapping, 'sidecar'

    unparseable = [n for n in names if not str(n).startswith(f"{subject}_")]
    if unparseable:
        raise ValueError(
            f"No pair sidecar for {subject}, and {len(unparseable)} channel name(s) are "
            f"not in <subject>_<shank><n1>-<n2> form (e.g. {unparseable[:3]}), so their "
            f"endpoints cannot be recovered from the name. Rebuild derivatives/bipolar "
            f"to generate the sidecar."
        )
    logger.warning(
        f"No pair sidecar for {subject}; falling back to parsing endpoints out of "
        f"channel names. Rebuild derivatives/bipolar to remove this dependency."
    )
    return {str(n): _split_bipolar_name(str(n), subject) for n in names}, 'name_regex'


def _assign_center(
    elec_tsv, subject, bids_root, ref, atlas_img, atlas_data, id_to_name,
    atlas_to_gross, units='auto'
):
    """Assign ROIs by sampling the atlas at electrode locations only.

    For ``ref='car'`` this is a single center voxel per contact. For
    ``ref='bipolar'`` the two endpoint contacts are read from the ``clean``
    derivative for midpoint consistency and endpoint-label QC only. The stored
    midpoint alone determines ROI and hemisphere; no endpoint rescue or mixed
    assignment is applied.
    """
    contact_lookup = None
    endpoints = {}
    endpoint_source = ''
    if ref == 'bipolar':
        contacts, contact_paths = _load_electrodes(bids_root, subject, 'clean')
        contact_units = _electrode_units(contact_paths[0])
        contact_lookup = {
            _strip_subject_prefix(row['name'], subject): row
            for _, row in contacts.iterrows()
        }
        logger.info(
            f"Loaded {len(contact_lookup)} monopolar contacts for bipolar endpoints"
        )
        endpoints, endpoint_source = _bipolar_endpoints(
            bids_root, subject, [str(n) for n in elec_tsv['name']]
        )

    records = []
    midpoint_errors = []
    for idx, row in elec_tsv.iterrows():
        # Normalize once at input; everything below is in millimeters.
        xyz = _to_mm(np.array([row['x'], row['y'], row['z']], dtype=float), units)
        name = str(row['name'])

        if ref == 'bipolar':
            contact_1, contact_2 = endpoints[name]
            missing = [c for c in (contact_1, contact_2) if c not in contact_lookup]
            if missing:
                raise KeyError(
                    f"Missing endpoint contact(s) for {name}: {', '.join(missing)}"
                )
            row_1, row_2 = contact_lookup[contact_1], contact_lookup[contact_2]
            xyz_1 = _to_mm(np.array([row_1['x'], row_1['y'], row_1['z']], dtype=float), contact_units)
            xyz_2 = _to_mm(np.array([row_2['x'], row_2['y'], row_2['z']], dtype=float), contact_units)
            midpoint_errors.append(
                (float(np.max(np.abs((xyz_1 + xyz_2) / 2.0 - xyz))), name)
            )
            # Label the stored midpoint rather than the recomputed one: after
            # unit conversion the two can differ by ~1e-13 mm, and exactly at a
            # half-voxel boundary that irrelevant floating-point tail would
            # select the neighboring anatomical voxel.
            label_1 = _label_at(xyz_1, atlas_img, atlas_data, id_to_name, contact_1)
            center = _label_at(xyz, atlas_img, atlas_data, id_to_name, name)
            label_2 = _label_at(xyz_2, atlas_img, atlas_data, id_to_name, contact_2)
            # Spatial order is required for deterministic cross-ROI names.
            labels = [label_1, center, label_2]
        else:
            contact_1 = _strip_subject_prefix(name, subject)
            contact_2 = ''
            center = _label_at(xyz, atlas_img, atlas_data, id_to_name, name)
            label_1, label_2 = center, ''
            labels = [center]

        # Endpoint labels are QC only, even when the midpoint is WM/Unknown.
        roi, mix = consensus_roi([center], atlas_to_gross)
        hemi = _hemisphere([center])
        records.append({
            'center': center,
            # Keep the a2009s label in `label` so decoding.parc_utils can still
            # split the insula into AIC/PIC by sub-label substring.
            'label': center,
            'roi': roi,
            'mix': bool(mix),
            'assignment_method': CENTER_ASSIGNMENT_METHOD,
            'hemi': hemi,
            'contact_1': contact_1,
            'contact_1_label': label_1,
            'contact_2': contact_2,
            'contact_2_label': label_2,
            # Records how the endpoints were resolved, so a group analysis can assert
            # every subject agreed rather than silently mixing the two paths.
            'endpoint_source': endpoint_source,
        })
        logger.info(
            f"{name}: ijk_labels={labels}, roi={roi}, mix={mix}, hemi={hemi}"
        )

    if midpoint_errors:
        max_error, worst = max(midpoint_errors)
        logger.info(f"Maximum stored-vs-computed bipolar midpoint error: {max_error:.12g} mm")
        if max_error > 1e-9:
            raise ValueError(
                f"Stored bipolar coordinates disagree with their endpoint midpoints "
                f"(worst: {worst}, {max_error} mm)"
            )

    for column, values in pd.DataFrame(records, index=elec_tsv.index).items():
        elec_tsv[column] = values
    return elec_tsv


def _sphere_gross_vote(voxel_labels, id_to_name, atlas_to_gross, *, weights=None, white_matter_policy="exclude"):
    """Pool fine labels by (gross ROI, hemisphere), then rank eligible ROIs.

    All fractions use the entire sampled sphere as denominator. WM, Unknown
    and hypointensity do not compete. A missing eligible winner or support below
    20% yields Unknown; runner-up support >80% of the winner yields Intersection.
    The most common fine label inside the winner is retained for downstream
    sub-label readers. Ties are deterministic and never favor the center voxel.
    """
    if white_matter_policy not in ('exclude', 'majority50'):
        raise ValueError('Unknown white_matter_policy')
    weighted = weights is not None
    if not weighted and white_matter_policy != 'exclude':
        raise ValueError('WM majority policy requires Gaussian weighted voting')
    ids, inverse, counts = np.unique(voxel_labels, return_inverse=True, return_counts=True)
    if weighted:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != np.asarray(voxel_labels).shape or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError('Voting weights must be finite, nonnegative and match voxel labels')
        counts = np.bincount(inverse, weights=weights, minlength=len(ids))
    total = float(counts.sum()) if weighted else int(counts.sum())
    if not total:
        raise ValueError('Cannot assign an empty sphere')
    cast = float if weighted else int
    raw = sorted([(cast(n), int(i), id_to_name.get(int(i), str(int(i))))
                  for i, n in zip(ids, counts)], key=lambda x: (-x[0], x[1]))
    groups = {}
    for count, label_id, label in raw:
        roi = _gross_roi(label, atlas_to_gross)
        if _roi_kind(roi, label) != 'tissue':
            continue
        key = (roi, _hemisphere([label]))
        if key not in groups:
            groups[key] = dict(roi=roi, hemi=key[1], count=0,
                               label=label, label_count=count)
        groups[key]['count'] += count
    ranked = sorted(groups.values(), key=lambda g: (-g['count'], g['roi'], g['hemi']))
    for group in ranked:
        group['fraction'] = group['count'] / total
    winner = ranked[0] if ranked else None
    fraction = winner['fraction'] if winner else 0.0
    final_roi = winner['roi'] if winner else 'Unknown'
    final_label = winner['label'] if winner else 'Unknown'
    tolerance = 1e-12 * total if weighted else 0
    if winner is None or 5 * winner['count'] < total - tolerance:
        final_roi = final_label = 'Unknown'
    elif len(ranked) > 1 and 5 * ranked[1]['count'] > 4 * winner['count'] + tolerance:
        # The strongest other gross ROI is sufficient: every later competitor
        # has <= its count. Integer arithmetic makes the 80% boundary exact.
        final_roi = final_label = 'Intersection'
    result = dict(label=final_label, roi=final_roi,
                  hemi=winner['hemi'] if winner else 'unknown',
                  fraction=fraction,
                  selected_roi=winner['roi'] if winner else '',
                  selected_label=winner['label'] if winner else '',
                  label_fraction=winner['label_count'] / total if winner else 0.0,
                  sphere_voxels=total,
                  assignment_method=SPHERE_ASSIGNMENT_METHOD,
                  roi_votes=json.dumps(ranked, separators=(',', ':')))
    # Retain raw fine-label diagnostics for existing readers; they do not vote
    # independently in the decision. Explicit gross diagnostics are separate.
    for index, ordinal in [(1, '2nd'), (2, '3rd')]:
        result[ordinal + ' label'] = raw[index][2] if len(raw) > index else ''
        result[ordinal + ' fraction'] = raw[index][0] / total if len(raw) > index else 0.0
        result[ordinal + ' roi'] = ranked[index]['roi'] if len(ranked) > index else ''
        result[ordinal + ' roi hemi'] = ranked[index]['hemi'] if len(ranked) > index else ''
        result[ordinal + ' roi fraction'] = ranked[index]['fraction'] if len(ranked) > index else 0.0
    if weighted:
        for group in ranked:
            group['weight'] = group.pop('count')
            group['label_weight'] = group.pop('label_count')
        result.pop('sphere_voxels')
        excluded = {'white_matter': 0., 'unknown': 0.}
        for weight, _, label in raw:
            kind = _roi_kind(_gross_roi(label, atlas_to_gross), label)
            if kind in excluded:
                excluded[kind] += weight
        result.update(
            assignment_method=GAUSSIAN_ASSIGNMENT_METHOD,
            roi_votes=json.dumps(ranked, separators=(',', ':')),
            weight_sum=total, kernel_voxels=int(len(voxel_labels)),
            white_matter_fraction=excluded['white_matter']/total,
            unknown_fraction=excluded['unknown']/total,
            eligible_fraction=sum(g['weight'] for g in ranked)/total,
            winner_runnerup_margin=fraction-(ranked[1]['fraction'] if len(ranked)>1 else 0.),
        )
        if white_matter_policy == 'majority50':
            result.update(assignment_method=GAUSSIAN_WM_MAJORITY_METHOD,
                          white_matter_policy=white_matter_policy,
                          eligible_winner_fraction=fraction)
            if result['white_matter_fraction'] > .5:
                wm = [(weight, label) for weight, _, label in raw
                      if _roi_kind(_gross_roi(label, atlas_to_gross), label) == 'white_matter']
                weight, label = wm[0]  # deterministic strongest WM fine label
                result.update(roi='WM', label=label, hemi=_hemisphere([label]),
                              selected_roi='WM', selected_label=label,
                              fraction=result['white_matter_fraction'],
                              label_fraction=weight/total)
    return result


def gaussian_parameters(fwhm_mm=3.5, truncate_sigma=4.0):
    """Return sigma and truncation radius in mm, independently of pair spacing."""
    if not np.isfinite(fwhm_mm) or fwhm_mm <= 0 or not np.isfinite(truncate_sigma) or truncate_sigma <= 0:
        raise ValueError('Gaussian FWHM and truncate_sigma must be finite and positive')
    sigma = float(fwhm_mm / np.sqrt(8 * np.log(2)))
    return sigma, float(sigma * truncate_sigma)


def gaussian_processing(fwhm_mm=3.5, truncate_sigma=4.0, pair_policy='consecutive', white_matter_policy='exclude'):
    """Short Gaussian ID for 4-sigma/consecutive; explicit ID for other policies."""
    gaussian_parameters(fwhm_mm, truncate_sigma)
    if white_matter_policy not in ('exclude', 'majority50'):
        raise ValueError('Unknown white_matter_policy')
    suffix = 'wm50' if white_matter_policy == 'majority50' else ''
    if pair_policy not in ('consecutive', 'all'):
        raise ValueError(f'Unknown pair_policy: {pair_policy!r}')
    def token(value):
        return format(float(value), '.12g').replace('.', 'p').replace('-', 'm').replace('+', '')
    if float(truncate_sigma) == 4.0 and pair_policy == 'consecutive':
        return f'gauss{token(fwhm_mm)}mm' + suffix
    return (f'gaussfwhm{token(fwhm_mm)}mmtrunc{token(truncate_sigma)}sigma'
            + ('adjacent' if pair_policy == 'consecutive' else 'allpairs') + suffix)


def _prepare_gaussian_pairs(elec_tsv, bids_root, subject, units, pair_policy):
    """Validate true endpoints, then split retained / excluded physical pairs."""
    endpoints, source = _bipolar_endpoints(bids_root, subject, elec_tsv['name'])
    if source != 'sidecar':
        raise ValueError('Gaussian bipolar assignment requires an authoritative pair sidecar')
    pairs = shaft.read_pair_sidecar(bids_root, subject)
    if pairs['name'].duplicated().any():
        raise ValueError('Duplicate names in bipolar pair sidecar')
    pairs = pairs.set_index('name')
    contacts, paths = _load_electrodes(bids_root, subject, 'clean', validate_acquisitions=True)
    contact_units = _electrode_units(paths[0])
    contact_xyz = {
        _strip_subject_prefix(r['name'], subject): _to_mm(r[['x', 'y', 'z']].to_numpy(float), contact_units)
        for _, r in contacts.iterrows()
    }
    result = elec_tsv.copy()
    records = []
    for _, row in result.iterrows():
        name = row['name']; pair = pairs.loc[name]
        n1, n2 = shaft.physical_pair_indices(pair)
        c1, c2 = endpoints[name]
        if c1 not in contact_xyz or c2 not in contact_xyz:
            raise ValueError(f'Missing clean endpoints for {name}')
        a, b = contact_xyz[c1], contact_xyz[c2]
        if not np.isfinite([a, b]).all():
            raise ValueError(f'Nonfinite clean endpoints for {name}')
        midpoint = (a+b)/2
        stored = _to_mm(row[['x', 'y', 'z']].to_numpy(float), units)
        error = float(np.max(np.abs(stored-midpoint)))
        if error > 1e-9:
            raise ValueError(f'Stored midpoint differs from true endpoints: {name} ({error} mm)')
        gap = abs(n2-n1)
        records.append(dict(contact_1=c1, contact_2=c2, shaft=pair['shaft'],
                            physical_index_1=n1, physical_index_2=n2, physical_index_gap=gap,
                            pair_distance_mm=float(np.linalg.norm(a-b)),
                            midpoint_error_mm=error, endpoint_source='sidecar',
                            pair_policy=pair_policy, exclusion_reason='nonconsecutive_contacts'
                            if pair_policy == 'consecutive' and gap != 1 else '',
                            x=midpoint[0]/1000, y=midpoint[1]/1000, z=midpoint[2]/1000))
    for column, values in pd.DataFrame(records, index=result.index).items():
        result[column] = values
    keep = result['exclusion_reason'].eq('')
    return result.loc[keep].reset_index(drop=True), result.loc[~keep].reset_index(drop=True)


def _gaussian_samples(xyz_mm, atlas_img, atlas_data, fwhm_mm, truncate_sigma):
    """Sample a continuous, physical-mm Gaussian at atlas voxel centers.

    Evaluate a spherical 4-sigma support by default, with no center rounding or
    partial-volume integration. Outside-volume samples remain Unknown (ID 0)
    in the denominator instead of shifting or clipping the Gaussian center.
    """
    sigma, radius = gaussian_parameters(fwhm_mm, truncate_sigma)
    xyz = np.asarray(xyz_mm, dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError('Gaussian center must be a finite three-vector')
    transform = np.asarray(atlas_img.header.get_vox2ras_tkr(), dtype=float)
    inverse = np.linalg.inv(transform)
    center = (inverse @ np.r_[xyz, 1.])[:3]
    # Row norms bound each voxel-axis displacement even for an oblique affine.
    extent = radius * np.linalg.norm(inverse[:3, :3], axis=1)
    low = np.ceil(center-extent).astype(int)
    high = np.floor(center+extent).astype(int)
    shape = high-low+1
    if np.any(shape <= 0) or np.prod(shape, dtype=float) > 2e6:
        raise ValueError('Gaussian support is empty or exceeds 2 million candidate voxels')
    grid = np.indices(tuple(shape)).reshape(3, -1).T + low
    displacement = (grid-center) @ transform[:3, :3].T
    distance2 = np.einsum('ij,ij->i', displacement, displacement)
    inside_kernel = distance2 <= radius**2
    grid = grid[inside_kernel]; distance2 = distance2[inside_kernel]
    weights = np.exp(-distance2/(2*sigma*sigma))
    inside_atlas = ((grid >= 0) & (grid < atlas_data.shape)).all(axis=1)
    labels = np.zeros(len(grid), dtype=int)
    labels[inside_atlas] = atlas_data[tuple(grid[inside_atlas].T)].astype(int)
    return labels, weights, float(weights[~inside_atlas].sum())


def _assign_gaussian(elec_tsv, atlas_img, atlas_data, id_to_name, atlas_to_gross,
                     fwhm_mm=3.5, truncate_sigma=4.0, units='m', white_matter_policy='exclude'):
    sigma, radius = gaussian_parameters(fwhm_mm, truncate_sigma)
    records = []
    for _, row in elec_tsv.iterrows():
        xyz = _to_mm(row[['x', 'y', 'z']].to_numpy(float), units)
        labels, weights, outside = _gaussian_samples(xyz, atlas_img, atlas_data, fwhm_mm, truncate_sigma)
        result = _sphere_gross_vote(labels, id_to_name, atlas_to_gross, weights=weights,
                                    white_matter_policy=white_matter_policy)
        ijk = np.rint(tkr_ras_to_voxel(xyz, atlas_img)).astype(int)
        center_id = int(atlas_data[tuple(ijk)]) if ((ijk >= 0) & (ijk < atlas_data.shape)).all() else 0
        result.update(center=id_to_name.get(center_id, str(center_id)), fwhm_mm=float(fwhm_mm),
                      sigma_mm=sigma, truncate_sigma=float(truncate_sigma), truncation_radius_mm=radius,
                      outside_atlas_fraction=outside/result['weight_sum'], mix=False,
                      coordinate_units='m', coordinate_frame='FreeSurfer-tkRAS',
                      sampling='voxel-centers-continuous-midpoint',
                      normalization='all-kernel-weights-including-excluded-and-outside')
        records.append(result)
    # Keep the schema for subjects with no retained pairs.
    if not records:
        dummy = _sphere_gross_vote(np.array([0]), id_to_name, atlas_to_gross, weights=np.array([1.]),
                                   white_matter_policy=white_matter_policy)
        for column in list(dummy)+['center','fwhm_mm','sigma_mm','truncate_sigma','truncation_radius_mm',
                                    'outside_atlas_fraction','mix','coordinate_units','coordinate_frame',
                                    'sampling','normalization']:
            elec_tsv[column] = pd.Series(index=elec_tsv.index, dtype=object)
    else:
        for column, values in pd.DataFrame(records, index=elec_tsv.index).items():
            elec_tsv[column] = values
    return elec_tsv


def _assign_sphere(elec_tsv, atlas_img, atlas_data, id_to_name, atlas_to_gross,
                   radius_mm, units='auto'):
    """Assign the largest eligible gross-ROI share within a radius-mm sphere.

    Preserve rounded centers and boundary clipping. Voxel distances equal mm
    only for 1 mm isotropic atlases; reject other geometry instead of silently
    interpreting the documented radius in voxel units.
    """
    if not np.isfinite(radius_mm) or radius_mm <= 0:
        raise ValueError('Sphere radius_mm must be finite and positive')
    if not np.allclose(atlas_img.header.get_zooms()[:3], [1., 1., 1.], rtol=0, atol=1e-6):
        raise ValueError('Sphere assignment requires 1 mm isotropic atlas voxels')
    r_vox = int(np.ceil(radius_mm))
    records = []
    for _, row in elec_tsv.iterrows():
        ras = _to_mm(np.array([row['x'], row['y'], row['z']], dtype=float), units)
        if not np.isfinite(ras).all():
            raise ValueError(f"Nonfinite coordinates for {row['name']}")
        center = np.rint(tkr_ras_to_voxel(ras, atlas_img)).astype(int)
        center = np.clip(center, 0, np.array(atlas_data.shape) - 1)
        low = np.maximum(center - r_vox, 0)
        high = np.minimum(center + r_vox, np.array(atlas_data.shape) - 1)
        ii, jj, kk = np.mgrid[low[0]:high[0]+1, low[1]:high[1]+1, low[2]:high[2]+1]
        mask = ((ii-center[0])**2 + (jj-center[1])**2 + (kk-center[2])**2) <= radius_mm**2
        local = atlas_data[low[0]:high[0]+1, low[1]:high[1]+1, low[2]:high[2]+1]
        result = _sphere_gross_vote(local[mask].astype(int), id_to_name, atlas_to_gross)
        center_id = int(atlas_data[tuple(center)])
        result['center'] = id_to_name.get(center_id, str(center_id))
        result['radius_mm'] = float(radius_mm)
        records.append(result)
        logger.info(f"{row['name']}: center={result['center']}, selected={result['selected_roi']}, "
                    f"fraction={result['fraction']:.3f}, roi={result['roi']}")
    for column, values in pd.DataFrame(records, index=elec_tsv.index).items():
        elec_tsv[column] = values
    return elec_tsv


def main(
    bids_root: str = None,
    recon_dir: str = None,
    subject: str = None,
    ref: str = 'car',
    roi_method: str = 'sphere',
    radius_mm: float = 3.0,
    config: str = None,
    fwhm_mm: float = 3.5,
    truncate_sigma: float = 4.0,
    pair_policy: str = 'consecutive',
    output_root: str = None,
    contact_method: str = 'gaussian',
    white_matter_policy: str = 'exclude',
    **kwargs
):

    """Parcellate iEEG electrodes to atlas labels using the versioned
    coordinate pipeline.

    Parameters
    ----------
    bids_root : str
        Root of the BIDS dataset.
    recon_dir : str
        Root of the FreeSurfer / ECoG_Recon directory (per-subject mr/atlas).
    subject : str
        BIDS subject ID, e.g. "D0019".
    ref : {"car", "bipolar"}
        Reference type. This decides which BIDS derivatives folder we use
        to read the electrodes.tsv ("clean" for car, "bipolar" for bipolar).
    roi_method : {"center", "sphere", "gaussian", "strict"}
        How the ROI is decided. ``"center"`` (explicit opt-in) samples the atlas at
        the contact location (CAR) or stored midpoint (bipolar) only. Bipolar
        endpoint labels are retained for QC, not used to choose ROI/hemisphere.
        No mixed labels are generated; assignment_method is center-voxel-v2.
        ``"sphere"`` (default, 3 mm radius) pools and ranks gross-ROI shares.
    radius_mm : float
        Radius of the spherical neighborhood (in mm) for gross-ROI
        voting around each electrode. Only used when ``roi_method="sphere"``.
    fwhm_mm, truncate_sigma : float
        Gaussian full width at half maximum and spherical support in sigma.
    pair_policy : {"consecutive", "all"}
        Gaussian bipolar eligibility, using the authoritative physical shaft.
        Other methods retain their historical channel membership.
    output_root : str or None
        Separate BIDS-like staging root for outputs; inputs still use bids_root.
    contact_method : {"gaussian", "center"}
        Endpoint classifier for strict bipolar assignment; default Gaussian.
    """
    if roi_method not in ('center', 'sphere', 'gaussian', 'strict'):
        raise ValueError(
            f"Unknown roi_method: {roi_method!r}; expected center, sphere, gaussian or strict"
        )
    if white_matter_policy not in ('exclude', 'majority50'):
        raise ValueError('Unknown white_matter_policy')
    if roi_method != 'gaussian' and white_matter_policy != 'exclude':
        raise ValueError('WM majority policy is only available for midpoint Gaussian')
    processing = (gaussian_processing(fwhm_mm, truncate_sigma, pair_policy, white_matter_policy)
                  if roi_method == 'gaussian' else
                  'center' if roi_method == 'center' else f'{radius_mm:g}mm')
    if roi_method == 'strict':
        from . import strict_parcellation as strict
        if ref != 'bipolar':
            raise ValueError('Strict endpoint assignment requires ref=bipolar')
        processing = strict.processing(contact_method, fwhm_mm, truncate_sigma, pair_policy)
    cfg = _config.load(config)
    bids_root = bids_root or cfg.bids_root
    recon_dir = recon_dir or cfg.recon_dir

    # -------------------------------------------------------------------------
    # 1. Load electrode coordinates from BIDS derivatives
    # -------------------------------------------------------------------------
    # We read the MNE-exported electrodes.tsv from BIDS derivatives. These
    # coordinates are in the same RAS space as the validation CSVs used to
    # match the MATLAB pipeline.
    description = 'bipolar' if ref == 'bipolar' else 'clean'
    elec_tsv, elec_path = _load_electrodes(
        bids_root, subject, description, validate_acquisitions=roi_method in ('gaussian', 'strict'))
    units = _electrode_units(elec_path[0])

    logger.info(f"Found electrode files: {elec_path}")

    # insert subject column at the beginning
    elec_tsv.insert(0, 'subject', subject)
    # remove size column if it exists
    elec_tsv = elec_tsv.drop(columns=['size'], errors='ignore')
    logger.info(f"Loaded {len(elec_tsv)} electrodes from BIDS electrodes.tsv")

    # Resolve BIDS ID to an existing atlas. Configured A/B identity is preferred;
    # an existing unsuffixed D{n} is the storage fallback. Never guess D{n}B.
    subject_id = cfg.resolve_recon_id(subject, recon_dir)

    # -------------------------------------------------------------------------
    # 2. Load subject-specific atlas volume (aparc.a2009s+aseg.mgz)
    # -------------------------------------------------------------------------
    # We use the aparc.a2009s+aseg.mgz atlas, exactly as in the MATLAB
    # parcellation. This volume is conformed to 256x256x256 1mm isotropic
    # FreeSurfer space.
    subj_dir = os.path.join(recon_dir, subject_id)
    atlas_path = os.path.join(subj_dir, 'mri', 'aparc.a2009s+aseg.mgz')

    logger.info(f"Using atlas for subject {subject}: {atlas_path}")
    try:
        atlas_img = nib.load(atlas_path)
    except Exception as e:
        raise Exception(f"Atlas not found or not readable for subject {subject}: {atlas_path}") from e
    # Load atlas volume and log shape
    atlas_data = atlas_img.get_fdata().astype('int32')
    logger.info(f"Atlas loaded. shape={atlas_data.shape}")

    # -------------------------------------------------------------------------
    # 3. Load FreeSurfer LUT (ID -> label name)
    # -------------------------------------------------------------------------
    # The LUT maps integer atlas IDs to human-readable label strings, e.g.
    #   1002 -> ctx_lh_G_front_inf-Opercular
    # This is necessary both for logging and for matching MATLAB labels.
    id_to_name = {}
    lut_path = str(_pkg_files("lexical_pipeline.data") / "FreeSurferColorLUT.txt")
    if os.path.isfile(lut_path):
        try:
            with open(lut_path, 'r') as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith('#'):
                        continue
                    parts = s.split()
                    if len(parts) >= 2 and parts[0].isdigit():
                        id_to_name[int(parts[0])] = parts[1]
            logger.info(f"Loaded LUT from {lut_path} with {len(id_to_name)} entries")
        except Exception as e:
            logger.info(f"Failed to load LUT {lut_path}: {e}")

    # -------------------------------------------------------------------------
    # 4. Load ROI mapping (atlas_label -> gross_label)
    # -------------------------------------------------------------------------
    # Map fine-grained atlas labels to a smaller set of
    # "gross" ROIs using a2009s.csv, e.g.:
    #   ctx_lh_G_front_inf-Opercular -> IFG (L)
    # Missing or malformed mappings are errors; do not silently publish a
    # table that mixes fine labels with gross ROIs.
    atlas_to_gross = load_roi_mapping()
    logger.info(f"Loaded {ROI_MAPPING_VERSION} with {len(atlas_to_gross)} entries")

    # -------------------------------------------------------------------------
    # 5. Assign an ROI to every electrode
    # -------------------------------------------------------------------------
    logger.info(f"Assigning ROIs with roi_method={roi_method!r} (ref={ref!r})")
    excluded = None
    if roi_method == 'strict':
        prepared, _ = _prepare_gaussian_pairs(elec_tsv, bids_root, subject, units, 'all')
        decisions, contacts, contact_paths = strict.assign_pairs(
            prepared, bids_root, subject, atlas_img, atlas_data, id_to_name, atlas_to_gross,
            method=contact_method, fwhm_mm=fwhm_mm, truncate_sigma=truncate_sigma,
            pair_policy=pair_policy)
        centers = []
        for xyz in decisions[['x', 'y', 'z']].to_numpy(float)*1000:
            ijk = np.rint(tkr_ras_to_voxel(xyz, atlas_img)).astype(int)
            label_id = int(atlas_data[tuple(ijk)]) if ((ijk >= 0) & (ijk < atlas_data.shape)).all() else 0
            centers.append(id_to_name.get(label_id, str(label_id)))
        decisions['center'] = centers  # midpoint QC only; no role in pair validity
        decisions['mapping_version'] = ROI_MAPPING_VERSION
        elec_tsv = decisions.loc[decisions['valid_pair']].reset_index(drop=True)
        excluded = decisions.loc[~decisions['valid_pair']].reset_index(drop=True)
    elif roi_method == 'gaussian':
        if ref == 'bipolar':
            elec_tsv, excluded = _prepare_gaussian_pairs(
                elec_tsv, bids_root, subject, units, pair_policy)
        else:
            elec_tsv[['x', 'y', 'z']] = _to_mm(elec_tsv[['x', 'y', 'z']].to_numpy(float), units)/1000
        elec_tsv = _assign_gaussian(
            elec_tsv, atlas_img, atlas_data, id_to_name, atlas_to_gross,
            fwhm_mm, truncate_sigma, units='m', white_matter_policy=white_matter_policy)
    elif roi_method == 'center':
        elec_tsv = _assign_center(
            elec_tsv, subject, bids_root, ref,
            atlas_img, atlas_data, id_to_name, atlas_to_gross, units,
        )
    else:
        elec_tsv = _assign_sphere(
            elec_tsv, atlas_img, atlas_data, id_to_name, atlas_to_gross, radius_mm,
            units,
        )

    # After all electrodes are processed, if ref is car, prefix all
    # electrode names with the BIDS subject ID using a vectorized map.
    if ref == 'car':
        elec_tsv['name'] = elec_tsv['name'].map(lambda n: f"{subject}_{n}")

    # ---------------------------------------------------------------------
    # 6. Save parcellation results back to BIDS derivatives
    # ---------------------------------------------------------------------
    # We save to:
    #   derivatives/parcellation/sub-<subject>/<ref>/
    #       sub-<subject>_proc-<center|Nmm>_aparc2009s.csv
    # The processing entity keeps the two ROI methods in separate files, since
    # downstream readers glob this folder by subject/ref only.
    save_path = BIDSPath(
        root=os.path.join(output_root or bids_root, 'derivatives', 'parcellation'),
        subject=subject,
        suffix='aparc2009s',
        datatype=ref,
        processing=processing,
        extension='.csv',
        check=False
    )
    save_path.mkdir(exist_ok=True)
    elec_tsv['mapping_version'] = ROI_MAPPING_VERSION
    elec_tsv.to_csv(save_path, index=False)
    if roi_method == 'strict':
        output = Path(str(save_path))
        paths = {key: output.with_name(output.name.replace('_aparc2009s.csv', suffix))
                 for key, suffix in [('excluded_table', '_excludedpairs.tsv'),
                                     ('contacts_table', '_contacts.tsv'),
                                     ('decisions_table', '_pairdecisions.tsv')]}
        excluded.to_csv(paths['excluded_table'], sep='\t', index=False)
        contacts.to_csv(paths['contacts_table'], sep='\t', index=False)
        decisions.to_csv(paths['decisions_table'], sep='\t', index=False)
        metadata = dict(assignment_method=strict.ASSIGNMENT_METHOD, processing=processing,
                        mapping_version=ROI_MAPPING_VERSION, subject=subject, reference=ref,
                        contact_method=contact_method, tissue_policy=strict.TISSUE_POLICY,
                        fwhm_mm=fwhm_mm if contact_method == 'gaussian' else None,
                        truncate_sigma=truncate_sigma if contact_method == 'gaussian' else None,
                        pair_policy=pair_policy, retained_pairs=len(elec_tsv), excluded_pairs=len(excluded),
                        contacts=len(contacts), **{k: str(v) for k, v in paths.items()},
                        source_electrodes=[str(path) for path in elec_path],
                        source_contacts=[str(path) for path in contact_paths],
                        source_units=units, atlas=str(atlas_path), output_coordinate_units='m',
                        coordinate_frame='FreeSurfer-tkRAS',
                        coordinate_frame_caveat='Input sidecars declare ACPC; inherited tkRAS interpretation needs reconciliation (JIA-246).',
                        agreement='gross ROI and hemisphere; resolved GM-GM or GM-WM only',
                        tissue_rule='largest summed GM/WM/other weight; ties within 1e-12 of total are ambiguous',
                        gray_matter_aseg_labels=sorted(strict._GM_ASEG),
                        gray_matter_cortex='mapped cortical labels excluding Unknown',
                        white_matter='normal White-Matter and CC_*; hypointensities are other',
                        other_tissue='CSF, unknown, mixed/unsupported and abnormal labels; not a gray/white rescue',
                        minimum_roi_support=0.2, intersection_runnerup_ratio=0.8,
                        normalization='all sampled weights including non-GM and outside-atlas Unknown',
                        sampling='continuous contact Gaussian at voxel centers' if contact_method == 'gaussian' else 'rounded contact voxel; no outside-volume clipping',
                        fraction='minimum endpoint ROI support for same-ROI GM-GM; GM endpoint support for GM-WM',
                        representative_label='GM endpoint; for GM-GM highest support, contact-name tie break')
        output.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n')
    if roi_method == 'gaussian':
        output = Path(str(save_path))
        excluded_path = output.with_name(output.name.replace('_aparc2009s.csv', '_excludedpairs.tsv'))
        if excluded is not None:
            excluded.to_csv(excluded_path, sep='\t', index=False)
        sigma, radius = gaussian_parameters(fwhm_mm, truncate_sigma)
        metadata = dict(assignment_method=(GAUSSIAN_WM_MAJORITY_METHOD if white_matter_policy == 'majority50'
                                           else GAUSSIAN_ASSIGNMENT_METHOD),
                        white_matter_policy=white_matter_policy,
                        white_matter_threshold=0.5 if white_matter_policy == 'majority50' else None,
                        white_matter_comparison='strictly_greater' if white_matter_policy == 'majority50' else None,
                        mapping_version=ROI_MAPPING_VERSION, processing=processing,
                        subject=subject, reference=ref, fwhm_mm=fwhm_mm, sigma_mm=sigma,
                        truncate_sigma=truncate_sigma, truncation_radius_mm=radius,
                        pair_policy=pair_policy if ref == 'bipolar' else 'not-applicable',
                        retained_pairs=len(elec_tsv), excluded_pairs=len(excluded) if excluded is not None else 0,
                        excluded_table=str(excluded_path) if excluded is not None else None,
                        source_electrodes=[str(p) for p in elec_path], source_units=units,
                        atlas=str(atlas_path), output_coordinate_units='m',
                        coordinate_frame='FreeSurfer-tkRAS',
                        coordinate_frame_caveat='Input sidecars currently declare ACPC; inherited tkRAS interpretation needs upstream reconciliation (JIA-246).',
                        sampling='voxel centers; continuous endpoint midpoint; no partial-volume integration',
                        normalization='all sampled weights including WM/Unknown and outside-atlas Unknown',
                        minimum_support=0.2, intersection_runnerup_ratio=0.8,
                        weighted_threshold_relative_tolerance=1e-12)
        output.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n')
    logger.info(f"Saved parcellated electrodes to {save_path}")

    print(elec_tsv)
    return

if __name__ == "__main__":
    # ---------------------------------------------------------------------
    # Command-line interface
    # ---------------------------------------------------------------------
    # This allows the script to be called directly, e.g.:
    #
    #   python parcellation.py --subject D0019 --ref car
    # writes historical proc-3mm; pass --roi_method center explicitly to opt in.
    #
    # so that we can easily test subjects and compare against the MATLAB
    # validation CSVs.
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids_root", default=None, type=str,
                        help="Root of the BIDS dataset (default: dataset.toml [paths].bids_root).")
    parser.add_argument("--recon_dir", default=None, type=str,
                        help="FreeSurfer/ECoG_Recon root (default: dataset.toml [paths].recon_dir).")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to dataset.toml (default: $LEXPIPE_DATASET_CONFIG or upward search).")
    parser.add_argument("--ref", type=str, default='car', choices=['car', 'bipolar'],
                        help="Reference type: 'car' (monopolar) or 'bipolar'.")
    parser.add_argument("--roi_method", type=str, default='sphere', choices=['center', 'sphere', 'gaussian', 'strict'],
                        help="ROI assignment: 'sphere' (default, 3 mm radius, pooled gross ROI) "
                             "or 'center' (explicit electrode-location opt-in).")
    parser.add_argument("--radius_mm", type=float, default=3.0,
                        help="Sphere radius in mm/voxels for neighborhood voting "
                             "(only used with --roi_method sphere).")
    parser.add_argument('--fwhm_mm', type=float, default=3.5,
                        help='Gaussian FWHM in physical mm (default 3.5).')
    parser.add_argument('--truncate_sigma', type=float, default=4.0,
                        help='Gaussian support radius in sigma (default 4).')
    parser.add_argument('--pair_policy', choices=['consecutive', 'all'], default='consecutive',
                        help='Gaussian bipolar physical-contact selection (default consecutive).')
    parser.add_argument('--output_root', default=None,
                        help='Separate BIDS-like output root for staged parcellation.')
    parser.add_argument('--contact_method', choices=['gaussian', 'center'], default='gaussian',
                        help='Endpoint classifier for --roi_method strict (default Gaussian).')
    parser.add_argument("--subject", type=str, default='D0027',
                        help="BIDS subject ID, e.g. 'D0019'.")

    parser.add_argument('--white_matter_policy', choices=['exclude', 'majority50'], default='exclude',
                        help='Gaussian WM gate: >50% becomes WM; otherwise WM never competes.')
    _args = parser.parse_args()
    main(**vars(_args))
