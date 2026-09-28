"""Assign each iEEG electrode an a2009s (Destrieux) atlas ROI.

Two ROI-assignment methods are available via ``roi_method``:

``'center'`` (explicit opt-in)
    Sample the atlas at the electrode location only -- no neighborhood. This is
    the algorithm used by the standalone reference pipeline
    (``reference/parcellation.py``): for ``ref='car'`` one center voxel per
    contact; for ``ref='bipolar'`` three voxels (Contact 1, midpoint,
    Contact 2) merged by :func:`consensus_roi`. White matter, Unknown, and
    hypointensity labels never win the ROI decision; two or more distinct
    tissue ROIs along a bipolar pair produce a joined ``"A–B"`` ROI (en dash,
    as in the reference) with ``mix=True``.

``'sphere'`` (default: 3 mm)
    Majority vote over a ``radius_mm`` spherical neighborhood in voxel space,
    reproducing the original MATLAB-compatible pipeline (``center`` /
    ``label`` / ``fraction`` / 2nd / 3rd columns, ``'Intersection'`` marking).

Both methods write the same key columns -- ``center``, ``label``, ``roi``,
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


def load_parcellation(bids_root, reference, *, processing='3mm',
                      atlas='aparc2009s', subjects=None):
    """Read the parcellation CSVs this module writes, for one ROI method.

    Parameters
    ----------
    bids_root : str
    reference : str
        Referencing scheme, e.g. ``'car'`` -- this is the ``datatype`` folder.
    processing : str
        ROI method to pin: ``'center'`` or ``'<N>mm'``. Defaults to the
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
                       if processing.endswith('mm') else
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
    """Return a gross ROI for a set of sampled labels and whether it is mixed.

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
        if lower.startswith("ctx_lh_") or lower.startswith("left-"):
            hemis.add("L")
        elif lower.startswith("ctx_rh_") or lower.startswith("right-"):
            hemis.add("R")
    if len(hemis) == 1:
        return next(iter(hemis))
    return "Mixed" if len(hemis) > 1 else "unknown"


def _load_electrodes(bids_root, subject, description):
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
    derivative and labelled alongside the stored midpoint, then merged with
    :func:`consensus_roi`.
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

        roi, mix = consensus_roi(labels, atlas_to_gross)
        hemi = _hemisphere(labels)
        records.append({
            'center': center,
            # Keep the a2009s label in `label` so decoding.parc_utils can still
            # split the insula into AIC/PIC by sub-label substring.
            'label': center,
            'roi': roi,
            'mix': bool(mix),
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


def _assign_sphere(elec_tsv, atlas_img, atlas_data, id_to_name, atlas_to_gross,
                   radius_mm, units='auto'):
    """Legacy MATLAB-compatible spherical-neighborhood majority vote."""
    names = elec_tsv["name"].values

    # -------------------------------------------------------------------------
    # Pre-compute sphere radius and bad labels
    # -------------------------------------------------------------------------
    # The atlas is a 256x256x256 conformed FreeSurfer volume with 1mm
    # isotropic voxels, so a radius in mm is equal to a radius in voxels.
    r_vox = int(np.ceil(radius_mm))

    # "Bad" labels that should be avoided when picking the final label.
    # IMPORTANT: This list MUST match the behavior of gen_labels/_pick_label
    # in the original MATLAB/Python code:
    #   - Center label is checked with EXACT string equality
    #   - Voted labels are checked with SUBSTRING matching
    # Only these four words are considered bad for the center; e.g.
    # "Right-Cerebral-White-Matter" is *not* in this tuple and therefore
    # treated as "good" for the center label, which is crucial to exactly
    # reproduce the MATLAB validation CSVs.
    bad_words = ('Unknown', 'unknown', 'hypointensities', 'White-Matter')
    for idx, row in elec_tsv.iterrows():
        ras = np.array([row['x'], row['y'], row['z']], dtype=float)

        # ---------------------------------------------------------------------
        # RAS (mm) -> Atlas voxel indices (i, j, k)
        # ---------------------------------------------------------------------
        # The electrodes.tsv coordinates are FreeSurfer surface RAS (tkRAS) in
        # the same native space as the subject's aparc.a2009s+aseg volume.
        # Convert them to voxel indices with the volume's own header transform,
        # inv(vox2ras_tkr), rather than the hardcoded 128/128/126 constants the
        # MATLAB pipeline was reverse-engineered into. The header transform is
        # exact for any volume geometry; for the standard 256^3 1mm conform it
        # reduces to i=128-x, j=128-z, k=128+y -- i.e. it also corrects the old
        # k offset, which was 126 instead of 128 (a 2-voxel A-P shift).
        #
        # atlas_data is indexed [i, j, k], matching the (i, j, k) axis order the
        # transform returns (i from x, j from z, k from y for the conform).

        # Production passes declared BIDS units, not a per-contact magnitude guess.
        ras = _to_mm(ras, units)

        # RAS (mm) -> continuous voxel IJK via the FreeSurfer header, rounded
        # to the nearest voxel.
        i, j, k = np.rint(tkr_ras_to_voxel(ras, atlas_img)).astype(int)

        # Clip to atlas bounds (guard against electrodes just outside the volume)
        i = int(np.clip(i, 0, atlas_data.shape[0] - 1))
        j = int(np.clip(j, 0, atlas_data.shape[1] - 1))
        k = int(np.clip(k, 0, atlas_data.shape[2] - 1))

        # Look up the atlas label at this center voxel and convert the integer
        # ID to a human-readable name via the LUT.
        label_id = int(atlas_data[i, j, k])
        nm = names[idx] if idx < len(names) else str(idx)
        center_name = id_to_name.get(label_id, str(label_id)) if id_to_name else str(label_id)

        # Sanity log for center voxel (very useful when debugging mismatches)
        logger.info(f"{nm}: ras_mm={ras}, ijk=({i},{j},{k}), center={center_name}")

        # ---------------------------------------------------------------------
        # Spherical neighborhood majority vote in voxel (IJK) space
        # ---------------------------------------------------------------------
        # We gather all voxels within a sphere of radius `radius_mm` (in
        # practice, voxels) around the center (i, j, k). We then examine the
        # distribution of atlas labels within this sphere and apply the
        # gen_labels/_pick_label logic to choose the final label.
        i0 = max(i - r_vox, 0)
        i1 = min(i + r_vox, atlas_data.shape[0] - 1)
        j0 = max(j - r_vox, 0)
        j1 = min(j + r_vox, atlas_data.shape[1] - 1)
        k0 = max(k - r_vox, 0)
        k1 = min(k + r_vox, atlas_data.shape[2] - 1)

        ii, jj, kk = np.mgrid[i0:i1+1, j0:j1+1, k0:k1+1]

        # Euclidean distance in voxel space (1mm isotropic)
        dist = np.sqrt((ii - i)**2 + (jj - j)**2 + (kk - k)**2)
        mask = dist <= radius_mm

        # Extract labels within the sphere
        valid_labels = atlas_data[i0:i1+1, j0:j1+1, k0:k1+1][mask].astype(int)

        if valid_labels.size == 0:
            # Edge case: sphere is empty (should be rare unless very near
            # volume borders). In this case we fall back to the center label
            # with fraction 1.0.
            logger.info(f"{nm}: no voxels within {radius_mm}mm sphere; using center label")
            primary_name = center_name
            frac = 1.0
        else:
            # Get the label distribution within the sphere and sort by
            # descending frequency.
            vals, counts = np.unique(valid_labels, return_counts=True)
            sorted_idx = np.argsort(-counts)  # Sort by descending count

            # -----------------------------------------------------------------
            # _pick_label logic (faithful reimplementation)
            # -----------------------------------------------------------------
            # We mimic the behavior of gen_labels/_pick_label from the
            # original pipeline:
            #   1) If the *center* label is NOT a bad word (EXACT match),
            #      we immediately return the center label.
            #   2) Otherwise, we iterate over the sphere vote labels (in
            #      order of frequency) and pick the first label that:
            #         - does NOT contain any bad_word as a SUBSTRING, and
            #         - has fraction > 5% of the sphere.
            #   3) If no such label is found, we fall back to the center
            #      label even if it is a bad label.
            #
            # Critically, the center label uses EXACT membership in
            # `bad_words`, while the votes use substring matching. This
            # asymmetry is what allows labels like "Right-Cerebral-White-Matter"
            # to be accepted as a center label but rejected as a vote label,
            # matching the MATLAB behavior exactly.
            percent_thresh = 0.05
            center_is_bad = any(bw in center_name for bw in bad_words)  # SUBSTRING match for center

            if not center_is_bad:
                # Center label is "good": use it directly.
                primary_name = center_name
                # Also compute the fraction of the sphere occupied by the
                # center label for completeness (this is not used in the
                # decision logic, but is informative for downstream use).
                center_label_id = int(atlas_data[i, j, k])
                frac = float(np.sum(valid_labels == center_label_id) / len(valid_labels))
            else:
                # Center is "bad": search the voted labels in order of
                # descending frequency for the first acceptable label.
                primary_name = None
                frac = 0.0

                for sort_i in sorted_idx:
                    label_id = int(vals[sort_i])
                    label_name = id_to_name.get(label_id, str(label_id)) if id_to_name else str(label_id)
                    label_frac = counts[sort_i] / len(valid_labels)

                    # We reject voted labels that *contain* any bad word
                    # as a substring (different from the exact-match check
                    # used for the center label above), and we require that
                    # the label occupies at least 5% of the sphere.
                    if not any(bad_word in label_name for bad_word in bad_words) and label_frac > percent_thresh:
                        primary_name = label_name
                        frac = label_frac
                        break

                # If no acceptable vote label is found, fall back to the
                # (possibly bad) center label, again computing its fraction.
                if primary_name is None:
                    primary_name = center_name
                    center_label_id = int(atlas_data[i, j, k])
                    frac = float(np.sum(valid_labels == center_label_id) / len(valid_labels))

        logger.info(f"{nm}: VOTE center={center_name}, vote={primary_name}, fraction={frac:.3f}")

        # Store both the original center label and the final chosen label
        # (primary_name) plus the fraction of the sphere occupied by this
        # label. This mirrors the information in the MATLAB-generated CSVs.
        elec_tsv.at[idx, 'center'] = center_name
        elec_tsv.at[idx, 'label'] = primary_name
        elec_tsv.at[idx, 'fraction'] = frac

        # Store top 3 labels and their fractions
        top_labels = ['', '', '']
        top_fractions = [0.0, 0.0, 0.0]

        if valid_labels.size > 0:
            # Get the label distribution within the sphere and sort by
            # descending frequency.
            vals, counts = np.unique(valid_labels, return_counts=True)
            sorted_idx = np.argsort(-counts)  # Sort by descending count

            # Prepare top 3 labels and fractions
            for rank in range(min(3, len(sorted_idx))):
                label_id = int(vals[sorted_idx[rank]])
                label_name = id_to_name.get(label_id, str(label_id)) if id_to_name else str(label_id)
                label_frac = counts[sorted_idx[rank]] / len(valid_labels)
                top_labels[rank] = label_name
                top_fractions[rank] = label_frac

        # Store 2nd and 3rd labels and fractions
        elec_tsv.at[idx, '2nd label'] = top_labels[1]
        elec_tsv.at[idx, '2nd fraction'] = top_fractions[1]
        elec_tsv.at[idx, '3rd label'] = top_labels[2]
        elec_tsv.at[idx, '3rd fraction'] = top_fractions[2]

        # -----------------------------------------------------------------
        # Determine final ROI label with intersection detection
        # -----------------------------------------------------------------
        # Logic:
        # 1. Default to Unknown if top1 fraction < 0.3
        # 2. Keep top1 if 2nd/3rd are Unknown or contain White-Matter
        # 3. Mark as Intersection if 2nd/3rd have different ROI and fraction > 0.15

        def get_roi_name(label):
            """Get ROI name from atlas label using mapping."""
            roi_full = atlas_to_gross.get(label, label)
            return roi_full.split('(')[0].strip() if '(' in roi_full else roi_full

        def is_ignorable(label):
            """Check if label is Unknown or White-Matter (should be ignored for intersection)."""
            return 'Unknown' in label or 'White-Matter' in label or label == ''

        # Get ROI for top1
        top1_roi = get_roi_name(primary_name)

        # Step 1: Default to Unknown if top1 fraction < 0.2
        if frac < 0.2:
            final_label = 'Unknown'
            final_roi = 'Unknown'
        else:
            final_label = primary_name
            final_roi = top1_roi

            # Step 2 & 3: Check 2nd and 3rd labels for intersection
            is_intersection = False
            for rank in [1, 2]:  # Check 2nd and 3rd
                other_label = top_labels[rank]
                other_frac = top_fractions[rank]

                # Skip if ignorable (Unknown or White-Matter)
                if is_ignorable(other_label):
                    continue

                # Get ROI for this label
                other_roi = get_roi_name(other_label)

                # Check if different ROI and fraction > 0.15
                if other_roi != top1_roi and other_frac > frac * 0.8:
                    is_intersection = True
                    break

            if is_intersection:
                final_label = 'Intersection'
                final_roi = 'Intersection'

        # Update label and roi columns
        elec_tsv.at[idx, 'label'] = final_label
        elec_tsv.at[idx, 'roi'] = final_roi

        # Determine hemisphere from primary_name (even if marked as Intersection)
        roi_label_full = atlas_to_gross.get(primary_name, primary_name)
        hemi = roi_label_full.split('(')[1].split(')')[0] if '(' in roi_label_full and ')' in roi_label_full else 'unknown'
        elec_tsv.at[idx, 'hemi'] = hemi

        logger.info(f"{nm}: final_label={final_label}, final_roi={final_roi}")

    return elec_tsv


def main(
    bids_root: str = None,
    recon_dir: str = None,
    subject: str = None,
    ref: str = 'car',
    roi_method: str = 'sphere',
    radius_mm: float = 3.0,
    config: str = None,
    **kwargs
):

    """Parcellate iEEG electrodes to atlas labels using a MATLAB-compatible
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
    roi_method : {"center", "sphere"}
        How the ROI is decided. ``"center"`` (explicit opt-in) samples the atlas at
        the electrode location only and matches the standalone reference
        pipeline; under ``ref="bipolar"`` it also labels the two endpoint
        contacts and merges the three via :func:`consensus_roi`.
        ``"sphere"`` (default, 3 mm) is the legacy neighborhood majority vote.
    radius_mm : float
        Radius of the spherical neighborhood (in mm/voxels) for majority
        voting around each electrode. Only used when ``roi_method="sphere"``.
    """
    if roi_method not in ('center', 'sphere'):
        raise ValueError(
            f"Unknown roi_method: {roi_method!r}; expected 'center' or 'sphere'"
        )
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
    elec_tsv, elec_path = _load_electrodes(bids_root, subject, description)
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
    # We optionally map fine-grained atlas labels to a smaller set of
    # "gross" ROIs using a2009s.csv, e.g.:
    #   ctx_lh_G_front_inf-Opercular -> IFG (L)
    # If the mapping file is missing, we simply fall back to using atlas
    # labels directly as ROI labels.
    atlas_to_gross = {}
    mapping_path = str(_pkg_files("lexical_pipeline.data") / "a2009s.csv")
    if os.path.isfile(mapping_path):
        try:
            mapping_df = pd.read_csv(mapping_path)
            # Create dictionary: atlas_label -> gross_label
            atlas_to_gross = dict(zip(mapping_df['atlas_label'], mapping_df['gross_label']))
            logger.info(f"Loaded ROI mapping from {mapping_path} with {len(atlas_to_gross)} entries")
        except Exception as e:
            logger.info(f"Failed to load mapping {mapping_path}: {e}")

    # -------------------------------------------------------------------------
    # 5. Assign an ROI to every electrode
    # -------------------------------------------------------------------------
    logger.info(f"Assigning ROIs with roi_method={roi_method!r} (ref={ref!r})")
    if roi_method == 'center':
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
    processing = 'center' if roi_method == 'center' else f'{int(radius_mm)}mm'
    save_path = BIDSPath(
        root=os.path.join(bids_root, 'derivatives', 'parcellation'),
        subject=subject,
        suffix='aparc2009s',
        datatype=ref,
        processing=processing,
        extension='.csv',
        check=False
    )
    save_path.mkdir(exist_ok=True)
    elec_tsv.to_csv(save_path, index=False)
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
    parser.add_argument("--roi_method", type=str, default='sphere', choices=['center', 'sphere'],
                        help="ROI assignment: 'sphere' (default, 3 mm legacy vote) "
                             "or 'center' (explicit electrode-location opt-in).")
    parser.add_argument("--radius_mm", type=float, default=3.0,
                        help="Sphere radius in mm/voxels for neighborhood voting "
                             "(only used with --roi_method sphere).")
    parser.add_argument("--subject", type=str, default='D0027',
                        help="BIDS subject ID, e.g. 'D0019'.")

    _args = parser.parse_args()
    main(**vars(_args))
