# here is where we load the data, correct the event onset, and save it to derivatives

"""Build bipolar-referenced iEEG derivatives from BIDS recordings.

Purpose:
- Load iEEG data from a BIDS layout.
- Group contacts into physical shafts and create adjacent bipolar pairs within each,
  using 3D geometry rather than contact names alone (see ``preprocess.shaft``).
- Compute bipolar signals (A - B) and construct a new Raw object with bipolar channels.
- Derive bipolar channel coordinates as midpoints from the existing montage.
- Write per-subject pairing QC tables and an authoritative bipolar->endpoint sidecar.
- Preserve annotations and align absolute timing by reusing meas_date when available.
- Save the result to BIDS derivatives with desc="bipolar" using the project save utility.

Pairing is shaft-aware. Contacts sharing a name prefix are split into physical shafts
(a composite prefix like ``LTH1``/``LTH2`` is detected from coordinates), 2D subdural
grids are skipped whole, and within a shaft the run is broken wherever the inter-contact
distance or turning angle says two contacts are not neighbours. Thresholds come from
``dataset.toml`` ``[preproc.bipolar]``; any CLI flag overrides the config value.

Outputs:
- A bipolar-referenced iEEG recording saved as a BIDS derivative.
- ``derivatives/bipolar/sub-<S>/ieeg/sub-<S>[_acq-<A>]_desc-bipolar_pairs.tsv`` + ``.json``
  -- the bipolar-name -> endpoint-contact mapping that ``parcellation`` reads.
- ``derivatives/qc/bipolar_pairing/sub-<S>_{segments,pairs,skipped,orphans,
  skipped_prefixes,reparse}.tsv``
"""
import argparse
import glob
import logging
import json
import sys
from pathlib import Path

import mne
import numpy as np
from bids.layout import BIDSLayout
from ieeg.io import raw_from_layout
from ieeg.io import save_derivative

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


def _str2bool(value: str) -> bool:
    """argparse type for tri-state flags whose default must stay None (config wins)."""
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', 't', 'yes', 'y', '1'):
        return True
    if value.lower() in ('false', 'f', 'no', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {value!r}")


def preproc(
    bids_layout: BIDSLayout,
    subject: str,
    source_pipeline: str = 'clean',
    gates: shaft.BipolarGates = None,
    qc_dir: str = None,
    dry_run: bool = False,
    **kwargs
):

    gates = gates or shaft.BipolarGates()

    # Load data
    raw = raw_from_layout(
        bids_layout.derivatives[('derivatives/' + source_pipeline)],
        subject=subject,
        extension='.edf',
        desc=source_pipeline,
        **kwargs
    )

    # record bad channels but don't drop yet - we need them for bipolar pairing
    logger.info(
        f"Loaded subject={subject} from source_pipeline={source_pipeline} with "
        f"{len(raw.ch_names)} channels @ {raw.info['sfreq']} Hz"
    )
    bads = set(raw.info.get('bads', []))
    if bads:
        logger.info(f"Found {len(bads)} bad channels: {sorted(bads)}")

    # Coordinates first: the pairing gates are geometric, and coord_map_from_raw is what
    # strips the NaN positions that mne_bids leaves in ch_pos for unlocalized contacts.
    # Without that strip every distance comparison against NaN is False and uncoordinated
    # contacts get paired as if they were neighbours.
    coord_map = shaft.coord_map_from_raw(raw)
    ch_types = dict(zip(raw.ch_names, raw.get_channel_types()))

    build = shaft.build_bipolar_pairs(
        subject, raw.ch_names, coord_map, bads, ch_types, gates=gates,
    )
    pairs = build.pairs
    bipolar_names = build.bipolar_names
    logger.info(
        f"Constructed {len(pairs)} bipolar pairs "
        f"({len(build.skipped_breaks)} shaft breaks, "
        f"{len(build.skipped_prefixes)} prefixes skipped, "
        f"{len(build.orphans)} orphan contacts)"
    )

    if qc_dir is None:
        qc_dir = str(Path(bids_layout.root) / 'derivatives' / 'qc' / 'bipolar_pairing')
    shaft.write_qc_reports(qc_dir, subject, build)

    if not pairs:
        # Never fall through to save_derivative here. The original code left `raw`
        # untouched when no pair was built, so an unmodified *monopolar* recording was
        # written out labelled desc-bipolar, with no error anywhere.
        raise RuntimeError(
            f"No bipolar pairs could be built for {subject}. See the QC tables under "
            f"{qc_dir} for which prefixes were skipped and why."
        )

    if dry_run:
        # Review mode: the pairing is fully computed and the QC tables are on disk, but
        # nothing under derivatives/bipolar is touched. Returning before load_data() keeps
        # this cheap enough to run for a whole cohort on the login node -- the pairing
        # needs only channel names, types, and the montage.
        shaft.write_pair_sidecar(
            Path(qc_dir) / f"sub-{subject}_desc-bipolar_pairs.tsv",
            subject, build, gates,
            extra_meta={'DryRun': True, 'SourcePipeline': source_pipeline},
        )
        logger.info(
            f"Dry run for {subject}: {len(pairs)} pairs computed, nothing written to "
            f"derivatives/bipolar"
        )
        return

    raw.load_data()

    # Midpoints are computed in the montage's NATIVE units (MNE stores metres), not in
    # the millimetres `coord_map` uses for the geometry gates. make_dig_montage expects
    # metres, and the electrodes.tsv that save_derivative writes from it is what
    # parcellation later reads -- rescaling here would inflate every coordinate 1000x
    # and trip parcellation's stored-vs-recomputed midpoint assertion.
    native_pos = raw.get_montage().get_positions().get('ch_pos', {})
    bipolar_coords = {}
    for (ch1, ch2), new_name in zip(pairs, bipolar_names):
        # Every emitted pair has both endpoints in coord_map by construction, so the
        # montage below covers all channels and set_montage cannot raise on a missing one.
        xyz1, xyz2 = np.asarray(native_pos[ch1], float), np.asarray(native_pos[ch2], float)
        bipolar_coords[new_name] = tuple((xyz1 + xyz2) / 2.0)
    logger.info(f"Computed coordinates for {len(bipolar_coords)} bipolar channels")

    # Fill a preallocated output array rather than building a list of per-pair arrays and
    # np.vstack()ing it. The list form holds TWO full copies of the output (the list, then
    # the stacked result) alive at once on top of the source recording. On the first
    # full-cohort run that peaked at the 64G ceiling and OOM-ed 9 of 50 subjects, with
    # several survivors finishing within 1-3G of the same ceiling. Reading two channels at
    # a time and subtracting straight into the destination row drops peak usage by ~30%.
    data = np.empty((len(pairs), raw.n_times), dtype=np.float64)
    for row, (ch1, ch2) in enumerate(pairs):
        pair_data = raw.get_data(picks=[ch1, ch2])
        np.subtract(pair_data[0], pair_data[1], out=data[row])
    info = mne.create_info(bipolar_names, raw.info['sfreq'], ch_types=['seeg'] * len(bipolar_names))
    raw_bip = mne.io.RawArray(data, info)
    if raw.info.get('meas_date', None) is not None:
        raw_bip.set_meas_date(raw.info['meas_date'])
    if bipolar_coords:
        # Use MRI (ACPC-aligned) coordinate frame for iEEG bipolar contacts
        montage = mne.channels.make_dig_montage(ch_pos=bipolar_coords, coord_frame='ras')
        raw_bip.set_montage(montage)
    if raw.annotations is not None:
        # Filter annotations to keep only one BAD boundary per run boundary
        # save_derivative uses 'BAD boundary' to split runs, but multiple BAD boundary
        # annotations at each boundary cause incorrect splitting
        from mne import Annotations
        ann = raw.annotations.copy()
        
        # Separate boundary and non-boundary annotations
        boundary_indices = [i for i, a in enumerate(ann) if a['description'] == 'BAD boundary']
        
        if len(boundary_indices) > 0:
            # Get boundary onsets and keep only the first one at each unique time (within 2s tolerance)
            boundary_onsets = [ann[i]['onset'] for i in boundary_indices]
            unique_boundary_onsets = []
            for onset in boundary_onsets:
                if not unique_boundary_onsets or abs(onset - unique_boundary_onsets[-1]) > 2.0:
                    unique_boundary_onsets.append(onset)
            
            # Build new annotations: non-boundary + unique boundaries
            new_onsets = []
            new_durations = []
            new_descriptions = []
            
            for a in ann:
                if a['description'] == 'BAD boundary':
                    # Only keep if this is a unique boundary
                    if a['onset'] in unique_boundary_onsets:
                        new_onsets.append(a['onset'])
                        new_durations.append(a['duration'])
                        new_descriptions.append(a['description'])
                        unique_boundary_onsets.remove(a['onset'])  # Don't add duplicates
                else:
                    new_onsets.append(a['onset'])
                    new_durations.append(a['duration'])
                    new_descriptions.append(a['description'])
            
            new_ann = Annotations(onset=new_onsets, duration=new_durations, 
                                 description=new_descriptions, orig_time=ann.orig_time)
            logger.info(f"Filtered annotations: {len(ann)} -> {len(new_ann)} (removed {len(ann) - len(new_ann)} duplicate boundaries)")
            raw_bip.set_annotations(new_ann)
        else:
            raw_bip.set_annotations(ann)
    # keep source file reference so save_derivative can infer BIDS entities
    if getattr(raw, 'filenames', None):
        try:
            raw_bip._filenames = raw.filenames
        except Exception:
            pass
    raw = raw_bip
    logger.info(f"Created bipolar Raw: n_channels={len(bipolar_names)}, n_times={raw.n_times}, sfreq={raw.info['sfreq']}")

    # save raw as derivatives
    save_derivative(
        raw,
        bids_layout,
        "bipolar",
        True,
    )

    _write_sidecar_beside_electrodes(
        bids_layout.root, subject, build, gates, source_pipeline
    )

    # Patch dataset_description.json so PyBIDS recognises it as a valid derivative
    desc_path = Path(bids_layout.root) / 'derivatives' / 'bipolar' / 'dataset_description.json'
    if desc_path.exists():
        with open(desc_path, 'r') as f:
            desc = json.load(f)
        desc['DatasetType'] = 'derivative'
        # Always refresh, never "only if absent": otherwise a rebuilt subject is
        # indistinguishable from one produced by the pre-shaft algorithm.
        desc['GeneratedBy'] = [{
            'Name': 'save_bipolar_derivative',
            'Version': gates.gates_version,
            'Description': 'Shaft-aware bipolar re-referencing (lexical_pipeline).',
        }]
        with open(desc_path, 'w') as f:
            json.dump(desc, f, indent=4)
        logger.info(f'Patched {desc_path} with GeneratedBy and DatasetType')


def _write_sidecar_beside_electrodes(bids_root, subject, build, gates, source_pipeline):
    """Place the pair sidecar next to the derivative's electrodes.tsv, matching entities."""
    ieeg_dir = Path(bids_root) / 'derivatives' / 'bipolar' / f'sub-{subject}' / 'ieeg'
    elec = sorted(glob.glob(str(ieeg_dir / '*_electrodes.tsv')))
    if elec:
        # sub-D0130_acq-01_space-ACPC_electrodes.tsv -> sub-D0130_acq-01
        stem = Path(elec[0]).name.split('_space-')[0].split('_electrodes')[0]
    else:
        stem = f'sub-{subject}'
        logger.warning(
            f"No electrodes.tsv under {ieeg_dir}; writing the pair sidecar as {stem}"
        )
    shaft.write_pair_sidecar(
        ieeg_dir / f'{stem}_desc-bipolar_pairs.tsv',
        subject, build, gates,
        extra_meta={'SourcePipeline': source_pipeline},
    )


def main(
    subject: str,
    bids_root: str = None,
    source_pipeline: str = None,
    config: str = None,
    qc_dir: str = None,
    dry_run: bool = False,
    **kwargs
):
    cfg = _config.load(config)
    bids_root = bids_root or cfg.bids_root
    bipolar_cfg = cfg.table('preproc').get('bipolar', {}) or {}
    source_pipeline = source_pipeline or bipolar_cfg.get('source_pipeline', 'clean')
    gates = shaft.BipolarGates.from_config(cfg, overrides=kwargs)
    if qc_dir is None and bipolar_cfg.get('qc_dir'):
        qc_dir = str(Path(bids_root) / bipolar_cfg['qc_dir'])

    bids_layout = BIDSLayout(
        root=bids_root,
        derivatives=True,
    )
    preproc(
        bids_layout=bids_layout,
        subject=subject,
        source_pipeline=source_pipeline,
        gates=gates,
        qc_dir=qc_dir,
        dry_run=dry_run,
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subject", type=str, required=True,
        help="BIDS subject id, e.g. D0130",
    )
    # No hardcoded default: it used to point at the NoDelay BIDS root, so a launcher in
    # another dataset that forgot --bids_root would silently write into NoDelay.
    parser.add_argument(
        "--bids_root", type=str, default=None,
        help="BIDS base; default = dataset.toml [paths].bids_root",
    )
    parser.add_argument(
        "--source_pipeline", type=str, default=None,
        help="Upstream derivatives pipeline to read; default = [preproc.bipolar]."
             "source_pipeline, else 'clean'",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to dataset.toml (default: $LEXPIPE_DATASET_CONFIG or upward search)",
    )
    parser.add_argument(
        "--qc_dir", type=str, default=None,
        help="Directory for per-subject pairing QC TSVs; "
             "default = <bids_root>/derivatives/qc/bipolar_pairing",
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Compute the pairing and write QC + sidecar, but do not touch "
             "derivatives/bipolar",
    )
    # Gate overrides. Each defaults to None so that dataset.toml wins unless the flag
    # is given; this is what makes a threshold sweep a loop over sbatch, not a toml edit.
    parser.add_argument("--max_pair_dist_mm", type=float, default=None,
                        help="Max 3D distance (mm) for shaft continuity and pairing")
    parser.add_argument("--max_turn_deg", type=float, default=None,
                        help="Max turning angle (deg) before breaking a shaft")
    parser.add_argument("--split_composite", type=_str2bool, default=None,
                        help="Re-parse prefixes that hold two physical shafts")
    parser.add_argument("--skip_planar", type=_str2bool, default=None,
                        help="Skip 2D subdural grids entirely")
    parser.add_argument("--on_name_overflow", type=str, default=None,
                        choices=["raise", "fallback"],
                        help="What to do when a label exceeds the EDF 16-char limit")

    _args = parser.parse_args()
    main(**vars(_args))