"""Shaft grouping, 3D segmentation, and bipolar pairing for sEEG/ECoG montages.

This module owns the *only* contact-name regex in the kernel. ``save_bipolar_derivative``
and ``epoching.set_laplacian_reference`` both call in here, so a shaft is grouped the
same way no matter who asks.

The pipeline is four steps, in this order:

1. **Group by name prefix** -- ``LTA1..LTA12`` -> prefix ``LTA``.
2. **Re-parse composite prefixes** (:func:`reparse_composite`). Two physical shafts can
   share a regex prefix: ``LTH11..LTH114`` and ``LTH21..LTH213`` are shafts ``LTH1`` and
   ``LTH2``, but ``^(.+?)(\\d+)$`` reads them as one ``LTH`` with contacts 11..213. The
   name alone cannot disambiguate (``LTH114`` could be LTH1-14, LTH11-4, or LTH-114), so
   the split is chosen by *coordinates*: absorb leading digits into the prefix and keep
   the split only if every subgroup becomes collinear. On D0130 this turns one group with
   PC1=0.62 into two with PC1=1.00.
3. **Detect planar arrays** (:func:`detect_planar`). A subdural grid is a 2D sheet, not a
   1D shaft, and numeric adjacency wraps its rows (``LTG16``->``LTG17`` is 76 mm). Grids
   are identified from the ``ecog`` channel type -- not a geometry threshold -- and are
   skipped whole.
4. **Segment and pair** (:func:`segment_shafts`, :func:`build_bipolar_pairs`). Within a
   shaft, break the run wherever the inter-contact distance or turning angle says the
   contacts are not neighbours, then pair adjacent survivors.

Ported from ``shinanlin/seeg-preprocessing`` ``lib/shaft_bipolar.py`` (commits ``01fdfe8``,
``999ae34``) with four deliberate divergences, each documented at its call site:
NaN-safe coordinates, whole-cloud unit detection, ``on_overflow="raise"`` by default, and
the re-parse step above (upstream has no equivalent and structurally cannot recover the
pairs it loses to composite prefixes).
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: The one true contact-name regex. Anchored, lazy prefix, trailing digit run.
SHAFT_RE = re.compile(r"^(?P<prefix>.+?)(?P<num>\d+)$")

EDF_LABEL_MAX_LEN = 16

#: Below this PC1 fraction a group is not a straight line, so try a composite re-parse.
PC1_LINEAR = 0.95
#: A re-parse is only accepted if every subgroup reaches this PC1 fraction.
PC1_RESCUE = 0.99
#: Subgroups smaller than this are not evidence of a real shaft.
MIN_REPARSE_CONTACTS = 3
#: Collinearity QC flag (does not drop pairs).
MAX_DEV_FLAG_MM = 10.0
#: An ECoG group larger than this is a grid, not a strip.
PLANAR_MIN_CONTACTS = 8
#: Sanity band for median nearest-neighbour spacing within a shaft, in mm.
SPACING_BOUNDS_MM = (0.5, 25.0)


# ---------------------------------------------------------------------------
# Name parsing
# ---------------------------------------------------------------------------
def parse_contact(ch_name: str) -> tuple[str, int] | None:
    """Split ``LTA10`` into ``("LTA", 10)``; return None if there is no trailing number."""
    match = SHAFT_RE.match(str(ch_name))
    if match is None:
        return None
    return match.group("prefix"), int(match.group("num"))


def group_by_prefix(ch_names: Iterable[str]) -> dict[str, list[tuple[str, int]]]:
    """Group contact names by prefix, each group sorted by contact number.

    Names with no trailing digits are dropped -- they are not contacts.
    """
    groups: dict[str, list[tuple[str, int]]] = {}
    for ch_name in ch_names:
        parsed = parse_contact(ch_name)
        if parsed is None:
            continue
        prefix, num = parsed
        groups.setdefault(prefix, []).append((ch_name, num))
    for prefix in groups:
        groups[prefix].sort(key=lambda item: item[1])
    return groups


def physical_pair_indices(row: Mapping[str, Any]) -> tuple[int, int]:
    """Read contact indices relative to a pair sidecar's physical ``shaft``.

    Never use the display-name n1/n2 fields: RHT17--RHT111 on shaft RHT1
    means contacts 7--11, not 17--111. Missing/ambiguous shaft metadata fails
    closed instead of guessing physical adjacency from a shortened EDF name.
    """
    prefix = row.get('shaft')
    if not isinstance(prefix, str) or not prefix:
        raise ValueError('Physical adjacency requires a nonempty pair-sidecar shaft')
    indices = []
    for field in ('contact_1', 'contact_2'):
        name = row.get(field)
        suffix = name[len(prefix):] if isinstance(name, str) and name.startswith(prefix) else ''
        if not suffix.isdigit() or int(suffix) < 1:
            raise ValueError(f'{field}={name!r} is inconsistent with physical shaft {prefix!r}')
        indices.append(int(suffix))
    if indices[0] == indices[1]:
        raise ValueError('A bipolar pair must contain two distinct physical contacts')
    return tuple(indices)


# ---------------------------------------------------------------------------
# Coordinates
# ---------------------------------------------------------------------------
def coord_to_mm(coords, units: str = "auto") -> np.ndarray:
    """Convert a coordinate array to millimetres.

    Unlike the upstream helper, the metres-vs-millimetres decision is made once over the
    **whole point cloud**, never per 3-vector. Deciding per vector misreads a genuine
    millimetre coordinate near the origin -- ``(2.0, 1.0, -3.0)`` mm would be multiplied
    by 1000 -- which is a silent 1000x error on exactly the contacts closest to the
    midline.
    """
    arr = np.asarray(coords, dtype=float)
    if units == "mm":
        return arr
    if units == "m":
        return arr * 1000.0
    if units != "auto":
        raise ValueError(f"units must be 'auto', 'm', or 'mm'; got {units!r}")
    finite = arr[np.isfinite(arr)]
    if finite.size and np.max(np.abs(finite)) < 10.0:
        return arr * 1000.0
    return arr


def coord_map_from_raw(raw, units: str = "auto") -> dict[str, np.ndarray]:
    """Build ``{channel: xyz_mm}`` from a Raw montage, dropping non-finite positions.

    **This NaN filter is the single most important line in the port.** ``mne_bids`` has a
    live bug in ``dig.py::_read_dig_bids``: it filters ``electrodes_dict["x"] != "n/a"``
    *after* the column has already been coerced to float, so the comparison is always
    True and every channel -- including unlocalized ones -- lands in ``ch_pos`` carrying
    NaN. Downstream, ``NaN > max_dist_mm`` is ``False``, so a membership test like
    ``ch in coord_map`` never fires and uncoordinated contacts get paired anyway. Upstream
    inherits this: its ``missing_coordinate`` branch is dead code on our data. Filtering
    here is what makes every geometry gate in this module actually reachable.
    """
    montage = raw.get_montage()
    if montage is None:
        logger.warning("No montage on raw; no coordinates available for pairing")
        return {}
    ch_pos = montage.get_positions().get("ch_pos", {})
    coord_map: dict[str, np.ndarray] = {}
    dropped: list[str] = []
    for name, xyz in ch_pos.items():
        arr = np.asarray(xyz, dtype=float)
        if arr.shape != (3,) or not np.all(np.isfinite(arr)):
            dropped.append(name)
            continue
        coord_map[name] = arr
    if dropped:
        logger.warning(
            f"{len(dropped)} channel(s) have no usable coordinate and will not be "
            f"paired: {sorted(dropped)}"
        )
    if not coord_map:
        return coord_map

    stacked = np.vstack(list(coord_map.values()))
    scaled = coord_to_mm(stacked, units)
    coord_map = {name: coord_to_mm(xyz, units) for name, xyz in coord_map.items()}
    _validate_spacing(coord_map, scaled)
    return coord_map


def _validate_spacing(coord_map: Mapping[str, np.ndarray], stacked_mm: np.ndarray) -> None:
    """Fail loudly if the unit guess produced implausible inter-contact spacing."""
    spacings: list[float] = []
    for ordered in group_by_prefix(coord_map.keys()).values():
        for (ch_a, _), (ch_b, _) in zip(ordered, ordered[1:]):
            spacings.append(float(np.linalg.norm(coord_map[ch_a] - coord_map[ch_b])))
    if not spacings:
        return
    median = float(np.median(spacings))
    low, high = SPACING_BOUNDS_MM
    if not (low <= median <= high):
        raise ValueError(
            f"Median inter-contact spacing is {median:.3g} mm, outside the plausible "
            f"range {low}-{high} mm. The montage units were probably misread "
            f"(cloud extent {np.max(np.abs(stacked_mm)):.3g}). Pass units='m' or "
            f"units='mm' explicitly."
        )


def dist_mm(coord_map: Mapping[str, np.ndarray], ch1: str, ch2: str) -> float:
    return float(np.linalg.norm(coord_map[ch1] - coord_map[ch2]))


def turn_angle_deg(
    coord_map: Mapping[str, np.ndarray], ch_prev: str, ch_mid: str, ch_next: str
) -> float:
    """Deviation from straight, in degrees. 0 = a perfectly collinear continuation."""
    v1 = coord_map[ch_mid] - coord_map[ch_prev]
    v2 = coord_map[ch_next] - coord_map[ch_mid]
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    cos_angle = np.clip(float(np.dot(v1, v2) / (n1 * n2)), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def linearity_metrics(coords_mm) -> dict[str, float | int]:
    """Collinearity of >=3 points via SVD; NaNs for shorter runs."""
    coords_mm = np.asarray(coords_mm, dtype=float)
    n = len(coords_mm)
    if n < 3:
        return {"n": n, "pc1_frac": np.nan, "max_dev_mm": np.nan, "rms_dev_mm": np.nan}
    centered = coords_mm - coords_mm.mean(axis=0)
    try:
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        logger.warning(f"SVD failed for a run of {n} contacts; skipping collinearity QC")
        return {"n": n, "pc1_frac": np.nan, "max_dev_mm": np.nan, "rms_dev_mm": np.nan}
    var = singular ** 2
    pc1_frac = float(var[0] / var.sum()) if var.sum() else 1.0
    direction = vt[0]
    residual = centered - np.outer(centered @ direction, direction)
    dev = np.linalg.norm(residual, axis=1)
    return {
        "n": n,
        "pc1_frac": pc1_frac,
        "max_dev_mm": float(dev.max()),
        "rms_dev_mm": float(np.sqrt((dev ** 2).mean())),
    }


def _group_pc1(names: list[str], coord_map: Mapping[str, np.ndarray]) -> float:
    """PC1 fraction of a named group; NaN when fewer than 3 contacts have coordinates."""
    coords = [coord_map[n] for n in names if n in coord_map]
    if len(coords) < 3:
        return float("nan")
    return float(linearity_metrics(np.vstack(coords))["pc1_frac"])


# ---------------------------------------------------------------------------
# Step 2: composite-prefix re-parse
# ---------------------------------------------------------------------------
def reparse_composite(
    groups: Mapping[str, list[tuple[str, int]]],
    coord_map: Mapping[str, np.ndarray],
    *,
    pc1_linear: float = PC1_LINEAR,
    pc1_rescue: float = PC1_RESCUE,
    min_contacts: int = MIN_REPARSE_CONTACTS,
) -> tuple[dict[str, list[tuple[str, int]]], list[dict[str, Any]]]:
    """Split prefixes that actually hold two or more physical shafts.

    For a group that is not collinear, try absorbing ``k`` leading digits of the contact
    number into the prefix (``LTH114`` -> prefix ``LTH1``, contact 14). The split is
    accepted only if *every* resulting subgroup reaches ``pc1_rescue`` and holds at least
    ``min_contacts`` contacts, so a genuine 2D grid -- which has no such split -- is left
    alone for :func:`detect_planar` to handle.

    Segmentation alone cannot substitute for this. Sorting ``LTH`` by parsed integer
    yields 11..19, 21..29, 110..114, 210..213, so the two shafts *interleave* and the
    distance gate splits ``LTH1`` into two pieces with nine contacts of ``LTH2`` between
    them. It removes the wrong pairs but cannot restore ``LTH19-LTH110``.
    """
    out: dict[str, list[tuple[str, int]]] = {}
    records: list[dict[str, Any]] = []

    for prefix, ordered in groups.items():
        pc1 = _group_pc1([name for name, _ in ordered], coord_map)
        if not np.isfinite(pc1) or pc1 >= pc1_linear:
            out[prefix] = list(ordered)
            continue

        accepted: dict[str, list[tuple[str, int]]] | None = None
        accepted_k = 0
        for k in (1, 2):
            candidate: dict[str, list[tuple[str, int]]] = {}
            usable = True
            for name, _ in ordered:
                digits = name[len(prefix):]
                if len(digits) <= k:          # no digits left for the contact number
                    usable = False
                    break
                candidate.setdefault(prefix + digits[:k], []).append(
                    (name, int(digits[k:]))
                )
            if not usable or len(candidate) < 2:
                continue
            if any(len(v) < min_contacts for v in candidate.values()):
                continue
            if any(
                not np.isfinite(_group_pc1([n for n, _ in v], coord_map))
                or _group_pc1([n for n, _ in v], coord_map) < pc1_rescue
                for v in candidate.values()
            ):
                continue
            accepted, accepted_k = candidate, k
            break

        if accepted is None:
            out[prefix] = list(ordered)
            records.append({
                "prefix": prefix, "n_contacts": len(ordered), "pc1_frac": pc1,
                "action": "kept", "split_into": "",
            })
            continue

        for sub_prefix, entries in accepted.items():
            entries.sort(key=lambda item: item[1])
            out[sub_prefix] = entries
        logger.info(
            f"Re-parsed composite prefix {prefix!r} (PC1={pc1:.3f}) into "
            + ", ".join(
                f"{p}(n={len(v)}, PC1={_group_pc1([n for n, _ in v], coord_map):.3f})"
                for p, v in sorted(accepted.items())
            )
        )
        records.append({
            "prefix": prefix, "n_contacts": len(ordered), "pc1_frac": pc1,
            "action": f"split_k{accepted_k}",
            "split_into": ",".join(sorted(accepted)),
        })

    return out, records


# ---------------------------------------------------------------------------
# Step 3: planar (grid) detection
# ---------------------------------------------------------------------------
def detect_planar(
    groups: Mapping[str, list[tuple[str, int]]],
    ch_types: Mapping[str, str] | None,
    coord_map: Mapping[str, np.ndarray],
    *,
    min_contacts: int = PLANAR_MIN_CONTACTS,
    pc1_linear: float = PC1_LINEAR,
    allow: Iterable[str] = (),
) -> dict[str, dict[str, Any]]:
    """Return ``{prefix: reason}`` for groups that are 2D arrays rather than 1D shafts.

    Primary rule: the channel type is ``ecog`` and the group has more than
    ``min_contacts`` contacts. This comes straight from ``channels.tsv``, so it needs no
    geometry threshold, and it separates cleanly -- ECoG contacts sit ~9.5 mm apart,
    sEEG ~3.7 mm, with no overlap. It also keeps 4-contact subdural *strips*, which are
    effectively linear, out of the skip list.

    Fallback for montages with no type information: a group that is both non-collinear
    and large. This runs after :func:`reparse_composite`, so a composite sEEG prefix has
    already been split and will not be mistaken for a grid.
    """
    allow = set(allow)
    planar: dict[str, dict[str, Any]] = {}
    for prefix, ordered in groups.items():
        if prefix in allow or len(ordered) <= min_contacts:
            continue
        names = [name for name, _ in ordered]
        types = {str(ch_types.get(n, "")).lower() for n in names} if ch_types else set()
        pc1 = _group_pc1(names, coord_map)
        if "ecog" in types:
            reason = "ecog_grid"
        elif not types and np.isfinite(pc1) and pc1 < pc1_linear:
            reason = "non_collinear"
        else:
            continue
        planar[prefix] = {
            "prefix": prefix, "n_contacts": len(ordered),
            "pc1_frac": pc1, "reason": reason,
        }
        logger.warning(
            f"Prefix {prefix!r} looks like a planar array ({reason}, n={len(ordered)}, "
            f"PC1={pc1:.3f}); skipping bipolar pairing for it"
        )
    return planar


# ---------------------------------------------------------------------------
# Step 4: segmentation and pairing
# ---------------------------------------------------------------------------
def segment_shafts(
    ordered: list[tuple[str, int]],
    coord_map: Mapping[str, np.ndarray],
    max_dist_mm: float = 20.0,
    max_turn_deg: float = 60.0,
) -> tuple[list[list[tuple[str, int]]], list[dict[str, Any]]]:
    """Split one shaft's ordered contacts into 3D-contiguous segments.

    Returns the segments plus a record for every numerically adjacent pair that was *not*
    joined, with the reason (``missing_coordinate`` / ``distance`` / ``turn_angle``).
    """
    if not ordered:
        return [], []

    segments: list[list[tuple[str, int]]] = [[ordered[0]]]
    skipped: list[dict[str, Any]] = []

    for ch_b, num_b in ordered[1:]:
        ch_a, _ = segments[-1][-1]
        if ch_a not in coord_map or ch_b not in coord_map:
            skipped.append({
                "ch1": ch_a, "ch2": ch_b, "dist_mm": np.nan, "turn_deg": np.nan,
                "reason": "missing_coordinate",
            })
            segments.append([(ch_b, num_b)])
            continue

        d_mm = dist_mm(coord_map, ch_a, ch_b)
        turn_deg = np.nan
        break_segment = d_mm > max_dist_mm
        reason = "distance" if break_segment else ""

        if not break_segment and len(segments[-1]) >= 2:
            ch_prev, _ = segments[-1][-2]
            if ch_prev in coord_map:
                turn_deg = turn_angle_deg(coord_map, ch_prev, ch_a, ch_b)
                if turn_deg > max_turn_deg:
                    break_segment = True
                    reason = "turn_angle"

        if break_segment:
            skipped.append({
                "ch1": ch_a, "ch2": ch_b, "dist_mm": d_mm,
                "turn_deg": turn_deg, "reason": reason,
            })
            segments.append([(ch_b, num_b)])
        else:
            segments[-1].append((ch_b, num_b))

    return segments, skipped


def bipolar_channel_name(
    subject: str,
    prefix: str,
    n1: int,
    n2: int,
    *,
    max_len: int = EDF_LABEL_MAX_LEN,
    on_overflow: str = "raise",
    taken: set[str] | None = None,
) -> tuple[str, str]:
    """Return ``(label, scheme)`` for a bipolar pair, fitting EDF's 16-character limit.

    ``scheme`` is ``plain`` / ``nounderscore`` / ``truncated``.

    ``on_overflow="raise"`` is the default, inverting upstream's silent fallback. Across
    both datasets the longest emitted label is exactly 16 characters and nothing
    overflows, so a fallback name is not a routine event -- it means a montage with an
    unaudited naming scheme has arrived. The fallback forms also break
    ``parcellation._split_bipolar_name``: dropping the underscore is recoverable, but
    truncating the prefix destroys information no parser can restore. Failing loudly is
    better than silently renaming channels. MNE's EDF exporter raises on >16 characters
    anyway, so this only moves the error earlier and makes it readable.
    """
    plain = f"{subject}_{prefix}{n1}-{n2}"
    if len(plain) <= max_len and (taken is None or plain not in taken):
        return plain, "plain"
    if on_overflow == "raise":
        raise ValueError(
            f"Bipolar label {plain!r} is {len(plain)} characters, over the EDF limit of "
            f"{max_len}. Set [preproc.bipolar] on_name_overflow = 'fallback' to shorten "
            f"it automatically, but note that a shortened label cannot be parsed back "
            f"into its endpoint contacts -- the pair sidecar becomes mandatory."
        )
    if on_overflow != "fallback":
        raise ValueError(f"on_overflow must be 'raise' or 'fallback'; got {on_overflow!r}")

    candidate = f"{subject}{prefix}{n1}-{n2}"
    if len(candidate) <= max_len and (taken is None or candidate not in taken):
        return candidate, "nounderscore"
    short = prefix
    while len(short) > 1:
        short = short[:-1]
        for template in (f"{subject}_{{stem}}", f"{subject}{{stem}}"):
            name = template.format(stem=f"{short}{n1}-{n2}")
            if len(name) <= max_len and (taken is None or name not in taken):
                return name, "truncated"
    raise ValueError(
        f"Cannot build a unique bipolar label <= {max_len} chars for "
        f"{subject} {prefix}{n1}-{n2}"
    )


@dataclass
class BipolarGates:
    """Every threshold that changes which pairs exist, in one serialisable object."""

    max_pair_dist_mm: float = 20.0
    max_turn_deg: float = 60.0
    require_coords: bool = True
    skip_planar: bool = True
    planar_allow: tuple[str, ...] = ()
    split_composite: bool = True
    edf_label_max_len: int = EDF_LABEL_MAX_LEN
    on_name_overflow: str = "raise"
    pc1_var_flag: float = PC1_LINEAR
    max_dev_flag_mm: float = MAX_DEV_FLAG_MM
    gates_version: str = "unversioned"

    @classmethod
    def from_config(cls, cfg, overrides: Mapping[str, Any] | None = None) -> "BipolarGates":
        """Build gates from ``dataset.toml`` ``[preproc.bipolar]``; CLI overrides win."""
        table: dict[str, Any] = {}
        if cfg is not None:
            table = dict(cfg.table("preproc").get("bipolar", {}) or {})
        for key, value in (overrides or {}).items():
            if value is not None:
                table[key] = value
        known = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = set(table) - known - {"source_pipeline", "qc_dir"}
        if unknown:
            logger.warning(f"Ignoring unknown [preproc.bipolar] keys: {sorted(unknown)}")
        kwargs = {k: v for k, v in table.items() if k in known}
        if "planar_allow" in kwargs:
            kwargs["planar_allow"] = tuple(kwargs["planar_allow"])
        return cls(**kwargs)


@dataclass
class BipolarBuildResult:
    pairs: list[tuple[str, str]] = field(default_factory=list)
    bipolar_names: list[str] = field(default_factory=list)
    segments: list[dict[str, Any]] = field(default_factory=list)
    pair_rows: list[dict[str, Any]] = field(default_factory=list)
    skipped_breaks: list[dict[str, Any]] = field(default_factory=list)
    orphans: list[dict[str, Any]] = field(default_factory=list)
    skipped_prefixes: list[dict[str, Any]] = field(default_factory=list)
    reparse_records: list[dict[str, Any]] = field(default_factory=list)


def build_bipolar_pairs(
    subject: str,
    ch_names: Iterable[str],
    coord_map: Mapping[str, np.ndarray],
    bads: set[str],
    ch_types: Mapping[str, str] | None = None,
    *,
    gates: BipolarGates | None = None,
) -> BipolarBuildResult:
    """Group, re-parse, filter, segment, and pair -- the whole shaft pipeline.

    ``coord_map`` must already be NaN-free (see :func:`coord_map_from_raw`); membership in
    it is treated as "this contact is localized".
    """
    gates = gates or BipolarGates()
    result = BipolarBuildResult()
    ch_names = list(ch_names)

    groups = group_by_prefix(ch_names)
    # Labels are always built from the *naive* parse, never the re-parsed one. A
    # re-parse changes what counts as the prefix (``X12`` becomes X1 contact 2), so
    # naming from it would rewrite every label on the shaft -- ``D0148_X12-13`` would
    # become ``D0148_X12-3``, which is both a gratuitous break with the existing
    # derivative and genuinely ambiguous to parse back. Keeping the naive parse means
    # re-parsing only ever *adds* the pairs it rescues and leaves every other name
    # byte-identical. Both members of a pair always share a naive prefix, because
    # re-parsed groups are subsets of naive ones.
    naive_lookup: dict[str, tuple[str, int]] = {
        name: (prefix, num)
        for prefix, ordered in groups.items()
        for name, num in ordered
    }
    if not coord_map:
        logger.warning(
            f"No montage coordinates for {subject}; skipping all bipolar pairing"
        )
        result.skipped_prefixes = [
            {"subject": subject, "prefix": p, "n_contacts": len(v),
             "pc1_frac": np.nan, "reason": "no_montage"}
            for p, v in sorted(groups.items())
        ]
        return result

    if gates.split_composite:
        groups, result.reparse_records = reparse_composite(
            groups, coord_map, pc1_linear=gates.pc1_var_flag
        )
        for record in result.reparse_records:
            record["subject"] = subject

    planar = (
        detect_planar(
            groups, ch_types, coord_map,
            pc1_linear=gates.pc1_var_flag, allow=gates.planar_allow,
        )
        if gates.skip_planar
        else {}
    )

    taken: set[str] = set()
    paired_contacts: set[str] = set()

    for prefix, ordered in sorted(groups.items()):
        if prefix in planar:
            result.skipped_prefixes.append({"subject": subject, **planar[prefix]})
            continue

        located = [name for name, _ in ordered if name in coord_map]
        if not located:
            logger.warning(
                f"No coordinates for prefix {prefix!r} on {subject}; skipping pairing"
            )
            result.skipped_prefixes.append({
                "subject": subject, "prefix": prefix, "n_contacts": len(ordered),
                "pc1_frac": np.nan, "reason": "no_coordinates",
            })
            continue

        segments, skipped = segment_shafts(
            ordered, coord_map,
            max_dist_mm=gates.max_pair_dist_mm, max_turn_deg=gates.max_turn_deg,
        )
        for row in skipped:
            result.skipped_breaks.append({"subject": subject, "prefix": prefix, **row})

        for seg_idx, segment in enumerate(segments):
            seg_names = [name for name, _ in segment]
            seg_coords = [coord_map[n] for n in seg_names if n in coord_map]
            # Upstream np.vstack()es this unconditionally and crashes on a segment made
            # entirely of uncoordinated contacts -- which its own segmentation guarantees
            # will exist. Guard instead.
            metrics = (
                linearity_metrics(np.vstack(seg_coords))
                if seg_coords
                else {"n": len(seg_names), "pc1_frac": np.nan,
                      "max_dev_mm": np.nan, "rms_dev_mm": np.nan}
            )
            flagged = bool(
                metrics["n"] >= 3
                and np.isfinite(metrics["pc1_frac"])
                and (
                    metrics["pc1_frac"] < gates.pc1_var_flag
                    or metrics["max_dev_mm"] > gates.max_dev_flag_mm
                )
            )
            result.segments.append({
                "subject": subject, "prefix": prefix, "segment_id": seg_idx,
                "contacts": ",".join(seg_names), "n_contacts": len(seg_names),
                "pc1_frac": metrics["pc1_frac"], "max_dev_mm": metrics["max_dev_mm"],
                "rms_dev_mm": metrics["rms_dev_mm"], "flagged": flagged,
            })
            if flagged:
                logger.warning(
                    f"Segment {subject} {prefix}[{seg_idx}] failed collinearity QC: "
                    f"PC1={metrics['pc1_frac']:.3f} max_dev={metrics['max_dev_mm']:.2f} mm"
                )

            for i in range(len(segment) - 1):
                ch1, n1 = segment[i]
                ch2, n2 = segment[i + 1]
                if ch1 in bads or ch2 in bads:
                    continue
                if ch1 not in coord_map or ch2 not in coord_map:
                    continue
                turn_deg = np.nan
                if i >= 1 and segment[i - 1][0] in coord_map:
                    turn_deg = turn_angle_deg(coord_map, segment[i - 1][0], ch1, ch2)

                name_prefix, name_n1 = naive_lookup[ch1]
                _, name_n2 = naive_lookup[ch2]
                label, scheme = bipolar_channel_name(
                    subject, name_prefix, name_n1, name_n2,
                    max_len=gates.edf_label_max_len,
                    on_overflow=gates.on_name_overflow,
                    taken=taken,
                )
                taken.add(label)
                result.pairs.append((ch1, ch2))
                result.bipolar_names.append(label)
                paired_contacts.update((ch1, ch2))
                result.pair_rows.append({
                    # `prefix`/`n1`/`n2` are what the label encodes (naive parse);
                    # `shaft` is the physical shaft after any composite re-parse.
                    "name": label, "contact_1": ch1, "contact_2": ch2,
                    "prefix": name_prefix, "n1": name_n1, "n2": name_n2,
                    "shaft": prefix, "segment_id": seg_idx,
                    "dist_mm": dist_mm(coord_map, ch1, ch2), "turn_deg": turn_deg,
                    "name_scheme": scheme,
                })

        for seg_idx, segment in enumerate(segments):
            for name, _ in segment:
                if name not in paired_contacts and name not in bads:
                    result.orphans.append({
                        "subject": subject, "prefix": prefix,
                        "segment_id": seg_idx, "contact": name,
                    })

    return result


# ---------------------------------------------------------------------------
# QC and sidecar output
# ---------------------------------------------------------------------------
_QC_COLUMNS = {
    "segments": ["subject", "prefix", "segment_id", "contacts", "n_contacts",
                 "pc1_frac", "max_dev_mm", "rms_dev_mm", "flagged"],
    "pairs": ["name", "contact_1", "contact_2", "prefix", "n1", "n2", "shaft",
              "segment_id", "dist_mm", "turn_deg", "name_scheme"],
    "skipped": ["subject", "prefix", "ch1", "ch2", "dist_mm", "turn_deg", "reason"],
    "orphans": ["subject", "prefix", "segment_id", "contact"],
    "skipped_prefixes": ["subject", "prefix", "n_contacts", "pc1_frac", "reason"],
    "reparse": ["subject", "prefix", "n_contacts", "pc1_frac", "action", "split_into"],
}


def write_qc_reports(qc_dir: str | Path, subject: str, build: BipolarBuildResult) -> None:
    """Write the per-subject shaft/pairing QC tables.

    Unlike upstream, ``skipped_prefixes`` is written out rather than only logged -- it is
    the table that says which whole electrodes were dropped, which is exactly what a
    reviewer needs to see.
    """
    qc_dir = Path(qc_dir)
    qc_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "segments": build.segments,
        "pairs": build.pair_rows,
        "skipped": build.skipped_breaks,
        "orphans": build.orphans,
        "skipped_prefixes": build.skipped_prefixes,
        "reparse": build.reparse_records,
    }
    for name, rows in tables.items():
        # Always emit a header, even when empty; a headerless empty TSV is unreadable.
        frame = pd.DataFrame(rows, columns=None if rows else _QC_COLUMNS[name])
        frame.to_csv(qc_dir / f"sub-{subject}_{name}.tsv", sep="\t", index=False)
    logger.info(f"Wrote bipolar QC reports for {subject} to {qc_dir}")


def write_pair_sidecar(
    tsv_path: str | Path,
    subject: str,
    build: BipolarBuildResult,
    gates: BipolarGates,
    extra_meta: Mapping[str, Any] | None = None,
) -> None:
    """Write the authoritative bipolar-name -> endpoint-contact mapping, plus provenance.

    This lives in its own file rather than as extra columns on ``electrodes.tsv`` because
    ``mne_bids.dig._write_electrodes_tsv`` rebuilds that file from a fresh OrderedDict of
    only ``name/x/y/z/size`` on every ``write_raw_bids`` call, so any extra column is
    silently wiped by the next partial re-run.
    """
    tsv_path = Path(tsv_path)
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        build.pair_rows, columns=None if build.pair_rows else _QC_COLUMNS["pairs"]
    )
    frame.to_csv(tsv_path, sep="\t", index=False)

    meta: dict[str, Any] = {
        "Description": "Bipolar channel to monopolar endpoint-contact mapping.",
        "Subject": subject,
        "GeneratedBy": "lexical_pipeline.preprocess.shaft",
        "Gates": asdict(gates),
        "NPairs": len(build.pair_rows),
        "NSkippedPrefixes": len(build.skipped_prefixes),
        "NOrphans": len(build.orphans),
    }
    meta.update(extra_meta or {})
    tsv_path.with_suffix(".json").write_text(json.dumps(meta, indent=4, default=str))
    logger.info(f"Wrote bipolar pair sidecar for {subject} to {tsv_path}")


def read_pair_sidecar(bids_root: str | Path, subject: str) -> pd.DataFrame | None:
    """Return the pair sidecar for a subject, or None when the derivative predates it."""
    pattern = f"sub-{subject}/ieeg/sub-{subject}*_desc-bipolar_pairs.tsv"
    matches = sorted(Path(bids_root, "derivatives", "bipolar").glob(pattern))
    if not matches:
        return None
    if len(matches) > 1:
        frames = [pd.read_csv(p, sep="\t") for p in matches]
        first = frames[0]
        for path, other in zip(matches[1:], frames[1:]):
            if not first.equals(other):
                raise ValueError(
                    f"Bipolar pair sidecars disagree for {subject}: "
                    f"{matches[0]} vs {path}"
                )
        return first
    return pd.read_csv(matches[0], sep="\t")
