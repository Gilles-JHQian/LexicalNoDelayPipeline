"""Joint phase preparation of fixed-network, trial-aligned pseudo-populations.

No P1 labels are used for QC. Missingness filters are intentionally the existing
50%-NaN/three-clean-trials rules, made joint and monotone across groups/phases.
"""
from collections import Counter
import os
from pathlib import Path
import tempfile
import h5py
import numpy as np
from lexical_pipeline.decomposition.component_groups import NETWORKS


def occurrence_ids(tokens):
    """Call on the complete source epoch sequence BEFORE any row/channel filter."""
    counts = Counter()
    out = []
    for token in tokens:
        counts[str(token)] += 1
        out.append(f'{token}_{counts[str(token)]}')
    return np.asarray(out, dtype=object)


def assemble_phase(blocks, candidate_channels):
    """Assemble subject blocks with explicit names and IDs; never positional join."""
    if not blocks:
        raise ValueError('No epoch blocks')
    times = np.asarray(blocks[0]['time'])
    trials = sorted({str(t) for b in blocks for t in b['trial_id']})
    channels = sorted(set(candidate_channels) & {str(c) for b in blocks for c in b['channel']})
    if not trials or not channels:
        raise ValueError('Empty phase candidates')
    row = {t: i for i, t in enumerate(trials)}
    col = {c: i for i, c in enumerate(channels)}
    data = np.full((len(trials), len(channels), len(times)), np.nan, dtype=np.float64)
    ownership = set()
    for b in blocks:
        if not np.array_equal(times, b['time']):
            raise ValueError('Epoch time grids disagree')
        if len(set(b['trial_id'])) != len(b['trial_id']) or len(set(b['channel'])) != len(b['channel']):
            raise ValueError('Duplicate source trial/channel identities')
        if set(b['channel']) & ownership:
            raise ValueError('Channels occur in multiple subject blocks')
        ownership.update(b['channel'])
        take = [i for i, c in enumerate(b['channel']) if c in col]
        data[np.ix_([row[t] for t in b['trial_id']], [col[b['channel'][i]] for i in take], np.arange(len(times)))] = b['X'][:, take]
    return {'X': data, 'trial_id': np.asarray(trials), 'channel': np.asarray(channels), 'time': times}


def joint_network_qc(phases, groups, max_nan=.5, min_clean=3):
    """Return identical row/column coordinates across phases at a fixed point."""
    if not phases or not 0 <= max_nan < 1 or min_clean < 1:
        raise ValueError('Invalid QC configuration')
    trials = sorted(set.intersection(*(set(p['trial_id']) for p in phases.values())))
    channels = sorted(set(groups['nmfall']) & set.intersection(*(set(p['channel']) for p in phases.values())))
    for p in phases.values():
        if len(set(p['trial_id'])) != len(p['trial_id']) or len(set(p['channel'])) != len(p['channel']):
            raise ValueError('Duplicate assembled identities')
    ledger = [{'iteration': 0, 'trials': len(trials), 'channels': len(channels),
               'missing_basis_channels': sorted(set(groups['nmfall']) - set(channels))}]
    arrays = {}
    for name, p in phases.items():
        r = {v: i for i, v in enumerate(p['trial_id'])}; c = {v: i for i, v in enumerate(p['channel'])}
        arrays[name] = p['X'][np.ix_([r[t] for t in trials], [c[n] for n in channels], np.arange(len(p['time'])))]
    trials, channels = np.asarray(trials), np.asarray(channels)
    while True:
        if not len(trials) or not len(channels):
            raise ValueError('Joint QC removed all trials/channels')
        good = np.ones(len(channels), dtype=bool)
        for x in arrays.values():
            clean = np.isfinite(x).all(axis=2)
            good &= (1-clean.mean(0) <= max_nan) & (clean.sum(0) >= min_clean)
        removed_channels = channels[~good].tolist()
        channels = channels[good]; arrays = {p: x[:, good] for p, x in arrays.items()}
        group_indices = {g: np.flatnonzero(np.isin(channels, groups[g])) for g in NETWORKS}
        if any(not len(i) for i in group_indices.values()):
            raise ValueError('Joint QC left an empty network')
        keep = np.ones(len(trials), dtype=bool)
        for x in arrays.values():
            for idx in group_indices.values():
                keep &= (~np.isfinite(x[:, idx]).all(axis=2)).mean(1) <= max_nan
        removed_trials = trials[~keep].tolist()
        trials = trials[keep]; arrays = {p: x[keep] for p, x in arrays.items()}
        ledger.append({'iteration': len(ledger), 'trials': len(trials), 'channels': len(channels),
                       'removed_channels': removed_channels, 'removed_trials': removed_trials})
        if not removed_channels and not removed_trials:
            break
    output = {p: dict(X=x, trial_id=trials.copy(), channel=channels.copy(), time=phases[p]['time']) for p, x in arrays.items()}
    return output, ledger


def atomic_h5(path, writer):
    """Stage locally, close and validate, then publish without replacing a file."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    fd, tmp = tempfile.mkstemp(prefix='.'+path.name+'.', dir=path.parent)
    os.close(fd)
    try:
        with h5py.File(tmp, 'w') as f:
            writer(f)
            f.flush()
        with h5py.File(tmp) as f:
            if 'X' in f:
                if f['X'].shape != (len(f['y']), len(f['channel']), len(f['time'])):
                    raise ValueError('Input H5 dimensions disagree')
            if 'accuracy' in f and not np.isfinite(f['accuracy'][:]).all():
                raise ValueError('Nonfinite decoding scores')
        os.link(tmp, path)  # atomic, same filesystem, refuses any existing target
    finally:
        os.unlink(tmp)
