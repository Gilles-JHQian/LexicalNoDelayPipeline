"""Name-resolved, validated hard groups from a fixed concat-phase NMF basis."""
from pathlib import Path
import hashlib
import h5py
import numpy as np

NETWORKS = ('sensory', 'intermediate', 'motor')


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_component_groups(path, expected_sha256=None):
    """Read group identities by name, never by component position or LOSO label."""
    path = Path(path)
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError('NMF basis hash mismatch')
    with h5py.File(path) as f:
        channels = f['channel'].asstr()[:]
        names = f['component_names'].asstr()[:]
        weights, labels = f['W'][:], f['labels'][:]
        attrs = {k: str(v) for k, v in f.attrs.items()}
    if len(set(channels)) != len(channels):
        raise ValueError('Duplicate NMF channel names')
    if set(names) != set(NETWORKS) or len(names) != 3:
        raise ValueError(f'Expected three named networks, got {names}')
    if weights.shape != (len(channels), 3) or labels.shape != (len(channels),):
        raise ValueError('NMF dimensions do not match names/channels')
    if not np.isfinite(weights).all() or (weights < 0).any() or (weights.sum(1) <= 0).any():
        raise ValueError('Invalid NMF loadings')
    if not np.array_equal(labels, weights.argmax(1)):
        raise ValueError('NMF labels disagree with W.argmax')
    groups = {str(name): tuple(sorted(channels[labels == idx])) for idx, name in enumerate(names)}
    if any(not groups[name] for name in NETWORKS):
        raise ValueError('Empty NMF network')
    groups['nmfall'] = tuple(sorted(channels))
    return dict(groups=groups, sha256=digest, path=str(path.resolve()), attrs=attrs,
                subjects=sorted({c.split('_', 1)[0] for c in channels}))


def select_channels_by_name(data, channel_names, requested):
    """Select/reorder axis 1 with exact unique channel identity validation."""
    channel_names, requested = list(channel_names), list(requested)
    if len(set(channel_names)) != len(channel_names) or len(set(requested)) != len(requested):
        raise ValueError('Duplicate channel names')
    lookup = {name: i for i, name in enumerate(channel_names)}
    missing = set(requested) - lookup.keys()
    if missing:
        raise ValueError(f'Missing channels: {sorted(missing)}')
    return data[:, [lookup[c] for c in requested], :]
