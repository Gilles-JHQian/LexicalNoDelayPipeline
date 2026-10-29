"""Production storage policy: dataset BIDS owns bulk scientific products.

Avalon owns figures and small summaries. Compatibility aliases there are for
reading historical provenance, never new production destinations. Validation
performs no filesystem mutation and resolves symlinks before accepting a path.
"""
from __future__ import annotations

from pathlib import Path


def require_dataset_output(path, bids_root, *, allow_bids_root=False) -> Path:
    """Validate a destination before mkdir/open, returning its canonical path."""
    requested = Path(path).expanduser().absolute()
    root = Path(bids_root).expanduser().resolve()
    if 'avalon' in {p.lower() for p in requested.parts}:
        raise ValueError(f'Production output cannot use Avalon (including aliases): {requested}; use {root}/results or derivatives')
    resolved = requested.resolve()
    allowed = [root / 'results', root / 'derivatives']
    if 'avalon' in {p.lower() for p in root.parts + resolved.parts}:
        raise ValueError(f'Production output resolves onto Avalon: {resolved}')
    if not ((allow_bids_root and resolved == root) or any(resolved.is_relative_to(p) for p in allowed)):
        raise ValueError(f'Production output must be inside dataset BIDS/results or BIDS/derivatives: {requested}; dataset={root}')
    return resolved


def driver_bids_root(driver_file) -> Path:
    """Resolve the owning dataset from the driver's config, independent of cwd."""
    from .config import load
    for parent in Path(driver_file).resolve().parents:
        candidate = parent / 'dataset.toml'
        if candidate.is_file():
            return Path(load(str(candidate)).bids_root)
    raise FileNotFoundError(f'No owning dataset.toml for {driver_file}')


def guard_output_roots(driver_file, *, bids_root=None, **outputs):
    """Check explicit producer overrides; None means use the validated default."""
    try:
        configured = driver_bids_root(driver_file).resolve()
    except FileNotFoundError:
        if bids_root is None:
            raise
        configured = Path(bids_root).resolve()
    supplied = Path(bids_root).resolve() if bids_root is not None else configured
    # A staged input-BIDS tree still belongs to its enclosing configured dataset.
    # A genuinely different explicit dataset (including a test fixture) owns its outputs.
    root = configured if supplied.is_relative_to(configured) else supplied
    for name, value in outputs.items():
        if value is not None:
            require_dataset_output(value, root, allow_bids_root=name == 'result_root')


def guard_cli_outputs(args, driver_file):
    """Validate conventional output options immediately after argument parsing."""
    names = ('result_root', 'output_root', 'normalization_output_root', 'run_root',
             'audit_root', 'transaction')
    guard_output_roots(driver_file, bids_root=getattr(args, 'bids_root', None), **{name: getattr(args, name) for name in names if hasattr(args, name)})
    return args
