import json
from pathlib import Path

import pytest
from ops.storage_guard import core, monthly, restore

PATTERNS = [f'derivatives/epoch({ref})/sub-*/{kind}'
            for ref in ('car', 'bipolar')
            for kind in ('epoch(raw)', 'epoch(band)(raw)')]


def test_selection_excludes_only_approved_epoch_families(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    excluded = [f'derivatives/epoch({ref})/sub-D0001/{kind}/data.h5'
                for ref in ('car', 'bipolar')
                for kind in ('epoch(raw)', 'epoch(band)(raw)')]
    kept = ['sub-D0001/ieeg/raw.edf', 'derivatives/clean/sub-D0001/data.edf',
            'derivatives/epoch(car)/sub-D0001/epoch(band)(power)/data.h5',
            'derivatives/epoch(bipolar)/sub-D0001/epoch(band)(zscore)/data.h5',
            'derivatives/epoch(bipolar)/sub-D0001/epoch(band)(diff)/data.h5',
            'derivatives/epoch(bipolar)_zscore_bak/sub-D0001/epoch(raw)/data.h5',
            'results/staging/derivatives/epoch(car)/sub-D0001/epoch(raw)/data.h5']
    for name in excluded + kept:
        p = source / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'fixture payload')
    backup, catalog = tmp_path / 'backup', tmp_path / 'catalog'
    first = monthly.backup_root(source, backup, catalog, 'full', 1)
    second = monthly.backup_root(source, backup, catalog, 'selected', 1,
                                 exclude_subtrees=PATTERNS)
    assert second['source_removed_paths'] == 0
    tree = backup / 'selected/tree'
    assert all((tree / n).is_file() for n in kept)
    assert all(not (tree / n).exists() for n in excluded)
    assert all((backup / 'full/tree' / n).is_file() for n in excluded)
    assert second['counts']['reused'] == len(kept)
    header, entries, _ = core.read_manifest(Path(second['manifest']), require_sidecar=True)
    assert header['exclude_subtrees'] == PATTERNS
    assert core.audit_manifest(Path(second['manifest']), tree, verify_hashes=True).ok
    restore.restore(backup / 'selected', tmp_path / 'drill', execute=True)
    with pytest.raises(core.GuardError, match='fresh restore only'):
        restore.restore(backup / 'selected', source, replace_original_root=source, execute=True)
    (source / kept[0]).unlink()
    third = monthly.backup_root(source, backup, catalog, 'removed', 1,
                                exclude_subtrees=PATTERNS)
    assert third['source_removed_paths'] == 1


@pytest.mark.parametrize('bad', ['../data', '/data', 'a//b', './data', 'a/**/b', '', 'a/../b'])
def test_invalid_exclusion_patterns_fail(bad):
    with pytest.raises(core.GuardError):
        monthly.validate_exclusions([bad])


def test_selected_source_change_check(tmp_path):
    (tmp_path / 'keep').write_text('old')
    (tmp_path / 'excluded').mkdir()
    (tmp_path / 'excluded/data').write_text('old')
    before = monthly.selected_entries(tmp_path, ['excluded'])
    (tmp_path / 'excluded/data').write_text('allowed change')
    monthly.check_source(tmp_path, before, ['excluded'])
    (tmp_path / 'keep').write_text('unexpected change')
    with pytest.raises(core.GuardError, match='source changed'):
        monthly.check_source(tmp_path, before, ['excluded'])


def test_retained_inventory_requires_full_hash_and_fresh_restore(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'keep').write_bytes(b'original')
    (source / 'retire').write_bytes(b'waveform')
    catalog, backup = tmp_path / 'catalog', tmp_path / 'backup'
    result = monthly.backup_root(source, backup, catalog, 'run', 1)
    snapshot = backup / 'run'
    (snapshot / 'VERIFIED.json').rename(snapshot / 'VERIFIED.pre-retention.json')
    (snapshot / 'tree/retire').unlink()
    _, entries, _ = core.read_manifest(Path(result['manifest']), require_sidecar=True)
    digest = core.write_manifest(snapshot / 'retained-completed.jsonl', root=source,
                                 root_id='fixture', snapshot_id='run',
                                 entries=[e for e in entries if e.relative_path != 'retire'],
                                 metadata={'target_root': str(snapshot / 'tree'), 'retention_pruned': True})
    monthly.write_json(snapshot / 'RETAINED.json',
                       {'status': 'retained-inventory-checked', 'snapshot': str(snapshot),
                        'manifest_sha256': digest})
    restored = tmp_path / 'restored'
    restore.restore(snapshot, restored, execute=True)
    assert (restored / 'keep').read_bytes() == b'original'
    assert not (restored / 'retire').exists()
    with pytest.raises(core.GuardError, match='fresh restore only'):
        restore.restore(snapshot, source, replace_original_root=source, execute=True)
    (snapshot / 'tree/keep').write_bytes(b'corrupt!')
    with pytest.raises(core.GuardError, match='audit failed'):
        restore.restore(snapshot, tmp_path / 'corrupt-drill', execute=True)
    assert not (tmp_path / 'corrupt-drill').exists()
