import json
import os
import errno
from pathlib import Path
from unittest.mock import patch

import pytest
from ops.storage_guard import core, monthly

from ops.storage_guard import restore


@pytest.fixture
def checkpoint(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "sub").mkdir()
    (source / "sub" / "data.bin").write_bytes(b"checkpoint bytes")
    (source / "reference").symlink_to("sub/data.bin")
    monthly.backup_root(source, tmp_path / "backup", tmp_path / "catalog", "run", 1)
    return tmp_path / "backup" / "run", source


def test_fresh_restore_bytes_links_and_full_hash(checkpoint, tmp_path):
    snapshot, source = checkpoint
    destination = tmp_path / "drill"
    report = restore.restore(snapshot, destination, execute=True)
    assert report["status"] == "restored-verified"
    assert (destination / "sub/data.bin").read_bytes() == b"checkpoint bytes"
    assert os.readlink(destination / "reference") == "sub/data.bin"
    assert core.audit_manifest(snapshot / "source-completed.jsonl", destination, verify_hashes=True).ok


def test_replace_quarantines_modified_and_extra_files(checkpoint):
    snapshot, source = checkpoint
    (source / "sub/data.bin").write_bytes(b"new values")
    (source / "new-output").write_bytes(b"new output")
    report = restore.restore(snapshot, source, replace_original_root=source, execute=True)
    quarantine = Path(report["quarantine"])
    assert (source / "sub/data.bin").read_bytes() == b"checkpoint bytes"
    assert not (source / "new-output").exists()
    assert (quarantine / "sub/data.bin").read_bytes() == b"new values"
    assert (quarantine / "new-output").read_bytes() == b"new output"


def test_corrupted_backup_refuses_before_destination_write(checkpoint, tmp_path):
    snapshot, source = checkpoint
    (snapshot / "tree/sub/data.bin").write_bytes(b"CORRUPTION bytes")
    destination = tmp_path / "drill"
    with pytest.raises(core.GuardError, match="audit failed"):
        restore.restore(snapshot, destination, execute=True)
    assert not destination.exists()
    assert not list(tmp_path.glob(".drill.restore-*"))


def test_target_identity_mismatch(checkpoint, tmp_path):
    snapshot, source = checkpoint
    other = tmp_path / "different"
    other.mkdir()
    with pytest.raises(core.GuardError, match="identity"):
        restore.restore(snapshot, other, replace_original_root=other, execute=True)
    assert list(other.iterdir()) == []


def test_dry_run_no_mutation(checkpoint, tmp_path):
    snapshot, source = checkpoint
    before = {str(p.relative_to(tmp_path)): p.lstat() for p in tmp_path.rglob("*")}
    result = restore.restore(snapshot, source, replace_original_root=source)
    after = {str(p.relative_to(tmp_path)): p.lstat() for p in tmp_path.rglob("*")}
    assert result["status"] == "dry-run"
    assert before.keys() == after.keys()
    assert all((before[p].st_mtime_ns, before[p].st_size, before[p].st_ino) ==
               (after[p].st_mtime_ns, after[p].st_size, after[p].st_ino) for p in before)


def test_symlink_ancestor_refused(checkpoint, tmp_path):
    snapshot, source = checkpoint
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path)
    with pytest.raises(core.GuardError, match="symlink"):
        restore.restore(snapshot, alias / "drill", execute=True)


def test_unpinned_existing_destination_refused(checkpoint):
    snapshot, source = checkpoint
    with pytest.raises(core.GuardError, match="absent"):
        restore.restore(snapshot, source, execute=True)


def test_live_target_mutation_refuses_and_preserves_new_bytes(checkpoint):
    snapshot, source = checkpoint
    original = core._copy_and_verify
    def mutate(*args):
        result = original(*args)
        (source / "sub/data.bin").write_bytes(b"concurrent writer")
        return result
    with patch.object(core, "_copy_and_verify", side_effect=mutate):
        with pytest.raises(core.GuardError, match="source changed"):
            restore.restore(snapshot, source, replace_original_root=source, execute=True)
    assert (source / "sub/data.bin").read_bytes() == b"concurrent writer"
    assert not list(source.parent.glob(".source.restore-*.quarantine"))


def test_failed_promotion_rolls_back_original(checkpoint):
    snapshot, source = checkpoint
    (source / "sub/data.bin").write_bytes(b"keep before restore")
    original = restore.rename_new
    def fail_promotion(src, dst):
        if str(src).endswith(".staging"):
            raise OSError("simulated publish failure")
        return original(src, dst)
    with patch.object(restore, "rename_new", side_effect=fail_promotion):
        with pytest.raises(OSError, match="publish failure"):
            restore.restore(snapshot, source, replace_original_root=source, execute=True)
    assert (source / "sub/data.bin").read_bytes() == b"keep before restore"
    reports = list(source.parent.glob(".source.restore-*.json"))
    assert json.loads(reports[0].read_text())["rollback"] == "original-root-restored"


def test_newly_created_destination_not_overwritten(checkpoint, tmp_path):
    snapshot, source = checkpoint
    destination = tmp_path / "drill"
    original = restore.rename_new
    def race(src, dst):
        if dst == destination:
            destination.mkdir()
        return original(src, dst)
    with patch.object(restore, "rename_new", side_effect=race):
        with pytest.raises(FileExistsError):
            restore.restore(snapshot, destination, execute=True)
    assert destination.is_dir()
    assert list(destination.iterdir()) == []


def test_missing_file_hash_refused_even_with_updated_certificate(checkpoint, tmp_path):
    snapshot, source = checkpoint
    manifest = snapshot / "source-completed.jsonl"
    header, entries, _ = core.read_manifest(manifest, require_sidecar=True)
    entries = [entry.with_hash(None) if entry.entry_type == "file" else entry for entry in entries]
    digest = core.write_manifest(manifest, root=source, root_id="source", snapshot_id="run",
                                 entries=entries, metadata={"target_root": str(snapshot / "tree")})
    record = json.loads((snapshot / "VERIFIED.json").read_text())
    record["manifest_sha256"] = digest
    monthly.write_json(snapshot / "VERIFIED.json", record)
    with pytest.raises(core.GuardError, match="missing/invalid SHA-256"):
        restore.restore(snapshot, tmp_path / "drill", execute=True)


def test_backup_file_changed_during_stage_is_refused(checkpoint, tmp_path):
    snapshot, source = checkpoint
    original = core._copy_and_verify
    def mutate(*args):
        result = original(*args)
        if args[-1].entry_type == "file":
            (snapshot / "tree/sub/data.bin").write_bytes(b"changed backup!!")
        return result
    destination = tmp_path / "drill"
    with patch.object(core, "_copy_and_verify", side_effect=mutate):
        with pytest.raises(core.GuardError, match="source changed"):
            restore.restore(snapshot, destination, execute=True)
    assert not destination.exists()


def test_external_symlinks_restored_without_touching_target(checkpoint, tmp_path):
    snapshot, source = checkpoint
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_bytes(b"unrelated")
    (source / "external").symlink_to(outside)
    monthly.backup_root(source, tmp_path / "backup", tmp_path / "catalog", "external", 1)
    restore.restore(tmp_path / "backup/external", tmp_path / "drill", execute=True)
    assert (outside / "keep").read_bytes() == b"unrelated"
    assert os.readlink(tmp_path / "drill/external") == str(outside)


def test_recorded_source_alias_allows_drill_but_requires_canonical_pin(tmp_path):
    real = tmp_path / "canonical"
    source = real / "source"
    source.mkdir(parents=True)
    (source / "data").write_bytes(b"original")
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    recorded = alias / "source"
    monthly.backup_root(recorded, tmp_path / "backup", tmp_path / "catalog", "alias-run", 1)
    snapshot = tmp_path / "backup/alias-run"
    restore.restore(snapshot, tmp_path / "drill", execute=True)
    with pytest.raises(core.GuardError, match="symlink"):
        restore.restore(snapshot, recorded, replace_original_root=recorded, execute=True)
    (source / "data").write_bytes(b"changed")
    result = restore.restore(snapshot, source, replace_original_root=source, execute=True)
    assert (source / "data").read_bytes() == b"original"
    assert result["recorded_original_root"] == str(recorded)
    assert result["original_root"] == str(source)
    alias.unlink()
    replacement = tmp_path / "rebound"
    (replacement / "source").mkdir(parents=True)
    alias.symlink_to(replacement, target_is_directory=True)
    with pytest.raises(core.GuardError, match="identity"):
        restore.restore(snapshot, source, replace_original_root=source, execute=True)


def test_portable_fallback_replaces_only_reserved_empty_directory(tmp_path):
    source, target = tmp_path / "stage", tmp_path / "destination"
    source.mkdir()
    (source / "data").write_bytes(b"restored")
    mode = restore._portable_directory_rename(source, target)
    assert mode.startswith("portable-reserved")
    assert (target / "data").read_bytes() == b"restored"


def test_portable_fallback_existing_target_refused(tmp_path):
    source, target = tmp_path / "stage", tmp_path / "destination"
    source.mkdir()
    target.mkdir()
    with pytest.raises(FileExistsError):
        restore._portable_directory_rename(source, target)
    assert source.exists() and target.exists()


def test_portable_fallback_replaced_reservation_refused(tmp_path):
    source, target = tmp_path / "stage", tmp_path / "destination"
    source.mkdir()
    preserved = tmp_path / "saved-reservation"
    original = Path.iterdir
    def replace_reservation(path):
        if path == target and not preserved.exists():
            os.rename(target, preserved)
            target.mkdir()
        return original(path)
    with patch.object(Path, "iterdir", replace_reservation):
        with pytest.raises(core.GuardError, match="identity changed"):
            restore._portable_directory_rename(source, target)
    assert target.exists() and source.exists() and preserved.exists()


def test_portable_fallback_publish_error_allows_rollback(checkpoint):
    snapshot, source = checkpoint
    (source / "sub/data.bin").write_bytes(b"keep original current state")
    original = os.rename
    def fail_stage(src, dst):
        if str(src).endswith(".staging"):
            raise OSError("simulated portable publication failure")
        return original(src, dst)
    with patch.object(restore, "rename_new", restore._portable_directory_rename):
        with patch.object(os, "rename", side_effect=fail_stage):
            with pytest.raises(OSError, match="portable publication"):
                restore.restore(snapshot, source, replace_original_root=source, execute=True)
    assert (source / "sub/data.bin").read_bytes() == b"keep original current state"


def test_only_unsupported_errors_trigger_portable_fallback(tmp_path):
    from types import SimpleNamespace
    class FailingRename:
        def __call__(self, *args):
            return -1
    with patch.object(restore.ctypes, "CDLL", return_value=SimpleNamespace(renameat2=FailingRename())):
        for code in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
            with patch.object(restore.ctypes, "get_errno", return_value=code):
                with patch.object(restore, "_portable_directory_rename", return_value="portable") as fallback:
                    assert restore.rename_new(tmp_path / "a", tmp_path / "b") == "portable"
                    fallback.assert_called_once()
        with patch.object(restore.ctypes, "get_errno", return_value=errno.EEXIST):
            with patch.object(restore, "_portable_directory_rename") as fallback:
                with pytest.raises(FileExistsError):
                    restore.rename_new(tmp_path / "a", tmp_path / "b")
                fallback.assert_not_called()
