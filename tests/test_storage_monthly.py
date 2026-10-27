from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ops.storage_guard import core, monthly
from tests import cleanup_temporary


class MonthlyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(cleanup_temporary, self.temp)
        self.base = Path(self.temp.name)
        self.source = self.base / "source"
        self.source.mkdir()
        self.backup = self.base / "backup"
        self.catalog = self.base / "catalog"
        (self.source / "data.bin").write_bytes(b"original payload")

    def run_backup(self, name):
        return monthly.backup_root(self.source, self.backup, self.catalog, name, 2)

    def tree(self, name):
        return self.backup / name / "tree"

    def test_versions_reuse_and_deletion_retention_with_restore_drill(self):
        (self.source / "keep.bin").write_bytes(b"unchanged")
        (self.source / "link").symlink_to("data.bin")
        first = self.run_backup("first")
        before = (self.tree("first") / "keep.bin").stat()
        (self.source / "data.bin").write_bytes(b"modified payload")
        (self.source / "new.bin").write_bytes(b"new")
        second = self.run_backup("second")
        self.assertEqual((self.tree("first") / "data.bin").read_bytes(), b"original payload")
        self.assertEqual((self.tree("second") / "data.bin").read_bytes(), b"modified payload")
        self.assertEqual(before.st_ino, (self.tree("second") / "keep.bin").stat().st_ino)
        self.assertEqual(before.st_mtime_ns, (self.tree("second") / "keep.bin").stat().st_mtime_ns)
        self.assertEqual(second["counts"]["reused"], 1)
        (self.source / "data.bin").unlink()
        third = self.run_backup("third")
        self.assertEqual(third["source_removed_paths"], 1)
        self.assertTrue((self.tree("second") / "data.bin").exists())
        restore = self.base / "isolated-restore"
        shutil.copytree(self.tree("first"), restore, symlinks=True)
        audit = core.audit_manifest(Path(first["manifest"]), restore, verify_hashes=True)
        self.assertTrue(audit.ok)
        self.assertFalse(audit.extra)
        self.assertTrue((restore / "link").is_symlink())

    def test_same_size_backup_corruption_is_not_reused(self):
        self.run_backup("first")
        prior = self.tree("first") / "data.bin"
        prior.write_bytes(b"corrupt! payload")
        result = self.run_backup("second")
        self.assertEqual(result["counts"]["copied"], 1)
        self.assertEqual((self.tree("second") / "data.bin").read_bytes(), b"original payload")
        self.assertEqual(prior.read_bytes(), b"corrupt! payload")

    def test_purged_previous_file_is_recopied(self):
        self.run_backup("first")
        (self.tree("first") / "data.bin").unlink()
        result = self.run_backup("second")
        self.assertEqual(result["counts"]["copied"], 1)

    def test_mode_change_does_not_modify_old_hardlink(self):
        os.chmod(self.source / "data.bin", 0o640)
        self.run_backup("first")
        os.chmod(self.source / "data.bin", 0o600)
        self.run_backup("second")
        self.assertEqual((self.tree("first") / "data.bin").stat().st_mode & 0o777, 0o640)
        self.assertEqual((self.tree("second") / "data.bin").stat().st_mode & 0o777, 0o600)

    def test_source_mutation_never_publishes_success(self):
        original = core._copy_and_verify
        def mutate(*args):
            result = original(*args)
            (self.source / "data.bin").write_bytes(b"concurrent writer")
            return result
        with patch.object(core, "_copy_and_verify", side_effect=mutate):
            with self.assertRaises(core.GuardError):
                self.run_backup("failed")
        self.assertFalse((self.backup / "failed").exists())
        self.assertFalse((self.catalog / "LATEST.json").exists())

    def test_external_symlinks_are_preserved_without_traversal(self):
        outside = self.base / "outside"
        outside.mkdir()
        (outside / "unrelated").write_bytes(b"outside scope")
        (self.source / "external").symlink_to(outside, target_is_directory=True)
        result = self.run_backup("first")
        _, entries, _ = core.read_manifest(Path(result["manifest"]), require_sidecar=True)
        self.assertNotIn("external/unrelated", [e.relative_path for e in entries])
        self.assertEqual(os.readlink(self.tree("first") / "external"), str(outside))

    def test_dry_run_writes_nothing(self):
        config = {"roots": [{"id": "test", "source": str(self.source)}],
                  "backup_root": str(self.backup), "catalog_root": str(self.catalog), "workers": 2}
        self.assertEqual(monthly.run(config), 0)
        self.assertFalse(self.catalog.exists())
        self.assertFalse(self.backup.exists())

    def test_one_failed_root_does_not_skip_remaining_roots(self):
        config = {"roots": [{"id": "bad", "source": str(self.source)},
                            {"id": "good", "source": str(self.source)}],
                  "backup_root": str(self.backup), "catalog_root": str(self.catalog), "workers": 2}
        actual = monthly.backup_root
        def fail_one(source, backup, catalog, run_id, workers, **kwargs):
            if catalog.name == "bad":
                raise core.GuardError("simulated I/O failure")
            return actual(source, backup, catalog, run_id, workers, **kwargs)
        with patch.object(monthly, "backup_root", side_effect=fail_one):
            self.assertEqual(monthly.run(config, execute=True), 2)
        self.assertTrue((self.catalog / "good" / "LATEST.json").exists())
        self.assertFalse((self.catalog / "LAST_SUCCESS.json").exists())
        self.assertEqual(json.loads((self.catalog / "LAST_ATTEMPT.json").read_text())["status"], "failed")

    def test_catalog_checksum_corruption_fails_closed(self):
        result = self.run_backup("first")
        with Path(result["manifest"]).open("a") as handle:
            handle.write("corruption\n")
        with self.assertRaises(core.GuardError):
            self.run_backup("second")


if __name__ == "__main__":
    unittest.main()
