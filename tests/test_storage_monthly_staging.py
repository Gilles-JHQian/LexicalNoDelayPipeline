from __future__ import annotations

import errno
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ops.storage_guard import core, monthly
from tests import cleanup_temporary


class StagingCleanupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(cleanup_temporary, self.temp)
        self.base = Path(self.temp.name)
        self.staging = self.base / "staging"
        self.staging.mkdir()

    def test_nested_empty_directories_are_removed(self):
        (self.staging / "a" / "b").mkdir(parents=True)
        (self.staging / "c").mkdir()
        with patch.object(monthly.time, "sleep") as sleep:
            monthly.remove_empty_staging(self.staging)
        self.assertFalse(self.staging.exists())
        sleep.assert_not_called()

    def test_stale_file_listing_is_rewalked_without_unlink(self):
        walk = os.walk
        calls = 0

        def stale_once(*args, **kwargs):
            nonlocal calls
            calls += 1
            rows = list(walk(*args, **kwargs))
            if calls == 1:
                current, directories, files = rows[-1]
                rows[-1] = (current, directories, files + [".nfs-stale"])
            yield from rows

        with patch.object(monthly.os, "walk", side_effect=stale_once), \
             patch.object(monthly.os, "unlink") as unlink, \
             patch.object(monthly.time, "sleep") as sleep, \
             patch.object(monthly, "emit") as emit:
            monthly.remove_empty_staging(self.staging)
        self.assertFalse(self.staging.exists())
        self.assertEqual(calls, 2)
        unlink.assert_not_called()
        sleep.assert_called_once_with(1.0)
        self.assertEqual(emit.call_args_list[0].kwargs["pending"][0]["files"], [".nfs-stale"])
        self.assertEqual(emit.call_args_list[-1].kwargs["event"], "staging-cleanup-complete")

    def test_persistent_file_is_retained_and_named_after_bounded_retries(self):
        residue = self.staging / ".nfs-persistent"
        residue.write_bytes(b"never delete evidence")
        with patch.object(monthly.os, "unlink") as unlink, \
             patch.object(monthly.time, "sleep") as sleep, \
             patch.object(monthly, "emit") as emit:
            with self.assertRaisesRegex(core.GuardError, r"after 10 attempts:.*\.nfs-persistent"):
                monthly.remove_empty_staging(self.staging)
        self.assertEqual(residue.read_bytes(), b"never delete evidence")
        unlink.assert_not_called()
        self.assertEqual(sleep.call_count, 9)
        self.assertTrue(all(call.args == (1.0,) for call in sleep.call_args_list))
        self.assertEqual(emit.call_count, 9)

    def test_transient_rmdir_enotempty_rewalks_nested_tree(self):
        child = self.staging / "child"
        child.mkdir()
        rmdir = os.rmdir
        failures = 0

        def delayed(path, *args, **kwargs):
            nonlocal failures
            if Path(path) == child and failures == 0:
                failures += 1
                raise OSError(errno.ENOTEMPTY, "transient directory visibility", str(path))
            return rmdir(path, *args, **kwargs)

        with patch.object(monthly.os, "rmdir", side_effect=delayed), \
             patch.object(monthly.time, "sleep") as sleep, \
             patch.object(monthly, "emit") as emit:
            monthly.remove_empty_staging(self.staging)
        self.assertFalse(self.staging.exists())
        sleep.assert_called_once_with(1.0)
        self.assertEqual(emit.call_args_list[0].kwargs["pending"][0]["errno"], "ENOTEMPTY")

    def test_persistent_rmdir_enotempty_is_bounded(self):
        with patch.object(monthly.os, "rmdir", side_effect=OSError(errno.ENOTEMPTY, "busy")) as rmdir, \
             patch.object(monthly.time, "sleep") as sleep, \
             patch.object(monthly, "emit"):
            with self.assertRaisesRegex(core.GuardError, "after 10 attempts:.*ENOTEMPTY"):
                monthly.remove_empty_staging(self.staging)
        self.assertTrue(self.staging.is_dir())
        self.assertEqual(rmdir.call_count, 10)
        self.assertEqual(sleep.call_count, 9)

    def test_directory_and_broken_symlinks_fail_without_touching_targets(self):
        outside = self.base / "outside"
        outside.mkdir()
        (outside / "empty-child").mkdir()
        for target in (outside, self.base / "missing"):
            link = self.staging / "unexpected-link"
            link.symlink_to(target, target_is_directory=target == outside)
            with self.subTest(target=target), patch.object(monthly.time, "sleep") as sleep:
                with self.assertRaisesRegex(core.GuardError, "unexpected staging symlink:.*unexpected-link"):
                    monthly.remove_empty_staging(self.staging)
                sleep.assert_not_called()
                self.assertTrue(link.is_symlink())
                self.assertTrue((outside / "empty-child").is_dir())
            link.unlink()

    def test_symlink_staging_root_is_not_traversed(self):
        target = self.staging
        (target / "empty-child").mkdir()
        link = self.base / "root-link"
        link.symlink_to(target, target_is_directory=True)
        with self.assertRaisesRegex(core.GuardError, "unexpected staging symlink:.*root-link"):
            monthly.remove_empty_staging(link)
        self.assertTrue(link.is_symlink())
        self.assertTrue((target / "empty-child").is_dir())

    def test_rmdir_permission_error_is_not_retried(self):
        with patch.object(monthly.os, "rmdir", side_effect=PermissionError(errno.EACCES, "denied")), \
             patch.object(monthly.time, "sleep") as sleep:
            with self.assertRaises(PermissionError):
                monthly.remove_empty_staging(self.staging)
        self.assertTrue(self.staging.is_dir())
        sleep.assert_not_called()

    def test_walk_permission_error_is_not_suppressed(self):
        with patch.object(monthly.os, "scandir", side_effect=PermissionError(errno.EACCES, "denied")), \
             patch.object(monthly.time, "sleep") as sleep:
            with self.assertRaises(PermissionError):
                monthly.remove_empty_staging(self.staging)
        self.assertTrue(self.staging.is_dir())
        sleep.assert_not_called()

    def test_directory_disappearing_before_rmdir_is_already_clean(self):
        rmdir = os.rmdir

        def disappears(path):
            rmdir(path)
            raise FileNotFoundError(errno.ENOENT, "already removed", str(path))

        with patch.object(monthly.os, "rmdir", side_effect=disappears), \
             patch.object(monthly.time, "sleep") as sleep:
            monthly.remove_empty_staging(self.staging)
        self.assertFalse(self.staging.exists())
        sleep.assert_not_called()

    def test_unpromoted_file_keeps_partial_and_prevents_publication(self):
        source, backup, catalog = (self.base / name for name in ("source", "backup", "catalog"))
        source.mkdir()
        (source / "data.bin").write_bytes(b"verified payload")
        copy = core._copy_and_verify

        def copy_with_residue(source_root, staging_root, entry):
            result = copy(source_root, staging_root, entry)
            (staging_root / "unpromoted.tmp").write_bytes(b"retain for diagnosis")
            return result

        with patch.object(core, "_copy_and_verify", side_effect=copy_with_residue), \
             patch.object(monthly.time, "sleep"), patch.object(monthly, "emit"):
            with self.assertRaisesRegex(core.GuardError, "unpromoted.tmp"):
                monthly.backup_root(source, backup, catalog, "first", workers=1)
        partial = backup / ".partial-first"
        self.assertEqual((partial / "staging/unpromoted.tmp").read_bytes(), b"retain for diagnosis")
        self.assertEqual((partial / "tree/data.bin").read_bytes(), b"verified payload")
        self.assertFalse((backup / "first").exists())
        self.assertFalse((catalog / "first/VERIFIED.json").exists())
        self.assertFalse((catalog / "LATEST.json").exists())


if __name__ == "__main__":
    unittest.main()
