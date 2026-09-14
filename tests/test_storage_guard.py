from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ops.storage_guard import core
from tests import cleanup_temporary


class StorageGuardTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(cleanup_temporary, self._temporary_directory)
        self.base = Path(self._temporary_directory.name)

    def make_directory(self, name: str) -> Path:
        path = self.base / name
        path.mkdir(parents=True)
        return path

    @staticmethod
    def write_file(path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    @staticmethod
    def entry_map(root: Path) -> dict[str, core.Entry]:
        return {entry.relative_path: entry for entry in core.scan_tree(root)}


class ScanTests(StorageGuardTestCase):
    def test_scan_tree_is_deterministic_and_sorted(self) -> None:
        source = self.make_directory("source")
        self.write_file(source / "zeta.txt", b"z")
        self.write_file(source / "beta" / "last.bin", b"last")
        self.write_file(source / "alpha" / "second.bin", b"second")
        self.write_file(source / "alpha" / "first.bin", b"first")

        first = core.scan_tree(source)
        second = core.scan_tree(source)

        # atime can change during directory traversal, depending on mount policy.
        self.assertEqual(
            [dataclasses.replace(e, atime_ns=0) for e in first],
            [dataclasses.replace(e, atime_ns=0) for e in second],
        )
        relative_paths = [entry.relative_path for entry in first]
        self.assertEqual(relative_paths, sorted(relative_paths))
        self.assertEqual(
            relative_paths,
            [
                "alpha",
                "alpha/first.bin",
                "alpha/second.bin",
                "beta",
                "beta/last.bin",
                "zeta.txt",
            ],
        )

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks are unavailable")
    def test_scan_tree_records_symlink_without_following_it(self) -> None:
        source = self.make_directory("source")
        outside = self.make_directory("outside")
        self.write_file(outside / "secret.bin", b"not part of the source tree")
        os.symlink(outside, source / "external")

        entries = self.entry_map(source)

        self.assertEqual(set(entries), {"external"})
        self.assertEqual(entries["external"].entry_type, "symlink")
        self.assertEqual(entries["external"].symlink_target, os.fspath(outside))
        self.assertNotIn("external/secret.bin", entries)

    def test_read_manifest_rejects_unsafe_entry_paths(self) -> None:
        safe_entry = core.Entry(
            relative_path="placeholder",
            entry_type="file",
            size_bytes=0,
            mode=0o600,
            uid=os.getuid(),
            gid=os.getgid(),
            mtime_ns=0,
            atime_ns=0,
            ctime_ns=0,
            inode=1,
            nlink=1,
        )

        for unsafe_path in ("../escape", "nested/../../escape", "/absolute", ".", "", "bad\x00name"):
            with self.subTest(unsafe_path=unsafe_path):
                manifest = self.base / f"unsafe-{len(list(self.base.glob('unsafe-*')))}.jsonl"
                record = dataclasses.asdict(dataclasses.replace(safe_entry, relative_path=unsafe_path))
                record["record_type"] = "entry"
                header = {
                    "record_type": "manifest",
                    "schema_version": core.SCHEMA_VERSION,
                    "entry_count": 1,
                }
                manifest.write_text(
                    json.dumps(header, sort_keys=True)
                    + "\n"
                    + json.dumps(record, sort_keys=True)
                    + "\n",
                    encoding="utf-8",
                )

                with self.assertRaises(core.GuardError):
                    core.read_manifest(manifest)


class PlanningTests(StorageGuardTestCase):
    def test_plan_is_read_only_and_does_not_clobber_existing_target(self) -> None:
        source = self.make_directory("source")
        target = self.make_directory("target")
        self.write_file(source / "missing.bin", b"copy candidate")
        self.write_file(source / "existing.bin", b"new source value")
        self.write_file(target / "existing.bin", b"keep this target")
        existing_before = (target / "existing.bin").read_bytes()
        target_mtime_before = target.stat().st_mtime_ns

        plan = core.plan_missing(source, target, existing_policy="preserve")

        actions = {item.source.relative_path: item.action for item in plan.entries}
        self.assertEqual(actions["missing.bin"], "copy")
        self.assertEqual(actions["existing.bin"], "present")
        self.assertFalse((target / "missing.bin").exists())
        self.assertEqual((target / "existing.bin").read_bytes(), existing_before)
        self.assertEqual(target.stat().st_mtime_ns, target_mtime_before)

    def test_existing_mismatch_can_be_preserved_or_made_strict(self) -> None:
        source = self.make_directory("source")
        target = self.make_directory("target")
        self.write_file(source / "payload.bin", b"longer source payload")
        self.write_file(target / "payload.bin", b"target")

        preserve = core.plan_missing(source, target, existing_policy="preserve")
        strict = core.plan_missing(source, target, existing_policy="require-match")

        self.assertEqual(preserve.entries[0].action, "present")
        self.assertEqual(strict.entries[0].action, "conflict")
        preserve_result = core.execute_missing_plan(
            preserve,
            catalog_root=self.base / "catalog-preserve",
            root_id="dataset",
            workers=1,
        )
        self.assertEqual(preserve_result.copied_files, 0)
        self.assertEqual((target / "payload.bin").read_bytes(), b"target")

    def test_same_size_hash_mismatch_can_be_preserved_or_made_strict(self) -> None:
        source = self.make_directory("source")
        target = self.make_directory("target")
        self.write_file(source / "payload.bin", b"source")
        self.write_file(target / "payload.bin", b"target")

        preserve = core.plan_missing(
            source,
            target,
            existing_policy="preserve",
            verify_existing_hashes=True,
        )
        strict = core.plan_missing(
            source,
            target,
            existing_policy="require-match",
            verify_existing_hashes=True,
        )

        self.assertEqual(preserve.entries[0].action, "present")
        self.assertIn("SHA-256", preserve.entries[0].reason)
        self.assertEqual(strict.entries[0].action, "conflict")
        self.assertIn("SHA-256", strict.entries[0].reason)
        self.assertEqual((target / "payload.bin").read_bytes(), b"target")
        with self.assertRaises(core.GuardError):
            core.execute_missing_plan(
                strict,
                catalog_root=self.base / "catalog-strict",
                root_id="dataset",
                workers=1,
            )
        self.assertEqual((target / "payload.bin").read_bytes(), b"target")

    def test_unknown_existing_policy_is_rejected(self) -> None:
        source = self.make_directory("source")
        target = self.make_directory("target")
        with self.assertRaises(core.GuardError):
            core.plan_missing(source, target, existing_policy="overwrite")


class ExecutionTests(StorageGuardTestCase):
    def test_execute_copies_only_missing_file_and_records_verified_hash(self) -> None:
        source = self.make_directory("source")
        target = self.make_directory("target")
        content = b"verified recovery payload\n"
        self.write_file(source / "nested" / "payload.bin", content)

        plan = core.plan_missing(source, target, existing_policy="require-match")
        result = core.execute_missing_plan(
            plan,
            catalog_root=self.base / "catalog",
            root_id="nodelay-clean",
            workers=1,
        )

        self.assertEqual(result.copied_files, 1)
        self.assertEqual(result.copied_bytes, len(content))
        self.assertEqual((target / "nested" / "payload.bin").read_bytes(), content)
        expected_digest = hashlib.sha256(content).hexdigest()
        header, entries, extras = core.read_manifest(result.manifest_path)
        manifest_entries = {entry.relative_path: entry for entry in entries}
        self.assertEqual(header["status"], "complete")
        self.assertEqual(manifest_entries["nested/payload.bin"].content_sha256, expected_digest)
        self.assertEqual(extras["nested/payload.bin"]["result"], "copied")
        sidecar_digest = result.manifest_path.with_suffix(result.manifest_path.suffix + ".sha256")
        self.assertEqual(sidecar_digest.read_text(encoding="utf-8").split()[0], result.manifest_sha256)

    def test_metadata_policy_distinguishes_source_mtime_from_safe_scratch(self) -> None:
        source = self.make_directory("source")
        exact_target = self.make_directory("exact-target")
        scratch_target = self.make_directory("scratch-target")
        payload = source / "payload.bin"
        self.write_file(payload, b"metadata policy")
        old_timestamp_ns = 946_684_800_123_456_789
        os.utime(payload, ns=(old_timestamp_ns, old_timestamp_ns))
        entries = core.scan_tree(source)

        exact_plan = core.plan_missing(source, exact_target, entries, existing_policy="require-match")
        core.execute_missing_plan(
            exact_plan,
            catalog_root=self.base / "catalog",
            root_id="exact",
            workers=1,
            metadata_policy="source-mtime",
        )
        scratch_plan = core.plan_missing(source, scratch_target, entries, existing_policy="require-match")
        core.execute_missing_plan(
            scratch_plan,
            catalog_root=self.base / "catalog",
            root_id="scratch",
            workers=1,
            metadata_policy="safe-scratch",
        )

        self.assertEqual((exact_target / "payload.bin").stat().st_mtime_ns, old_timestamp_ns)
        self.assertGreater((scratch_target / "payload.bin").stat().st_mtime_ns, old_timestamp_ns)
        self.assertEqual(payload.stat().st_mtime_ns, old_timestamp_ns)

    def test_repeat_execution_is_a_no_op_for_target_data(self) -> None:
        source = self.make_directory("source")
        target = self.make_directory("target")
        self.write_file(source / "nested" / "payload.bin", b"stable")
        catalog = self.base / "catalog"

        first_plan = core.plan_missing(source, target, existing_policy="require-match")
        first_result = core.execute_missing_plan(
            first_plan,
            catalog_root=catalog,
            root_id="dataset",
            workers=1,
        )
        target_file = target / "nested" / "payload.bin"
        first_target_stat = target_file.stat()

        second_plan = core.plan_missing(source, target, existing_policy="require-match")
        second_result = core.execute_missing_plan(
            second_plan,
            catalog_root=catalog,
            root_id="dataset",
            workers=1,
        )

        self.assertEqual(first_result.copied_files, 1)
        self.assertEqual(second_result.copied_files, 0)
        self.assertEqual(second_result.copied_bytes, 0)
        self.assertEqual(target_file.read_bytes(), b"stable")
        self.assertEqual(target_file.stat().st_mtime_ns, first_target_stat.st_mtime_ns)
        self.assertEqual(target_file.stat().st_ino, first_target_stat.st_ino)

    def test_target_appearing_after_staging_is_not_clobbered(self) -> None:
        source = self.make_directory("source")
        target = self.make_directory("target")
        self.write_file(source / "payload.bin", b"planned source")
        plan = core.plan_missing(source, target, existing_policy="require-match")
        race_target = target / "payload.bin"

        def create_race_winner(
            completed: int,
            total: int,
            completed_bytes: int,
            relative_path: str,
        ) -> None:
            del completed, total, completed_bytes, relative_path
            if not race_target.exists():
                race_target.write_bytes(b"race winner")

        with self.assertRaisesRegex(core.GuardError, "target (appeared after staging|tree changed during the run)"):
            core.execute_missing_plan(
                plan,
                catalog_root=self.base / "catalog",
                root_id="dataset",
                workers=1,
                progress=create_race_winner,
            )

        self.assertEqual(race_target.read_bytes(), b"race winner")

    def test_atomic_promotion_cannot_clobber_a_post_check_race_winner(self) -> None:
        source = self.make_directory("source")
        target = self.make_directory("target")
        self.write_file(source / "payload.bin", b"planned source")
        plan = core.plan_missing(source, target, existing_policy="require-match")
        race_target = target / "payload.bin"
        original_lexists = core._lexists
        injected = False

        def inject_after_absence_check(path: Path) -> bool:
            nonlocal injected
            exists = original_lexists(path)
            if Path(path) == race_target and not exists and not injected:
                injected = True
                race_target.write_bytes(b"post-check race winner")
            return exists

        with mock.patch.object(core, "_lexists", side_effect=inject_after_absence_check):
            with self.assertRaisesRegex(core.GuardError, "refusing to overwrite|atomic promotion"):
                core.execute_missing_plan(
                    plan,
                    catalog_root=self.base / "catalog",
                    root_id="dataset",
                    workers=1,
                )

        self.assertTrue(injected)
        self.assertEqual(race_target.read_bytes(), b"post-check race winner")


class AuditTests(StorageGuardTestCase):
    def test_audit_reports_missing_size_and_hash_problems(self) -> None:
        source = self.make_directory("source")
        target = self.make_directory("target")
        self.write_file(source / "missing.bin", b"missing")
        self.write_file(source / "wrong-size.bin", b"expected size")
        self.write_file(source / "wrong-hash.bin", b"abcd")

        entries = [
            entry.with_hash(core.sha256_file(source / entry.relative_path))
            for entry in core.scan_tree(source)
        ]
        manifest = self.base / "manifest.jsonl"
        core.write_manifest(
            manifest,
            root=source,
            root_id="dataset",
            snapshot_id="snapshot",
            entries=entries,
        )
        self.write_file(target / "wrong-size.bin", b"short")
        self.write_file(target / "wrong-hash.bin", b"wxyz")

        result = core.audit_manifest(manifest, target, verify_hashes=True)

        self.assertEqual(result.checked, 3)
        self.assertFalse(result.ok)
        self.assertEqual([problem.relative_path for problem in result.missing], ["missing.bin"])
        mismatches = {problem.relative_path: problem.problem for problem in result.mismatched}
        self.assertIn("size is", mismatches["wrong-size.bin"])
        self.assertEqual(mismatches["wrong-hash.bin"], "SHA-256 differs")


class LockTests(StorageGuardTestCase):
    def test_lock_is_exclusive_and_is_removed_on_exit(self) -> None:
        lock_path = self.base / "catalog" / ".lock"

        with core.ExclusiveLock(lock_path):
            self.assertTrue(lock_path.exists())
            with self.assertRaises(core.GuardError):
                with core.ExclusiveLock(lock_path):
                    self.fail("a second holder unexpectedly acquired the lock")

        self.assertFalse(lock_path.exists())
        with core.ExclusiveLock(lock_path):
            self.assertTrue(lock_path.exists())
        self.assertFalse(lock_path.exists())


if __name__ == "__main__":
    unittest.main()
