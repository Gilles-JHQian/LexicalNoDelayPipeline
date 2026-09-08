from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from ops.storage_guard import core
from tests import cleanup_temporary


class AdditionalStorageGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(cleanup_temporary, temporary)
        self.base = Path(temporary.name)

    def test_manifest_sidecar_detects_tampering(self) -> None:
        source = self.base / "source"
        source.mkdir()
        (source / "payload").write_bytes(b"original")
        manifest = self.base / "manifest.jsonl"
        core.write_manifest(
            manifest,
            root=source,
            root_id="fixture",
            snapshot_id="snapshot",
            entries=core.scan_tree(source),
        )

        manifest.write_text(manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8")

        with self.assertRaisesRegex(core.GuardError, "SHA-256 mismatch"):
            core.read_manifest(manifest)

    def test_manifest_sidecar_can_be_required(self) -> None:
        source = self.base / "source"
        source.mkdir()
        (source / "payload").write_bytes(b"original")
        manifest = self.base / "manifest.jsonl"
        core.write_manifest(
            manifest,
            root=source,
            root_id="fixture",
            snapshot_id="snapshot",
            entries=core.scan_tree(source),
        )
        manifest.with_suffix(".jsonl.sha256").unlink()

        with self.assertRaisesRegex(core.GuardError, "sidecar is required"):
            core.read_manifest(manifest, require_sidecar=True)

    def test_audit_reports_but_does_not_fail_on_extra_paths(self) -> None:
        source = self.base / "source"
        target = self.base / "target"
        source.mkdir()
        target.mkdir()
        (source / "expected").write_bytes(b"value")
        (target / "expected").write_bytes(b"value")
        (target / "retained-extra").write_bytes(b"do not delete")
        manifest = self.base / "manifest.jsonl"
        core.write_manifest(
            manifest,
            root=source,
            root_id="fixture",
            snapshot_id="snapshot",
            entries=core.scan_tree(source),
        )

        result = core.audit_manifest(manifest, target)

        self.assertTrue(result.ok)
        self.assertEqual([problem.relative_path for problem in result.extra], ["retained-extra"])
        self.assertEqual((target / "retained-extra").read_bytes(), b"do not delete")

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks are unavailable")
    def test_missing_symlink_is_published_without_following(self) -> None:
        source = self.base / "source"
        target = self.base / "target"
        source.mkdir()
        target.mkdir()
        os.symlink("../../outside", source / "link")

        result = core.execute_missing_plan(
            core.plan_missing(source, target, existing_policy="require-match"),
            catalog_root=self.base / "catalog",
            root_id="fixture",
            workers=1,
        )

        self.assertEqual(result.copied_files, 1)
        self.assertTrue((target / "link").is_symlink())
        self.assertEqual(os.readlink(target / "link"), "../../outside")

    def test_source_times_policy_restores_original_atime_and_mtime(self) -> None:
        source = self.base / "source"
        target = self.base / "target"
        source.mkdir()
        target.mkdir()
        payload = source / "payload"
        payload.write_bytes(b"metadata")
        atime_ns = 946_684_700_111_111_111
        mtime_ns = 946_684_800_222_222_222
        os.utime(payload, ns=(atime_ns, mtime_ns))

        core.execute_missing_plan(
            core.plan_missing(source, target, existing_policy="require-match"),
            catalog_root=self.base / "catalog",
            root_id="fixture",
            workers=1,
            metadata_policy="source-times",
        )

        target_stat = (target / "payload").stat()
        self.assertEqual(target_stat.st_atime_ns, atime_ns)
        self.assertEqual(target_stat.st_mtime_ns, mtime_ns)

    def test_subset_restore_tolerates_retained_source_extras(self) -> None:
        source = self.base / "source"
        target = self.base / "target"
        source.mkdir()
        target.mkdir()
        (source / "selected").write_bytes(b"restore me")
        (source / "retained-extra").write_bytes(b"not in this manifest")
        selected = [
            entry
            for entry in core.scan_tree(source)
            if entry.relative_path == "selected"
        ]

        result = core.execute_missing_plan(
            core.plan_missing(
                source,
                target,
                selected,
                existing_policy="require-match",
                require_complete_source=False,
            ),
            catalog_root=self.base / "catalog",
            root_id="restore",
            workers=1,
        )

        self.assertEqual(result.copied_files, 1)
        self.assertEqual((target / "selected").read_bytes(), b"restore me")

    def test_frozen_content_hash_rejects_same_size_source_change(self) -> None:
        source = self.base / "source"
        target = self.base / "target"
        source.mkdir()
        target.mkdir()
        payload = source / "payload"
        payload.write_bytes(b"approved")
        frozen = core.scan_tree(source)[0]
        frozen = frozen.with_hash(core.sha256_file(payload))
        payload.write_bytes(b"modified")
        os.utime(payload, ns=(frozen.atime_ns, frozen.mtime_ns))
        plan = core.plan_missing(source, target, [frozen], existing_policy="require-match")

        with self.assertRaisesRegex(core.GuardError, "checksum changed"):
            core.execute_missing_plan(
                plan,
                catalog_root=self.base / "catalog",
                root_id="fixture",
                workers=1,
            )

        self.assertFalse((target / "payload").exists())


if __name__ == "__main__":
    unittest.main()
