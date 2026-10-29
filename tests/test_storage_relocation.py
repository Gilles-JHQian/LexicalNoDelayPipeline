import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from ops.storage_guard import core, relocate

class RelocationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name); self.source = self.base/'source'; self.source.mkdir()
        (self.source/'data').write_bytes(b'original scientific payload')
        self.target = self.base/'BIDS'/'results'/'run'; self.target.parent.mkdir(parents=True)
        self.catalog = self.base/'catalog'
    def copy(self):
        plan = core.plan_missing(self.source,self.target,allow_missing_target=True)
        return core.execute_missing_plan(plan,catalog_root=self.catalog,root_id='test').manifest_path
    def test_relocation_preserves_bytes_and_alias(self):
        (self.source/'link').symlink_to('data')
        report = relocate.relocate(self.source,self.target,self.catalog)
        self.assertEqual(report['status'],'complete')
        self.assertTrue(self.source.is_symlink())
        self.assertEqual((self.source/'link').read_bytes(),b'original scientific payload')
        self.assertFalse(Path(report['quarantine']).exists())
    def test_target_tamper_keeps_source(self):
        manifest=self.copy(); (self.target/'data').write_bytes(b'corrupt')
        with self.assertRaises(core.GuardError): relocate.retire_verified(self.source,self.target,manifest)
        self.assertFalse(self.source.is_symlink())
        self.assertEqual((self.source/'data').read_bytes(),b'original scientific payload')
    def test_source_addition_keeps_source(self):
        manifest=self.copy(); (self.source/'new').write_bytes(b'new result')
        with self.assertRaises(core.GuardError): relocate.retire_verified(self.source,self.target,manifest)
        self.assertTrue((self.source/'new').exists())
    def test_existing_target_rejected(self):
        self.target.mkdir(); (self.target/'keep').write_bytes(b'keep')
        with self.assertRaises(core.GuardError): relocate.relocate(self.source,self.target,self.catalog)
        self.assertEqual((self.target/'keep').read_bytes(),b'keep')
    def test_escaping_relative_link_rejected(self):
        (self.source/'link').symlink_to('../external')
        with self.assertRaises(core.GuardError): relocate.relocate(self.source,self.target,self.catalog)
        self.assertFalse(self.target.exists())
    def test_explicit_bootstrap(self):
        manifest=self.copy()
        r=relocate.retire_verified(self.source,self.target,manifest,bootstrap_full_disk=True)
        self.assertEqual(r['bootstrap']['status'],'aliased')
        self.assertEqual((self.source/'data').read_bytes(),b'original scientific payload')
    def test_alias_failure_rolls_source_back(self):
        manifest=self.copy()
        with patch('ops.storage_guard.relocate.os.symlink', side_effect=OSError('test allocation failure')):
            with self.assertRaises(OSError): relocate.retire_verified(self.source,self.target,manifest)
        self.assertFalse(self.source.is_symlink())
        self.assertEqual((self.source/'data').read_bytes(), (self.target/'data').read_bytes())
    def test_manifest_cannot_retire_another_root(self):
        manifest=self.copy();other=self.base/'unrelated';other.mkdir();(other/'keep').write_text('keep')
        with self.assertRaises(core.GuardError): relocate.retire_verified(other,self.target,manifest)
        self.assertEqual((other/'keep').read_text(),'keep')
    def test_sidecar_preserves_adjacent_metadata(self):
        (self.source/'panel.canvas.json').write_text('metadata')
        report=relocate.relocate_file(self.source/'data',self.target/'data',self.catalog)
        self.assertEqual(report['status'],'complete')
        self.assertTrue((self.source/'data').is_symlink())
        self.assertEqual((self.source/'data').read_bytes(),b'original scientific payload')
        self.assertEqual((self.source/'panel.canvas.json').read_text(),'metadata')
    def test_sidecar_existing_target_is_never_overwritten(self):
        self.target.mkdir();(self.target/'data').write_bytes(b'existing')
        with self.assertRaises(core.GuardError):
            relocate.relocate_file(self.source/'data',self.target/'data',self.catalog)
        self.assertEqual((self.target/'data').read_bytes(),b'existing')
        self.assertFalse((self.source/'data').is_symlink())
