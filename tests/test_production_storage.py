import tempfile
import unittest
from pathlib import Path
from lexical_pipeline.config import DatasetConfig
from lexical_pipeline.storage import require_dataset_output, guard_output_roots

class ProductionStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name); self.bids=self.base/'dataset'/'BIDS'
        self.bids.mkdir(parents=True)
    def test_results_and_derivatives_allowed(self):
        for sub in ('results/run/normalization','derivatives/epoch(bipolar)'):
            path=self.bids/sub
            self.assertEqual(require_dataset_output(path,self.bids),path)
            self.assertFalse(path.exists())
    def test_raw_code_other_dataset_and_avalon_rejected(self):
        for path in (self.bids/'sub-D0001',self.bids/'code/cache',self.base/'other/BIDS/results',self.base/'avalon/results'):
            with self.subTest(path=path),self.assertRaises(ValueError):require_dataset_output(path,self.bids)
    def test_symlink_escape_rejected(self):
        (self.bids/'results').mkdir();(self.bids/'results/escape').symlink_to(self.base/'outside')
        with self.assertRaises(ValueError):require_dataset_output(self.bids/'results/escape/file.h5',self.bids)
    def test_avalon_alias_is_read_only_compatibility(self):
        (self.base/'avalon').mkdir();(self.base/'avalon/old').symlink_to(self.bids/'results')
        with self.assertRaises(ValueError):require_dataset_output(self.base/'avalon/old/new.h5',self.bids)
    def test_invalid_config_fails_closed(self):
        cfg=DatasetConfig({'paths':{'bids_root':str(self.bids),'result_root':str(self.base/'avalon')}},str(self.base),'test')
        with self.assertRaises(ValueError): _=cfg.result_root
        cfg._d['paths']['result_root']=str(self.bids)
        self.assertEqual(cfg.result_root,str(self.bids))
    def test_explicit_override_and_result_root(self):
        guard_output_roots(__file__,bids_root=self.bids,result_root=self.bids,output_root=None)
        with self.assertRaises(ValueError):guard_output_roots(__file__,bids_root=self.bids,run_root=self.base/'outside')
    def test_nested_input_bids_uses_owning_dataset(self):
        code=self.bids/'code';code.mkdir()
        (code/'dataset.toml').write_text('[paths]\nbids_root = "'+str(self.bids)+'"\n')
        driver=code/'driver.py';driver.write_text('')
        staged=self.bids/'results/run/input-bids'
        guard_output_roots(driver,bids_root=staged,result_root=self.bids/'results/run/products')
        with self.assertRaises(ValueError):
            guard_output_roots(driver,bids_root=staged,result_root=self.base/'other')
