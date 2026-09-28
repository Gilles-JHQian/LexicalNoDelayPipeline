"""JIA-158: recon identity, coordinate units and historical 3 mm defaults."""

import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from lexical_pipeline.config import DatasetConfig
from lexical_pipeline.preprocess import parcellation


class ParcellationHealthTests(unittest.TestCase):
    def setUp(self):
        self.cfg = DatasetConfig(
            {"preproc": {"recon_id_format": "D{n}",
                         "recon_subject_overrides": {"D0139": "D139A"}}},
            root="/unused", source="/unused/dataset.toml",
        )

    def test_recon_prefers_declared_variant_and_falls_back_to_plain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("D139", "D139A", "D139B"):
                atlas = root / name / "mri" / "aparc.a2009s+aseg.mgz"
                atlas.parent.mkdir(parents=True)
                atlas.touch()
            self.assertEqual(self.cfg.resolve_recon_id("D0139", tmp), "D139A")
            (root / "D139A" / "mri" / "aparc.a2009s+aseg.mgz").unlink()
            self.assertEqual(self.cfg.resolve_recon_id("D0139", tmp), "D139")
            (root / "D139" / "mri" / "aparc.a2009s+aseg.mgz").unlink()
            with self.assertRaises(FileNotFoundError):
                self.cfg.resolve_recon_id("D0139", tmp)  # never D139B

    def test_future_split_requires_explicit_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            atlas = Path(tmp) / "D107A" / "mri" / "aparc.a2009s+aseg.mgz"
            atlas.parent.mkdir(parents=True)
            atlas.touch()
            with self.assertRaises(FileNotFoundError):
                self.cfg.resolve_recon_id("D0107", tmp)
            self.cfg._d["preproc"]["recon_subject_overrides"]["D0107"] = "D107A"
            self.assertEqual(self.cfg.resolve_recon_id("D0107", tmp), "D107A")

    def test_sidecar_units_prevent_small_mm_coordinate_misread(self):
        with tempfile.TemporaryDirectory() as tmp:
            electrodes = Path(tmp) / "sub-D0139_space-ACPC_electrodes.tsv"
            sidecar = Path(tmp) / "sub-D0139_space-ACPC_coordsystem.json"
            sidecar.write_text(json.dumps({"iEEGCoordinateUnits": "mm"}))
            units = parcellation._electrode_units(electrodes)
            np.testing.assert_array_equal(parcellation._to_mm([5, 3, 2], units), [5, 3, 2])
            sidecar.write_text(json.dumps({"iEEGCoordinateUnits": "m"}))
            units = parcellation._electrode_units(electrodes)
            np.testing.assert_array_equal(parcellation._to_mm([.005, .003, .002], units), [5, 3, 2])

    def test_header_transform_contains_historical_two_voxel_correction(self):
        # Standard 1 mm conform: i=128-x, j=128-z, k=128+y (not 126+y).
        image = Mock()
        image.header.get_vox2ras_tkr.return_value = np.array(
            [[-1, 0, 0, 128], [0, 0, 1, -128], [0, -1, 0, 128], [0, 0, 0, 1]],
            dtype=float,
        )
        np.testing.assert_array_equal(
            parcellation.tkr_ras_to_voxel([5, 3, 2], image), [123, 126, 131]
        )

    def test_all_public_parcellation_defaults_are_historical_3mm(self):
        self.assertEqual(inspect.signature(parcellation.main).parameters["roi_method"].default, "sphere")
        self.assertEqual(inspect.signature(parcellation.main).parameters["radius_mm"].default, 3.0)
        self.assertEqual(inspect.signature(parcellation.load_parcellation).parameters["processing"].default, "3mm")


if __name__ == "__main__":
    unittest.main()
