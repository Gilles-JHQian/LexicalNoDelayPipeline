"""LP validation and compatibility of the historical UP sample grid."""
import csv
import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import mne
import numpy as np

from lexical_pipeline.lexicon.up_alignment import (
    load_last_phone_onsets, cut_landmark_aligned_epochs, cut_up_aligned_epochs,
)


class LandmarkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.csv = self.root / 'stim.csv'
        self.csv.write_text('content\na\nb\n')
        (self.root / 'a_phones.txt').write_text('0 .2 A\n.2 .4 B\n')
        (self.root / 'b_phones.txt').write_text('0 .5 C\n.5 .8 D\n')

    def test_last_start_not_end_and_wav_bounds(self):
        self.assertEqual(load_last_phone_onsets(self.csv, self.root,
            wav_durations={'a': .4, 'b': .8}), {'a': .2, 'b': .5})
        for durations in ({'a': .2, 'b': .8}, {'a': .4}, {'a': float('nan'), 'b': .8}):
            with self.assertRaises(ValueError):
                load_last_phone_onsets(self.csv, self.root, wav_durations=durations)

    def test_missing_file(self):
        (self.root / 'b_phones.txt').unlink()
        with self.assertRaises(FileNotFoundError):
            load_last_phone_onsets(self.csv, self.root)

    def test_invalid_annotations(self):
        for body in ('', '\n', '.2 .4 A\n.1 .3 B', '0 .4 A\n.3 .5 B',
                     '0 0 A', '-.1 .2 A', 'nan .2 A', '0 inf A', 'malformed'):
            with self.subTest(body=body):
                (self.root / 'b_phones.txt').write_text(body)
                with self.assertRaises(ValueError):
                    load_last_phone_onsets(self.csv, self.root)

    def test_invalid_csv(self):
        for body in ('wrong\na\n', 'content\n', 'content\na\na\n', 'content\n../bad\n'):
            with self.subTest(body=body):
                self.csv.write_text(body)
                with self.assertRaises(ValueError):
                    load_last_phone_onsets(self.csv, self.root)

    def raw(self, onsets=(3., 6.)):
        raw = mne.io.RawArray(np.arange(1000)[None, :] * 1e-8,
                             mne.create_info(['A1'], 100, 'seeg'), verbose=False)
        raw.set_annotations(mne.Annotations(onsets, [.8, .8],
            ['Auditory_stim/Yes_No/Word/a/CORRECT',
             'Auditory_stim/Yes_No/Nonword/b/NOISY_BSL']))
        events, ids = mne.events_from_annotations(raw, verbose=False)
        return raw, events, ids

    def test_rounding_padding_data_and_up_equivalence(self):
        raw, events, ids = self.raw()
        offsets = {'a': .205, 'b': .215}
        lp = cut_landmark_aligned_epochs(raw, events, ids, 'Yes_No', -1, 1.5, offsets)
        up = cut_up_aligned_epochs(raw, events, ids, 'Yes_No', -1, 1.5, offsets)
        np.testing.assert_array_equal(lp.events[:, 0], [320, 622])
        np.testing.assert_array_equal(lp.events, up.events)
        np.testing.assert_array_equal(lp.get_data(), up.get_data())
        np.testing.assert_array_equal(lp.times, up.times)
        np.testing.assert_allclose(lp.times[[0, -1]], [-1.5, 2.])
        np.testing.assert_array_equal(lp.get_data()[0, 0], raw.get_data()[0, 170:521])

    def test_missing_map_is_fatal_only_for_new_api(self):
        raw, events, ids = self.raw()
        with self.assertRaisesRegex(ValueError, "token 'b'"):
            cut_landmark_aligned_epochs(raw, events, ids, 'Yes_No', -1, 1.5, {'a': .2})
        old = cut_up_aligned_epochs(raw, events, ids, 'Yes_No', -1, 1.5, {'a': .2})
        self.assertEqual(len(old), 1)

    def test_boundary_drop_reports_source_event(self):
        raw, events, ids = self.raw(onsets=(.1, 6.))
        with self.assertRaisesRegex(ValueError, 'source event.*10, 0'):
            cut_landmark_aligned_epochs(raw, events, ids, 'Yes_No', -1, 1.5,
                                        {'a': .2, 'b': .5})

    def test_mismatch_is_fatal(self):
        raw, events, ids = self.raw()
        with self.assertRaisesRegex(ValueError, 'count mismatch'):
            cut_landmark_aligned_epochs(raw, events[:1], ids, 'Yes_No', -1, 1.5,
                                        {'a': .2, 'b': .5})

    def test_shared_baseline_is_never_written(self):
        from lexical_pipeline.preprocess import epoching
        from mne_bids import BIDSPath
        base = BIDSPath(root=str(self.root / 'derivatives/epoch(car)'), subject='X',
                       task='Test', description='Decision', processing='baseline',
                       extension='.h5', check=False)
        paths = [base.copy().update(datatype='epoch(raw)', suffix='raw'),
                 base.copy().update(datatype='epoch(band)(power)', suffix='highgamma')]
        for path in paths:
            path.mkdir(exist_ok=True)
            path.fpath.write_bytes(b'canonical baseline')
        task, baseline = MagicMock(), MagicMock()
        # All transforms stay on the mock so every output save is inspectable.
        for epoch in (task, baseline):
            for method in ('copy', 'crop', 'resample', 'shift_time'):
                getattr(epoch, method).return_value = epoch
        with patch.object(epoching, 'align_event_mapping'), patch.object(epoching.gamma, 'extract'):
            epoching.save_epochs_and_bands(task, baseline, 'Decision', 'LP', -1, 1.5,
                0, 128, MagicMock(root=str(self.root)), 'car', 'X', {}, 'Test',
                {'highgamma': (70, 200)}, save_baseline=False)
        baseline.save.assert_not_called()
        self.assertEqual(task.save.call_count, 3)
        for path in paths:
            self.assertEqual(path.fpath.read_bytes(), b'canonical baseline')


if __name__ == '__main__':
    unittest.main()
