"""Midpoint anatomy must be independent of endpoint anatomy (JIA-246)."""
import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from lexical_pipeline.preprocess import parcellation as p


@pytest.mark.parametrize('middle,expected,hemi', [
    ('ctx_lh_G_temporal_inf', 'ITG', 'L'),
    ('ctx_rh_S_temporal_inf', 'ITS', 'R'),
    ('Left-Cerebral-White-Matter', 'WM', 'L'),
    ('Unknown', 'Unknown', 'unknown'),
    ('Left-WM-hypointensities', 'Unknown', 'L'),
])
def test_endpoints_cannot_override_midpoint(monkeypatch, middle, expected, hemi):
    data = np.zeros((9, 9, 9), dtype=np.int32)
    data[2, 4, 4], data[4, 4, 4], data[6, 4, 4] = 1, 2, 3
    image = nib.MGHImage(data, np.eye(4))
    xyz = nib.affines.apply_affine(image.header.get_vox2ras_tkr(), [[2, 4, 4], [4, 4, 4], [6, 4, 4]])
    contacts = pd.DataFrame([dict(name=name, x=a[0], y=a[1], z=a[2]) for name,a in [('A1',xyz[0]),('A2',xyz[2])]])
    table = pd.DataFrame([dict(name='D0001_A1-2', x=xyz[1,0], y=xyz[1,1], z=xyz[1,2])])
    monkeypatch.setattr(p, '_load_electrodes', lambda *a: (contacts, ['unused']))
    monkeypatch.setattr(p, '_electrode_units', lambda *a: 'mm')
    monkeypatch.setattr(p, '_bipolar_endpoints', lambda *a: ({'D0001_A1-2': ('A1','A2')}, 'pair_sidecar'))
    labels = {0:'Unknown', 1:'ctx_rh_S_temporal_sup', 2:middle, 3:'ctx_lh_S_temporal_inf'}
    result = p._assign_center(table, 'D0001', '/unused', 'bipolar', image, data, labels, p.load_roi_mapping(), 'mm').iloc[0]
    assert (result.roi, result.hemi, result['mix']) == (expected, hemi, False)
    assert result['center'] == result['label'] == middle
    assert result.assignment_method == 'center-voxel-v2'
    assert result.contact_1_label == labels[1] and result.contact_2_label == labels[3]
    # The identity/coordinate QC still rejects a malformed stored midpoint.
    table.loc[0,'x'] += 0.1
    with pytest.raises(ValueError, match='disagree with their endpoint midpoints'):
        p._assign_center(table, 'D0001', '/unused', 'bipolar', image, data, labels, p.load_roi_mapping(), 'mm')


def test_car_still_samples_single_contact():
    data = np.ones((9, 9, 9), dtype=np.int32)
    image = nib.MGHImage(data, np.eye(4))
    xyz = nib.affines.apply_affine(image.header.get_vox2ras_tkr(), [4,4,4])
    frame = pd.DataFrame([dict(name='A1', x=xyz[0], y=xyz[1], z=xyz[2])])
    result = p._assign_center(frame, 'D0001', '/unused', 'car', image, data, {1:'ctx_lh_S_temporal_inf'}, p.load_roi_mapping(), 'mm').iloc[0]
    assert (result.roi, result.hemi, result['mix']) == ('ITS','L',False)
