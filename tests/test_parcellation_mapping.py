"""Anatomical regression contracts for JIA-246 (independent LUT + synthetic atlas)."""
from importlib.resources import files

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from lexical_pipeline.preprocess import parcellation as p
from lexical_pipeline.decoding.parc_utils import process_parc


def test_map_covers_destrieux_and_preserves_hemispheres():
    mapping = p.load_roi_mapping()
    lut = {}
    for line in (files('lexical_pipeline.data') / 'FreeSurferColorLUT.txt').read_text().splitlines():
        parts = line.split()
        if parts and parts[0].isdigit():
            lut[int(parts[0])] = parts[1]
    # Each hemisphere: Unknown plus 74 anatomically named Destrieux regions.
    for base, hemi, prefix in [(11100, 'L', 'ctx_lh_'), (12100, 'R', 'ctx_rh_')]:
        for number in range(base, base + 76):
            if number == base + 42:  # medial wall is not one of the 74 parcels
                continue
            label = lut[number]
            assert label.startswith(prefix)
            assert mapping[label].endswith(f'({hemi})')
    # Only deliberately retained old thalamus aliases may be absent from this LUT.
    assert set(mapping) - set(lut.values()) == {'Left-Thalamus-Proper', 'Right-Thalamus-Proper'}
    for label, roi in mapping.items():
        if label.startswith('ctx_lh_'):
            assert mapping[label.replace('ctx_lh_', 'ctx_rh_', 1)] == roi.replace('(L)', '(R)')


@pytest.mark.parametrize('hemi', ['lh', 'rh'])
def test_inferior_sulcus_is_not_superior_sulcus_or_inferior_gyrus(hemi):
    mapping = p.load_roi_mapping()
    assert p.consensus_roi([f'ctx_{hemi}_S_temporal_inf'], mapping) == ('ITS', False)
    assert p.consensus_roi([f'ctx_{hemi}_S_temporal_sup'], mapping) == ('STS', False)
    assert p.consensus_roi([f'ctx_{hemi}_G_temporal_inf'], mapping) == ('ITG', False)
    assert p.consensus_roi([f'ctx_{hemi}_S_temporal_sup', f'ctx_{hemi}_S_temporal_inf'], mapping) == ('STS–ITS', True)


@pytest.mark.parametrize('label,roi,hemi', [
    ('ctx_lh_S_temporal_inf', 'ITS', 'L'),
    ('ctx_rh_S_temporal_sup', 'STS', 'R'),
    ('ctx_lh_G_temporal_inf', 'ITG', 'L'),
    ('Left-Thalamus', 'Thal', 'L'),
    ('Right-Pallidum', 'Pallidum', 'R'),
    ('Right-Cerebral-White-Matter', 'Unknown', 'unknown'),
])
def test_sphere_anatomy_in_homogeneous_atlas(label, roi, hemi):
    data = np.ones((9, 9, 9), dtype=np.int32)
    image = nib.MGHImage(data, np.eye(4))
    xyz = nib.affines.apply_affine(image.header.get_vox2ras_tkr(), [4, 4, 4])
    table = pd.DataFrame([dict(name='contact', x=xyz[0], y=xyz[1], z=xyz[2])])
    result = p._assign_sphere(table, image, data, {1: label}, p.load_roi_mapping(), 3, 'mm')
    assert result.loc[0, 'label'] == ('Unknown' if roi == 'Unknown' else label)
    assert result.loc[0, 'roi'] == roi
    assert result.loc[0, 'hemi'] == hemi


def test_coarse_partition_retains_its_and_drops_bilateral_subcortex():
    labels = ['ITS', 'STS', 'ITG', 'Right-Pallidum', 'Left-Pallidum', 'Pallidum', 'Thal', 'CC_Central', 'CC_Mid_Anterior']
    frame = pd.DataFrame({'roi': labels})
    assert process_parc(frame, scheme='coarse_lobe').roi.tolist() == labels[:3] + ['DROP'] * 6


@pytest.mark.parametrize('body', [
    'atlas_label,gross_label\na,A\na,B\n',
    'atlas_label,gross_label\na,\n',
    'atlas_label,gross_label\na,   \n',
    'atlas_label,wrong\na,A\n',
])
def test_mapping_rejects_malformed_rows(tmp_path, body):
    path = tmp_path / 'mapping.csv'
    path.write_text(body)
    with pytest.raises(ValueError):
        p.load_roi_mapping(path)


def test_mapping_ignores_comments_and_hyphen_unknown_has_hemisphere(tmp_path):
    path = tmp_path / 'mapping.csv'
    path.write_text('gross_label,atlas_label\n# note\nITS(L),ctx_lh_S_temporal_inf\n')
    assert p.load_roi_mapping(path) == {'ctx_lh_S_temporal_inf': 'ITS(L)'}
    assert p._hemisphere(['ctx-rh-unknown']) == 'R'
