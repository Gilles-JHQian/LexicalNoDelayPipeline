"""JIA-257: physical Gaussian sampling and explicit physical-pair eligibility."""
import json
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from lexical_pipeline.preprocess import parcellation as p, shaft


@pytest.mark.parametrize('spacing', [(1., 1., 1.), (2., .8, 1.3)])
def test_continuous_gaussian_matches_independent_full_volume_sampling(spacing):
    shape = (25, 25, 25)
    data = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    image = nib.MGHImage(data, np.diag([*spacing, 1.]))
    transform = image.header.get_vox2ras_tkr()
    center = nib.affines.apply_affine(transform, [12.23, 12.47, 11.88])
    labels, weights, outside = p._gaussian_samples(center, image, data, 3.5, 4.)
    # Independent world-coordinate enumeration over the ENTIRE synthetic atlas.
    indices = np.array(list(np.ndindex(shape)))
    world = nib.affines.apply_affine(transform, indices)
    distance = np.linalg.norm(world-center, axis=1)
    sigma = 3.5/(2*np.sqrt(2*np.log(2)))
    selected = distance <= 4*sigma
    expected_labels = data[tuple(indices[selected].T)]
    expected_weights = np.exp(-.5*(distance[selected]/sigma)**2)
    np.testing.assert_array_equal(labels, expected_labels)
    np.testing.assert_allclose(weights, expected_weights, atol=2e-15, rtol=2e-14)
    assert outside == 0
    assert np.exp(-.5*(1.75/sigma)**2) == pytest.approx(.5)
    assert p.gaussian_parameters()[0] == pytest.approx(1.486313150504)


def test_outside_atlas_weight_remains_unknown_without_clipping_center():
    data = np.ones((17, 17, 17), dtype=np.int32)
    image = nib.MGHImage(data, np.eye(4))
    xyz = nib.affines.apply_affine(image.header.get_vox2ras_tkr(), [-1., 8., 8.])
    labels, weights, outside = p._gaussian_samples(xyz, image, data, 3.5, 4.)
    assert outside == pytest.approx(weights[labels == 0].sum())
    assert outside/weights.sum() > .5
    vote = p._sphere_gross_vote(labels, {0:'Unknown', 1:'ctx_lh_G_temporal_inf'},
                                p.load_roi_mapping(), weights=weights)
    assert vote['unknown_fraction'] == pytest.approx(outside/weights.sum())
    assert vote['eligible_fraction'] + vote['unknown_fraction'] == pytest.approx(1.)


def test_weighted_vote_pools_fine_labels_and_retains_excluded_denominator():
    lut = {0:'Unknown', 1:'Left-Cerebral-White-Matter', 2:'ctx_lh_A', 3:'ctx_lh_B', 4:'ctx_lh_C'}
    mapping = {'ctx_lh_A':'STG(L)', 'ctx_lh_B':'STG(L)', 'ctx_lh_C':'MTG(L)'}
    labels = np.array([0,1,2,3,4])
    vote = p._sphere_gross_vote(labels, lut, mapping, weights=np.array([.1,.4,.18,.12,.2]))
    assert vote['roi'] == 'STG'
    assert vote['selected_label'] == 'ctx_lh_A'
    assert vote['fraction'] == pytest.approx(.3)
    assert vote['white_matter_fraction'] == pytest.approx(.4)
    assert vote['unknown_fraction'] == pytest.approx(.1)
    assert vote['winner_runnerup_margin'] == pytest.approx(.1)
    assert [g['weight'] for g in json.loads(vote['roi_votes'])] == pytest.approx([.3,.2])
    # A winner with 19% of the FULL kernel fails even if it is all eligible tissue.
    failed = p._sphere_gross_vote(np.array([1,2]), lut, mapping, weights=np.array([.81,.19]))
    assert failed['roi'] == 'Unknown'


@pytest.mark.parametrize('second,expected', [(.8,'A'), (.800001,'Intersection'), (1.,'Intersection')])
def test_weighted_intersection_boundary_and_hemisphere_separation(second, expected):
    vote = p._sphere_gross_vote(np.array([1,2]), {1:'ctx_lh_A',2:'ctx_rh_A'},
                                {'ctx_lh_A':'A(L)','ctx_rh_A':'A(R)'},
                                weights=np.array([1.,second]))
    assert vote['roi'] == expected
    assert len(json.loads(vote['roi_votes'])) == 2


def test_physical_indices_use_sidecar_shaft_not_display_numbers():
    assert shaft.physical_pair_indices(dict(shaft='RHT1',contact_1='RHT19',contact_2='RHT110')) == (9,10)
    assert shaft.physical_pair_indices(dict(shaft='RHT1',contact_1='RHT17',contact_2='RHT111')) == (7,11)
    with pytest.raises(ValueError):
        shaft.physical_pair_indices(dict(shaft='RHT1',contact_1='RHT19',contact_2='RHT21'))
    with pytest.raises(ValueError):
        shaft.physical_pair_indices(dict(contact_1='A1',contact_2='A2'))


@pytest.mark.parametrize('value', [0., -1., np.nan, np.inf])
def test_invalid_width_and_truncation(value):
    with pytest.raises(ValueError): p.gaussian_parameters(value,4.)
    with pytest.raises(ValueError): p.gaussian_parameters(3.5,value)


@pytest.mark.parametrize('include_consecutive', [True, False])
@pytest.mark.parametrize('roi_method', ['gaussian', 'strict', 'gaussian_wm'])
def test_main_stages_filtered_variant_and_public_reader(tmp_path, monkeypatch, include_consecutive, roi_method):
    root = tmp_path/'input'; output = tmp_path/'output'; recon = tmp_path/'recon'
    subject = 'D0001'
    data = np.full((25,25,25),11138,dtype=np.int32)  # actual LUT middle temporal gyrus
    image = nib.MGHImage(data,np.eye(4))
    atlas_path = recon/'D1/mri/aparc.a2009s+aseg.mgz'; atlas_path.parent.mkdir(parents=True)
    nib.save(image,atlas_path)
    monkeypatch.setattr(p._config,'load',lambda _: SimpleNamespace(
        bids_root=str(root),recon_dir=str(recon),resolve_recon_id=lambda *a:'D1'))
    points = nib.affines.apply_affine(image.header.get_vox2ras_tkr(),[[9,12,12],[12,12,12],[15,12,12]])/1000
    contacts = pd.DataFrame(points,columns=['x','y','z']); contacts.insert(0,'name',['A1','A3','A4'])
    endpoints = [('A1','A3')] + ([('A3','A4')] if include_consecutive else [])
    names = [f'{subject}_{a}-{b[1:]}' for a,b in endpoints]
    lookup = contacts.set_index('name')
    bipolar = pd.DataFrame([(lookup.loc[a]+lookup.loc[b])/2 for a,b in endpoints]).reset_index(drop=True)
    bipolar.insert(0,'name',names)
    protected = {}
    for description,table in [('clean',contacts),('bipolar',bipolar)]:
        if description == 'clean':
            # Unlocalized channels unused by any pair are legal in clean input.
            table = pd.concat([table,pd.DataFrame([dict(name='UNUSED1',x=np.nan,y=np.nan,z=np.nan)])],ignore_index=True)
        directory = root/f'derivatives/{description}/sub-{subject}/ieeg'; directory.mkdir(parents=True)
        electrodes = directory/f'sub-{subject}_space-ACPC_electrodes.tsv'
        table.to_csv(electrodes,sep='\t',index=False)
        electrodes.with_name(electrodes.name.replace('_electrodes.tsv','_coordsystem.json')).write_text(json.dumps({'iEEGCoordinateUnits':'m'}))
        protected[electrodes] = electrodes.read_bytes()
    pairs = root/f'derivatives/bipolar/sub-{subject}/ieeg/sub-{subject}_desc-bipolar_pairs.tsv'
    pd.DataFrame([dict(name=n,contact_1=a,contact_2=b,shaft='A') for n,(a,b) in zip(names,endpoints)]).to_csv(pairs,sep='\t',index=False)
    p.main(bids_root=str(root),recon_dir=str(recon),subject=subject,ref='bipolar',
           roi_method='gaussian' if roi_method == 'gaussian_wm' else roi_method,output_root=str(output),
           white_matter_policy='majority50' if roi_method == 'gaussian_wm' else 'exclude')
    result = p.load_parcellation(str(output),'bipolar',processing=('gauss3p5mmwm50' if roi_method == 'gaussian_wm' else p.gaussian_processing() if roi_method == 'gaussian' else 'strict3p5mm'))
    assert len(result) == int(include_consecutive)
    if include_consecutive:
        assert result['physical_index_gap'].tolist() == [1]
        assert result['name'].tolist() == [f'{subject}_A3-4']
        assert result['fraction'].iloc[0] == pytest.approx(1.)
    excluded_file = next(output.rglob('*_excludedpairs.tsv'))
    assert pd.read_csv(excluded_file,sep='\t')['name'].tolist() == [f'{subject}_A1-3']
    metadata = json.loads(next(output.rglob('*_aparc2009s.json')).read_text())
    if roi_method == 'strict':
        contacts = pd.read_csv(next(output.rglob('*_contacts.tsv')), sep='\t')
        decisions = pd.read_csv(next(output.rglob('*_pairdecisions.tsv')), sep='\t')
        assert len(decisions) == 1 + int(include_consecutive)
        assert len(contacts) == 2 + int(include_consecutive)
        assert contacts['roi'].eq('MTG').all()
        assert decisions['valid_pair'].sum() == int(include_consecutive)
    assert metadata['excluded_pairs'] == 1
    assert metadata['retained_pairs'] == int(include_consecutive)
    assert all(path.read_bytes() == data for path,data in protected.items())
    assert not (root/'derivatives/parcellation').exists()


@pytest.mark.parametrize('wm,expected', [(0.499999,'A'),(.5,'A'),(.500001,'WM'),(.9,'WM')])
def test_wm_majority_strict_boundary_and_priority(wm, expected):
    labels=np.array([1,2]); lut={1:'Left-Cerebral-White-Matter',2:'ctx_lh_A'}
    vote=p._sphere_gross_vote(labels,lut,{'ctx_lh_A':'A(L)'},
                             weights=np.array([wm,1-wm]),white_matter_policy='majority50')
    assert vote['roi']==expected
    assert vote['assignment_method']==p.GAUSSIAN_WM_MAJORITY_METHOD
    assert vote['fraction']==pytest.approx(wm if expected=='WM' else 1-wm)
    assert [g['roi'] for g in json.loads(vote['roi_votes'])]==['A']
    assert vote['eligible_winner_fraction']==pytest.approx(1-wm)
    assert vote['hemi']=='L'


def test_wm_majority_pools_labels_and_preserves_eligible_rules():
    lut={0:'Unknown',1:'Left-Cerebral-White-Matter',2:'Right-Cerebral-White-Matter',3:'ctx_lh_A',4:'ctx_lh_B'}
    mapping={'ctx_lh_A':'A(L)','ctx_lh_B':'B(L)'}
    for weights,expected in [([.0,.3,.21,.25,.24],'WM'),([.3,.5,0,.1,.1],'Unknown'),([0,.5,0,.26,.24],'Intersection')]:
        vote=p._sphere_gross_vote(np.arange(5),lut,mapping,weights=np.array(weights),white_matter_policy='majority50')
        assert vote['roi']==expected
    assert p.gaussian_processing(white_matter_policy='majority50')=='gauss3p5mmwm50'
    assert p.gaussian_processing()=='gauss3p5mm'
    with pytest.raises(ValueError): p.gaussian_processing(white_matter_policy='bad')
