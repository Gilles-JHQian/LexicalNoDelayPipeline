"""Strict endpoint decisions, tissue safety and replaceable contact methods."""
import numpy as np
import pandas as pd
import nibabel as nib
import pytest
from lexical_pipeline.preprocess import parcellation as p, strict_parcellation as s

LUT = {0:'Unknown', 2:'Left-Cerebral-White-Matter',
       11:'ctx_lh_G_temp_sup-Lateral', 12:'ctx_lh_G_temp_sup-Plan_polar',
       13:'ctx_lh_G_temporal_middle', 14:'ctx_rh_G_temp_sup-Lateral',
       4:'Left-Lateral-Ventricle', 77:'WM-hypointensities', 251:'CC_Posterior'}
MAP = p.load_roi_mapping()


def test_tissue_sum_precedes_roi_vote_and_unknown_is_not_white():
    # Pool fine labels into STG, but compare total GM against total WM first.
    vote = s.contact_vote([11,12,2,4], [.25,.2,.4,.15], LUT, MAP)
    assert (vote['tissue'], vote['roi']) == ('gray_matter','STG')
    assert vote['fraction'] == pytest.approx(.45)
    vote = s.contact_vote([11,2,4], [.4,.45,.15], LUT, MAP)
    assert (vote['tissue'], vote['roi']) == ('white_matter','WM')
    vote = s.contact_vote([11,4,77], [.3,.4,.3], LUT, MAP)
    assert (vote['tissue'], vote['roi']) == ('other','Unknown')
    assert vote['other_fraction'] == pytest.approx(.7)
    vote = s.contact_vote([11,2], [.5,.5], LUT, MAP)
    assert (vote['tissue'], vote['roi']) == ('ambiguous','Unknown')
    assert s.tissue_kind('CC_Posterior', MAP) == 'white_matter'
    for label in ['Brain-Stem','Left-VentralDC','Left-choroid-plexus','ctx_lh_Unknown','Unmapped']:
        assert s.tissue_kind(label, MAP) == 'other'


def test_contact_roi_ambiguity_preserves_whole_kernel_denominator():
    vote = s.contact_vote([11,13,2], [.3,.3,.4], LUT, MAP)
    assert vote['tissue'] == 'gray_matter'
    assert vote['roi'] == 'Intersection'
    assert vote['fraction'] == pytest.approx(.3)
    vote = s.contact_vote([11,13,2], [.3,.24,.46], LUT, MAP)
    assert vote['roi'] == 'STG'  # exactly 80% is retained


def assignment(name, roi='STG', tissue='gray_matter', hemi='L', fraction=.7, label=None):
    return dict(name=name,roi=roi,tissue=tissue,hemi=hemi,fraction=fraction,
                label=label or ('ctx_lh_G_temp_sup-Lateral' if roi=='STG' else roi))


@pytest.mark.parametrize('second,expected,relation',[
    (assignment('B'), True, 'same_roi'),
    (assignment('B',label='ctx_lh_G_temp_sup-Plan_polar'), True, 'same_roi'),
    (assignment('B',roi='MTG'), False, 'different_roi_or_hemisphere'),
    (assignment('B',hemi='R'), False, 'different_roi_or_hemisphere'),
    (assignment('B',roi='WM',tissue='white_matter'), True, 'gray_white'),
    (assignment('B',roi='Unknown',tissue='other'), False, 'unresolved_endpoint'),
    (assignment('B',roi='Intersection'), False, 'unresolved_endpoint'),
    (assignment('B',roi='Unknown',tissue='ambiguous'), False, 'unresolved_endpoint'),
])
def test_pair_rule_and_endpoint_order_invariance(second, expected, relation):
    contacts = pd.DataFrame([assignment('A'),second])
    pairs = pd.DataFrame([dict(name='forward',contact_1='A',contact_2='B',physical_index_gap=1),
                          dict(name='reverse',contact_1='B',contact_2='A',physical_index_gap=1)])
    result = s.combine_pairs(pairs,contacts)
    assert result.valid_pair.tolist() == [expected,expected]
    assert result.pair_relation.tolist() == [relation,relation]
    assert result.roi.nunique() == result.label.nunique() == result.representative_contact.nunique() == 1
    if expected: assert result.roi.tolist() == ['STG','STG']


def test_no_white_or_unknown_only_rescue_and_gap_cannot_be_rescued():
    contacts = pd.DataFrame([assignment('A'),assignment('B',roi='WM',tissue='white_matter'),
                            assignment('C',roi='WM',tissue='white_matter'),
                            assignment('D',roi='Unknown',tissue='other')])
    pairs = pd.DataFrame([dict(name='ww',contact_1='B',contact_2='C',physical_index_gap=1),
                          dict(name='wu',contact_1='B',contact_2='D',physical_index_gap=1),
                          dict(name='gap',contact_1='A',contact_2='B',physical_index_gap=2)])
    r = s.combine_pairs(pairs,contacts)
    assert not r.valid_pair.any()
    assert r.exclusion_reason.tolist() == ['white_white','unresolved_endpoint','nonconsecutive_contacts']
    assert s.combine_pairs(pairs,contacts,pair_policy='all').valid_pair.tolist() == [False,False,True]
    with pytest.raises(ValueError,match='Missing endpoint'):
        s.combine_pairs(pairs,contacts.iloc[:-1])
    with pytest.raises(ValueError,match='duplicate'):
        s.combine_pairs(pairs,pd.concat([contacts,contacts.iloc[:1]]))


def test_custom_contact_table_controls_combination_without_atlas_sampling():
    contacts = pd.DataFrame([assignment('A',fraction=.6),assignment('B',fraction=.9,label='second_fine_label')])
    pairs = pd.DataFrame([dict(name='P',contact_1='A',contact_2='B',physical_index_gap=1)])
    result = s.combine_pairs(pairs,contacts).iloc[0]
    assert result['fraction'] == .6
    assert result['label'] == 'second_fine_label'
    assert result['representative_contact'] == 'B'
    assert result['contact_1_fraction'] == .6 and result['contact_2_fraction'] == .9


def test_gaussian_and_center_are_interchangeable_contact_methods():
    data = np.full((21,21,21), 2, np.int32)
    data[10,10,10] = 11
    image = nib.MGHImage(data,np.eye(4))
    world = nib.affines.apply_affine(image.header.get_vox2ras_tkr(),[10,10,10])
    contacts = pd.DataFrame([dict(name='A',x=world[0],y=world[1],z=world[2])])
    center = s.assign_contacts(contacts,image,data,LUT,MAP,method='center',units='mm')
    gauss = s.assign_contacts(contacts,image,data,LUT,MAP,units='mm')
    assert center.tissue.tolist() == ['gray_matter']
    assert gauss.tissue.tolist() == ['white_matter']
    np.testing.assert_allclose(gauss[['x','y','z']].to_numpy(),world[None,:]/1000)
    # Independent enumeration of the complete synthetic image's voxel centers.
    grid = np.array(list(np.ndindex(data.shape)))
    distances = np.linalg.norm(nib.affines.apply_affine(image.header.get_vox2ras_tkr(),grid)-world,axis=1)
    sigma=3.5/np.sqrt(8*np.log(2)); mask=distances <= 4*sigma
    weights=np.exp(-.5*(distances[mask]/sigma)**2)
    labels=data[tuple(grid[mask].T)]
    assert gauss.gray_matter_fraction.iloc[0] == pytest.approx(weights[labels==11].sum()/weights.sum())
    assert s.processing() == 'strict3p5mm'
    assert s.processing('center') == 'strictcenter'


def test_center_outside_volume_is_unknown_without_clipping():
    data=np.full((9,9,9),11,np.int32); image=nib.MGHImage(data,np.eye(4))
    world=nib.affines.apply_affine(image.header.get_vox2ras_tkr(),[-1,4,4])
    contacts=pd.DataFrame([dict(name='A',x=world[0],y=world[1],z=world[2])])
    result=s.assign_contacts(contacts,image,data,LUT,MAP,method='center',units='mm')
    assert result.roi.tolist()==['Unknown']
    assert result.outside_atlas_fraction.tolist()==[1.]
