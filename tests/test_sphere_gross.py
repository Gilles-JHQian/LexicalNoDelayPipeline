"""Scientific contracts for gross-ROI plurality, denominator and sphere radius."""
import json
import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from lexical_pipeline.preprocess import parcellation as p

LABELS={1:'ctx_lh_A1',2:'ctx_lh_A2',3:'ctx_lh_B',4:'Left-Cerebral-White-Matter',5:'Unknown',6:'ctx_rh_A1',7:'Left-WM-hypointensities'}
MAPPING={'ctx_lh_A1':'A (L)','ctx_lh_A2':'A (L)','ctx_lh_B':'B (L)','ctx_rh_A1':'A (R)'}

def vote(counts):
    return p._sphere_gross_vote(np.concatenate([np.repeat(i,n) for i,n in counts.items()]),LABELS,MAPPING)


def test_pool_before_ranking_and_intersection():
    # Each A fine label loses to B, but combined A wins decisively.
    r=vote({1:30,2:25,3:35,4:10})
    assert r['roi']=='A' and r['selected_label']=='ctx_lh_A1'
    assert r['fraction']==.55 and r['label_fraction']==.30
    assert r['2nd roi']=='B' and r['2nd roi fraction']==.35
    assert len(json.loads(r['roi_votes']))==2


def test_excluded_voxels_still_in_denominator():
    assert vote({1:19,4:81})['roi']=='Unknown'
    r=vote({1:10,2:10,4:80})
    assert r['roi']=='A' and r['fraction']==.20
    assert vote({1:25,4:75})['roi']=='A'
    assert vote({4:80,5:10,7:10})['roi']=='Unknown'


def test_exact_eighty_percent_boundary_and_ties():
    assert vote({1:20,3:16,4:64})['roi']=='A'
    assert vote({1:20,3:17,4:63})['roi']=='Intersection'
    r=vote({1:40,3:40,4:20})
    assert r['roi']=='Intersection' and r['selected_roi']=='A'


def test_do_not_pool_across_hemispheres():
    r=vote({1:30,6:25,4:45})
    assert r['roi']=='Intersection' and r['fraction']==.30
    assert r['2nd roi']=='A' and r['2nd roi hemi']=='R'


def test_center_never_overrides_plurality_and_three_mm_is_radius():
    data=np.ones((9,9,9),dtype=np.int32)
    data[4,4,4]=3
    image=nib.MGHImage(data,np.eye(4))
    xyz=nib.affines.apply_affine(image.header.get_vox2ras_tkr(),[4,4,4])
    frame=pd.DataFrame([dict(name='pair',x=xyz[0],y=xyz[1],z=xyz[2])],index=[7])
    result=p._assign_sphere(frame,image,data,LABELS,MAPPING,3.,'mm').loc[7]
    assert result['center']=='ctx_lh_B' and result.roi=='A'
    assert result.sphere_voxels==123  # integer points x²+y²+z² <= 9, not <= 2.25
    assert result.fraction==122/123 and result.radius_mm==3.
    assert result.assignment_method=='sphere-gross-majority-v3'


@pytest.mark.parametrize('radius',[0,-1,np.inf,np.nan])
def test_reject_invalid_radius(radius):
    image=nib.MGHImage(np.ones((3,3,3),dtype=np.int32),np.eye(4))
    with pytest.raises(ValueError,match='radius_mm'):
        p._assign_sphere(pd.DataFrame(),image,np.asarray(image.dataobj),LABELS,MAPPING,radius,'mm')


def test_reject_voxel_geometry_that_would_change_radius_units():
    image=nib.MGHImage(np.ones((3,3,3),dtype=np.int32),np.diag([2,2,2,1]))
    with pytest.raises(ValueError,match='1 mm isotropic'):
        p._assign_sphere(pd.DataFrame(),image,np.asarray(image.dataobj),LABELS,MAPPING,3,'mm')
