import json
import numpy as np
import pandas as pd
import pytest
from lexical_pipeline.stats.roi_grouping import load_grouping, group_membership, DEFAULT_SPEC
from lexical_pipeline.stats.roi_contrast import combine_statistics


def test_partition_and_membership_preserve_side_order_and_exclusion():
    g=load_grouping(excluded_labels=['UNMAPPED'])
    assert len(g['primary'])==11 and len(g['inventory'])==20
    members=pd.DataFrame(dict(roi=['STG','STS','HG','PhG','Hipp','WM','UNMAPPED','CC'],hemi=['L','L','R','L','R','L','','L'],subject=['a']*8,included_analysis=[True]*5+[False,False,True],exclusion_reason=['']*8))
    out=group_membership(members,g)
    assert out.roi.tolist()==['ST','ST','HG','MTL','MTL','WM','UNMAPPED','CC']
    assert out.hemi.tolist()==members.hemi.tolist() and out.fine_roi.tolist()==members.roi.tolist()
    assert out.included_analysis.tolist()==[True]*5+[False]*3
    assert out.exclusion_reason.iloc[-1]=='excluded_by_roi_grouping'
    with pytest.raises(ValueError,match='already'):group_membership(out,g)
    with pytest.raises(ValueError,match='Unknown'):group_membership(members.assign(roi='new'),g)


def test_invalid_overlap_and_excluded_conflict(tmp_path):
    spec=json.loads(DEFAULT_SPEC.read_text());spec['groups'][1]['rois'].append('STG')
    p=tmp_path/'bad.json';p.write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='Overlapping'):load_grouping(p)
    with pytest.raises(ValueError,match='excluded'):load_grouping(excluded_labels=['STG'])


def test_subject_weights_recomputed_after_union():
    members=pd.DataFrame(dict(roi=['STG','STS','STS'],subject=['a','a','b'],hemi=['L']*3,included_analysis=[True]*3,exclusion_reason=['']*3))
    grouped=group_membership(members,load_grouping())
    p=np.array([[.01,.2,.5],[.3,.1,.2],[.7,.5,.2]])
    values=-2*np.log(p)
    result=combine_statistics(p,grouped.subject.to_numpy(),methods=['method3'],min_subjects=1,min_electrodes=1,fisher_weighting='subject_equal')['method3']
    expected=(values[:,:2].mean(axis=1)+values[:,2])/2
    np.testing.assert_allclose(np.r_[result['statistic'],result['null']],expected)
    direct=combine_statistics(p,grouped.subject.to_numpy(),methods=['method3'],min_subjects=1,min_electrodes=1,fisher_weighting='electrode_equal')['method3']
    np.testing.assert_allclose(np.r_[direct['statistic'],direct['null']],values.sum(axis=1))
