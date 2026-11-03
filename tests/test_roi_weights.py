import numpy as np
import pytest
from lexical_pipeline.stats.roi_contrast import (
    fixed_member_weights,combine_weighted_statistics,combine_roi,directional_ranks)


def test_hand_calculated_weighted_fisher_and_contributions():
    p=np.array([[.01,.2,.8],[.3,.4,.5],[.02,.7,.9],[.6,.5,.1]])
    w=np.array([1.,2.,4.]);subjects=np.array(['a','a','b'])
    result=combine_weighted_statistics(p,subjects,w,min_subjects=2,min_electrodes=3)['method3']
    expected=np.array([sum(-2*np.log(v)*weight/7 for v,weight in zip(row,w)) for row in p])
    np.testing.assert_allclose(np.r_[result['statistic'],result['null']],expected)
    assert result['p_raw']==(1+sum(expected[1:]>=expected[0]))/len(p)
    np.testing.assert_allclose(result['subject_statistic'],[-2*(np.log(.01)+2*np.log(.2))/7,-8*np.log(.8)/7])
    plan=fixed_member_weights(w,subjects)
    assert plan['n_eff_electrodes']==pytest.approx(49/21)
    assert plan['n_eff_subjects']==pytest.approx(49/25)


@pytest.mark.parametrize('mode',['direct_W','subject_equal_W'])
def test_scaling_reordering_zero_nan_rows_and_binary_recovery(mode):
    rng=np.random.default_rng(42);p=rng.uniform(.001,1,(101,12));subjects=np.repeat(['a','b','c'],[3,4,5])
    w=rng.uniform(.01,3,12);kw=dict(weighting=mode,min_subjects=3,min_electrodes=10,methods=['method1','method3'])
    def calc(p,s,w):return combine_weighted_statistics(p,s,w,**kw)
    a=calc(p,subjects,w);b=calc(p,subjects,w*1e100)
    order=rng.permutation(12);c=calc(p[:,order],subjects[order],w[order])
    d=calc(np.column_stack([p,np.full(101,np.nan)]),np.concatenate([subjects,['z']]),np.r_[w,0])
    for method in a:
        for other in [b,c,d]:
            np.testing.assert_allclose(a[method]['null'],other[method]['null'],rtol=1e-14)
            assert a[method]['p_raw']==other[method]['p_raw']
    binary=calc(p,subjects,np.ones(12))
    legacy=combine_roi(p,subjects,min_subjects=3,min_electrodes=10,
        fisher_weighting='electrode_equal' if mode=='direct_W' else 'subject_equal')
    np.testing.assert_allclose(binary['method3']['null'],legacy['method3']['null']/(12 if mode=='direct_W' else 1))
    assert binary['method3']['p_raw']==legacy['method3']['p_raw']
    if mode=='subject_equal_W':
        np.testing.assert_allclose(binary['method1']['null'],legacy['method1']['null'])
        scaled=w.copy();scaled[subjects=='b']*=500
        np.testing.assert_allclose(calc(p,subjects,scaled)['method3']['null'],a['method3']['null'])
    else:
        scaled=w.copy();scaled[subjects=='b']*=500
        assert not np.allclose(calc(p,subjects,scaled)['method3']['null'],a['method3']['null'])


@pytest.mark.parametrize('w',[[1,-1],[np.nan,1],[np.inf,1],[1e308,1e308]])
def test_invalid_weights_fail_closed(w):
    with pytest.raises(ValueError):fixed_member_weights(w,['a','b'])


def test_zero_support_coverage_invalid_partial_ties_and_signed_infinity():
    p=np.ones((5,3));subjects=['a','a','b']
    def calc(p,w,**kw):return combine_weighted_statistics(p,subjects,w,**kw)['method3']
    assert calc(p,[0,0,0])['reason']=='zero_weight_support'
    assert calc(p,[1,0,0])['reason']=='insufficient_coverage'
    assert calc(p,[1,1,1],min_subjects=2,min_electrodes=3)['p_raw']==1
    p[3,0]=np.nan
    r=calc(p,[1,1,1],min_subjects=2,min_electrodes=3)
    assert r['reason']=='invalid_partial_test' and r['n_electrodes']==3
    t=np.zeros((5,3));t[0,0]=np.inf
    r=combine_weighted_statistics(directional_ranks(t)['NwWd'],subjects,[1,1,1],
        methods=['method3','sum_t'],signed_t=t,min_subjects=2,min_electrodes=3)
    assert r['method3']['status']=='ok' and r['sum_t']['reason']=='nonfinite_signed_t'


def test_weighted_signed_sum_cancellation_and_assignment_symmetry():
    t=np.array([[6.,-3.,1.],[1.,2.,-2.],[-1.,0.,2.]])
    w=[1,2,3];s=['a','b','b'];p=directional_ranks(t)['NwWd']
    kw=dict(methods=['sum_t'],min_subjects=2,min_electrodes=3)
    r=combine_weighted_statistics(p,s,w,signed_t=t,**kw)['sum_t']
    expected=(t*np.array(w)/6).sum(axis=1)
    np.testing.assert_allclose(np.r_[r['statistic'],r['null']],expected)
    rev=combine_weighted_statistics(p,s,w,signed_t=t,direction='WdNw',**kw)['sum_t']
    np.testing.assert_allclose(rev['null'],-r['null'])
    order=[2,0,1];new=combine_weighted_statistics(p[order],s,w,signed_t=t[order],**kw)['sum_t']
    np.testing.assert_allclose(np.r_[new['statistic'],new['null']],expected[order])
