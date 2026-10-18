import numpy as np
import pandas as pd
import pytest
import mne
from scipy import sparse
from lexical_pipeline.rerp import design as D, fit as F, readout as R


def trials():
    rng = np.random.default_rng(12)
    n = 40
    stim = 20 + np.arange(n)*60
    duration = rng.integers(6, 14, n)
    return pd.DataFrame(dict(condition=['Repeat']*n, token=[f't{i}' for i in range(n)],
        lexicality=np.where(np.arange(n)%2, 'Word', 'Nonword'), accuracy=['CORRECT']*n,
        resp_correct=[True]*n, stim_samp=stim, offset_samp=stim+duration,
        resp_samp=stim+duration+rng.integers(4, 14, n), up_samp=np.full(n,np.nan),
        duration=duration/20))


def assemble(df):
    return D.assemble_rerp_events(df, include_up=False,
        lexical_anchors=('Stim','Offset','Resp'), frequency_anchor=None,
        split_lex=True, split_resp=True, nudge_collisions=False)


def test_no_up_and_error_routing():
    df=trials(); df.loc[0,'resp_correct']=False
    ev, eid, cov=assemble(df)
    assert 'UP' not in eid and not any(c.startswith('up') for c in cov)
    for code, prefix in [(1,'stim'),(3,'off'),(5,'resp')]:
        idx=np.flatnonzero(ev[:,2]==code)[0]
        assert cov.loc[idx,prefix+'_lex']==0
        assert cov.loc[idx,prefix+'_lex_err']==.5
    for prefix in ('stim','off','resp'):
        assert cov[prefix+'_lex'].abs().sum()==39*.5


def test_no_up_trial_selection_and_passive():
    df=trials()
    assert len(D.filter_trials(df,'Repeat',False,require_up=False))==40
    assert len(D.filter_trials(df,'Repeat',False))==0
    ev,eid,cov=D.assemble_rerp_events(df,include_up=False,include_resp=False,
        lexical_anchors=('Stim','Offset'),frequency_anchor='Stim',nudge_collisions=False)
    assert set(eid)=={'Stim','Offset'}
    assert not any(c.startswith(('up','resp')) for c in cov)


def test_rank_gate_rejects_exact_alias():
    x=sparse.csr_matrix([[1.,1.],[0.,0.]])
    slices={'up_lex':slice(0,1),'off_lex':slice(1,2)}
    result=D.design_vif_report(x,slices,strict=True)
    assert result['rank']==1 and not result['go']
    assert np.isinf(result['condition_number'])


@pytest.mark.parametrize('collision',[False,True])
def test_sparse_ols_recovers_known_kernels(collision):
    df=trials()
    if collision:
        df.loc[0,'offset_samp']=df.loc[0,'stim_samp']
    ev,eid,cov=assemble(df);cov=F._drop_zero_covariates(cov)
    windows={k:(0.,.2) for k in [*eid,*cov.columns]}
    X,slices=D.build_design_matrix(ev,eid,cov,windows,20,2500)
    assert D.design_vif_report(X,slices,targets=('stim_lex','off_lex','resp_lex'),strict=True)['go']
    beta=np.random.default_rng(99).normal(size=(X.shape[1],2))
    raw=mne.io.RawArray((X@beta).T,mne.create_info(['a','b'],20,['ecog']*2),verbose=False)
    evk=F.fit_rerp(raw,ev,eid,cov,windows,solver='sparse_cholesky')
    for key,sl in slices.items():
        np.testing.assert_allclose(evk[key].data,beta[sl].T,atol=1e-12)
    reconstructed=R.word_nonword_kernels(evk)
    for prefix in ('stim','off','resp'):
        np.testing.assert_allclose(reconstructed[prefix+'_nonword'][0]-reconstructed[prefix+'_word'][0],evk[prefix+'_lex'].data,atol=1e-12)
    if collision:
        assert ev[0,0]==ev[1,0]
    else:
        legacy=F.fit_rerp(raw,ev,eid,cov,windows)
        for key in evk:
            np.testing.assert_allclose(evk[key].data,legacy[key].data,atol=1e-12)


def test_sparse_rejects_active_nonfinite():
    df=trials();ev,eid,cov=assemble(df);cov=F._drop_zero_covariates(cov)
    windows={k:(0.,.2) for k in [*eid,*cov.columns]}
    data=np.zeros((1,2500));data[0,ev[0,0]]=np.nan
    raw=mne.io.RawArray(data,mne.create_info(['a'],20,['ecog']),verbose=False)
    with pytest.raises(ValueError,match='Non-finite'):
        F.fit_rerp(raw,ev,eid,cov,windows,solver='sparse_cholesky')
