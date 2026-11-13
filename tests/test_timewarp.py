import numpy as np
import pandas as pd
import pytest
from lexical_pipeline.preprocess.timewarp import build_piecewise_time_map, warp_trial_array, map_piecewise
from lexical_pipeline.preprocess.timewarp_source import native_trial_table, build_supported_long_source
from lexical_pipeline.preprocess.timewarp_io import build_warp_product, write_artifact, read_warp_zscore, SCHEMA_VERSION, sha256


def test_identity_and_channel_scaling():
    t=np.arange(-1,3.001,1/128); x=np.stack([np.sin(t),2*np.sin(t)])[None]
    m=build_piecewise_time_map([[-1,0,1,2,3]],[-1,0,1,2,3],t)
    r=warp_trial_array(x,t,m)
    np.testing.assert_allclose(r['zscore'],x,atol=1e-12)
    assert r['antialias_halfwidth_samples'][0]==0


def test_known_piecewise_ramp_anchor_inverse():
    t=np.arange(-2,5.01,1/128); u=np.arange(-1,2.501,1/128)
    a=np.array([[-1,0,.7,2.6,3.1],[-1,0,.9,1.5,2.]])
    m=build_piecewise_time_map(a,[-1,0,1,2,2.5],u,min_source_segment=2/128)
    x=np.broadcast_to(t,(2,2,len(t))).copy()
    r=warp_trial_array(x,t,m)
    np.testing.assert_allclose(r['zscore'][:,0],m['inverse_source_times'],atol=1e-10)
    for i in range(2):
        np.testing.assert_allclose(map_piecewise(m['inverse_source_times'][i],a[i],m['target_knots']),u,atol=1e-12)
    assert np.all(np.diff(m['inverse_source_times'],axis=1)>0)


def test_invalid_knots_are_never_repaired():
    m=build_piecewise_time_map([[0,1,2],[0,1,.9],[0,np.nan,2],[0,.001,2]],[0,1,2],np.linspace(0,2,17),min_source_segment=.01)
    assert m['invalid_reason'].tolist()==['','nonpositive_segment','missing_anchor','insufficient_source_samples']
    assert np.isnan(m['inverse_source_times'][1:]).all()
    assert np.isnan(map_piecewise([-1,3],[0,1,2],[0,1,2])).all()


def test_no_nan_bridging_and_no_extrapolation():
    t=np.arange(129)/128; x=np.ones((1,1,129)); x[...,64]=np.nan
    u=np.linspace(-.1,1.1,309)
    m=build_piecewise_time_map([[-.1,1.1]],[-.1,1.1],u)
    r=warp_trial_array(x,t,m)['zscore'][0,0]
    assert np.isnan(r[u<0]).all() and np.isnan(r[u>1]).all()
    assert np.isnan(r[np.abs(u-.5)<1/128]).all()
    np.testing.assert_allclose(r[np.isfinite(r)],1.)


def test_compression_suppresses_alias_and_preserves_dc():
    t=np.arange(-2,6,1/128); u=np.arange(129)/128
    m=build_piecewise_time_map([[0,4]],[0,1],u)
    x=np.stack([np.ones_like(t),np.sin(2*np.pi*40*t),np.sin(2*np.pi*3*t)])[None]
    r=warp_trial_array(x,t,m)['zscore'][0]
    np.testing.assert_allclose(r[0],1.,atol=1e-12)
    assert np.sqrt(np.mean(r[1]**2))<.005
    np.testing.assert_allclose(r[2],np.sin(2*np.pi*3*m['inverse_source_times'][0]),atol=.003)


def test_compression_requires_whole_fir_support():
    t=np.arange(-1,4,1/128); u=np.arange(129)/128
    x=np.ones((1,1,len(t)));x[...,np.argmin(abs(t-1.))]=np.nan
    m=build_piecewise_time_map([[0,2]],[0,1],u)
    r=warp_trial_array(x,t,m)
    assert not r['finite_mask'][0,0,64]
    assert not r['finite_mask'][0,0,60]
    assert r['finite_mask'][0,0,10]


def event_frame(mismatch=False):
    rows=[]
    for i in range(4):
        token=f'w{i}'; base=3+8*i; tag='NOISY_BSL' if i==1 else 'CORRECT'
        for phase,onset,dur,tok in [('Cue',base,0,token),('Auditory_stim',base+2,.75,token),('Resp',base+3.5,.1,'wrong' if mismatch and i==2 else token)]:
            rows.append(dict(onset=onset,duration=dur,trial_type=f'{phase}/Repeat/Word/{tok}/{tag}'))
    return pd.DataFrame(rows)


def test_pairing_never_uses_wrong_response():
    tt=native_trial_table(event_frame(True),sfreq=2048,subject='S',run_id='r',source_file='x')
    assert len(tt)==4 and not tt.response_pair_valid.iloc[2]
    assert np.isnan(tt.response_rt_seconds.iloc[2])
    assert tt.response_valid.iloc[1] # noisy baseline is not response error
    assert tt.trial_id.is_unique


def make_source(seconds=36, slow_drift=False):
    import mne
    fs=512;t=np.arange(int(seconds*fs))/fs
    x=np.stack([2+.1*np.sin(2*np.pi*3*t)+.03*np.cos(2*np.pi*17*t),3+.2*np.cos(2*np.pi*5*t)])
    if slow_drift: x += .15*np.sin(.3*t)[None,:]
    raw=mne.io.RawArray(x,mne.create_info(['a','b'],fs,'seeg'),verbose=False)
    e=event_frame();raw.set_annotations(mne.Annotations(e.onset,e.duration,e.trial_type))
    tt=native_trial_table(e,sfreq=fs,subject='S',run_id='r',source_file='x')
    tt['hg_stimulus_seconds']=tt.stimulus_onset_seconds
    tt['epoch_origin_seconds']=tt.stimulus_onset_seconds
    tt['stimulus_in_epoch_seconds']=0.
    tt['hg_cue_seconds']=tt.cue_onset_seconds
    tt['hg_next_cue_seconds']=tt.next_cue_seconds
    return build_supported_long_source(raw,tt,'Repeat')


def test_supported_source_baseline_and_full_identity():
    s=make_source()
    assert s['zscore'].shape==(4,2,897)
    assert s['baseline_keep'].tolist()==[True,False,True,True]
    b=s['baseline_power'][s['baseline_keep']]
    mu=b.mean(axis=(0,2)); sd=b.std(axis=(0,2),ddof=1)
    np.testing.assert_allclose(s['baseline_mean'],mu,atol=1e-12)
    np.testing.assert_allclose(s['baseline_sd'],sd,atol=1e-12)
    expected=(s['power']-mu[None,:,None])/sd[None,:,None]
    expected[s['outlier_cells']]=np.nan
    np.testing.assert_allclose(s['zscore'],expected,atol=1e-12,equal_nan=True)


def test_artifact_roundtrip_selection_and_storage_guard(tmp_path):
    s=make_source(); arrays,tt,meta=build_warp_product(s)
    assert len(arrays['coordinate'])==449
    np.testing.assert_allclose(tt.event_offset_coordinate,1.)
    np.testing.assert_allclose(tt.event_response_coordinate,2.)
    bids=tmp_path/'BIDS';p=bids/'results/run/warp.h5'
    digest=write_artifact(p,arrays,tt,meta,bids_root=bids,schema=SCHEMA_VERSION)
    r=read_warp_zscore(p,channels=['b'],trial_ids=tt.trial_id.iloc[[2,0]].tolist(),window=(0,2),expected_sha256=digest)
    assert r['zscore'].shape==(2,1,257)
    assert r['trials'].trial_id.tolist()==tt.trial_id.iloc[[2,0]].tolist()
    with pytest.raises(ValueError): read_warp_zscore(p,channels=['unknown'])
    with pytest.raises(ValueError): read_warp_zscore(p,expected_coordinate_id='seconds')
    with pytest.raises(FileExistsError): write_artifact(p,arrays,tt,meta,bids_root=bids,schema=SCHEMA_VERSION)
    with pytest.raises(ValueError): write_artifact(tmp_path/'bad.h5',arrays,tt,meta,bids_root=bids,schema=SCHEMA_VERSION)
    assert sha256(p)==digest


def test_passive_has_no_response_anchor():
    s=make_source(); s['trials']['response_rt_seconds']=np.nan
    a,t,m=build_warp_product(s,passive=True)
    assert m['anchor_names']==['stimulus','offset'] and len(a['coordinate'])==321
    assert t.event_response_coordinate.isna().all()
    assert a['mapping_valid'].all()


def test_independent_validator(tmp_path):
    from lexical_pipeline.preprocess.timewarp_io import write_long_source
    from lexical_pipeline.preprocess.timewarp_validation import validate_warp_pair
    s=make_source();a,t,m=build_warp_product(s)
    root=tmp_path/'BIDS';sp=root/'results/s.h5';wp=root/'results/w.h5'
    write_long_source(sp,s,{},bids_root=root)
    write_artifact(wp,a,t,m,bids_root=root,schema=SCHEMA_VERSION)
    report=validate_warp_pair(sp,wp)
    assert report['status']=='PASS_BUILD_VALIDATION' and report['replayed_trial_channels']>0


def test_extra_source_margin_retains_long_response_flank():
    # Longest behaviorally valid response in the audit is about 3.96 s.
    u=np.arange(-1,2.501,1/128);k=[[-1,0,.8,3.96,4.46]]
    m=build_piecewise_time_map(k,[-1,0,1,2,2.5],u)
    short=np.arange(-2,4.501,1/128);long=np.arange(-2,5.001,1/128)
    assert not warp_trial_array(np.ones((1,1,len(short))),short,m)['finite_mask'][0,0,-1]
    assert warp_trial_array(np.ones((1,1,len(long))),long,m)['finite_mask'].all()


def test_late_response_keeps_original_candidate_and_explicit_reason():
    e=event_frame();e.loc[2,'onset']=11.1
    tt=native_trial_table(e,sfreq=2048,subject='S',run_id='r',source_file='x')
    assert not tt.response_pair_valid.iloc[0]
    assert tt.response_pair_reason.iloc[0]=='response_after_next_cue'
    assert tt.candidate_response_onset_seconds.iloc[0]==11.1
    assert np.isnan(tt.response_rt_seconds.iloc[0])


def test_recording_edge_recovers_available_core_without_extrapolation():
    full=make_source(slow_drift=True);edge=make_source(seconds=32.5,slow_drift=True)
    assert edge['trials'].source_epoch_kept.all()
    assert edge['trials'].source_epoch_partial.tolist()==[False,False,False,True]
    assert edge['trials'].source_initial_drop_reason.iloc[-1]=='TOO_SHORT'
    t=edge['source_times'];core=(t>=-1)&(t<=2)
    np.testing.assert_allclose(edge['power'][-1,:,core],full['power'][-1,:,core],atol=1e-12)
    assert np.isnan(edge['power'][-1,:,t>=3.5]).all()
    a,tt,m=build_warp_product(edge)
    assert a['core_complete_channel'][-1].all()
    assert np.isfinite(a['zscore'][-1]).all()
