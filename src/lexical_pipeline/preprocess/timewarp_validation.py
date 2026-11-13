"""Independent artifact checks; never treats a producer sentinel as validation."""
import io
import json
import h5py
import numpy as np
import pandas as pd
from scipy.signal import firwin, convolve
from .timewarp_io import SCHEMA_VERSION, SOURCE_SCHEMA_VERSION


def validate_warp_pair(source_path, warp_path):
    """Check every row/map/support and replay two signal channels per trial.

    Reconstruct normalization from baseline observations, not producer moments;
    use signal.convolve for a separate resampling replay. This validates the
    build, not statistical utility or removal of duration/RT confounding.
    """
    with h5py.File(source_path) as s, h5py.File(warp_path) as h:
        if s.attrs['schema_version']!=SOURCE_SCHEMA_VERSION or h.attrs['schema_version']!=SCHEMA_VERSION: raise ValueError('Schema mismatch')
        tt=pd.read_json(io.StringIO(h['trial_table_json'].asstr()[()]),orient='table')
        st=pd.read_json(io.StringIO(s['trial_table_json'].asstr()[()]),orient='table')
        assert tt.trial_id.tolist()==st.trial_id.tolist() and tt.trial_id.is_unique
        assert h['channel_names'].asstr()[:].tolist()==s['channel_names'].asstr()[:].tolist()
        names=h['channel_names'].asstr()[:].tolist()
        meta=json.loads(h.attrs['metadata_json'])
        assert meta['coordinate_unit']=='event_phase'
        t,u=s['source_times'][:],h['coordinate'][:]
        knots,target=h['source_knots'][:],h['target_knots'][:]
        inverse=h['inverse_source_times'][:]; valid=h['mapping_valid'][:]
        np.testing.assert_allclose(h['inverse_stimulus_seconds'][:],
            inverse-st.stimulus_in_epoch_seconds.to_numpy(float)[:,None],
            atol=1e-10,rtol=0,equal_nan=True)
        assert h['zscore'].shape==(len(tt),len(names),len(u))
        assert np.all(np.diff(u)>0) and np.allclose(np.diff(u),1/meta['intervals_per_phase'])
        assert not np.isfinite(inverse[~valid]).any()
        for i in np.flatnonzero(valid):
            expected=np.interp(u,target,knots[i])
            np.testing.assert_allclose(inverse[i],expected,atol=1e-12,rtol=0)
            assert np.all(np.diff(inverse[i])>0)
            np.testing.assert_allclose(np.interp(knots[i],inverse[i],u),target,atol=1e-9,rtol=0)
        np.testing.assert_allclose(tt.event_stimulus_coordinate[valid],0,atol=1e-9)
        np.testing.assert_allclose(tt.event_offset_coordinate[valid],1,atol=1e-9)
        if len(meta['anchor_names'])==3: np.testing.assert_allclose(tt.event_response_coordinate[valid],2,atol=1e-9)
        b=s['baseline_power'][:][s['baseline_keep'][:]]
        mean=np.nanmean(b,axis=(0,2));sd=np.nanstd(b,axis=(0,2),ddof=1)
        np.testing.assert_allclose(s['baseline_mean'][:],mean,atol=1e-12,equal_nan=True)
        np.testing.assert_allclose(s['baseline_sd'][:],sd,atol=1e-12,equal_nan=True)
        finite_n=np.isfinite(b).sum(axis=(0,2));base_valid=(finite_n>=2)&np.isfinite(mean)&np.isfinite(sd)&(sd>0)
        np.testing.assert_array_equal(s['baseline_valid_channel'][:],base_valid)
        core=(u>=0)&(u<=meta['anchor_coordinates'][-1]); finite_total=0; n_replayed=0;max_error=0.
        fs=1/np.diff(t)[0]
        for i in range(len(tt)):
            power=s['power'][i]; z=s['zscore'][i]; y=h['zscore'][i]; fm=h['finite_mask'][i]
            with np.errstate(divide='ignore',invalid='ignore'): expected=(power-mean[:,None])/sd[:,None]
            expected[~base_valid]=np.nan;expected[s['outlier_cells'][i]]=np.nan
            np.testing.assert_allclose(z,expected,atol=1e-10,rtol=1e-10,equal_nan=True)
            np.testing.assert_array_equal(np.isfinite(y),fm)
            np.testing.assert_array_equal(h['core_complete_channel'][i],fm[:,core].all(axis=-1))
            finite_total+=int(fm.sum())
            if not valid[i]:
                assert not fm.any();continue
            # Select channels with most actual signal, so NaN-only channels
            # cannot make the numerical replay vacuous.
            channels=np.argsort(np.isfinite(z).sum(axis=1))[-min(2,len(names)):]
            ratio=float(np.max(np.diff(inverse[i]))*fs)
            filt=None
            if ratio>1+1e-9:
                half=int(np.ceil(10*ratio));cut=.45*fs/ratio
                assert int(h['antialias_halfwidth_samples'][i])==half
                np.testing.assert_allclose(h['antialias_cutoff_hz'][i],cut,atol=1e-10)
                filt=firwin(2*half+1,cut,fs=fs,window=('kaiser',5.))
            for ch in channels:
                arr=z[ch].copy(); good=np.isfinite(arr)
                if filt is not None:
                    arr=convolve(np.where(good,arr,0),filt,mode='same',method='direct')
                    support=convolve(good.astype(float),np.ones(len(filt)),mode='same',method='direct')
                    arr[support<len(filt)-.5]=np.nan
                q=(inverse[i]-t[0])*fs; q=np.where(abs(q-np.rint(q))<1e-8,np.rint(q),q)
                left=np.floor(q).astype(int);right=np.ceil(q).astype(int)
                mask=(left>=0)&(right<len(t));left=np.clip(left,0,len(t)-1);right=np.clip(right,0,len(t)-1)
                mask &= np.isfinite(arr[left])&np.isfinite(arr[right])
                pred=np.full(len(u),np.nan)
                pred[mask]=arr[left[mask]]*(right[mask]-q[mask])+arr[right[mask]]*(q[mask]-left[mask])
                exact=mask&(left==right);pred[exact]=arr[left[exact]]
                np.testing.assert_allclose(y[ch],pred,atol=1e-9,rtol=1e-9,equal_nan=True)
                if mask.any(): max_error=max(max_error,float(np.max(abs(y[ch,mask]-pred[mask]))));n_replayed+=1
        assert finite_total>0, 'No finite signal in product'
        report=dict(status='PASS_BUILD_VALIDATION',trials=len(tt),channels=len(names),samples=len(u),
            mapping_valid=int(valid.sum()),behavior_valid=int(tt.response_valid.sum()),
            analysis_eligible=int(tt.analysis_eligible.sum()),
            full_core_supported_trial_channels=int(h['core_complete_channel'][:].sum()),finite_samples=finite_total,
            invalid_mapping_reasons=tt.mapping_invalid_reason[~valid].value_counts().to_dict(),
            baseline_trials_retained=int(s['baseline_keep'][:].sum()),
            baseline_valid_channels=int(base_valid.sum()), outlier_trial_channels=int(s['outlier_cells'][:].sum()),
            replayed_trial_channels=n_replayed,max_replay_absolute_error=max_error,
            validation_scope='all row identities, knots, inverse maps, finite masks, baseline moments and source zscores; two most-supported waveform channels per mapping-valid trial')
        return report
