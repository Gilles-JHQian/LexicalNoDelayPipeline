import subprocess
import unittest
import tempfile
from pathlib import Path
import h5py
import numpy as np
from lexical_pipeline.decomposition.component_groups import load_component_groups, select_channels_by_name
from lexical_pipeline.decoding.preparation import occurrence_ids, assemble_phase, joint_network_qc, atomic_h5


class PreparationTests(unittest.TestCase):
    def test_basis_names_and_guards(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'basis.h5'
            with h5py.File(p, 'w') as f:
                f['channel'] = np.array(['D1_a','D1_b','D1_c'], dtype=h5py.string_dtype())
                f['component_names'] = np.array(['motor','sensory','intermediate'], dtype=h5py.string_dtype())
                f['W'] = np.eye(3); f['labels'] = np.arange(3)
            b = load_component_groups(p)
            self.assertEqual(b['groups']['sensory'], ('D1_b',))
            with self.assertRaises(ValueError): load_component_groups(p, 'wrong')
            with h5py.File(p,'r+') as f: f['labels'][0]=1
            with self.assertRaises(ValueError): load_component_groups(p)
            with h5py.File(p,'r+') as f: f['labels'][0]=0; f['channel'][0]='D1_b'
            with self.assertRaises(ValueError): load_component_groups(p)
            with h5py.File(p,'r+') as f: f['channel'][0]='D1_a'; f['component_names'][0]='other'
            with self.assertRaises(ValueError): load_component_groups(p)

    def test_named_alignment_and_monotone_qc(self):
        ids = occurrence_ids(['m','m','t','t','b','b'])
        self.assertEqual(ids[[1,4]].tolist(), ['m_2','b_1'])
        ch = np.array(['s','i','m','s2'])
        x = np.arange(6*4*3,dtype=float).reshape(6,4,3)
        groups={'sensory':['s','s2'],'intermediate':['i'],'motor':['m'],'nmfall':ch}
        x[0,3]=np.nan; x[1:,3]=np.nan
        a={'X':x,'trial_id':ids,'channel':ch,'time':np.arange(3)}
        order=[2,0,3,1]
        b={'X':x[::-1][:,order], 'trial_id':ids[::-1], 'channel':ch[order], 'time':np.arange(3)}
        out,ledger=joint_network_qc({'A':a,'B':b},groups)
        np.testing.assert_equal(out['A']['X'],out['B']['X'])
        self.assertEqual(set(out['A']['channel']), {'s','i','m'})
        self.assertIn('s2',ledger[1]['removed_channels'])
        np.testing.assert_equal(select_channels_by_name(x,ch,['m','i']),x[:,[2,1]])
        with self.assertRaises(ValueError): select_channels_by_name(x,ch,['missing'])
        with self.assertRaises(ValueError): joint_network_qc({'A':a},groups,min_clean=99)

    def test_assembly_duplicate_and_time_guards(self):
        b={'X':np.zeros((3,3,2)),'trial_id':['a','b','c'],'channel':['s','i','m'],'time':[0,1]}
        a=assemble_phase([b],b['channel'])
        self.assertEqual(a['X'].shape,(3,3,2))
        with self.assertRaises(ValueError): assemble_phase([b,b],b['channel'])
        with self.assertRaises(ValueError): assemble_phase([],[])

    def test_exclusive_publish(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.h5'
            atomic_h5(p,lambda f:f.create_dataset('accuracy',data=np.ones((5,2))))
            with self.assertRaises(FileExistsError): atomic_h5(p,lambda f:None)

    def test_decoder_regression(self):
        # Load the committed pre-feature decoder in isolation; exact tiny null
        # comparison proves the diagnostics did not change any numerical path.
        from lexical_pipeline.decoding import decoder as current
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler, FunctionTransformer
        from sklearn.decomposition import PCA
        from sklearn.svm import LinearSVC
        from sklearn.model_selection import StratifiedKFold
        repo=Path(__file__).resolve().parents[1]
        old_code=subprocess.check_output(['git','-C',str(repo),'show','4e7c7b0:src/lexical_pipeline/decoding/decoder.py'],text=True)
        ns={'__name__':'legacy_decoder_regression'};exec(compile(old_code,'<legacy>','exec'),ns)
        x=np.random.RandomState(3).normal(size=(30,4,8));x[0,0,:]=np.nan
        y=np.tile(np.arange(5),6)
        clf=make_pipeline(FunctionTransformer(lambda a:a.reshape(len(a),-1)),StandardScaler(),PCA(.6),LinearSVC(class_weight='balanced',random_state=42,max_iter=10000))
        cv=StratifiedKFold(5,shuffle=True,random_state=42)
        opts=dict(n_permutations=3,n_jobs=1,use_pattern=False)
        expected=ns['decode_windowed_permutation'](x,y,cv,clf,[0,2],4,**opts)
        actual=current.decode_windowed_permutation(x,y,cv,clf,[0,2],4,return_diagnostics=True,**opts)
        for key in ['accuracies','acc_mask','acc_p_corrected']:
            np.testing.assert_equal(expected[key],actual[key])
        rng=np.random.RandomState(42)
        from sklearn.metrics import get_scorer
        null=np.array([[ns['_cv_one_window'](x[...,s:s+4],yp,cv,clf,get_scorer('accuracy'),False)[0].mean() for s in [0,2]] for yp in [rng.permutation(y) for _ in range(3)]])
        np.testing.assert_equal(null,actual['null_accuracy'])
        self.assertEqual(actual['observed_iteration_limit'].shape,(5,2))

if __name__=='__main__': unittest.main()
