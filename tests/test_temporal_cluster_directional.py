import unittest
from unittest.mock import patch
import numpy as np
from scipy.stats import ttest_ind
from lexical_pipeline.stats import temporal_cluster as tc

class DirectionalTests(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(43)
        x=rng.lognormal(size=(11,3,9));x[:4,0,1:4]+=3;x[:4,0,5:8]-=3
        x[0,1,4]=np.nan
        maps=np.array([rng.permutation(11) for _ in range(99)])
        return x,np.arange(9.),np.arange(11)<4,maps
    def test_matches_separate_calls_and_computes_welch_once(self):
        x,t,y,m=self.fixture();kw=dict(n_perm=len(m),permutation_indices=m,descriptive_extent=True,channel_batch=2,permutation_batch=19)
        with patch.object(tc,'_safe_welch',wraps=tc._safe_welch) as fn:
            both=tc.directional_temporal_cluster_permutation(x,t,y,(1,7),**kw);shared_calls=fn.call_count
        for name,tail in [('NwWd',1),('WdNw',-1)]:
            with patch.object(tc,'_safe_welch',wraps=tc._safe_welch) as fn:
                separate=tc.temporal_cluster_permutation(x,t,y,(1,7),tails=tail,**kw)
                self.assertEqual(shared_calls,fn.call_count)
            for k,v in separate.items():
                if isinstance(v,np.ndarray):np.testing.assert_equal(both['directions'][name][k],v,err_msg=k)
                else:self.assertEqual(both['directions'][name][k],v)
        self.assertIs(both['directions']['NwWd']['permutation_indices'],both['directions']['WdNw']['permutation_indices'])
    def test_independent_scipy_directional_nulls(self):
        x,t,y,m=self.fixture();result=tc.directional_temporal_cluster_permutation(x,t,y,(0,8),n_perm=len(m),permutation_indices=m)
        ensemble=np.array([ttest_ind(x[z,0],x[~z,0],equal_var=False).statistic for z in np.vstack([y,y[m]])])
        for name,sign in [('NwWd',1),('WdNw',-1)]:
            u=sign*ensemble
            p=np.array([np.mean(u>=row-100*np.finfo(float).eps*np.abs(row),axis=0) for row in u])
            def groups(row,rank):
                groups=[]
                for i in range(len(row)):
                    if rank[i]<=.05 and sign*row[i]>0:
                        if groups and groups[-1][-1]==i-1:groups[-1].append(i)
                        else:groups.append([i])
                return groups
            maxima=np.array([max([len(g) for g in groups(row,rank)],default=0) for row,rank in zip(ensemble[1:],p[1:])])
            side=result['directions'][name]
            np.testing.assert_allclose(side['point_pvalues'][0],p[0])
            np.testing.assert_equal(side['null_max_size'][:,0],maxima)
            expected=np.ones(len(t))
            for group in groups(ensemble[0],p[0]):expected[group]=(1+sum(maxima>=len(group)))/(len(m)+1)
            np.testing.assert_equal(side['cluster_pvalues'][0],expected)
    def test_reversing_labels_swaps_direction(self):
        x,t,y,m=self.fixture();kw=dict(n_perm=len(m),permutation_indices=m)
        a=tc.directional_temporal_cluster_permutation(x,t,y,(1,7),**kw)
        b=tc.directional_temporal_cluster_permutation(x,t,~y,(1,7),**kw)
        for name,other in [('NwWd','WdNw'),('WdNw','NwWd')]:
            for key in ['point_pvalues','cluster_pvalues','strict_mask','null_max_size']:
                np.testing.assert_equal(a['directions'][name][key],b['directions'][other][key])

class DirectionalIOTests(unittest.TestCase):
    def test_audit_and_five_key_views_preserve_each_tail(self):
        import h5py
        from lexical_pipeline.stats.temporal_cluster_io import (
            write_directional_temporal_cluster_audit, write_directional_temporal_cluster_stats)
        x,t,y,m=DirectionalTests().fixture()
        both=tc.directional_temporal_cluster_permutation(x,t,y,(1,7),n_perm=len(m),permutation_indices=m)
        names=['a','b','c']
        with h5py.File('audit','w',driver='core',backing_store=False) as audit:
            write_directional_temporal_cluster_audit(audit,both,t,names)
            self.assertNotIn('point_pvalues',audit)
            self.assertEqual(audit.attrs['method_version'],tc.DIRECTIONAL_METHOD_VERSION)
            for direction in ['NwWd','WdNw']:
                side=both['directions'][direction]
                np.testing.assert_equal(audit[direction]['null_max_size'][:],side['null_max_size'])
                self.assertNotIn('permutation_indices',audit[direction])
                with h5py.File(direction,'w',driver='core',backing_store=False) as wire:
                    write_directional_temporal_cluster_stats(wire,both,t,names,direction,
                        audit_path='/audit.h5',audit_sha256='a'*64)
                    self.assertEqual(set(wire),{'mask','pvals','times','ch_names','sig_ch_names'})
                    np.testing.assert_equal(wire['pvals'][:],np.where(np.isnan(side['point_pvalues']),1,side['point_pvalues']))
                    self.assertEqual(wire.attrs['tails'],side['tails'])
                    self.assertEqual(wire.attrs['audit_group'],direction)
                    self.assertIn('no cross-direction',wire.attrs['multiplicity'])

if __name__=='__main__':unittest.main()
