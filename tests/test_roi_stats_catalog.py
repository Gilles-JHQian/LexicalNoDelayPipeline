import json
from pathlib import Path
import pandas as pd
import pytest
from lexical_pipeline.stats.roi_stats_catalog import (
    config_identity, method_identity, normalize_tables, inspect_run, export_run,
    fingerprint, write_json, build_catalog, load_catalog_table)


def fixture_run(root, *, hemi='separate'):
    root.mkdir(parents=True)
    cfg=dict(schema='directional-roi-hemispheres-v1',dataset='TestDataset',
        anatomy_processing='gauss3p5mm',subjects=['S1'],references=['bipolar'],tasks=['Repeat'],
        windows={'Early':{'window':[0,.5]}},canonical={'tokens':['a','b'],'labels':['Word','Nonword']},
        source_inputs=[],source_manifest={'sha256':'a'},source_plan={'sha256':'b'},
        anatomy_inputs=[],hemisphere_mode=hemi,n_perm=1999,seed=42,min_subjects=5,
        min_electrodes=10,min_tokens=2,threshold=.05,alpha=.05,excluded_rois=['WM'],
        bh_family=['method','reference','task','window','direction'],
        permutation_plan={'sha256':'c'},scientific_status='exploratory')
    write_json(root/'meta/config.json',cfg)
    h=fingerprint(root/'meta/config.json')['sha256']
    for method in ['method1','method3']:
        p=root/method/'meta';p.mkdir(parents=True)
        rows=[dict(method=method,reference='bipolar',task='Repeat',window='Early',direction='NwWd',
                   roi='STG',hemi='L',statistic=2.,p_raw=.01,p_bh=.02,n_perm=1999,n_subjects=5,
                   n_electrodes=10,status='ok',reason='',raw_count=2,invalid_electrodes=0,
                   null_mean=1.,null_q025=.1,null_q975=2.1,family_m=2,reject_bh=True,config_sha256=h),
              dict(method=method,reference='bipolar',task='Repeat',window='Early',direction='NwWd',
                   roi='STG',hemi='R',statistic=0.,p_raw=None,p_bh=None,n_perm=1999,n_subjects=1,
                   n_electrodes=1,status='not_testable',reason='coverage',raw_count=0,invalid_electrodes=0,
                   null_mean=1.,null_q025=.1,null_q975=2.1,family_m=2,reject_bh=False,config_sha256=h)]
        pd.DataFrame(rows).to_csv(p/'roi_bh.csv',index=False)
    write_json(root/'meta/computation.json',{'status':'computed'})
    write_json(root/'meta/validation.json',dict(status='PASS_NUMERICAL_AND_ARTIFACTS',
        config_sha256=h,computation_sha256=fingerprint(root/'meta/computation.json')['sha256']))
    files={str(p.relative_to(root)):fingerprint(p) for p in root.rglob('*') if p.is_file()}
    write_json(root/'meta/delivery.json',dict(status='INITIAL_IMPLEMENTATION_AND_NUMERICAL_VALIDATION_COMPLETE',
        validation=fingerprint(root/'meta/validation.json'),artifacts=files))
    return cfg


def test_explicit_old_defaults_and_statistic_meanings(tmp_path):
    cfg=fixture_run(tmp_path/'run')
    assert config_identity(cfg)['n_assignments']==2000
    assert method_identity(dict(cfg,fisher_weighting='electrode_equal'),'method1')['weighting']=='subject_equal'
    assert method_identity(cfg,'sum_t')['statistic_name']=='signed_welch_sum'
    assert config_identity(dict(cfg,anatomy_processing='strict3p5mm'))['white_matter_policy']=='endpoint_tissue_rules'
    with pytest.raises(ValueError):config_identity(dict(cfg,anatomy_processing='mystery'))


def test_hash_binding_rejects_modified_outputs(tmp_path):
    root=tmp_path/'run';fixture_run(root)
    assert inspect_run(root)[0]['integrity']=='verified'
    with (root/'method3/meta/roi_bh.csv').open('a') as f:f.write('\n')
    rec,_=inspect_run(root)
    assert rec['integrity']=='failed'
    assert not rec['comparison_eligible']


def test_preserves_na_and_rejects_duplicate_hypotheses(tmp_path):
    root=tmp_path/'run';cfg=fixture_run(root)
    frame=normalize_tables(root,cfg)
    assert len(frame)==4 and frame.p_raw.isna().sum()==2
    p=root/'method1/meta/roi_bh.csv';t=pd.read_csv(p);pd.concat([t,t]).to_csv(p,index=False)
    with pytest.raises(ValueError,match='Duplicate'):normalize_tables(root,cfg)


def test_collection_excludes_pooled_and_exact_duplicates(tmp_path):
    source=tmp_path/'source'
    fixture_run(source/'a');fixture_run(source/'b');fixture_run(source/'pooled',hemi='pooled')
    output=tmp_path/'catalog';manifest=build_catalog(source,output)
    assert manifest['n_verified']==3
    assert manifest['n_unique_eligible_variants']==2
    assert len(load_catalog_table(output))==4
    assert len(load_catalog_table(output,eligible_only=False))==12
    with pytest.raises(FileExistsError):build_catalog(source,output)


def test_additive_export_preserves_all_original_bytes(tmp_path):
    root=tmp_path/'run';fixture_run(root)
    before={str(p):fingerprint(p)['sha256'] for p in root.rglob('*') if p.is_file()}
    export_run(root)
    assert all(fingerprint(p)['sha256']==h for p,h in before.items())
    with pytest.raises(FileExistsError):export_run(root)


@pytest.mark.parametrize('status',['HEMISPHERE_REGROUPING_AND_NUMERICAL_VALIDATION_COMPLETE',
                                  'PARCELLATION_VARIANT_ROI_NUMERICAL_VALIDATION_COMPLETE'])
def test_embedded_historical_validation(tmp_path,status):
    root=tmp_path/'run';fixture_run(root)
    p=root/'meta/delivery.json';d=json.loads(p.read_text())
    d['status']=status;d['validation']=json.loads((root/'meta/validation.json').read_text())
    p.write_text(json.dumps(d))
    assert inspect_run(root)[0]['integrity']=='verified'
    d['validation']['config_sha256']='wrong';p.write_text(json.dumps(d))
    assert inspect_run(root)[0]['integrity']=='failed'


def test_variant_evidence_overrides_inherited_label_but_new_exports_reject(tmp_path):
    root=tmp_path/'run';cfg=fixture_run(root)
    cfg.update(anatomy_processing='3mm',anatomy_variant={'processing':'gauss3p5mm'})
    assert config_identity(cfg)['parcellation']=='gauss3p5mm'
    (root/'meta/config.json').write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='Conflicting anatomy'):export_run(root)
