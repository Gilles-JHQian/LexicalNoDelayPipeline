"""Cross-dataset protocol checks preserve scope and asymmetric label counts."""
from copy import deepcopy
import pytest
from lexical_pipeline.stats.roi_contrast_io import validate_config, expected_artifacts, FAMILY


def config(dataset, subjects, references):
    return dict(schema='directional-roi-v1', dataset=dataset, subjects=subjects,
                references=references, tasks=['Repeat'], windows=['StimulusEarly'],
                canonical=dict(tokens=['w1', 'w2', 'n1'], labels=['Word', 'Word', 'Nonword']),
                groups=[dict(subject=s, reference=r, task='Repeat') for s in subjects for r in references],
                bh_family=FAMILY)


@pytest.mark.parametrize('dataset,subjects,references', [
    ('LexicalNoDelay', ['D0001','D0100'], ['bipolar']),
    ('UniquenessPoint', ['D0100'], ['car','bipolar'])])
def test_common_layout_keeps_dataset_scope(dataset, subjects, references):
    cfg = config(dataset, subjects, references)
    original = deepcopy(cfg)
    paths = expected_artifacts(cfg)
    assert cfg == original
    assert 'cache/001/StimulusEarly.npz' in paths
    assert sum(p.endswith('.h5') for p in paths) == len(references)
    assert 'method3/meta/roi_bh.csv' in paths
    cfg.update(schema='directional-roi-hemispheres-v1', hemispheres=['L','R'],
               hypothesis_key=FAMILY+['roi','hemi'])
    assert not any(p.startswith('cache/') for p in expected_artifacts(cfg, hemispheres=True))


@pytest.mark.parametrize('problem', ['missing_group','duplicate_group','duplicate_token','family','dataset'])
def test_corrupt_scope_refused(problem):
    cfg = config('ND',['D0100'],['bipolar'])
    if problem == 'missing_group': cfg['groups'] = []
    if problem == 'duplicate_group': cfg['groups'] *= 2
    if problem == 'duplicate_token': cfg['canonical']['tokens'][0] = 'w2'
    if problem == 'family': cfg['bh_family'] = FAMILY+['hemi']
    if problem == 'dataset': del cfg['dataset']
    with pytest.raises(ValueError): validate_config(cfg)


@pytest.mark.parametrize('prefix', ['up-', 'nd-'])
def test_frozen_schemas_remain_readable_without_rewriting(prefix):
    cfg = config('legacy',['D0100'],['bipolar'])
    cfg['schema'] = prefix+'directional-roi-v1'
    del cfg['dataset']
    assert validate_config(cfg) is cfg


def test_selected_statistics_artifact_contract():
    cfg = config('UP',['D0100'],['bipolar'])
    cfg['methods'] = ['method3', 'sum_t']
    paths = expected_artifacts(cfg)
    assert 'sum_t/meta/roi_bh.csv' in paths and 'method1/meta/roi_bh.csv' not in paths
    cfg['methods'] = ['bad']
    with pytest.raises(ValueError): validate_config(cfg)
