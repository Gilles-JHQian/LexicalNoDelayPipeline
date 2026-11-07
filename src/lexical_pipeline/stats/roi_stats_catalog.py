"""Versioned, read-only adapters for ROI stats; never estimates new neural tests.

Drivers own discovery and storage guards. Historical source files are immutable.
Semantic identities do not contain filesystem locations or presentation choices.
"""
from __future__ import annotations
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

SCHEMA = 'roi-stats-catalog-v1'
ROW_SCHEMA = 'roi-stats-table-v1'
METHODS = {'method1': ('threshold_fraction', 'subject_equal'),
           'method3': ('fisher_npc', None), 'sum_t': ('signed_welch_sum', 'electrode_equal')}
NUMERIC = ['statistic', 'p_raw', 'p_bh', 'n_perm', 'n_subjects', 'n_electrodes',
           'raw_count', 'invalid_electrodes', 'null_mean', 'null_q025', 'null_q975', 'family_m']
KEY = ['reference', 'task', 'window', 'direction', 'roi', 'hemi']


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def fingerprint(path):
    """Hash exact bytes and reject changes during reading (including symlink targets)."""
    path = Path(path)
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    after = path.stat()
    stamp = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    if stamp(before) != stamp(after):
        raise RuntimeError(f'Source changed while hashing: {path}')
    return {'path': str(path.resolve()), 'sha256': h.hexdigest(), 'bytes': after.st_size}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def write_table(path, frame):
    """Exclusive create with deterministic gzip bytes."""
    with Path(path).open('xb') as raw:
        with gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0) as stream:
            stream.write(frame.to_csv(index=False, float_format='%.17g').encode())


def config_identity(cfg):
    """Normalize documented historical defaults; never infer science from run names."""
    schema = cfg['schema']
    if 'directional-roi' not in schema:
        raise ValueError(f'Unsupported ROI source schema: {schema}')
    dataset = cfg.get('dataset')
    if not dataset:
        dataset = {'up': 'UniquenessPoint', 'nd': 'LexicalNoDelay'}.get(schema.split('-')[0])
    if not dataset:
        raise ValueError('Missing dataset identity')
    variant = cfg.get('anatomy_variant', {})
    processing = variant.get('processing') or cfg.get('anatomy_processing')
    if not processing:
        entities = {re.search(r'_proc-([^_]+)_', r['path']).group(1)
                    for r in cfg.get('anatomy_inputs', [])
                    if re.search(r'_proc-([^_]+)_', r['path'])}
        if entities == {'3mm'}:
            processing = '3mm'
        else:
            raise ValueError(f'Ambiguous historical parcellation: {entities}')
    policies = {'3mm': ('sphere', 'legacy_eligible_plurality'),
                'gauss3p5mm': ('midpoint_gaussian', 'legacy_eligible_plurality'),
                'gauss3p5mmwm50': ('midpoint_gaussian', 'majority_gt_0.5'),
                'strict3p5mm': ('strict_endpoints', 'endpoint_tissue_rules')}
    if processing not in policies:
        raise ValueError(f'Unsupported parcellation: {processing}')
    gate = cfg.get('activation_gate')
    canonical = cfg['canonical']
    source_inputs = sorted({(r.get('subject'), r.get('reference'), r.get('condition', r.get('task')),
                             r.get('phase'), r['sha256']) for r in cfg.get('source_inputs', [])
                            if r.get('reference') in cfg['references']})
    identity = dict(dataset=dataset, references=cfg['references'], subjects=sorted(cfg['subjects']),
                cohort_sha256=digest(sorted(cfg['subjects'])), tasks=cfg['tasks'], windows=cfg['windows'],
                window_endpoints='inclusive_shared_boundary',
                passive_response_anchor=('offset_plus_0.8s_virtual' if any(
                    'Passive Response is virtual offset +0.8 s' in x for x in cfg.get('limitations',[])) else 'source_certificate_bound'),
                canonical_sha256=digest(canonical), source_inputs_sha256=digest(source_inputs),
                source_manifest_sha256=cfg.get('source_manifest', {}).get('sha256'),
                source_plan_sha256=cfg.get('source_plan', {}).get('sha256'),
                response_aggregation='trial_time_mean_then_token_mean', token_weighting='equal',
                trial_policy='source_certificate_bound',
                parcellation=processing, assignment_method=policies[processing][0],
                white_matter_policy=policies[processing][1],
                anatomy_sha256=cfg.get('anatomy_snapshot', {}).get('sha256'),
                anatomy_inputs_sha256=digest(sorted({r['sha256'] for r in cfg.get('anatomy_inputs', [])})),
                anatomy_variant_parameters={k:v for k,v in variant.items() if k in
                    ['assignment_method','processing','fwhm_mm','truncate_sigma','pair_policy','white_matter_policy']},
                hemisphere_mode=cfg.get('hemisphere_mode', 'pooled'),
                activation_profile=gate['profile'] if gate else 'none',
                activation_scope='subject_task_window' if gate else 'none',
                activation_sha256=digest(gate) if gate else None,
                n_perm=int(cfg['n_perm']), n_assignments=int(cfg['n_perm'])+1,
                seed=int(cfg['seed']), permutation_plan_sha256=cfg['permutation_plan']['sha256'],
                min_subjects=cfg['min_subjects'], min_electrodes=cfg['min_electrodes'],
                min_tokens=cfg['min_tokens'], count_threshold=cfg['threshold'], alpha=cfg['alpha'],
                excluded_rois=sorted(cfg['excluded_rois']), bh_family=cfg['bh_family'],
                bh_hemisphere_scope='joint_L_R' if cfg.get('hemisphere_mode')=='separate' else 'pooled',
                scientific_status=cfg['scientific_status'])
    if cfg.get('roi_grouping'):
        group=cfg['roi_grouping']
        identity.update(roi_grouping=group['name'],roi_grouping_sha256=group['spec']['sha256'],
                        roi_grouping_definition_sha256=digest(group['lookup']))
    return identity


def method_identity(cfg, method):
    if method not in METHODS:
        raise ValueError(f'Unknown statistic {method}')
    statistic, weighting = METHODS[method]
    weighting = weighting or cfg.get('fisher_weighting', 'subject_equal')
    return dict(method=method, statistic_name=statistic, weighting=weighting)


def normalize_tables(root, cfg):
    """One row per hypothesis; NA/coverage failures remain rows, never zeroes."""
    root = Path(root)
    identity = config_identity(cfg)
    chunks = []
    for method in cfg.get('methods', ['method1', 'method3']):
        path = root/method/'meta/roi_bh.csv'
        if not path.exists():
            raise ValueError(f'Missing {path}')
        table = pd.read_csv(path, keep_default_na=False, na_values=[''])
        if set(table.method) != {method}:
            raise ValueError('Method/table mismatch')
        if 'hemi' not in table:
            table['hemi'] = 'pooled'
        if table.duplicated(KEY).any():
            raise ValueError('Duplicate hypothesis')
        if not (table.n_perm == identity['n_perm']).all():
            raise ValueError('Permutation count/table mismatch')
        valid = table.status.eq('ok')
        if table.loc[valid, ['p_raw','p_bh']].isna().any().any():
            raise ValueError('Testable hypothesis has missing p/q')
        if not table.loc[valid, ['p_raw','p_bh']].ge(0).all().all() or not table.loc[valid, ['p_raw','p_bh']].le(1).all().all():
            raise ValueError('Invalid p/q')
        if table.loc[~valid, ['p_raw','p_bh']].notna().any().any():
            raise ValueError('Untestable hypothesis has p/q')
        if not np.array_equal(table.reject_bh.to_numpy(bool), (valid & table.p_bh.le(identity['alpha'])).to_numpy()):
            raise ValueError('BH decision mismatch')
        mi = method_identity(cfg, method)
        if 'combination_weighting' in table and not table.combination_weighting.eq(mi['weighting']).all():
            raise ValueError('Weighting/table mismatch')
        for k, v in mi.items(): table[k] = v
        for k in ['dataset','parcellation','white_matter_policy','hemisphere_mode','activation_profile',
                  'activation_scope','n_assignments','cohort_sha256','scientific_status']:
            table[k] = identity[k]
        table['roi_grouping'] = identity.get('roi_grouping','gross')
        table['roi_grouping_sha256'] = identity.get('roi_grouping_sha256','')
        table['row_schema'] = ROW_SCHEMA
        table['source_root'] = str(root.resolve())
        table['run_id'] = root.name
        table['source_table_sha256'] = fingerprint(path)['sha256']
        for ref in identity['references']:
            scope = dict(identity, references=[ref], **mi)
            table.loc[table.reference.eq(ref), 'analysis_id'] = digest(scope)
        chunks.append(table)
    return pd.concat(chunks, ignore_index=True, sort=False)


def table_signature(frame):
    columns = ['method','statistic_name','weighting',*KEY,'status','reason',*NUMERIC,'reject_bh']
    columns = [c for c in columns if c in frame]
    csv = frame.sort_values(['method', *KEY])[columns].to_csv(index=False,float_format='%.17g')
    return hashlib.sha256(csv.encode()).hexdigest()


def inspect_run(root, *, verify_all=True):
    """Bind old validation to current bytes; detect stale or partial deliveries."""
    root = Path(root).resolve()
    cfg_file = root/'meta/config.json'
    cfg_rec = fingerprint(cfg_file)
    cfg = read_json(cfg_file)
    identity = config_identity(cfg)
    rec = dict(schema=SCHEMA, run_id=root.name, source_root=str(root), config=cfg_rec,
               identity=identity, methods=[method_identity(cfg,m) for m in cfg.get('methods',['method1','method3'])],
               runtime=cfg.get('runtime',{}), parent_root=cfg.get('parent_root'),
               limitations=cfg.get('limitations',[]), integrity='incomplete', errors=[], artifacts={})
    declared = cfg.get('anatomy_processing')
    actual = cfg.get('anatomy_variant',{}).get('processing')
    rec['metadata_warnings'] = ([dict(field='anatomy_processing',declared=declared,
        resolved=actual,evidence='anatomy_variant plus bound anatomy_inputs and snapshot')]
        if declared and actual and declared != actual else [])
    delivery_file = root/'meta/delivery.json'
    if not delivery_file.exists():
        rec['errors'].append('Missing delivery certificate')
        return rec, None
    delivery_rec = fingerprint(delivery_file)
    delivery = read_json(delivery_file)
    rec['delivery'] = delivery_rec
    if delivery.get('status') not in {
            'INITIAL_IMPLEMENTATION_AND_NUMERICAL_VALIDATION_COMPLETE',
            'HEMISPHERE_REGROUPING_AND_NUMERICAL_VALIDATION_COMPLETE',
            'PARCELLATION_VARIANT_ROI_NUMERICAL_VALIDATION_COMPLETE'}:
        rec['errors'].append('Unaccepted delivery status')
    required = {'meta/config.json', 'meta/computation.json', 'meta/validation.json'}
    required.update(f'{m}/meta/roi_bh.csv' for m in cfg.get('methods',['method1','method3']))
    if not required <= delivery['artifacts'].keys():
        rec['errors'].append('Required products absent from delivery manifest')
    snapshots = {}
    for rel, expected in delivery['artifacts'].items():
        path = root/rel
        if Path(rel).is_absolute() or '..' in Path(rel).parts:
            raise ValueError('Unsafe artifact relative path')
        if not path.is_file():
            rec['errors'].append('Missing artifact: '+rel)
            continue
        st = path.stat(); snapshots[rel] = (st.st_size,st.st_mtime_ns,st.st_ctime_ns)
        if verify_all or path.suffix in {'.csv','.json'} or path.name=='membership.csv.gz':
            current = fingerprint(path)
            rec['artifacts'][rel] = current
            if current['sha256'] != expected['sha256']:
                rec['errors'].append('Changed artifact: '+rel)
        else:
            rec['artifacts'][rel] = dict(expected, path=str(path.resolve()), verification='not_rehashed')
    try:
        val = read_json(root/'meta/validation.json')
        rec['validation_status'] = val['status']
        if val['status'] != 'PASS_NUMERICAL_AND_ARTIFACTS' or val['config_sha256'] != cfg_rec['sha256']:
            rec['errors'].append('Validation/config binding mismatch')
        if val['computation_sha256'] != fingerprint(root/'meta/computation.json')['sha256']:
            rec['errors'].append('Validation/computation binding mismatch')
        binding = delivery.get('validation', {})
        if 'sha256' in binding:
            matched = binding['sha256'] == fingerprint(root/'meta/validation.json')['sha256']
        else:
            # Documented October certificates embedded the complete validation.
            matched = binding == val
        if not matched:
            rec['errors'].append('Delivery/validation binding mismatch')
    except (OSError, KeyError, ValueError) as exc:
        rec['errors'].append(str(exc))
    table = None
    try:
        table = normalize_tables(root,cfg)
        if not table.config_sha256.eq(cfg_rec['sha256']).all():
            rec['errors'].append('Table/config binding mismatch')
        rec['numeric_signature'] = table_signature(table)
        rec['rows'] = len(table)
        rec['testable_rows'] = int(table.status.eq('ok').sum())
        rec['rejections'] = int(table.reject_bh.sum())
    except (OSError,KeyError,ValueError) as exc:
        rec['errors'].append(str(exc))
    for rel, before in snapshots.items():
        st=(root/rel).stat()
        if before != (st.st_size,st.st_mtime_ns,st.st_ctime_ns):
            rec['errors'].append('Source changed during audit: '+rel)
    if fingerprint(delivery_file)['sha256'] != delivery_rec['sha256'] or fingerprint(cfg_file)['sha256'] != cfg_rec['sha256']:
        rec['errors'].append('Certificate changed during audit')
    rec['integrity'] = 'verified' if not rec['errors'] and verify_all else ('failed' if rec['errors'] else 'partial')
    rec['comparison_eligible'] = rec['integrity']=='verified' and identity['hemisphere_mode']=='separate'
    rec['exclusion_reason'] = ('pooled_hemispheres' if identity['hemisphere_mode']!='separate'
                               else '' if rec['comparison_eligible'] else rec['integrity'])
    return rec, table


def export_run(root):
    """Called by guarded driver finalize BEFORE delivery; additive common interface.

Does not rewrite config, numerical products or old certificates. Exclusive writes
make accidental publication over an existing run fail visibly.
"""
    root = Path(root)
    cfg = read_json(root/'meta/config.json')
    if (cfg.get('anatomy_processing') and cfg.get('anatomy_variant',{}).get('processing')
            and cfg['anatomy_processing'] != cfg['anatomy_variant']['processing']):
        raise ValueError('Conflicting anatomy identity cannot be published')
    table = normalize_tables(root,cfg)
    path = root/'meta/roi-stats.csv.gz'
    write_table(path,table)
    manifest = dict(schema=SCHEMA, table_schema=ROW_SCHEMA, run_id=root.name,
                    identity=config_identity(cfg), config=fingerprint(root/'meta/config.json'),
                    methods=[method_identity(cfg,m) for m in cfg.get('methods',['method1','method3'])],
                    table=fingerprint(path), numerical_signature=table_signature(table),
                    status='numerically_validated_delivery_pending',
                    scientific_status=cfg['scientific_status'])
    write_json(root/'meta/roi-stats-manifest.json',manifest)
    return manifest


def load_catalog_table(catalog, *, eligible_only=True):
    """Public consumer interface, with table hash verification and explicit filtering."""
    catalog = Path(catalog)
    manifest = read_json(catalog/'meta/catalog.json')
    if manifest['schema'] != SCHEMA:
        raise ValueError('Unsupported catalog')
    path = catalog/'meta/results.csv.gz'
    if fingerprint(path)['sha256'] != manifest['results']['sha256']:
        raise ValueError('Catalog table changed')
    table = pd.read_csv(path,keep_default_na=False,na_values=[''])
    if eligible_only:
        table = table[table.comparison_eligible & ~table.duplicate_variant]
    if 'roi_grouping' not in table: table['roi_grouping']='gross'
    else: table['roi_grouping']=table.roi_grouping.fillna('gross')
    if 'roi_grouping_sha256' not in table: table['roi_grouping_sha256']=''
    else: table['roi_grouping_sha256']=table.roi_grouping_sha256.fillna('')
    return table


def equivalence_key(cfg, reference, method, frame):
    """Deduplicate only same source/design and exact normalized numerical results.

Certificate/CSV serialization differences are retained in separate run records.
No rounding and no p-value-only equivalence is used.
"""
    identity = config_identity(cfg)
    for key in ['references','source_inputs_sha256','anatomy_sha256','anatomy_inputs_sha256']:
        identity.pop(key)
    identity['reference'] = reference
    identity['source_input_hashes'] = sorted({r['sha256'] for r in cfg.get('source_inputs', [])
                                             if r.get('reference') == reference})
    return digest(dict(identity=identity, method=method_identity(cfg,method),
                       numerical_signature=table_signature(frame)))


def build_catalog(source_root, output, *, related_roots=()):
    """Guarded dataset driver calls this; completed output is exclusive/immutable.

This is an indexed collection, not a physical relocation. Existing paths remain
valid. All declared delivery bytes are rehashed, including cached/null arrays.
"""
    source_root, output = Path(source_root).resolve(), Path(output).resolve()
    if output.exists(): raise FileExistsError(output)
    if output.is_relative_to(source_root): raise ValueError('Catalog cannot be inside its discovery root')
    output.mkdir(parents=True)
    (output/'meta').mkdir(); (output/'runs').mkdir(); (output/'by-variant').mkdir()
    runs, frames, inventory, variants = [], [], [], []
    seen = {}
    for root in sorted(source_root.iterdir()):
        if not root.is_dir(): continue
        config = root/'meta/config.json'
        if not config.exists():
            kind = 'execution_journal' if root.name.endswith('-execution') else 'preflight_or_auxiliary'
            inventory.append(dict(path=str(root), kind=kind, normalized=False))
            continue
        rec, frame = inspect_run(root)
        rec['record_id'] = rec['config']['sha256']
        if frame is not None:
            frame['comparison_eligible'] = rec.get('comparison_eligible',False)
            frame['integrity'] = rec['integrity']
            frame['duplicate_variant'] = False
            cfg = read_json(config)
            for (reference,method), ix in frame.groupby(['reference','method']).groups.items():
                part=frame.loc[ix]
                eq = equivalence_key(cfg,reference,method,part)
                duplicate = seen.get(eq) if rec.get('comparison_eligible') else None
                # First lexical path is a stable canonical representative; every alias stays traceable.
                if duplicate:
                    frame.loc[ix,'duplicate_variant'] = True
                elif rec.get('comparison_eligible'):
                    seen[eq] = f'{root.name}:{reference}:{method}'
                mi=method_identity(cfg,method)
                item=dict(run_id=root.name, source_root=str(root), reference=reference, **mi,
                          **{k:rec['identity'][k] for k in ['dataset','parcellation','white_matter_policy',
                              'hemisphere_mode','activation_profile','n_perm','n_assignments','cohort_sha256']},
                          integrity=rec['integrity'], comparison_eligible=rec.get('comparison_eligible',False),
                          duplicate_of=duplicate or '', equivalence_id=eq,
                          analysis_id=part.analysis_id.iloc[0], rows=len(part),
                          testable=int(part.status.eq('ok').sum()), rejected=int(part.reject_bh.sum()))
                variants.append(item)
                folder=output/'by-variant'/f"{item['dataset']}_{reference}_{item['parcellation']}_{mi['statistic_name']}_{mi['weighting']}_perm{item['n_perm']}_act-{item['activation_profile']}_{item['hemisphere_mode']}_{digest([root.name,rec['record_id']])[:12]}"
                folder.mkdir()
                write_json(folder/'manifest.json',item)
                (folder/'source').symlink_to(root,target_is_directory=True)
            frames.append(frame)
        write_json(output/'runs'/f"{root.name}.json",rec)
        runs.append(rec)
        print(json.dumps(dict(run=root.name,integrity=rec['integrity'],errors=rec['errors'],rows=rec.get('rows'))),flush=True)
    for collection in related_roots:
        collection=Path(collection)
        if collection.exists():
            for root in sorted(collection.iterdir()):
                if root.is_dir():
                    files={str(p.relative_to(root)):fingerprint(p) for p in root.rglob('*.json') if p.is_file()}
                    inventory.append(dict(path=str(root),kind=collection.name,
                                          normalized=False,reason='Different estimand; not anatomical directional ROI inference',
                                          json_files=files))
    table = pd.concat(frames,ignore_index=True,sort=False) if frames else pd.DataFrame()
    if table.empty: raise ValueError('No ROI result tables discovered')
    write_table(output/'meta/results.csv.gz',table)
    pd.DataFrame(variants).to_csv(output/'meta/variants.csv',index=False)
    write_json(output/'meta/inventory.json',inventory)
    manifest=dict(schema=SCHEMA,table_schema=ROW_SCHEMA,source_root=str(source_root),
                  operation='immutable_index_no_source_move_or_rewrite',issue='JIA-227',
                  results=fingerprint(output/'meta/results.csv.gz'),
                  variants=fingerprint(output/'meta/variants.csv'),inventory=fingerprint(output/'meta/inventory.json'),
                  runs=[dict(run_id=r['run_id'],record=fingerprint(output/'runs'/f"{r['run_id']}.json"),
                             integrity=r['integrity'],comparison_eligible=r.get('comparison_eligible',False)) for r in runs],
                  verification='all_declared_delivery_files_rehashed_with_source_change_checks',
                  n_runs=len(runs),n_rows=len(table),n_variants=len(variants),
                  n_verified=sum(r['integrity']=='verified' for r in runs),
                  n_unique_eligible_variants=sum(v['comparison_eligible'] and not v['duplicate_of'] for v in variants),
                  producer=fingerprint(__file__))
    write_json(output/'meta/catalog.json',manifest)
    (output/'README.md').write_text(
        '# ROI stats catalog v1 — JIA-227\n\n'
        'Start at meta/variants.csv; by-variant/*/manifest.json describes each version and source links to the immutable run.\n'
        'meta/results.csv.gz is the normalized complete hypothesis table; meta/catalog.json binds hashes.\n'
        'runs/*.json retains source config, provenance, acceptance, all delivery hashes and limitations.\n'
        'Pooled hemispheres, incomplete/changed outputs and exact duplicate variants are excluded from the default consumer.\n'
        'Nothing was moved, deleted or rewritten at source. Component and early response estimands are indexed separately.\n'
        'Numerical artifact integrity does not certify token exchangeability or anatomical registration.\n')
    return manifest
