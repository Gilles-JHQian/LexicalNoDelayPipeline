"""Contact assignment and strict bipolar combination (JIA-257).

Sampling/ROI voting reuse parcellation; pair logic consumes a replaceable contact
assignment table and never samples the bipolar midpoint to choose anatomy.
"""
import json
import re
import numpy as np
import pandas as pd
from . import parcellation as p

ASSIGNMENT_METHOD = 'strict-endpoints-v1'
TISSUE_POLICY = 'kernel-tissue-plurality-v1'
_GM_ASEG = {'Amygdala', 'Hippocampus', 'Thalamus', 'Thalamus-Proper', 'Caudate',
            'Putamen', 'Pallidum', 'Accumbens-area', 'Cerebellum-Cortex'}


def tissue_kind(label, mapping):
    """Explicit normal GM/WM whitelist; CSF, mixed and abnormal tissue are other."""
    if 'hypointens' in label.lower():
        return 'other'
    if 'White-Matter' in label or label.startswith('CC_'):
        return 'white_matter'
    cortex = label.startswith(('ctx_lh_', 'ctx_rh_', 'ctx-lh-', 'ctx-rh-'))
    if cortex and label in mapping and p._gross_roi(label, mapping) != 'Unknown':
        return 'gray_matter'
    if re.sub(r'^(Left|Right)-', '', label) in _GM_ASEG:
        return 'gray_matter'
    return 'other'


def processing(contact_method='gaussian', fwhm_mm=3.5, truncate_sigma=4.,
               pair_policy='consecutive'):
    if pair_policy not in ('consecutive', 'all'):
        raise ValueError(f'Unknown pair policy: {pair_policy}')
    if contact_method == 'gaussian':
        base = p.gaussian_processing(fwhm_mm, truncate_sigma, pair_policy)
        return 'strict' + base.removeprefix('gauss')
    if contact_method == 'center':
        return 'strictcenter' + ('allpairs' if pair_policy == 'all' else '')
    raise ValueError(f'Unknown contact method: {contact_method}')


def contact_vote(labels, weights, id_to_name, mapping):
    """Compare summed tissue weights, then gross GM ROIs using existing gates."""
    labels = np.asarray(labels)
    weights = np.asarray(weights, dtype=float)
    if labels.shape != weights.shape or weights.ndim != 1 or not len(weights):
        raise ValueError('Contact vote needs matching nonempty label/weight vectors')
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError('Invalid contact weights')
    kinds = np.array([tissue_kind(id_to_name.get(int(i), str(i)), mapping) for i in labels])
    masses = {k: float(weights[kinds == k].sum()) for k in ('gray_matter', 'white_matter', 'other')}
    total = float(weights.sum())
    ranked = sorted(masses, key=lambda k: (-masses[k], k))
    tissue = ranked[0] if masses[ranked[0]] - masses[ranked[1]] > 1e-12*total else 'ambiguous'
    # Mask non-GM to Unknown, retaining their weight in the full denominator.
    vote = p._sphere_gross_vote(np.where(kinds == 'gray_matter', labels, 0),
                                {**id_to_name, 0: 'Unknown'}, mapping, weights=weights)
    if tissue == 'white_matter':
        roi = label = 'WM'; hemi = 'unknown'
    elif tissue == 'gray_matter':
        roi, label, hemi = vote['roi'], vote['label'], vote['hemi']
    else:
        roi = label = 'Unknown'; hemi = 'unknown'
    return dict(tissue=tissue, roi=roi, label=label, hemi=hemi,
                fraction=vote['fraction'] if tissue == 'gray_matter' else masses['white_matter']/total if tissue == 'white_matter' else 0.,
                gray_matter_fraction=masses['gray_matter']/total,
                white_matter_fraction=masses['white_matter']/total,
                other_fraction=masses['other']/total,
                tissue_margin=(masses[ranked[0]]-masses[ranked[1]])/total,
                tissue_policy=TISSUE_POLICY, weight_sum=total, kernel_voxels=len(labels),
                selected_roi=vote['selected_roi'], selected_label=vote['selected_label'],
                roi_votes=vote['roi_votes'], winner_runnerup_margin=vote['winner_runnerup_margin'])


def assign_contacts(contacts, atlas_img, atlas_data, id_to_name, atlas_to_gross, *,
                    method='gaussian', fwhm_mm=3.5, truncate_sigma=4., units='m'):
    """Assign unique contact rows. Built-ins: Gaussian and center sampling.

    A different classifier may instead produce the documented contact-table
    schema and call combine_pairs directly; combination is classifier-agnostic.
    """
    processing(method, fwhm_mm, truncate_sigma)
    if contacts.empty or contacts['name'].isna().any() or contacts['name'].duplicated().any():
        raise ValueError('Contacts must be nonempty with unique, nonmissing names')
    result = contacts.copy()
    records = []
    for _, row in result.iterrows():
        xyz = p._to_mm(row[['x', 'y', 'z']].to_numpy(float), units)
        if not np.isfinite(xyz).all():
            raise ValueError(f'Nonfinite contact coordinate: {row["name"]}')
        ijk = np.rint(p.tkr_ras_to_voxel(xyz, atlas_img)).astype(int)
        center_id = int(atlas_data[tuple(ijk)]) if ((ijk >= 0) & (ijk < atlas_data.shape)).all() else 0
        if method == 'gaussian':
            labels, weights, outside = p._gaussian_samples(xyz, atlas_img, atlas_data, fwhm_mm, truncate_sigma)
        else:
            labels, weights = np.array([center_id]), np.ones(1)
            outside = float(not ((ijk >= 0) & (ijk < atlas_data.shape)).all())
        vote = contact_vote(labels, weights, id_to_name, atlas_to_gross)
        vote.update(center=id_to_name.get(center_id, str(center_id)),
                    contact_method=method, assignment_method='contact-'+method+'-tissue-v1',
                    outside_atlas_fraction=outside/weights.sum(),
                    coordinate_units='m', coordinate_frame='FreeSurfer-tkRAS',
                    x=xyz[0]/1000, y=xyz[1]/1000, z=xyz[2]/1000,
                    fwhm_mm=fwhm_mm if method == 'gaussian' else np.nan,
                    truncate_sigma=truncate_sigma if method == 'gaussian' else np.nan,
                    mapping_version=p.ROI_MAPPING_VERSION)
        records.append(vote)
    for column, values in pd.DataFrame(records, index=result.index).items():
        result[column] = values
    return result


def combine_pairs(pairs, contacts, *, pair_policy='consecutive'):
    """Return ALL pair decisions from caller-supplied endpoint assignments.

    Required contact fields: name, tissue, roi, label, hemi, fraction. tissue is
    gray_matter/white_matter/other/ambiguous. Only resolved GM pairs can be valid;
    same gross ROI AND hemisphere, or one resolved GM plus one definite WM.
    Unknown/Intersection never rescue a pair. physical_index_gap is required.
    """
    if pair_policy not in ('consecutive', 'all'):
        raise ValueError(f'Unknown pair policy: {pair_policy}')
    required = ['name', 'tissue', 'roi', 'label', 'hemi', 'fraction']
    if not set(required).issubset(contacts):
        raise ValueError('Contact assignments lack required columns')
    if contacts[required].isna().any().any() or contacts['name'].duplicated().any():
        raise ValueError('Contact assignments contain missing values or duplicate names')
    if not contacts['tissue'].isin(['gray_matter','white_matter','other','ambiguous']).all():
        raise ValueError('Unknown contact tissue category')
    fractions = contacts['fraction'].to_numpy(float)
    if not np.isfinite(fractions).all() or ((fractions < 0) | (fractions > 1)).any():
        raise ValueError('Contact fractions must be finite and in [0,1]')
    if pairs['name'].duplicated().any() or pairs[['contact_1','contact_2','physical_index_gap']].isna().any().any():
        raise ValueError('Invalid pair identities')
    lookup = contacts.set_index('name', drop=False)
    missing = (set(pairs['contact_1']) | set(pairs['contact_2'])) - set(lookup.index)
    if missing:
        raise ValueError(f'Missing endpoint assignments: {sorted(missing)}')
    def gm(contact):
        return (contact['tissue'] == 'gray_matter' and contact['roi'] not in
                ('Unknown', 'Intersection', 'WM', '') and contact['label'] not in
                ('Unknown', 'Intersection', 'WM', '') and contact['hemi'] in ('L', 'R'))
    records = []
    for _, row in pairs.iterrows():
        a, b = lookup.loc[row['contact_1']], lookup.loc[row['contact_2']]
        chosen = None; relation = 'unresolved_endpoint'; reason = relation
        fraction = 0.
        if gm(a) and gm(b):
            if (a['roi'], a['hemi']) == (b['roi'], b['hemi']):
                relation = 'same_roi'; reason = ''
                chosen = sorted([a,b], key=lambda c: (-c['fraction'], str(c['name'])))[0]
                fraction = min(a['fraction'], b['fraction'])
            else:
                relation = reason = 'different_roi_or_hemisphere'
        elif (gm(a) and b['tissue'] == 'white_matter') or (gm(b) and a['tissue'] == 'white_matter'):
            relation = 'gray_white'; reason = ''; chosen = a if gm(a) else b
            fraction = chosen['fraction']
        elif a['tissue'] == b['tissue'] == 'white_matter':
            relation = reason = 'white_white'
        reasons = ([reason] if reason else [])
        gap = float(row['physical_index_gap'])
        if not np.isfinite(gap) or gap < 1 or gap != int(gap):
            raise ValueError('physical_index_gap must be a positive integer')
        if pair_policy == 'consecutive' and gap != 1:
            reasons.insert(0, 'nonconsecutive_contacts')
        valid = not reasons
        record = dict(valid_pair=valid, pair_relation=relation, exclusion_reason=';'.join(reasons),
                      roi=chosen['roi'] if valid else 'Unknown',
                      label=chosen['label'] if valid else 'Unknown',
                      hemi=chosen['hemi'] if valid else 'unknown', fraction=fraction if valid else 0.,
                      representative_contact=chosen['name'] if valid else '',
                      assignment_method=ASSIGNMENT_METHOD, pair_policy=pair_policy,
                      coordinate_units='m', coordinate_frame='FreeSurfer-tkRAS', mix=False)
        for i, contact in [(1,a),(2,b)]:
            for field in contacts.columns:
                if field != 'name':
                    record[f'contact_{i}_{field}'] = contact[field]
        records.append(record)
    result = pairs.copy()
    for column, values in pd.DataFrame(records, index=result.index).items():
        result[column] = values
    return result


def assign_pairs(pairs, bids_root, subject, atlas_img, atlas_data, lut, mapping, *,
                 method='gaussian', fwhm_mm=3.5, truncate_sigma=4., pair_policy='consecutive'):
    """Resolve actual clean contacts and classify each unique used endpoint once."""
    contacts, paths = p._load_electrodes(bids_root, subject, 'clean', validate_acquisitions=True)
    contacts['name'] = contacts['name'].map(lambda name: p._strip_subject_prefix(name, subject))
    wanted = set(pairs['contact_1']) | set(pairs['contact_2'])
    contacts = contacts.loc[contacts['name'].isin(wanted)].copy().reset_index(drop=True)
    contacts.insert(0, 'subject', subject)
    if set(contacts['name']) != wanted:
        raise ValueError('Missing coordinates for an endpoint')
    assigned = assign_contacts(contacts, atlas_img, atlas_data, lut, mapping,
                               method=method, fwhm_mm=fwhm_mm, truncate_sigma=truncate_sigma,
                               units=p._electrode_units(paths[0]))
    decisions = combine_pairs(pairs, assigned, pair_policy=pair_policy)
    return decisions, assigned, paths
