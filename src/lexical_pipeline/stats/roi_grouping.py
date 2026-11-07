"""Explicit disjoint ROI unions; anatomy assignment and statistical estimands stay separate."""
from pathlib import Path
import hashlib
import json

DEFAULT_SPEC = Path(__file__).resolve().parents[1]/'data/coarse_roi_mapping_v2.json'


def load_grouping(path=DEFAULT_SPEC, *, excluded_labels=()):
    path=Path(path).resolve(); data=path.read_bytes(); spec=json.loads(data)
    if spec['schema']!='jia227-coarse-roi-mapping-v2':raise ValueError('Unknown grouping schema')
    lookup={}; roles={}; primary=[]
    def add(label, output, role):
        if label in lookup:raise ValueError('Overlapping input ROI: '+label)
        lookup[label]=output
        if output is not None:
            if output in roles and roles[output]!=role:raise ValueError('Conflicting output ROI role')
            roles[output]=role
    for group in spec['groups']:
        label=group['abbr']
        if not label or '/' in label or label in primary:raise ValueError('Invalid/duplicate coarse ROI')
        primary.append(label)
        if not group['rois']:raise ValueError('Empty anatomical group')
        for roi in group['rois']:add(roi,label,'primary')
    for kind,role in [('boundary_rois','boundary'),('standalone_rois','standalone'),('excluded_rois','excluded')]:
        for roi in spec[kind]:add(roi,None if role=='excluded' else roi,role)
    for roi in excluded_labels:
        if roi in lookup and lookup[roi] is not None:raise ValueError('Grouping retains an excluded anatomical label')
        lookup[roi]=None
    return dict(name='coarse-v2',spec=dict(path=str(path),sha256=hashlib.sha256(data).hexdigest()),
                lookup=lookup,inventory=sorted(roles),roles=roles,primary=primary,
                membership_policy='Regroup assigned eligible gross ROI labels; do not recalculate spatial votes or WM admission',
                bh_policy='All testable coarse and retained standalone/boundary units, jointly L/R, in each existing method/task/window/direction family')


def group_membership(members, grouping):
    if 'fine_roi' in members:raise ValueError('Membership is already grouped')
    unknown=set(members.roi)-set(grouping['lookup'])
    if unknown:raise ValueError('Unknown input ROI labels: '+str(sorted(unknown)))
    result=members.copy(); result['fine_roi']=members.roi
    mapped=members.roi.map(grouping['lookup'])
    result['grouping_eligible']=mapped.notna()
    result['roi']=mapped.where(mapped.notna(),members.roi)
    excluded=result.included_analysis & ~result.grouping_eligible
    result.loc[excluded,'exclusion_reason']='excluded_by_roi_grouping'
    result['included_analysis']=result.included_analysis & result.grouping_eligible
    return result
