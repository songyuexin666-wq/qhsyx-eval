"""M2 tensorization and explicit, versioned replay records.

This is an opt-in data interface, not an automatic Replay/Agent migration.
Current observed features and future supervision have separate APIs.
"""
from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path
import numpy as np

from .canonical import canonical_bytes
from .feasibility_contract import (
    Boundary, CHANNELS, SKILLS, STATES, Check, Condition, Fact, FactSource,
    PADDING, UNKNOWN, require_sha256, schema_manifest,
)


LABEL = 'entity_feasibility'
KNOWN = LABEL + '_known'
APPLICABLE = LABEL + '_applicable'
APPKNOWN = LABEL + '_applicability_known'
NSR_TARGET_SCHEMA = 'c3_nsr_transition_targets_v2'
NEXT_TARGET_KEYS = ('nsr_next_labels', 'nsr_next_mask', 'nsr_next_matched',
                    'nsr_next_skill_labels', 'nsr_next_skill_mask',
                    'nsr_next_applicable', 'nsr_next_applicability_known')

ARRAY_KEYS = (LABEL, KNOWN, APPLICABLE, APPKNOWN, 'entity_present',
              'robot_present', 'skill_avail', 'skill_avail_known')


def _condition_dict(condition):
    return asdict(condition)


def _condition_load(row):
    if not isinstance(row, dict) or set(row) != {'state', 'scope', 'checks', 'reason'}:
        raise ValueError('invalid condition audit')
    try:
        checks = tuple(Check(c['name'], c['value'], tuple(c['evidence']), c['reason'])
                       for c in row['checks'])
        return Condition(row['state'], row['scope'], checks, row['reason'])
    except (KeyError, TypeError) as exc:
        raise ValueError('invalid condition checks') from exc


@dataclass(frozen=True)
class TensorBatch:
    arrays: dict
    manifest: dict
    audit: dict

    def current_inputs(self):
        """Current facts only. No audit IDs, raw -1/-2 labels or future targets."""
        validate_batch(self)
        output = {k: v.copy() for k, v in self.arrays.items()
                  if k not in (LABEL, 'skill_avail')}
        output[LABEL] = np.where(self.arrays[KNOWN], self.arrays[LABEL], 0).astype(np.float32)
        output['skill_avail'] = np.where(self.arrays['skill_avail_known'],
                                        self.arrays['skill_avail'], 0).astype(np.float32)
        return output


def tensorize_frame(frame, *, entity_capacity=None, robot_capacity=None):
    contexts, robots = frame.contexts, frame.robot_ids
    e = len(contexts) if entity_capacity is None else entity_capacity
    r = len(robots) if robot_capacity is None else robot_capacity
    if type(e) is not int or type(r) is not int or e < len(contexts) or r < len(robots):
        raise ValueError('capacity must cover all contexts/robots; no silent truncation')
    if e < 0 or r < 1:
        raise ValueError('invalid tensor capacities')
    shape = (e, r, len(SKILLS), len(CHANNELS))
    arrays = {LABEL: np.full(shape, PADDING, np.int8),
              KNOWN: np.zeros(shape, bool), APPLICABLE: np.zeros(shape, bool),
              APPKNOWN: np.zeros(shape, bool), 'entity_present': np.arange(e) < len(contexts),
              'robot_present': np.arange(r) < len(robots),
              'skill_avail': np.full((r, len(SKILLS)), PADDING, np.int8),
              'skill_avail_known': np.zeros((r, len(SKILLS)), bool)}
    cells, skill_rows = [], []
    for i, context in enumerate(contexts):
        for j, robot in enumerate(robots):
            for k, skill in enumerate(SKILLS):
                for c, channel in enumerate(CHANNELS):
                    condition = frame.conditions[context.key, robot, skill, channel]
                    label, _, applicable, appknown, known = STATES[condition.state]
                    arrays[LABEL][i,j,k,c] = label
                    arrays[KNOWN][i,j,k,c] = known
                    arrays[APPLICABLE][i,j,k,c] = applicable
                    arrays[APPKNOWN][i,j,k,c] = appknown
                    cells.append(dict(entity_key=context.key, robot_id=robot,
                                      skill=skill, channel=channel,
                                      condition=_condition_dict(condition)))
    for j, robot in enumerate(robots):
        for k, skill in enumerate(SKILLS):
            condition = frame.skills[robot,skill]
            arrays['skill_avail'][j,k] = condition.label
            arrays['skill_avail_known'][j,k] = condition.supervised
            skill_rows.append(dict(robot_id=robot, skill=skill,
                                   condition=_condition_dict(condition)))
    audit = dict(boundary=asdict(frame.boundary), robot_ids=list(robots),
                 contexts=[asdict(c) for c in contexts], cells=cells, skills=skill_rows,
                 facts=[dict(boundary=asdict(f.boundary), path=list(f.path), value=f.value,
                             source=f.source.value, scope=f.scope,
                             evidence_sha256=f.evidence_sha256) for f in frame.facts])
    manifest = dict(contract=schema_manifest(), entity_capacity=e, robot_capacity=r)
    batch = TensorBatch(arrays, manifest, audit)
    validate_batch(batch)
    return batch


def validate_batch(batch):
    if not isinstance(batch, TensorBatch):
        raise ValueError('TensorBatch required')
    m, a, audit = batch.manifest, batch.arrays, batch.audit
    if (not isinstance(m, dict) or set(m) != {'contract','entity_capacity','robot_capacity'}
            or m['contract'] != schema_manifest()):
        raise ValueError('schema, vocabulary or normalizer mismatch; legacy records rejected')
    e,r = m['entity_capacity'],m['robot_capacity']
    if type(e) is not int or type(r) is not int or e < 0 or r < 1:
        raise ValueError('invalid capacities')
    shape = (e,r,len(SKILLS),3)
    if set(a) != set(ARRAY_KEYS):
        raise ValueError('unexpected/missing tensor fields')
    for key in ARRAY_KEYS:
        expected_shape = (e,) if key == 'entity_present' else (r,) if key == 'robot_present' else (
            (r,len(SKILLS)) if key.startswith('skill_avail') else shape)
        dtype = np.dtype('int8') if key in (LABEL,'skill_avail') else np.dtype('bool')
        if not isinstance(a[key],np.ndarray) or a[key].shape != expected_shape or a[key].dtype != dtype:
            raise ValueError('tensor dtype/shape mismatch: '+key)
    if not isinstance(audit,dict) or set(audit) != {'boundary','robot_ids','contexts','cells','skills','facts'}:
        raise ValueError('explicit provenance audit required')
    try:
        boundary = Boundary(**audit['boundary'])
    except (TypeError,KeyError) as exc:
        raise ValueError('invalid audit boundary') from exc
    robots, contexts = audit['robot_ids'], audit['contexts']
    if (not isinstance(robots,list) or not robots or len(robots)>r
            or any(not isinstance(x,str) or not x for x in robots)
            or len(set(robots)) != len(robots)):
        raise ValueError('invalid robot audit roster')
    if not isinstance(contexts,list) or len(contexts)>e:
        raise ValueError('invalid entity context audit')
    keys=[]
    for context in contexts:
        if set(context) != {'key','target_id','binding_id','task_id','predicate_id','skill','matchable'}:
            raise ValueError('invalid entity identity fields')
        require_sha256(context['key'])
        if type(context['matchable']) is not bool or context['skill'] not in SKILLS:
            raise ValueError('invalid entity matchability or skill')
        if any(not isinstance(context[k],str) for k in ('target_id','binding_id','task_id','predicate_id')):
            raise ValueError('invalid context references')
        keys.append(context['key'])
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate entity context')
    if not np.array_equal(a['entity_present'],np.arange(e)<len(contexts)) or not np.array_equal(a['robot_present'],np.arange(r)<len(robots)):
        raise ValueError('presence masks disagree with audit')
    present = a['entity_present'][:,None,None,None] & a['robot_present'][None,:,None,None]
    present = np.broadcast_to(present,shape)
    if np.any(a[LABEL][~present] != PADDING) or any(np.any(a[k][~present]) for k in (KNOWN,APPLICABLE,APPKNOWN)):
        raise ValueError('noncanonical padding')
    if np.any(~np.isin(a[LABEL],[PADDING,UNKNOWN,0,1])):
        raise ValueError('invalid condition labels')
    if np.any(a[KNOWN] & ~(present & a[APPLICABLE] & a[APPKNOWN])):
        raise ValueError('known label outside applicable present scope')
    if not np.array_equal(a[KNOWN], np.isin(a[LABEL],[0,1])):
        raise ValueError('known mask disagrees with labels')
    if np.any(a[LABEL][present & ~a[KNOWN]] != UNKNOWN):
        raise ValueError('unknown labels must not become negatives')
    if np.any(present & ~a[APPKNOWN] & ~a[APPLICABLE]):
        raise ValueError('unknown applicability must remain open')
    catalog = {}
    for row in audit['facts']:
        try:
            fact = Fact.create(Boundary(**row['boundary']),row['path'],row['value'],
                               FactSource(row['source']),row['scope'],row['evidence_sha256'])
        except (ValueError,KeyError,TypeError) as exc:
            raise ValueError('invalid evidence catalog') from exc
        if fact.source == FactSource.EMPIRICAL_KB:
            raise ValueError('empirical KB is not a hard condition evidence source')
        if fact.boundary != boundary:
            raise ValueError('future/cross-boundary fact in replay')
        catalog.setdefault(fact.evidence_sha256,set()).add('/'.join(fact.path))
    def checked_condition(row):
        condition = _condition_load(row)
        for check in condition.checks:
            for digest in check.evidence:
                if digest not in catalog:
                    raise ValueError('condition evidence is missing from audit catalog')
                if check.name != 'interaction_requirements_complete' and check.name not in catalog[digest]:
                    raise ValueError('condition evidence path mismatch')
        return condition
    seen=set()
    emap,rmap={x:i for i,x in enumerate(keys)},{x:i for i,x in enumerate(robots)}
    for row in audit['cells']:
        try:
            key=(row['entity_key'],row['robot_id'],row['skill'],row['channel'])
            index=(emap[key[0]],rmap[key[1]],SKILLS.index(key[2]),CHANNELS.index(key[3]))
        except (KeyError,ValueError,TypeError) as exc:
            raise ValueError('unknown cell audit identity') from exc
        if key in seen:
            raise ValueError('duplicate cell evidence')
        seen.add(key)
        condition=checked_condition(row['condition'])
        skill,channel=key[2],key[3]
        if skill in ('KEEP','HOLD'):
            if condition.state!='not_applicable' or condition.scope!='targetless_control':
                raise ValueError('targetless control must not invent entity feasibility')
        elif skill != contexts[index[0]]['skill']:
            if condition.state!='unknown_applicability' or condition.scope!='unobserved_skill_variant':
                raise ValueError('unobserved skill variant cannot gain labels')
        else:
            expected_scope = {
                'reachable':'delivered_single_robot_path_reachability',
                'interactable':'target_preconditions_excluding_navigation:dispatch',
                'task_ready':'compiler_precedence_and_hard_readiness',
            }[channel]
            if condition.scope != expected_scope:
                raise ValueError('channel evidence scope mismatch')
            if channel=='interactable' and skill not in ('PRESS','PICK','PLACE','OPEN','CLOSE') and condition.state!='not_applicable':
                raise ValueError('navigation cannot gain interaction labels')
        label,_,applicable,appknown,known=STATES[condition.state]
        if (a[LABEL][index],a[APPLICABLE][index],a[APPKNOWN][index],a[KNOWN][index]) != (label,applicable,appknown,known):
            raise ValueError('tensor label/masks disagree with scoped evidence')
    if len(seen) != len(contexts)*len(robots)*len(SKILLS)*3:
        raise ValueError('incomplete condition audit')
    seen=set()
    for row in audit['skills']:
        try:
            key=(row['robot_id'],row['skill']); index=(rmap[key[0]],SKILLS.index(key[1]))
        except (KeyError,ValueError,TypeError) as exc:
            raise ValueError('invalid skill audit') from exc
        if key in seen:
            raise ValueError('duplicate skill evidence')
        seen.add(key)
        condition=checked_condition(row['condition'])
        if condition.scope != 'robot_local_support':
            raise ValueError('incorrect skill support scope')
        if condition.state not in ('known_true','known_false','unknown_value'):
            raise ValueError('robot-local skill support cannot be inapplicable')
        if (a['skill_avail'][index],a['skill_avail_known'][index]) != (condition.label,condition.supervised):
            raise ValueError('skill labels disagree with evidence')
    if len(seen) != len(robots)*len(SKILLS):
        raise ValueError('incomplete skill evidence')
    if np.any(a['skill_avail'][len(robots):] != PADDING) or np.any(a['skill_avail_known'][len(robots):]):
        raise ValueError('invalid robot skill padding')
    return batch


@dataclass(frozen=True)
class TransitionSupervision:
    labels: np.ndarray
    mask: np.ndarray
    matched_entities: np.ndarray
    applicable: np.ndarray
    applicability_known: np.ndarray
    skill_labels: np.ndarray
    skill_mask: np.ndarray
    coverage: dict

    def loss_inputs(self):
        # Masked placeholders are zero only at the loss boundary, never
        # negative labels in stored data. Empty masks imply zero contribution.
        return np.where(self.mask,self.labels,0).astype(np.float32),self.mask.copy()


def transition_supervision(before, after):
    validate_batch(before); validate_batch(after)
    b=Boundary(**before.audit['boundary']); n=Boundary(**after.audit['boundary'])
    if b.episode_id != n.episode_id or n.step != b.step+1:
        raise ValueError('supervision requires adjacent boundaries in one episode')
    if n.snapshot_id == b.snapshot_id and n.revision == b.revision:
        raise ValueError('next boundary must not reuse the same snapshot revision')
    br,nr=before.audit['robot_ids'],after.audit['robot_ids']
    if set(br)!=set(nr):
        raise ValueError('episode robot roster changed')
    labels=np.full(before.arrays[LABEL].shape,UNKNOWN,np.int8)
    mask=np.zeros(labels.shape,bool)
    applicable=np.zeros(labels.shape,bool)
    applicability_known=np.zeros(labels.shape,bool)
    present=before.arrays['entity_present'][:,None,None,None] & before.arrays['robot_present'][None,:,None,None]
    labels[np.broadcast_to(~present,labels.shape)]=PADDING
    matched=np.zeros(before.manifest['entity_capacity'],bool)
    next_context={c['key']:i for i,c in enumerate(after.audit['contexts']) if c['matchable']}
    for i,context in enumerate(before.audit['contexts']):
        if not context['matchable'] or context['key'] not in next_context:
            continue
        matched[i]=True; j=next_context[context['key']]
        for r,robot in enumerate(br):
            rr=nr.index(robot)
            labels[i,r]=after.arrays[LABEL][j,rr]
            mask[i,r]=after.arrays[KNOWN][j,rr]
            applicable[i,r]=after.arrays[APPLICABLE][j,rr]
            applicability_known[i,r]=after.arrays[APPKNOWN][j,rr]
    skill_labels=np.full(before.arrays['skill_avail'].shape,PADDING,np.int8)
    skill_mask=np.zeros(skill_labels.shape,bool)
    for r,robot in enumerate(br):
        rr=nr.index(robot)
        skill_labels[r]=after.arrays['skill_avail'][rr]
        skill_mask[r]=after.arrays['skill_avail_known'][rr]
    coverage=dict(current_entities=len(before.audit['contexts']), matched_entities=int(matched.sum()),
                  supervised_cells=int(mask.sum()),
                  # task_ready is repeated across R; count it once per entity/skill.
                  unique_task_ready_cells=int(mask[...,2].any(axis=1).sum()))
    return TransitionSupervision(labels,mask,matched,applicable,applicability_known,
                                 skill_labels,skill_mask,coverage)


def write_record(path, batch):
    """New sidecar+NPZ only; never overwrite legacy/current Replay files."""
    validate_batch(batch)
    path=Path(path); meta_path=path.with_suffix('.json')
    if path.suffix != '.npz' or path.exists() or meta_path.exists():
        raise ValueError('new .npz record and sidecar paths required')
    payload=io.BytesIO(); np.savez_compressed(payload,**batch.arrays)
    data=payload.getvalue()
    metadata=dict(manifest=batch.manifest,audit=batch.audit,
                  payload_sha256=hashlib.sha256(data).hexdigest())
    # Exclusive creation prevents silently replacing an existing Replay.
    wrote_payload=False
    wrote_metadata=False
    try:
        with path.open('xb') as stream:
            wrote_payload=True
            stream.write(data)
        with meta_path.open('xb') as stream:
            wrote_metadata=True
            stream.write(canonical_bytes(metadata))
    except Exception:
        if wrote_payload:
            path.unlink(missing_ok=True)
        if wrote_metadata:
            meta_path.unlink(missing_ok=True)
        raise


def read_record(path):
    path=Path(path)
    try:
        metadata=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    except (FileNotFoundError,json.JSONDecodeError) as exc:
        raise ValueError('M2 sidecar required; legacy Replay cannot be inferred') from exc
    if set(metadata) != {'manifest','audit','payload_sha256'}:
        raise ValueError('invalid replay metadata')
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=metadata['payload_sha256']:
        raise ValueError('Replay payload integrity mismatch')
    try:
        with np.load(io.BytesIO(data),allow_pickle=False) as stored:
            if len(stored.files)!=len(ARRAY_KEYS) or set(stored.files)!=set(ARRAY_KEYS):
                raise ValueError('invalid Replay payload keys')
            arrays={key:stored[key].copy() for key in ARRAY_KEYS}
    except (OSError,TypeError) as exc:
        raise ValueError('invalid Replay payload') from exc
    return validate_batch(TensorBatch(arrays,metadata['manifest'],metadata['audit']))
