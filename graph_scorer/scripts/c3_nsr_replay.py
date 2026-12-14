"""Host-only NSR replay targets; audit identities never enter policy features."""
from pathlib import Path
import json
import numpy as np
from graph_scorer.c3.planning.feasibility_tensor import read_record, transition_supervision
from graph_scorer.c3.planning.feasibility_contract import require_sha256


def empty_targets(batch):
    present=batch.arrays['entity_present'][:,None,None,None] & batch.arrays['robot_present'][None,:,None,None]
    labels=np.where(present,-1,-2).astype(np.int8)
    labels=np.broadcast_to(labels,batch.arrays['entity_feasibility'].shape).copy()
    return dict(nsr_next_labels=labels,
        nsr_next_applicable=np.zeros_like(batch.arrays['entity_feasibility_known']),
        nsr_next_applicability_known=np.zeros_like(batch.arrays['entity_feasibility_known']),
        nsr_next_mask=np.zeros_like(batch.arrays['entity_feasibility_known']),
        nsr_next_matched=np.zeros_like(batch.arrays['entity_present']),
        nsr_next_skill_labels=np.full_like(batch.arrays['skill_avail'],-1),
        nsr_next_skill_mask=np.zeros_like(batch.arrays['skill_avail_known']))


def online_nsr_callback(add, workers):
    """Delay each current row until its actual next boundary has arrived.

    Labels are attached only after identity-aware producer matching. Last rows
    flush immediately with empty masks, so episodes cannot supervise each other.
    """
    pending={}
    counts={}
    kb_workers={}
    def execution_target(worker,previous,row):
        path=Path(workers[worker].worker_info['nsr_directory'])/f"execution_{previous.audit['boundary']['step']:06d}.json"
        target=json.loads(path.read_text())
        boundary=previous.audit['boundary']
        if (target['schema']!='delivered_execution_target_v1' or target['episode_id']!=boundary['episode_id']
                or target['before_step']!=boundary['step'] or target['delivered_step']!=boundary['step']+1
                or target['requested_slot']!=int(row['plan'])):
            raise ValueError('execution target does not match pre-action Replay row')
        if type(target['mask']) is not bool or target['label'] not in (0.,1.) or (target['mask'] and not target['receipt_sha256']):
            raise ValueError('invalid explicit execution label/source')
        for source in target['receipt_sha256']: require_sha256(source)
        return dict(nsr_execution_label=np.asarray(target['label'],np.float32),
                    nsr_execution_mask=np.asarray(target['mask'],bool))
    def callback(row,worker):
        if bool(row['is_first']):
            if worker in pending:
                raise ValueError('NSR episode reset before terminal row')
            counts[worker]=0
            kb_workers[worker]='kb_reliability' in row
            if kb_workers[worker] != ('kb_reliability_valid' in row): raise ValueError('incomplete KB Replay schema')
        if worker in kb_workers and kb_workers[worker] != ('kb_reliability' in row and 'kb_reliability_valid' in row):
            raise ValueError('KB Replay schema changed within worker episode')
        if worker not in counts:
            raise ValueError('NSR replay must begin at episode boundary')
        path=Path(workers[worker].worker_info['nsr_directory'])/f'frame_{counts[worker]:06d}.npz'
        batch=read_record(path)
        counts[worker]+=1
        if worker in pending:
            old,previous= pending.pop(worker)
            sup=transition_supervision(previous,batch)
            targets=dict(nsr_next_labels=sup.labels,nsr_next_mask=sup.mask,
                nsr_next_applicable=sup.applicable,nsr_next_applicability_known=sup.applicability_known,
                nsr_next_matched=sup.matched_entities,nsr_next_skill_labels=sup.skill_labels,
                nsr_next_skill_mask=sup.skill_mask)
            if kb_workers[worker]: targets.update(execution_target(worker,previous,old))
            add(dict(old,**targets),worker)
        if bool(row['is_last']):
            targets=empty_targets(batch)
            if kb_workers[worker]: targets.update(nsr_execution_label=np.asarray(0.,np.float32),nsr_execution_mask=np.asarray(False))
            add(dict(row,**targets),worker)
            counts.pop(worker)
        else:
            pending[worker]=(dict(row),batch)
    return callback


def validate_target_fields(rows):
    """Reject v1 extras; N/A cannot be reconstructed from unknown label values."""
    from graph_scorer.c3.planning.feasibility_tensor import NEXT_TARGET_KEYS
    missing=set(NEXT_TARGET_KEYS)-set(rows)
    if missing: raise ValueError('NSR target schema v2 fields missing: '+str(sorted(missing)))
    labels=np.asarray(rows['nsr_next_labels'])
    if labels.ndim < 4 or labels.shape[-3:]!=(3,10,3) or labels.dtype!=np.int8:
        raise ValueError('NSR target labels shape/dtype mismatch')
    for key in ('nsr_next_mask','nsr_next_applicable','nsr_next_applicability_known'):
        value=np.asarray(rows[key])
        if value.shape!=labels.shape or value.dtype!=np.dtype(bool):
            raise ValueError('NSR target applicability/mask shape/dtype mismatch')
    matched=np.asarray(rows['nsr_next_matched'])
    if matched.shape!=labels.shape[:-3] or matched.dtype!=np.dtype(bool):
        raise ValueError('NSR target identity mask shape/dtype mismatch')
    if np.any(rows['nsr_next_applicability_known'] & ~matched[...,None,None,None]):
        raise ValueError('unmatched NSR target cannot assert applicability')
    return True


def validate_target_replay(replay):
    for chunk in replay.chunks.values():
        if chunk.length:
            keys = [k for k in chunk.keys() if k.startswith('nsr_next_')]
            # Bound the target audit independently of the logical chunk size.
            for start in range(0, chunk.length, 16):
                validate_target_fields(chunk.slice(start, min(16, chunk.length-start), keys))
