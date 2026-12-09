"""Host-only NSR replay targets; audit identities never enter policy features."""
from pathlib import Path
import numpy as np
from graph_scorer.c3.planning.feasibility_tensor import read_record, transition_supervision


def empty_targets(batch):
    present=batch.arrays['entity_present'][:,None,None,None] & batch.arrays['robot_present'][None,:,None,None]
    labels=np.where(present,-1,-2).astype(np.int8)
    labels=np.broadcast_to(labels,batch.arrays['entity_feasibility'].shape).copy()
    return dict(nsr_next_labels=labels,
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
    def callback(row,worker):
        if bool(row['is_first']):
            if worker in pending:
                raise ValueError('NSR episode reset before terminal row')
            counts[worker]=0
        if worker not in counts:
            raise ValueError('NSR replay must begin at episode boundary')
        path=Path(workers[worker].worker_info['nsr_directory'])/f'frame_{counts[worker]:06d}.npz'
        batch=read_record(path)
        counts[worker]+=1
        if worker in pending:
            old,previous= pending.pop(worker)
            sup=transition_supervision(previous,batch)
            targets=dict(nsr_next_labels=sup.labels,nsr_next_mask=sup.mask,
                nsr_next_matched=sup.matched_entities,nsr_next_skill_labels=sup.skill_labels,
                nsr_next_skill_mask=sup.skill_mask)
            add(dict(old,**targets),worker)
        if bool(row['is_last']):
            add(dict(row,**empty_targets(batch)),worker)
            counts.pop(worker)
        else:
            pending[worker]=(dict(row),batch)
    return callback
