"""Episode-local observed condition ledger, independent of active bindings.

This is observation memory, not an empirical-success KB. No stale condition
is promoted to a current label; entity disappearance masks supervision.
"""
from .canonical import sha256_hex
from copy import deepcopy


SCHEMA='persistent_delivered_conditions_v1'
BOOL_FIELDS=('opened','pressed','door_open','route_enabled')


class PersistentConditionLedger:
    def __init__(self):
        self.reset()

    def reset(self):
        self.episode=None
        self.previous=None
        self.generations={}
        self.keys=set()

    def update(self,receipts):
        observation=receipts['observation']; compiler=receipts['compiler']
        digest=receipts['observation_receipt_sha256']
        if sha256_hex(observation)!=digest:
            raise ValueError('observation receipt integrity mismatch')
        if sha256_hex({k:v for k,v in compiler.items() if k!='receipt_sha256'})!=compiler['receipt_sha256']:
            raise ValueError('compiler receipt integrity mismatch')
        episode=observation['episode_id']; step=observation['step']
        if self.episode is not None and self.episode!=episode:
            raise ValueError('reset ledger before changing episode')
        if self.previous is not None and step!=self.previous['step']+1:
            raise ValueError('ledger requires consecutive decision boundaries')
        if (compiler['snapshot_id'],compiler['revision'],compiler['information_cutoff'])!=(
                observation['snapshot_id'],observation['revision'],observation['information_cutoff']):
            raise ValueError('compiler and observation boundary mismatch')
        self.episode=episode
        tracks={}
        for track in observation['semantic_tracks']:
            row=track if isinstance(track,dict) else vars(track)
            tracks[row['global_track_id']]=row
        current={}
        for target,state in observation['skill_state']['targets'].items():
            if state.get('observed') is not True:
                continue
            if target in tracks:
                first=tracks[target]['first_capture_time']
                if not 0<=first<=observation['information_cutoff']:
                    raise ValueError('invalid entity generation time')
                self.generations[target]=first
            if target not in self.generations:
                # No witnessed identity anchor: keep it out of transition labels.
                continue
            identity=sha256_hex(dict(episode=episode,target=target,generation=self.generations[target]))
            for name in BOOL_FIELDS:
                if name not in state: continue
                if type(state[name]) is not bool:
                    raise ValueError('condition must be an observed boolean')
                key=identity+':'+name
                current[key]=dict(kind='entity',entity=target,condition=name,value=state[name],
                                  source_sha256=digest)
        completed=compiler['completed_task_ids']
        if completed is not None:
            for task in compiler['mission']['subtasks']:
                task_id=task['task_id']
                predecessors=[a for a,b in compiler['mission']['precedence'] if b==task_id]
                for name,value in (('completed',task_id in completed),
                                   ('predecessors_satisfied',all(p in completed for p in predecessors))):
                    identity=sha256_hex(dict(episode=episode,task=task_id))
                    current[identity+':'+name]=dict(kind='task',entity=task_id,condition=name,
                        value=value,source_sha256=compiler['receipt_sha256'])
        changes=[]; matched=0
        if self.previous is not None:
            for key in sorted(current.keys() & self.previous['conditions'].keys()):
                old=self.previous['conditions'][key]; new=current[key]; matched+=1
                if old['value']!=new['value']:
                    changes.append(dict(key=key,kind=new['kind'],entity=new['entity'],
                        condition=new['condition'],before=old['value'],after=new['value'],
                        before_source_sha256=old['source_sha256'],after_source_sha256=new['source_sha256']))
        self.keys.update(current)
        row=dict(schema=SCHEMA,episode_id=episode,step=step,conditions=current,
                 remembered_condition_count=len(self.keys),matched_conditions=matched,changes=changes,
                 scope='observed_check_states_not_aggregate_feasibility_labels')
        self.previous=deepcopy(row)
        return row
