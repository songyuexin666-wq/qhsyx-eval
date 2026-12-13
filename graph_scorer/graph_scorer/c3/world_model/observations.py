"""World-model boundaries made from delivered C3 observations, never SharedState.

Keep this independent of a Dreamer implementation: RGB-D, belief, typed graph,
route memory and real PlanAction identities can feed the upstream learner without
pretending the privileged 16-fact prototype has the same observation contract.
"""
from __future__ import annotations
from ..planning.action_space import MENU_CONTRACT_VERSION
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping
import numpy as np

from ..planning.canonical import sha256_hex, canonical_bytes
from ..planning.hetero_graph import PlanHeteroGraph
from ..planning.habitat_rgbd_belief import _array_sha256
from .high_level_skills import (
    FACILITY_ACTIONS, FACILITY_STATES, TARGET_STATE_FIELDS)

OBSERVATION_SCHEMA = 'c3_delivered_world_observation_v2'
REPLAY_SCHEMA = 'c3_delivered_world_episode_v1'
BASE_PROVENANCE = {
    'evidence_source':'delivered_rgbd_fog_belief',
    'delivery_cutoff_enforced':True,
    'hidden_truth_present':False,
    'completed_map_present':False,
    'route_source':'delivered_belief_route',
}
SEMANTIC_TEACHER_KEYS = {
    'semantic_evidence_source','semantic_training_teacher',
    'semantic_direct_annotation_pose_exposed','semantic_noise',
}


def _validated_provenance(raw):
    """Accept either deployed perception or the explicit noisy training proxy."""
    if not isinstance(raw,Mapping):
        raise ValueError('requires delivered RGB-D policy provenance')
    provenance=deepcopy(dict(raw))
    if any(provenance.get(key)!=value for key,value in BASE_PROVENANCE.items()):
        raise ValueError('requires delivered RGB-D policy provenance')
    extras=set(provenance)-set(BASE_PROVENANCE)
    if not extras:
        return provenance
    if extras!=SEMANTIC_TEACHER_KEYS:
        raise ValueError('unsupported policy provenance extension')
    if (provenance['semantic_evidence_source']!='c3_noisy_simulator_semantics_v1'
            or provenance['semantic_training_teacher'] is not True
            or provenance['semantic_direct_annotation_pose_exposed'] is not False):
        raise ValueError('invalid noisy semantic teacher provenance')
    noise=provenance['semantic_noise']
    required={'miss_probability','position_std_m','confidence_mean','confidence_std',
              'max_delay_segments','stale_after_segments'}
    if not isinstance(noise,Mapping) or set(noise)!=required:
        raise ValueError('semantic teacher noise contract is incomplete')
    values={name:float(noise[name]) for name in required}
    if (not all(math.isfinite(value) for value in values.values())
            or not 0<=values['miss_probability']<1
            or values['position_std_m']<0 or values['confidence_std']<0
            or not 0<values['confidence_mean']<=1
            or int(values['max_delay_segments'])!=values['max_delay_segments']
            or int(values['stale_after_segments'])!=values['stale_after_segments']
            or values['max_delay_segments']<0 or values['stale_after_segments']<1):
        raise ValueError('semantic teacher noise contract is invalid')
    return provenance


@dataclass(frozen=True)
class ObservedBoundary:
    """Owned copies at a single cutoff; scores and hidden labels are excluded."""
    metadata: Mapping[str, Any]
    tensors: Mapping[str, np.ndarray]

    @property
    def identity(self): return self.metadata['observation_sha256']

    def validate(self):
        meta=dict(self.metadata);identity=meta.pop('observation_sha256')
        if sha256_hex(meta)!=identity or meta['tensor_sha256']!={k:_array_sha256(v) for k,v in self.tensors.items()}:
            raise ValueError('observation was modified after capture')

    def save(self, directory):
        self.validate()
        directory=Path(directory)
        directory.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(directory/'observation.npz',**self.tensors)
        (directory/'observation.json').write_text(json.dumps(self.metadata,ensure_ascii=False,indent=2)+'\n')


def validate_typed_semantics(typed_semantics,tracks,cutoff):
    rows=deepcopy(list(typed_semantics)); seen=set()
    for row in rows:
        if not isinstance(row,Mapping) or set(row)!={'target_id','kind','track_version','capture_time','evidence_refs'}:
            raise ValueError('invalid typed semantic evidence fields')
        track=tracks.get(row['target_id'])
        if (row['target_id'] in seen or track is None or track.status not in ('CONFIRMED','ATTACHED')
                or row['kind'] not in ('door','button','object','receptacle')
                or type(row['track_version']) is not int or row['track_version']!=track.track_version
                or type(row['capture_time']) not in (int,float)
                or row['capture_time']!=track.last_capture_time
                or not math.isfinite(row['capture_time']) or not 0<=row['capture_time']<=cutoff
                or not row['evidence_refs'] or tuple(row['evidence_refs'])!=tuple(track.evidence_refs)):
            raise ValueError('typed evidence is not a delivered confirmed track')
        seen.add(row['target_id'])
    return rows


def build_observed_boundary(policy_input, decision, delivered_rgbd, *, episode_id,
                            skill_state=None, typed_semantics=None):
    """Export the exact delivered policy input used to build this decision.

    Frames must match the producer's evidence hashes, IDs and delivery cutoff.
    The graph/map/snapshot must all refer to the same decision. Nothing accepts
    an environment object, facility truth, rollout label or predicted Q8 score.
    """
    if not isinstance(episode_id,str) or not episode_id:raise ValueError('episode identity required')
    allowed={'schema_version','provenance','information_cutoff','grid','resolution_m',
             'origin_xy','map_revision','robot_rows','capability_route_ready',
             'delivered_watermarks','route_facts_by_binding','tracks','associations',
             'room_hypotheses','stair_portals','semantic_revision','frames','incumbent_controls',
             'pair_link_evidence'}
    if set(policy_input)-allowed:raise ValueError('non-observation fields in policy input')
    if policy_input.get('schema_version')!='c3_delivered_policy_input_v1':
        raise ValueError('requires delivered RGB-D policy provenance')
    provenance=_validated_provenance(policy_input.get('provenance'))
    cutoff=float(policy_input['information_cutoff'])
    if not math.isfinite(cutoff) or cutoff<0:raise ValueError('invalid observation cutoff')
    grid=np.asarray(policy_input['grid'])
    if grid.dtype!=np.int8 or grid.ndim!=2 or not grid.size or not np.isin(grid,[-1,0,1]).all():
        raise ValueError('requires observed occupancy with explicit unknown value -1')
    cycle=decision.cycle_result;frozen=cycle['decision_snapshot'];map_evidence=cycle['map_evidence']
    if (frozen.information_cutoff!=cutoff or frozen.map_revision!=policy_input['map_revision']
            or not np.array_equal(grid,map_evidence.grid)
            or tuple(policy_input['origin_xy'])!=tuple(map_evidence.origin_xy)
            or float(policy_input['resolution_m'])!=map_evidence.resolution_m):
        raise ValueError('observation and decision map/cutoff mismatch')
    if tuple(tuple(r) for r in policy_input['robot_rows'])!=tuple(cycle['robot_snapshot'].robots):
        raise ValueError('observation and decision telemetry mismatch')
    has_links = 'pair_link_evidence' in policy_input
    if has_links != ('pair_link_evidence' in cycle) or (has_links and
            canonical_bytes(policy_input['pair_link_evidence']) !=
            canonical_bytes(cycle['pair_link_evidence'])):
        raise ValueError('observation and decision communication evidence mismatch')
    snapshot=decision.planning_snapshot
    if snapshot.route_contract_version=='legacy_binding_route_probe_v1' and snapshot.bindings:
        raise ValueError('world observation requires delivered per-robot route facts')
    for row in snapshot.robot_binding_routes:
        route=row.route
        if (route.planner!='astar_octile' or not route.route_id.startswith('delivered-astar-route:')
                or route.map_evidence_id!=frozen.map_evidence_id or route.map_revision!=frozen.map_revision):
            raise ValueError('route facts are not from the delivered occupancy map')
    graph=PlanHeteroGraph.from_payload(decision.hetero_graph_payload)
    if graph.snapshot_id!=decision.planning_snapshot.snapshot_id or graph.provenance.get('map_evidence_id')!=frozen.map_evidence_id:
        raise ValueError('observation and graph snapshot mismatch')
    roster=tuple(sorted(str(r[0]) for r in policy_input['robot_rows']))
    if len(roster)!=3 or len(set(roster))!=3 or set(delivered_rgbd)!=set(roster):
        raise ValueError('requires three distinct robot RGB-D observations')
    tensors={'occupancy':grid.copy(),'occupancy_known':(grid!=-1).astype(np.uint8),
             'map_geometry':np.asarray([*map_evidence.origin_xy,map_evidence.resolution_m],np.float32)}
    frame_records={}
    for index,robot in enumerate(roster):
        frame=delivered_rgbd[robot]
        if set(frame)!={'rgb','depth','evidence'}:raise ValueError('non-observation fields in RGB-D frame')
        evidence=deepcopy(frame['evidence'])
        if evidence['robot_id']!=robot or evidence['frame_id']!=policy_input['frames'][robot]:
            raise ValueError('RGB-D frame identity mismatch')
        times=[float(evidence[k]) for k in ('capture_time','arrival_time','ready_time','delivery_time')]
        if not all(math.isfinite(t) and 0<=t<=cutoff for t in times) or times!=sorted(times):
            raise ValueError('RGB-D frame is unavailable at decision cutoff')
        rgb=np.asarray(frame['rgb']);depth=np.asarray(frame['depth'])
        if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3 or depth.shape!=rgb.shape[:2] or depth.dtype!=np.float32:
            raise ValueError('requires aligned uint8 RGB and float32 depth')
        if _array_sha256(rgb)!=evidence['rgb_sha256'] or _array_sha256(depth)!=evidence['depth_sha256']:
            raise ValueError('RGB-D content does not match delivered evidence')
        valid=np.isfinite(depth)&(depth>0)
        tensors[f'rgb_{index}']=rgb.copy()
        tensors[f'depth_{index}']=np.where(valid,depth,0).astype(np.float32)
        tensors[f'depth_valid_{index}']=valid.astype(np.uint8)
        tensors[f'frame_age_{index}']=np.array([cutoff-times[0],cutoff-times[3]],np.float32)
        frame_records[robot]=evidence
    # Preserve all typed nodes, edges, history and actual topology. No mean pooling
    # or squeezing the full map into the prototype's seven fixed entities.
    for kind,nodes in graph.node_sets.items():tensors[f'nodes__{kind}']=nodes.x.detach().cpu().numpy().copy()
    for key,edges in graph.edge_sets.items():
        name='__'.join(key)
        tensors[f'edge_index__{name}']=edges.edge_index.detach().cpu().numpy().copy()
        tensors[f'edge_attr__{name}']=edges.edge_attr.detach().cpu().numpy().copy()
    for i,plan in enumerate(decision.plan_menu):
        # Scores are intentionally excluded; only action content belongs to obs.
        if not plan.controls:raise ValueError('candidate must contain actual robot controls')
    embodiments={str(row[0]):str(row[1]) for row in policy_input['robot_rows']}
    if set(embodiments)!=set(roster):raise ValueError('robot embodiment roster mismatch')
    skill_state=deepcopy(dict(skill_state or {
        'held_by':{},'robot_floors':{},'targets':{}}))
    if set(skill_state) != {'held_by','robot_floors','targets'}:
        raise ValueError('skill state must contain held_by, robot_floors, and targets')
    if (not isinstance(skill_state['held_by'],Mapping)
            or not isinstance(skill_state['robot_floors'],Mapping)
            or not isinstance(skill_state['targets'],Mapping)
            or any(not isinstance(state,Mapping) or set(state)!=TARGET_STATE_FIELDS
                   for state in skill_state['targets'].values())):
        raise ValueError('skill state may expose only discrete observed effects')
    if (any(robot_id not in roster or not isinstance(floor,int) or floor < 0
            for robot_id,floor in skill_state['robot_floors'].items())
            or any(state['facility_state'] not in FACILITY_STATES
                   or state['facility_action'] not in FACILITY_ACTIONS
                   or type(state['select_floor_step']) is not int
                   or (state['select_floor_step'] not in (-1, 1)
                       if state['facility_action'] == 'SELECT'
                       else state['select_floor_step'] != 0)
                   or not isinstance(state['occupants'],list)
                   or any(robot_id not in roster for robot_id in state['occupants'])
                   for state in skill_state['targets'].values())):
        raise ValueError('skill state contains an invalid discrete facility effect')
    metadata={'episode_id':episode_id,'schema_version':OBSERVATION_SCHEMA,'information_cutoff':cutoff,'robot_ids':list(roster),
              'robot_embodiments':embodiments,
              'skill_state':skill_state,
              'frames':frame_records,'provenance':provenance,
              'observed_world_state':frozen.canonical(),'planning_snapshot_id':graph.snapshot_id,
              'hetero_graph':graph.to_payload(),
              'plan_menu':[json.loads(canonical_bytes(p)) for p in decision.plan_menu],
              'action_table_sha256':decision.action_table_sha256,
              'menu_contract_version':MENU_CONTRACT_VERSION,
              'tensor_sha256':{k:_array_sha256(v) for k,v in tensors.items()},
              'scope':('delivered observations plus noisy simulator semantic proxy; '
                       'no direct annotation pose or predicted outcomes'
                       if provenance.get('semantic_training_teacher') else
                       'delivered observations; no simulator facility truth or predicted outcomes')}
    if typed_semantics is not None:
        if not provenance.get('semantic_training_teacher'):
            raise ValueError('typed proxy evidence requires declared semantic teacher')
        tracks={t.global_track_id:t for t in cycle['semantic_belief'].tracks}
        rows=validate_typed_semantics(typed_semantics,tracks,cutoff)
        metadata['typed_semantics']=dict(schema='delivered_noisy_semantic_type_v1',rows=rows)
    metadata['observation_sha256']=sha256_hex(metadata)
    return ObservedBoundary(metadata,tensors)


class ObservedEpisodeWriter:
    """Save actual consecutive (observe, PlanAction, reward, next observe) segments.

    Future observations appear only as next targets. Counterfactual branches or
    episodes cannot be concatenated; reward is measured by the caller's actual
    execution reducer and must never be a world-model prediction.
    """
    def __init__(self,directory,episode_id):
        self.directory=Path(directory)
        if self.directory.exists():raise ValueError('use a new episode directory')
        if not episode_id:raise ValueError('episode_id is required')
        self.directory.mkdir(parents=True)
        self.episode_id=str(episode_id);self.current=None;self.count=0;self.ended=False

    def start(self,observation):
        if self.current is not None:raise ValueError('episode already started')
        if observation.metadata['episode_id']!=self.episode_id:raise ValueError('episode identity mismatch')
        observation.save(self.directory/'observe_000000')
        self.current=observation

    def append(self,*,before,plan_id,after,reward,terminated,truncated=False):
        if self.ended or self.current is None:raise ValueError('episode is not active')
        before.validate();after.validate()
        if before.identity!=self.current.identity:raise ValueError('non-contiguous observation sequence')
        if after.metadata['episode_id']!=self.episode_id:raise ValueError('episode identity mismatch')
        if after.metadata['information_cutoff']<=before.metadata['information_cutoff']:
            raise ValueError('next observation must follow actual execution')
        if before.metadata['robot_ids']!=after.metadata['robot_ids']:raise ValueError('robot roster changed')
        plans=[p for p in before.metadata['plan_menu'] if p['plan_id']==plan_id]
        if len(plans)!=1:raise ValueError('executed plan is not in the before-observation menu')
        if not math.isfinite(float(reward)):raise ValueError('nonfinite actual reward')
        self.count+=1
        after.save(self.directory/f'observe_{self.count:06d}')
        row={'schema_version':REPLAY_SCHEMA,'episode_id':self.episode_id,'segment':self.count-1,
             'before_observation':before.identity,'after_observation':after.identity,
             'plan':plans[0],'reward':float(reward),'terminated':bool(terminated),'truncated':bool(truncated)}
        with (self.directory/'transitions.jsonl').open('a') as stream:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        self.current=after;self.ended=bool(terminated or truncated)
