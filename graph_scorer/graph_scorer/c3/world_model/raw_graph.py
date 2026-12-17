"""Parameter-free packing of delivered C3 graphs for joint JAX training.

Replay stores raw observations, never embeddings from an obsolete encoder.
Indices are routing metadata; all features come from the captured boundary.
"""
import json
import numpy as np
from ..planning.canonical import canonical_bytes
from ..planning.hetero_graph import PlanHeteroGraph, NODE_FEATURE_DIMS, EDGE_FEATURE_DIMS, build_plan_hetero_graph
from ..world_state.adaptive_history import select_history_rows
from ..planning.plan_tensor import tensorize_plan_actions
from ..world_state.traversed_topology import bfs_subgraph
from .agentic_skills import (
    GLOBAL_SKILL_ORDER, capability_mask, skill_one_hot, supports_request_arm)
from .high_level_skills import FACILITY_ACTIONS, FACILITY_STATES
from ..task_ir.preference import resolve_profile
from ..planning.candidate_semantics import (
    LEGACY_ABI, SEMANTIC_ABI, tensorize_semantic_candidates)

NODE_TYPES = ('robot', 'team', 'frontier', 'task', 'region', 'portal', 'semantic', 'history')
RELATIONS = tuple(sorted(EDGE_FEATURE_DIMS))
NODE_WIDTH = max(NODE_FEATURE_DIMS.values())
RAW_NODE_WIDTH = NODE_WIDTH + len(GLOBAL_SKILL_ORDER)
SKILL_STATE_WIDTH = 26
RAW_NODE_WIDTH += SKILL_STATE_WIDTH
EDGE_WIDTH = max(EDGE_FEATURE_DIMS.values())
ACTION_CONTEXT_WIDTH = 64


def _candidate_action_context(nodes, types, candidates, valid):
    """Build a slot-invariant physical descriptor for every joint plan.

    Node indices are deliberately excluded. Their observed node attributes,
    robot embodiment, skill, binding, and route features are projected with a
    fixed signed hash so replay semantics do not depend on learned weights.
    """
    target_index = candidates[..., 0].astype(np.int64)
    task_index = candidates[..., 2].astype(np.int64)
    target_valid = candidates[..., 1:2]
    task_valid = candidates[..., 3:4]
    target_nodes = nodes[np.clip(target_index, 0, len(nodes) - 1)] * target_valid
    task_nodes = nodes[np.clip(task_index, 0, len(nodes) - 1)] * task_valid
    type_count = len(NODE_TYPES) + 1  # Includes traversed-topology nodes.
    target_types = np.eye(type_count, dtype=np.float32)[
        np.clip(types[target_index].astype(np.int64), 0, type_count - 1)] * target_valid
    task_types = np.eye(type_count, dtype=np.float32)[
        np.clip(types[task_index].astype(np.int64), 0, type_count - 1)] * task_valid
    robot_nodes = np.broadcast_to(nodes[:3], target_nodes.shape)
    # Keep validity bits and all physical candidate fields, but remove the two
    # allocation-dependent graph indices at columns 0 and 2.
    local = np.concatenate((
        candidates[..., 1:2], candidates[..., 3:], robot_nodes,
        target_nodes, task_nodes, target_types, task_types), axis=-1)
    flat = np.sign(local) * np.log1p(np.abs(local))
    flat = flat.reshape(len(candidates), -1)
    source = np.arange(flat.shape[-1], dtype=np.uint64)
    bucket = ((source * np.uint64(2654435761) + np.uint64(2246822519))
              % np.uint64(ACTION_CONTEXT_WIDTH)).astype(np.int64)
    sign = np.where(((source * np.uint64(3266489917)) >> np.uint64(31)) & 1,
                    -1.0, 1.0).astype(np.float32)
    counts = np.maximum(np.bincount(bucket, minlength=ACTION_CONTEXT_WIDTH), 1)
    projection = np.zeros((flat.shape[-1], ACTION_CONTEXT_WIDTH), np.float32)
    projection[source.astype(np.int64), bucket] = sign / np.sqrt(counts[bucket])
    return (flat @ projection) * valid[:, None]


class RawGraphFeatures:
    def __init__(self, *, max_plans=64, max_nodes=32, max_frontiers=None,
                 max_edges=2048, max_topology=192, memory_ablation=None,
                 include_history=None, include_topology=None,
                 adaptive_history_enabled=False, history_budget_min=8, history_budget_max=32,
                 candidate_abi=LEGACY_ABI, kb_enabled=False, kb_entity_capacity=128):
        if candidate_abi not in (LEGACY_ABI, SEMANTIC_ABI):
            raise ValueError(f'unsupported candidate ABI: {candidate_abi}')
        if type(kb_enabled) is not bool: raise ValueError("kb_enabled must be boolean")
        self.kb_enabled=kb_enabled
        if type(kb_entity_capacity) is not int or kb_entity_capacity<1: raise ValueError('positive integer KB capacity required')
        self.kb_entity_capacity=kb_entity_capacity
        self.candidate_abi = candidate_abi
        self.last_semantic_batch = None
        # Legacy memory_ablation is the combined alias for both controls.
        for name, value in (('memory_ablation', memory_ablation),
                            ('include_history', include_history), ('include_topology', include_topology)):
            if value is not None and not isinstance(value, bool):
                raise ValueError(f'{name} must be a boolean')
        if not isinstance(adaptive_history_enabled, bool):
            raise ValueError('adaptive_history_enabled must be a boolean')
        for value in (include_history, include_topology):
            if memory_ablation is not None and value is not None and value == memory_ablation:
                raise ValueError('memory_ablation contradicts explicit memory controls')
        default = not bool(memory_ablation)
        self.include_history = default if include_history is None else include_history
        self.include_topology = default if include_topology is None else include_topology
        self.adaptive_history_enabled = adaptive_history_enabled
        self.history_budget_min = int(history_budget_min)
        self.history_budget_max = int(history_budget_max)
        if not 1 <= self.history_budget_min <= self.history_budget_max <= 32:
            raise ValueError('model history budgets must satisfy 1 <= min <= max <= 32')
        self.memory_ablation = not self.include_history and not self.include_topology
        self.max_plans, self.max_edges, self.max_topology = max_plans, max_edges, max_topology
        self.capacities = {k: max_nodes for k in NODE_TYPES}
        self.capacities['frontier'] = int(max_frontiers or max_nodes)
        self.capacities.update(robot=3, team=1, history=96)
        self.offsets = {}
        count = 0
        for key in NODE_TYPES:
            self.offsets[key] = count
            count += self.capacities[key]
        self.topology_offset = count
        self.count = count + max_topology
        if min(max_plans, max_nodes, self.capacities['frontier'], max_edges, max_topology) < 1 or max_topology % 3:
            raise ValueError('positive capacities required; topology capacity must divide across three robots')

    def __call__(self, boundary, decision, *, kb=None, condition_frame=None):
        boundary.validate()
        if [json.loads(canonical_bytes(p)) for p in decision.plan_menu] != boundary.metadata['plan_menu']:
            raise ValueError('candidate menu differs from captured observation')
        graph = PlanHeteroGraph.from_payload(boundary.metadata['hetero_graph'])
        if not self.include_history or self.adaptive_history_enabled:
            # Rebuild only the model graph. The shared planning snapshot, menu,
            # ledgers and boundary stay intact. This also removes summaries in
            # robot/team/frontier/portal nodes, not just explicit history nodes.
            result = dict(decision.cycle_result)
            memory = dict(result.get('route_memory', {}))
            if self.include_history:
                recent = result.get('model_history_rows', memory.get('robot_recent_keyframes', {}))
                memory['robot_recent_keyframes'] = {
                    robot: select_history_rows(rows, maximum=self.history_budget_max,
                        minimum=self.history_budget_min, adaptive=True)
                    for robot, rows in recent.items()}
            else:
                for key in ('robot_recent_keyframes', 'frontier_attempt_memory', 'topology_edge_memory'):
                    memory[key] = {}
            result['route_memory'] = memory
            graph = build_plan_hetero_graph(decision.planning_snapshot, result,
                                           mission=result.get('mission'))
        if tuple(graph.node_sets['robot'].ids) != tuple(boundary.metadata['robot_ids']):
            raise ValueError('robot identity mismatch')
        self.last_graph = graph
        nodes = np.zeros((self.count, RAW_NODE_WIDTH), np.float32)
        mask = np.zeros(self.count, np.float32)
        types = np.zeros(self.count, np.float32)
        edges = []
        for kind in NODE_TYPES:
            block = graph.node_sets[kind].x.detach().cpu().numpy()
            n, width = block.shape
            if n > self.capacities[kind]:
                raise ValueError(
                    f'{kind} capacity exceeded: {n} > {self.capacities[kind]}; '
                    'raw graph cannot be truncated silently')
            start = self.offsets[kind]
            # Memory ablation keeps the history slots but marks them absent,
            # exactly like a graph whose history node set is empty.
            if not (not self.include_history and kind == 'history'):
                nodes[start:start+n, :width] = block
                mask[start:start+n] = 1
            types[start:start+self.capacities[kind]] = NODE_TYPES.index(kind)
        embodiments = boundary.metadata.get('robot_embodiments')
        if not isinstance(embodiments, dict) or set(embodiments) != set(boundary.metadata['robot_ids']):
            raise ValueError('world observation lacks the robot embodiment contract')
        for robot_index, robot_id in enumerate(boundary.metadata['robot_ids']):
            nodes[self.offsets['robot'] + robot_index, NODE_WIDTH:] = capability_mask(
                embodiments[robot_id]).tolist() + [0.]*SKILL_STATE_WIDTH
        skill_state = boundary.metadata.get(
            'skill_state', {'held_by':{},'robot_floors':{},'targets':{}})
        held_by = skill_state.get('held_by',{})
        robot_floors = skill_state.get('robot_floors',{})
        occupants = {str(robot_id) for state in skill_state.get('targets',{}).values()
                     for robot_id in state.get('occupants',())}
        for robot_index, robot_id in enumerate(boundary.metadata['robot_ids']):
            embodiment = embodiments[robot_id]
            suffix = NODE_WIDTH+len(GLOBAL_SKILL_ORDER)
            nodes[self.offsets['robot'] + robot_index,suffix:suffix+3] = [
                float(embodiment in held_by),
                (float(robot_floors.get(robot_id,-1))+1.)/4.,
                float(robot_id in occupants)]
        mission = decision.cycle_result.get('mission')
        profile = getattr(mission,'preference_profile','balanced')
        intent = np.asarray(resolve_profile(profile),dtype=np.float32)
        if intent.shape != (4,):
            raise ValueError('TaskIR preference profile must resolve to four dimensions')
        nodes[self.offsets['team'],NODE_WIDTH:NODE_WIDTH+4] = intent
        semantic_ids = graph.node_sets['semantic'].ids
        for semantic_index, target_id in enumerate(semantic_ids):
            state = skill_state.get('targets',{}).get(target_id)
            if state is None:
                continue
            suffix = NODE_WIDTH + len(GLOBAL_SKILL_ORDER)
            vector = np.zeros(SKILL_STATE_WIDTH,np.float32)
            vector[:6] = [float(bool(state.get('observed'))),
                          float(state.get('held_by') is not None),
                          float(state.get('placed_on') is not None),
                          float(bool(state.get('opened'))),
                          float(bool(state.get('pressed'))),
                          float(state.get('facility_type')=='ELEVATOR')]
            facility_state = str(state.get('facility_state','NONE'))
            facility_action = str(state.get('facility_action','NONE'))
            if facility_state in FACILITY_STATES:
                vector[6+FACILITY_STATES.index(facility_state)] = 1.
            if facility_action in FACILITY_ACTIONS:
                vector[12+FACILITY_ACTIONS.index(facility_action)] = 1.
            vector[15:19] = [
                (float(state.get('current_floor',-1))+1.)/4.,
                (float(state.get('destination_floor',-1))+1.)/4.,
                (float(state.get('served_floor',-1))+1.)/4.,
                float(bool(state.get('door_open')))]
            target_occupants = set(map(str,state.get('occupants',())))
            vector[19:22] = [float(robot_id in target_occupants)
                             for robot_id in boundary.metadata['robot_ids']]
            step = state.get('select_floor_step', 0)
            vector[22:] = [min(float(state.get('capacity',0))/3.,1.),
                           float(bool(state.get('route_enabled',True))),
                           float(step == 1), float(step == -1)]
            nodes[self.offsets['semantic'] + semantic_index,
                  suffix:suffix+SKILL_STATE_WIDTH] = vector
        def edge(source, target, relation, features):
            row = np.zeros(3+EDGE_WIDTH, np.float32)
            row[:3] = source, target, relation
            row[3:3+len(features)] = features
            edges.append(row)
        for key in RELATIONS:
            block = graph.edge_sets.get(key)
            if block is None:
                continue
            # Memory ablation drops every relation that touches history nodes.
            if not self.include_history and 'history' in (key[0], key[2]):
                continue
            for (source,target), attrs in zip(block.edge_index.T.tolist(), block.edge_attr.tolist()):
                edge(self.offsets[key[0]]+source, self.offsets[key[2]]+target, RELATIONS.index(key), attrs)
        # Memory ablation packs no traversed topology, matching the encoding
        # of an observation whose delivered topology is still empty.
        topology = ({} if not self.include_topology
                    else (graph.traversed_topology or {}))
        for robot, rid in enumerate(boundary.metadata['robot_ids']):
            sub = bfs_subgraph(topology, rid, max_nodes=self.max_topology//3)
            if not sub:
                continue
            start = self.topology_offset + robot*(self.max_topology//3)
            root = sub['nodes'][0]
            lookup = {}
            for i, (node,hop) in enumerate(zip(sub['nodes'],sub['hops'])):
                slot = start+i
                lookup[node['node_id']] = slot
                nodes[slot,:6] = [*(np.array(node['position_xyz'])-root['position_xyz']),
                                  node['floor'], node['floor']-root['floor'], hop]
                mask[slot], types[slot] = 1, len(NODE_TYPES)
                edge(robot, slot, len(RELATIONS), [])
                edge(slot, robot, len(RELATIONS)+1, [])
            for row in sub['edges']:
                a,b = lookup[row['source']],lookup[row['target']]
                edge(a,b,len(RELATIONS)+2,[row['length_m']])
                edge(b,a,len(RELATIONS)+2,[row['length_m']])
        if len(edges)>self.max_edges:
            raise ValueError(f'edge capacity exceeded: {len(edges)} > {self.max_edges}')
        packed_edges = np.zeros((self.max_edges, 3+EDGE_WIDTH), np.float32)
        edge_mask = np.zeros(self.max_edges, np.float32)
        if edges:
            packed_edges[:len(edges)] = edges
            edge_mask[:len(edges)] = 1
        if self.candidate_abi == SEMANTIC_ABI:
            from ..planning.candidate_semantics import delivered_goal_offsets
            self.last_goal_offsets = delivered_goal_offsets(graph)
            batch = tensorize_semantic_candidates(
                decision.planning_snapshot, decision.plan_menu, goal_offsets=self.last_goal_offsets,
                robot_ids=boundary.metadata['robot_ids'], max_plans=self.max_plans,
                skill_state=boundary.metadata.get('skill_state'),
                mission=decision.cycle_result.get('mission'))
            batch = batch.with_admission_evidence(getattr(decision, 'admission_evidence', ()))
            self.last_semantic_batch = batch
            # State graph has no candidate axis. The semantic set is separate.
            result = dict(graphnodes=nodes.reshape(-1), graphmask=mask, graphtypes=types,
                        graphedges=packed_edges.reshape(-1), edgemask=edge_mask,
                        frameage=np.concatenate([boundary.tensors[f'frame_age_{i}']
                                                 for i in range(3)]),
                        **batch.learning_inputs())
            if not all(np.isfinite(value).all() for value in result.values()):
                raise ValueError('raw graph contains nonfinite observations')
            return self._with_kb(result,boundary,decision,kb,condition_frame)
        plans = decision.plan_menu
        if len(plans)>self.max_plans:
            raise ValueError('candidate capacity exceeded')
        tensor = tensorize_plan_actions(graph, plans, role_dim=8, assignment_dim=8,
            route_feature_dim=EDGE_WIDTH, plan_feature_dim=1, hyperedge_feature_dim=0)
        # Each plan contains robot-specific skill, observed target/task routing,
        # binding and route features. This retains joint coalition membership.
        arm_dim = len(GLOBAL_SKILL_ORDER)
        binding_dim = tensor.control_binding_features.shape[-1]
        width = 4+arm_dim+binding_dim+EDGE_WIDTH
        candidates = np.zeros((self.max_plans, 3, width), np.float32)
        controls = {(plan_index, control.robot_id):control
                    for plan_index,plan in enumerate(plans) for control in plan.controls}
        robot_ids = tuple(graph.node_sets['robot'].ids)
        for i,(p,r) in enumerate(zip(tensor.control_plan_index.tolist(),tensor.control_robot_index.tolist())):
            control = controls[(p, robot_ids[r])]
            embodiment = embodiments[control.robot_id]
            if not supports_request_arm(embodiment, control.arm):
                raise ValueError(f'candidate contains unsupported skill: {control.robot_id}/{control.arm.value}')
            target_kind = tensor.control_target_types[i]
            target = self.offsets[target_kind]+int(tensor.control_target_index[i]) if tensor.control_target_valid[i] else 0
            task_kind = tensor.control_task_types[i]
            task = self.offsets[task_kind]+int(tensor.control_task_index[i]) if tensor.control_task_valid[i] else 0
            candidates[p,r] = [target, float(tensor.control_target_valid[i]), task,
                float(tensor.control_task_valid[i]), *skill_one_hot(control.arm).tolist(),
                *tensor.control_binding_features[i].tolist(), *tensor.control_route_features[i].tolist()]
        valid = np.zeros(self.max_plans,np.float32)
        valid[:len(plans)] = 1
        candidate_context = _candidate_action_context(
            nodes, types, candidates, valid).astype(np.float32, copy=False)
        result = dict(graphnodes=nodes.reshape(-1), graphmask=mask, graphtypes=types,
            graphedges=packed_edges.reshape(-1), edgemask=edge_mask,
            candidates=candidates.reshape(-1), candidatevalid=valid,
            candidatecontext=candidate_context.reshape(-1),
            frameage=np.concatenate([boundary.tensors[f'frame_age_{i}'] for i in range(3)]))
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ValueError('raw graph contains nonfinite observations')
        return self._with_kb(result,boundary,decision,kb,condition_frame)

    def extension_manifest(self):
        from .dynamic_semantic_kb import KB_SCHEMA
        return dict(schema=KB_SCHEMA,include_history=self.include_history,
            include_topology=self.include_topology,adaptive_history_enabled=self.adaptive_history_enabled,
            kb_enabled=self.kb_enabled,features=['kappa','clearance','reach','nav_stall','collision','precondition','timeout'],
            fields={'kb_reliability':dict(shape=[self.kb_entity_capacity,3,10,7],dtype='<f4'),
                    'kb_reliability_valid':dict(shape=[self.kb_entity_capacity,3,10],dtype='|b1')})

    def _with_kb(self,result,boundary,decision,kb,frame):
        if not self.kb_enabled: return result
        from .dynamic_semantic_kb import frame_kb_inputs
        snapshot=decision.planning_snapshot
        if (kb is None or frame is None or frame.boundary.episode_id!=boundary.metadata['episode_id']
                or frame.boundary.snapshot_id!=snapshot.snapshot_id or frame.boundary.revision!=snapshot.revision):
            raise ValueError('KB raw_graph requires the current delivered frame')
        return dict(result,**frame_kb_inputs(kb,frame,boundary.metadata['robot_embodiments'],
            entity_capacity=self.kb_entity_capacity))
