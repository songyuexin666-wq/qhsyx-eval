"""semantic_v2 candidate ABI. References are audit data, never model inputs.

This adapter consumes only a frozen delivered PlanningSnapshot. Legal menu
membership is NOT evidence of verified physical feasibility.
"""
from dataclasses import dataclass, replace
from enum import IntEnum
import hashlib
import json

import numpy as np

from .contracts import BindingKind, RequestArm
from ..task_ir.types import OPERATIONS, TARGET_KINDS


LEGACY_ABI = 'legacy_v1'
SEMANTIC_ABI = 'semantic_v2'
SKILLS = tuple(arm.value for arm in RequestArm)  # Stair is distinct from static.
KINDS = tuple(kind.value for kind in BindingKind)
TASK_TYPES = ('explore_flat', 'coverage', 'semantic_search', 'manipulate',
              'enter_rooms', 'comm_relay')
SEMANTIC_FIELDS = (
    *(f'skill:{name}' for name in SKILLS),
    *(f'binding_kind:{name}' for name in KINDS),
    'target_applicable', 'task_bound', 'precedence_ready', 'hard_ready',
    'coalition_required', 'requires_open_vocab', 'requires_dual_arm_grasp',
    'min_manip_reach', 'role_executor',
    'relative_goal_x', 'relative_goal_y',
    *(f'task_type:{name}' for name in TASK_TYPES),
    *(f'task_operation:{name}' for name in OPERATIONS),
    *(f'target_kind:{name}' for name in TARGET_KINDS),
)
ROUTE_FIELDS = (
    'distance_m', 'clearance_m', 'required_clearance_m', 'repeat_ratio',
    'backtrack_ratio', 'progress_per_meter', 'stalled', 'deadlock_cycle',
    'delivered', 'discovered_portal', 'quarantine', 'direction',
)
STATE_FIELDS = ('opened', 'door_open', 'pressed', 'route_enabled',
                'current_floor', 'destination_floor', 'capacity')
RESOURCE_FIELDS = ('same_target', 'same_conflict_key', 'same_corridor')
LEARNING_KEYS = (
    'candidate_semantics', 'candidate_semantic_known',
    'candidate_semantic_applicable', 'candidate_route_summary',
    'candidate_route_known', 'candidate_route_applicable',
    'candidate_known_state', 'candidate_state_known',
    'candidate_state_applicable',
    'candidate_resource_mask', 'candidate_resource_known',
    'candidate_valid', 'candidate_unknown',
)


class Feasibility(IntEnum):
    PADDING = -2
    UNKNOWN = -1
    VERIFIED_INFEASIBLE = 0
    VERIFIED_FEASIBLE = 1


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def schema_manifest(robot_count, max_plans):
    """Versioned field order, dimensions and dtype contract for replay manifests."""
    result = dict(abi_version=SEMANTIC_ABI, robot_count=robot_count,
                  max_plans=max_plans, semantics=list(SEMANTIC_FIELDS),
                  route=list(ROUTE_FIELDS), state=list(STATE_FIELDS),
                  resources=list(RESOURCE_FIELDS), learning_keys=list(LEARNING_KEYS),
                  float_dtype='float32', mask_dtype='bool', label_dtype='int8',
                  feasibility={item.name: int(item) for item in Feasibility})
    return dict(result, schema_sha256=_digest(result))


@dataclass(frozen=True)
class SemanticCandidateBatch:
    features: dict
    audit: dict
    labels: dict
    manifest: dict

    def learning_inputs(self):
        # Explicit allowlist: references and labels cannot enter through this API.
        return {key: self.features[key] for key in LEARNING_KEYS}

    def with_admission_evidence(self, rows):
        """Attach scoped gate labels; never upgrade a gate pass to feasibility."""
        by_plan = {}
        for row in rows:
            if row['stage'] != 'admission' or row['label_scope'] != 'checked_admission_gates':
                raise ValueError('incorrect admission evidence scope')
            if row['plan_id'] in by_plan:
                raise ValueError('duplicate admission plan identity')
            by_plan[row['plan_id']] = row
        labels = dict(self.labels)
        preconditions = np.full(self.features['candidate_valid'].shape,
                                Feasibility.PADDING, np.int8)
        preconditions[self.features['candidate_valid']] = Feasibility.UNKNOWN
        for ref in self.audit['candidates']:
            row = by_plan.get(ref['plan_id'])
            if row is None:
                continue
            if row['admitted'] is not True or row['precondition_label'] != 1:
                raise ValueError('rejected candidate present in executable menu')
            preconditions[ref['menu_index']] = Feasibility.VERIFIED_FEASIBLE
        labels.update(precondition_label=preconditions,
                      precondition_scope='checked_admission_gates',
                      feasibility_scope='full_joint_macro_not_certified')
        return replace(self, labels=labels)

    def with_feasibility_labels(self, values, sources):
        """Attach B's auditable labels separately; never infer them from legality."""
        raw = np.asarray(values)
        present = self.features['candidate_valid']
        if raw.shape != present.shape or len(sources) != len(present):
            raise ValueError('label shape differs from candidate capacity')
        if not np.isin(raw, [int(x) for x in Feasibility]).all():
            raise ValueError('invalid feasibility label')
        if np.any(raw[~present] != Feasibility.PADDING) or np.any(raw[present] == Feasibility.PADDING):
            raise ValueError('padding and real labels must remain distinct')
        for value, source in zip(raw, sources):
            if value in (0, 1) and source not in ('rule', 'execution_receipt', 'gold_audit'):
                raise ValueError('verified labels require an explicit evidence source')
            if value == Feasibility.UNKNOWN and source != 'unknown':
                raise ValueError('unknown label source must be unknown')
            if value == Feasibility.PADDING and source != 'padding':
                raise ValueError('padding label source must be padding')
        return replace(self, labels=dict(feasibility_label=raw.astype(np.int8),
                                         label_source=list(sources)))


def delivered_goal_offsets(graph):
    """The assignment table has zero placeholders for missing targets.
    Require a resolved delivered node; a genuine zero offset is valid.
    """
    offsets = {}
    for key, features in graph.assignment_route_features.items():
        context = graph.binding_contexts.get(key[1])
        if (context is None or not context.target_type or
                context.target_id not in graph.id_to_index.get(context.target_type, {})):
            continue
        offsets[key] = tuple(map(float, features[:2]))
    return offsets


def tensorize_semantic_candidates(snapshot, plans, *, robot_ids, max_plans,
                                  skill_state=None, mission=None, goal_offsets=None):
    """Pack a complete joint menu without consulting graph or menu indices.

    Missing binding evidence (e.g. a KEEP incumbent) stays unknown. A HOLD
    target/route is inapplicable, rather than an unknown invented target.
    Resource axes are robot pairs and fixed relation types, not resource IDs.
    """
    robots = tuple(robot_ids)
    if not robots or len(set(robots)) != len(robots):
        raise ValueError('unique nonempty robot roster required')
    if max_plans < 1 or len(plans) > max_plans:
        raise ValueError('candidate capacity exceeded or invalid')
    if not set(robots).issubset({r.robot_id for r in snapshot.robots}):
        raise ValueError('robot roster absent from snapshot')
    bindings = {b.binding_id: b for b in snapshot.bindings}
    capabilities = {robot.robot_id: robot for robot in snapshot.robots}
    tasks = {task.task_id: task for task in getattr(mission, 'subtasks', ())}
    if len(bindings) != len(snapshot.bindings):
        raise ValueError('duplicate binding identity')
    k, r = max_plans, len(robots)
    sem = np.zeros((k, r, len(SEMANTIC_FIELDS)), np.float32)
    sk = np.zeros_like(sem, dtype=bool)
    sa = np.zeros_like(sk)
    route = np.zeros((k, r, len(ROUTE_FIELDS)), np.float32)
    rk = np.zeros_like(route, dtype=bool)
    ra = np.zeros_like(rk)
    state = np.zeros((k, r, len(STATE_FIELDS)), np.float32)
    known = np.zeros_like(state, dtype=bool)
    state_applicable = np.zeros_like(known)
    resources = np.zeros((k, r, r, len(RESOURCE_FIELDS)), np.float32)
    resource_known = np.zeros_like(resources, dtype=bool)
    present = np.zeros(k, bool)
    unknown = np.zeros(k, bool)
    labels = np.full(k, Feasibility.PADDING, np.int8)
    audit_rows = []
    targets = (skill_state or {}).get('targets', {})
    for p, plan in enumerate(plans):
        controls = {c.robot_id: c for c in plan.controls}
        if len(controls) != r or set(controls) != set(robots):
            raise ValueError('complete joint controls must match robot roster')
        present[p] = True
        labels[p] = Feasibility.UNKNOWN
        refs, bound, routes = [], [], []
        member_roles = {m.robot_id: m.role for m in plan.members}
        for j, robot in enumerate(robots):
            control = controls[robot]
            binding = bindings.get(control.binding_id)
            if binding is not None and binding.target_id != control.target_id:
                raise ValueError('control target disagrees with binding')
            facts = snapshot.route_for(robot, control.binding_id) if binding else None
            bound.append(binding)
            routes.append(facts)
            def put(name, value):
                index = SEMANTIC_FIELDS.index(name)
                sem[p, j, index], sk[p, j, index] = value, True
            sa[p, j] = True
            for name in SKILLS:
                put('skill:' + name, control.arm.value == name)
            put('target_applicable', control.arm != RequestArm.HOLD)
            if control.arm == RequestArm.HOLD:
                sa[p, j, len(SKILLS):] = False
                sa[p, j, SEMANTIC_FIELDS.index('target_applicable')] = True
            elif binding is not None:
                for name in KINDS:
                    put('binding_kind:' + name, binding.kind.value == name)
                put('task_bound', bool(binding.source_task_id))
                for name in ('precedence_ready', 'hard_ready', 'coalition_required',
                             'requires_open_vocab', 'requires_dual_arm_grasp',
                             'min_manip_reach'):
                    put(name, getattr(binding, name))
                role = member_roles.get(robot)
                if role is not None:
                    put('role_executor', role == 'executor')
                task = tasks.get(binding.source_task_id)
                if not binding.source_task_id:
                    for name in SEMANTIC_FIELDS:
                        if name.startswith(('task_type:', 'task_operation:', 'target_kind:')):
                            sa[p, j, SEMANTIC_FIELDS.index(name)] = False
                elif task is not None:
                    if task.task_type in TASK_TYPES:
                        for name in TASK_TYPES:
                            put('task_type:' + name, name == task.task_type)
                    goal = task.semantic_goal
                    if goal is not None:
                        if goal.operation in OPERATIONS:
                            for name in OPERATIONS:
                                put('task_operation:' + name, name == goal.operation)
                        if goal.target_kind in TARGET_KINDS:
                            for name in TARGET_KINDS:
                                put('target_kind:' + name, name == goal.target_kind)
                    else:
                        for name in SEMANTIC_FIELDS:
                            if name.startswith(('task_operation:', 'target_kind:')):
                                sa[p, j, SEMANTIC_FIELDS.index(name)] = False
            ra[p, j] = control.arm != RequestArm.HOLD
            if facts is not None:
                # Undelivered facts do not become policy-visible route evidence.
                if facts.delivered:
                    route[p, j] = [getattr(facts, name) for name in ROUTE_FIELDS]
                    rk[p, j] = True
                    offset = (goal_offsets or {}).get((robot,control.binding_id))
                    if offset is None and facts.world_waypoints_xy:
                        goal = facts.world_waypoints_xy[-1]
                        pose = capabilities[robot].pose_xy
                        offset = (goal[0]-pose[0],goal[1]-pose[1])
                    if offset is not None:
                        put('relative_goal_x',offset[0])
                        put('relative_goal_y',offset[1])
            observed = targets.get(control.target_id, {})
            state_applicable[p, j] = control.arm != RequestArm.HOLD
            if observed.get('observed'):
                for s, name in enumerate(STATE_FIELDS):
                    if name in observed and observed[name] is not None:
                        if name in ('current_floor', 'destination_floor') and observed[name] < 0:
                            continue  # Existing provider uses -1 as unknown.
                        state[p, j, s] = float(observed[name])
                        known[p, j, s] = True
            task_id = binding.source_task_id if binding else ''
            # References are strings, outside numeric policy observations.
            refs.append(dict(robot_id=robot, skill=control.arm.value,
                             role=member_roles.get(robot, ''),
                             entity_id=control.target_id, binding_id=control.binding_id,
                             task_id=task_id,
                             route_id=facts.route_id if facts and facts.delivered else '',
                             route_sha256=facts.route_sha256 if facts and facts.delivered else ''))
        for a in range(r):
            for b in range(r):
                ca, cb = controls[robots[a]], controls[robots[b]]
                resources[p, a, b, 0] = bool(ca.target_id and ca.target_id == cb.target_id)
                resource_known[p, a, b, 0] = True
                if ca.arm == RequestArm.HOLD or cb.arm == RequestArm.HOLD:
                    resource_known[p, a, b] = True
                if bound[a] is not None and bound[b] is not None:
                    resources[p, a, b, 1] = bool(bound[a].conflict_key and
                                                       bound[a].conflict_key == bound[b].conflict_key)
                    resource_known[p, a, b, 1] = True
                if routes[a] and routes[b] and routes[a].delivered and routes[b].delivered:
                    resources[p, a, b, 2] = bool(routes[a].corridor_id and
                                                       routes[a].corridor_id == routes[b].corridor_id)
                    resource_known[p, a, b, 2] = True
        unknown[p] = (np.any(sa[p] & ~sk[p]) or np.any(ra[p] & ~rk[p])
                      or np.any(state_applicable[p] & ~known[p]) or np.any(~resource_known[p]))
        uid = _digest(dict(abi=SEMANTIC_ABI, controls=refs))
        audit_rows.append(dict(candidate_uid=uid, plan_id=plan.plan_id,
                               menu_index=p, controls=refs))
    features = dict(zip(LEARNING_KEYS, (sem, sk, sa, route, rk, ra, state, known, state_applicable,
                                        resources, resource_known, present, unknown)))
    for value in features.values():
        if not np.isfinite(value).all():
            raise ValueError('nonfinite semantic candidate input')
    return SemanticCandidateBatch(features, dict(candidates=audit_rows),
                                  dict(feasibility_label=labels,
                                       label_source=['unknown'] * len(plans) +
                                       ['padding'] * (max_plans - len(plans))),
                                  schema_manifest(r, k))
