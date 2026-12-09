"""C1 acceptance tests; unittest keeps the ABI tests independent of JAX/Habitat."""
from dataclasses import replace
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph_scorer.c3.planning.contracts import (
    AtomicAssignment, BindingKind, PlanAction, PlanControl, PlanningSnapshot,
    RequestArm, RobotBindingRoute, RobotCapability, RouteFacts, SpatialBindingV3)
from graph_scorer.c3.planning.candidate_semantics import (
    Feasibility, SEMANTIC_FIELDS, tensorize_semantic_candidates)
from graph_scorer.c3.task_ir.types import MissionSubtask, MissionTask, SemanticGoal


def fixture():
    robots = tuple(RobotCapability(name, pose_xy=(i, 0.)) for i, name in enumerate(('a', 'b', 'c')))
    route = RouteFacts('route-door', .6, .4, corridor_id='hall', distance_m=3.,
                       world_waypoints_xy=((0., 0.), (3., 0.)), route_sha256='a' * 64)
    binding = SpatialBindingV3('binding', BindingKind.SEMANTIC_TRACK, 'door',
                                'exclusive-door', RequestArm.OPEN, route,
                                source_task_id='task-open')
    snapshot = PlanningSnapshot('snapshot', 1, robots, (binding,),
        tuple(RobotBindingRoute(r.robot_id, 'binding', route) for r in robots))
    plans = []
    for name in ('a', 'b'):
        controls = tuple(PlanControl(r.robot_id, RequestArm.OPEN, 'binding', 'door')
                         if r.robot_id == name else PlanControl(r.robot_id, RequestArm.HOLD)
                         for r in robots)
        plans.append(PlanAction('plan-' + name,
            (AtomicAssignment(name, 'binding', 'door', RequestArm.OPEN),),
            ('exclusive-door',), controls=controls))
    plans.append(PlanAction('hold', (), (), status_quo=True,
                            controls=tuple(PlanControl(r.robot_id, RequestArm.HOLD) for r in robots)))
    mission = MissionTask('taskir_v3', 'balanced', 'mean',
        (MissionSubtask('task-open', 'manipulate', semantic_goal=
                       SemanticGoal('structure_class', 'open', 'any', 'door')),), ())
    return snapshot, tuple(plans), mission


def pack(snapshot, plans, mission=None):
    return tensorize_semantic_candidates(snapshot, plans, robot_ids=('a', 'b', 'c'),
        max_plans=5, mission=mission, skill_state={'targets': {
            snapshot.bindings[0].target_id: {'observed': True, 'opened': False}}})


class SemanticCandidateAbiTests(unittest.TestCase):
    def setUp(self):
        self.snapshot, self.plans, self.mission = fixture()

    def test_menu_permutation_is_equivariant(self):
        original = pack(self.snapshot, self.plans, self.mission)
        rng = np.random.default_rng(73)
        for _ in range(20):
            order = rng.permutation(3)
            permuted = pack(self.snapshot, tuple(self.plans[i] for i in order), self.mission)
            for key, value in original.features.items():
                np.testing.assert_array_equal(permuted.features[key][:3], value[order])
                np.testing.assert_array_equal(permuted.features[key][3:], value[3:])
            self.assertEqual([row['candidate_uid'] for row in permuted.audit['candidates']],
                             [original.audit['candidates'][i]['candidate_uid'] for i in order])

    def test_reference_remapping_changes_audit_only(self):
        before = pack(self.snapshot, self.plans, self.mission)
        route = replace(self.snapshot.bindings[0].route, route_id='random-route', corridor_id='random-hall')
        binding = replace(self.snapshot.bindings[0], binding_id='random-binding',
            target_id='random-entity', source_task_id='random-task', conflict_key='random-resource', route=route)
        snapshot = replace(self.snapshot, bindings=(binding,), robot_binding_routes=tuple(
            RobotBindingRoute(r.robot_id, binding.binding_id, route) for r in self.snapshot.robots))
        plans = tuple(replace(plan, plan_id='random-' + plan.plan_id,
            controls=tuple(replace(c, binding_id=binding.binding_id, target_id=binding.target_id)
                           if c.target_id else c for c in plan.controls),
            members=tuple(replace(m, binding_id=binding.binding_id, target_id=binding.target_id)
                          for m in plan.members),
            conflict_keys=('random-resource',) if plan.members else ()) for plan in self.plans)
        mission = replace(self.mission, subtasks=(replace(self.mission.subtasks[0], task_id='random-task'),))
        after = pack(snapshot, plans, mission)
        for key in before.features:
            np.testing.assert_array_equal(before.features[key], after.features[key])
        self.assertNotEqual(before.audit, after.audit)

    def test_snapshot_storage_order_does_not_define_semantics(self):
        before = pack(self.snapshot, self.plans, self.mission)
        after = pack(replace(self.snapshot, robots=self.snapshot.robots[::-1],
                             robot_binding_routes=self.snapshot.robot_binding_routes[::-1]),
                     tuple(replace(p, controls=p.controls[::-1]) for p in self.plans), self.mission)
        for key in before.features:
            np.testing.assert_array_equal(before.features[key], after.features[key])

    def test_padding_unknown_infeasible_and_inapplicable_are_distinct(self):
        batch = pack(self.snapshot, self.plans, self.mission)
        self.assertTrue(batch.features['candidate_valid'][0])
        self.assertTrue(batch.features['candidate_unknown'][0])
        self.assertFalse(batch.features['candidate_unknown'][2])  # Fully specified HOLD.
        self.assertFalse(batch.features['candidate_route_applicable'][2].any())
        self.assertFalse(batch.features['candidate_valid'][3])
        self.assertEqual(batch.labels['feasibility_label'][0], Feasibility.UNKNOWN)
        self.assertEqual(batch.labels['feasibility_label'][3], Feasibility.PADDING)
        labeled = batch.with_feasibility_labels([0, -1, 1, -2, -2],
            ['rule', 'unknown', 'execution_receipt', 'padding', 'padding'])
        np.testing.assert_array_equal(labeled.labels['feasibility_label'], [0, -1, 1, -2, -2])
        for key in batch.learning_inputs():
            np.testing.assert_array_equal(batch.features[key], labeled.features[key])
        with self.assertRaises(ValueError):
            batch.with_feasibility_labels([0, -1, 1, -2, -2], ['model_prediction'] * 5)

    def test_missing_and_undelivered_route_are_unknown(self):
        snapshot = replace(self.snapshot, route_contract_version='per_robot_v1',
                           robot_binding_routes=())
        batch = pack(snapshot, self.plans)
        self.assertFalse(batch.features['candidate_route_known'][0, 0].any())
        snapshot = replace(self.snapshot, robot_binding_routes=tuple(
            replace(row, route=replace(row.route, delivered=False))
            for row in self.snapshot.robot_binding_routes))
        self.assertFalse(pack(snapshot, self.plans).features['candidate_route_known'].any())

    def test_stair_skill_does_not_alias_static(self):
        plans = (replace(self.plans[0], controls=tuple(
            replace(c, arm=RequestArm.TRAVERSE_STAIR) if c.target_id else c
            for c in self.plans[0].controls), members=(replace(
                self.plans[0].members[0], request_arm=RequestArm.TRAVERSE_STAIR),)),)
        batch = pack(self.snapshot, plans)
        self.assertEqual(batch.features['candidate_semantics'][0, 0,
                         SEMANTIC_FIELDS.index('skill:TRAVERSE_STAIR')], 1.)
        self.assertEqual(batch.features['candidate_semantics'][0, 0,
                         SEMANTIC_FIELDS.index('skill:ASSIGN_STATIC')], 0.)

    def test_partial_controls_capacity_and_nonfinite_fail_closed(self):
        with self.assertRaises(ValueError):
            pack(self.snapshot, (replace(self.plans[2], controls=self.plans[2].controls[:1]),))
        with self.assertRaises(ValueError):
            pack(self.snapshot, self.plans * 2)
        snapshot = replace(self.snapshot, robot_binding_routes=tuple(
            replace(row, route=replace(row.route, distance_m=float('nan')))
            for row in self.snapshot.robot_binding_routes))
        with self.assertRaises(ValueError):
            pack(snapshot, self.plans)

    def test_resource_identity_is_expressed_as_relation(self):
        plan = PlanAction('joint', self.plans[0].members + self.plans[1].members,
            ('exclusive-door',), controls=(self.plans[0].controls[0],
                                         self.plans[1].controls[1], self.plans[0].controls[2]))
        batch = pack(self.snapshot, (plan,))
        np.testing.assert_array_equal(batch.features['candidate_resource_mask'][0, 0, 1], [1, 1, 1])
        # Representing a conflict never grants permission to execute it.
        self.assertEqual(batch.labels['feasibility_label'][0], Feasibility.UNKNOWN)

    def test_reference_and_label_keys_excluded_from_model_inputs(self):
        batch = pack(self.snapshot, self.plans)
        for key in batch.learning_inputs():
            self.assertNotIn('ids', key)
            self.assertNotIn('uid', key)
            self.assertNotIn('label', key)
        self.assertEqual(batch.manifest['abi_version'], 'semantic_v2')
        self.assertEqual(len(batch.manifest['schema_sha256']), 64)

    def test_provider_negative_floor_sentinel_is_not_a_known_floor(self):
        from graph_scorer.c3.planning.candidate_semantics import STATE_FIELDS
        batch = tensorize_semantic_candidates(self.snapshot, self.plans,
            robot_ids=('a', 'b', 'c'), max_plans=5,
            skill_state={'targets': {'door': {'observed': True,
                'current_floor': -1, 'destination_floor': 0}}})
        self.assertFalse(batch.features['candidate_state_known'][0, 0,
                         STATE_FIELDS.index('current_floor')])
        self.assertTrue(batch.features['candidate_state_known'][0, 0,
                        STATE_FIELDS.index('destination_floor')])


if __name__ == '__main__':
    unittest.main()
