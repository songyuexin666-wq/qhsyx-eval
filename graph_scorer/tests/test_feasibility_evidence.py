"""Scoped evidence, real executor gates and temporal isolation regression."""
from dataclasses import replace
from pathlib import Path
import json
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph_scorer.c3.planning.contracts import RequestArm
from graph_scorer.c3.planning.feasibility_evidence import (
    admission_record, check, execution_record)
from graph_scorer.c3.world_model.high_level_skills import HighLevelSkillExecutor
from test_semantic_candidate_abi import fixture, pack


class FeasibilityEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.skills = HighLevelSkillExecutor([
            dict(target_id='door', kind='door', position_xyz=[0, 0, 0],
                 observed=True),
            dict(target_id='cup', kind='object', position_xyz=[0, 0, 0], observed=True),
            dict(target_id='table', kind='receptacle', position_xyz=[0, 0, 0], observed=True)])
        self.snapshot, self.plans, self.mission = fixture()

    def test_opened_door_rejection_then_close_unlocks_open(self):
        self.skills.targets['door']['opened'] = True
        rows = self.skills.admissibility_checks('g1', RequestArm.OPEN, 'door')
        self.assertEqual(rows[-1]['rule'], 'open_precondition')
        self.assertFalse(rows[-1]['passed'])
        evidence = admission_record(self.plans[0], rows)
        self.assertEqual(evidence['feasibility_label'], 0)
        self.skills.execute('g1', 'g1', RequestArm.CLOSE, 'door', [0, 0, 0])
        self.assertTrue(self.skills.admissible('g1', RequestArm.OPEN, 'door'))
        self.assertTrue(rows[-1]['facts']['opened'])
    def test_pass_not_upgraded_to_full_feasibility(self):
        row = admission_record(self.plans[-1], [check('embodiment_support', True)])
        self.assertEqual(row['precondition_label'], 1)
        self.assertEqual(row['feasibility_label'], -1)
        self.assertEqual(admission_record(self.plans[-1], [])['precondition_label'], -1)

    def test_unobserved_target_is_admission_rejection(self):
        self.skills.targets['cup']['observed'] = False
        rows = self.skills.admissibility_checks('g1', RequestArm.PICK, 'cup')
        self.assertEqual(rows[-1]['rule'], 'target_observed')
        self.assertFalse(rows[-1]['passed'])

    def test_reach_checked_only_at_endpoint(self):
        self.assertTrue(self.skills.admissible('g1', RequestArm.PICK, 'cup'))
        rows = self.skills.admissibility_checks('g1', RequestArm.PICK, 'cup', robot_xyz=[10, 0, 0])
        self.assertEqual(rows[-1]['rule'], 'endpoint_reach')
        self.assertFalse(rows[-1]['passed'])

    def test_unsupported_inventory_and_door_rules(self):
        self.assertFalse(self.skills.admissible('go2', RequestArm.PICK, 'cup'))
        self.assertFalse(self.skills.admissible('g1', RequestArm.PLACE, 'table'))
        self.skills.held_by['g1'] = 'cup'
        self.assertFalse(self.skills.admissible('g1', RequestArm.PICK, 'cup'))
        self.assertTrue(self.skills.admissible('g1', RequestArm.PLACE, 'table'))
        self.skills.targets['door']['opened'] = True
        self.assertFalse(self.skills.admissible('g1', RequestArm.OPEN, 'door'))
        self.assertTrue(self.skills.admissible('g1', RequestArm.CLOSE, 'door'))

    def test_execution_outcome_is_not_counterfactual_feasibility(self):
        robots = ('a', 'b', 'c')
        receipts = {r: dict(status='completed', effect='route_completed') for r in robots}
        collisions = dict.fromkeys(robots, 0)
        success = execution_record(self.plans[-1], robots, receipts, collisions)
        self.assertEqual(success['outcome_label'], 1)
        self.assertEqual(success['feasibility_label'], -1)
        receipts['a'] = dict(status='failed', failure_reason='body_clearance')
        failure = execution_record(self.plans[-1], robots, receipts, collisions)
        self.assertEqual(failure['outcome_label'], 0)
        self.assertEqual(failure['feasibility_label'], -1)
        self.assertEqual(failure['robots'][0]['receipt']['failure_reason'], 'body_clearance')
        self.assertEqual(execution_record(self.plans[-1], robots, {}, collisions)['outcome_label'], -1)

    def test_labels_permute_by_identity_without_changing_learning_inputs(self):
        batch = pack(self.snapshot, self.plans, self.mission)
        rows = [admission_record(plan, [check('test_gate', True)]) for plan in self.plans]
        enriched = batch.with_admission_evidence(rows[::-1])
        self.assertEqual(enriched.labels['precondition_label'].tolist(), [1, 1, 1, -2, -2])
        self.assertEqual(enriched.labels['feasibility_label'].tolist(), [-1, -1, -1, -2, -2])
        for key, value in batch.learning_inputs().items():
            np.testing.assert_array_equal(value, enriched.learning_inputs()[key])
        partial = batch.with_admission_evidence(rows[:1])
        self.assertEqual(partial.labels['precondition_label'].tolist(), [1, -1, -1, -2, -2])
        order = [2, 0, 1]
        permuted = pack(self.snapshot, tuple(self.plans[i] for i in order), self.mission)
        self.assertEqual(permuted.with_admission_evidence(rows[:1]).labels[
            'precondition_label'].tolist(), [-1, 1, -1, -2, -2])

    def test_rejected_in_menu_and_duplicate_evidence_fail_closed(self):
        batch = pack(self.snapshot, self.plans, self.mission)
        row = admission_record(self.plans[0], [check('cup', False)])
        with self.assertRaises(ValueError):
            batch.with_admission_evidence([row])
        with self.assertRaises(ValueError):
            batch.with_admission_evidence([row, row])

    def test_check_evidence_is_snapshot_and_json_safe(self):
        facts = {'occupants': ['g1']}
        row = check('capacity', True, facility=facts)
        facts['occupants'].append('go2')
        self.assertEqual(row['facts']['facility']['occupants'], ['g1'])
        json.dumps(admission_record(self.plans[0], [row]))


if __name__ == '__main__':
    unittest.main()
