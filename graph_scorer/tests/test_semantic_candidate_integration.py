"""Synthetic boundary/graph integration; no Habitat or learned policy claims."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph_scorer.c3.canonical import canonical_sha256
from graph_scorer.c3.planning.canonical import canonical_bytes, sha256_hex
from graph_scorer.c3.planning.contracts import PlanAction, PlanControl, PlanningSnapshot, RobotCapability, RequestArm
from graph_scorer.c3.planning.hetero_graph import (
    PlanHeteroGraph, TypedNodeBatch, TypedEdgeBatch, NODE_TYPES,
    NODE_FEATURE_DIMS, EDGE_TYPES, EDGE_FEATURE_DIMS, GRAPH_SCHEMA_VERSION)
from graph_scorer.c3.world_model.observations import ObservedBoundary, _array_sha256
from graph_scorer.c3.world_model.raw_graph import RawGraphFeatures
from graph_scorer.c3.world_model.upstream_observed import ObservedPlanEnv
from graph_scorer.c3.planning.feasibility_evidence import admission_record, check


def captured_boundary(reverse_nodes=False, cutoff=1.):
    roster = ('g1', 'go2', 'wheeled')
    plan = PlanAction('hold', (), (), status_quo=True,
                      controls=tuple(PlanControl(r, RequestArm.HOLD) for r in roster))
    snapshot = PlanningSnapshot('s', 1, tuple(RobotCapability(r) for r in roster), ())
    nodes = {}
    for kind in NODE_TYPES:
        ids = roster if kind == 'robot' else ('team',) if kind == 'team' else ()
        if kind == 'semantic':
            ids = ('door-a', 'door-b')
        values = torch.zeros((len(ids), NODE_FEATURE_DIMS[kind]), dtype=torch.float32)
        if kind == 'semantic':
            values[:, 0] = torch.tensor([1., 2.])
            if reverse_nodes:
                ids, values = ids[::-1], values.flip(0)
        nodes[kind] = TypedNodeBatch(kind, ids, values)
    edges = {key: TypedEdgeBatch(*key, torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((0, EDGE_FEATURE_DIMS[key]), dtype=torch.float32)) for key in EDGE_TYPES}
    graph = PlanHeteroGraph(GRAPH_SCHEMA_VERSION, 's', nodes, edges,
        {kind: {identity: i for i, identity in enumerate(nodes[kind].ids)} for kind in NODE_TYPES},
        {}, {}, {}, {}, {}, '')
    graph = replace(graph, graph_sha256=canonical_sha256(graph.canonical(include_hash=False)))
    tensors = {f'frame_age_{i}': np.zeros(2, np.float32) for i in range(3)}
    meta = dict(episode_id='C1_SYNTHETIC_ONLY', robot_ids=list(roster),
        information_cutoff=cutoff, robot_embodiments=dict(zip(roster, roster)),
        plan_menu=[json.loads(canonical_bytes(plan))], hetero_graph=graph.to_payload(),
        tensor_sha256={k: _array_sha256(v) for k, v in tensors.items()})
    meta['observation_sha256'] = sha256_hex(meta)
    return ObservedBoundary(meta, tensors), SimpleNamespace(
        plan_menu=(plan,), planning_snapshot=snapshot, cycle_result={})


class CandidateIntegrationTests(unittest.TestCase):
    def test_contract_fixture_accepts_worker_episode_offset(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        from c3_dreamerv3_contract_fixture import make_env
        with tempfile.TemporaryDirectory() as directory:
            env = make_env(output=directory, episode_index_offset=3, candidate_abi='semantic_v2')
            try:
                obs = env.reset()
                self.assertTrue(env.boundary.metadata['episode_id'].endswith(':4'))
                self.assertIn('candidate_semantics', obs)
            finally:
                env.close()

    def test_default_equals_explicit_legacy_and_state_is_separate(self):
        boundary, decision = captured_boundary()
        default = RawGraphFeatures()(boundary, decision)
        explicit = RawGraphFeatures(candidate_abi='legacy_v1')(boundary, decision)
        self.assertEqual(default.keys(), explicit.keys())
        for key in default:
            np.testing.assert_array_equal(default[key], explicit[key])
        semantic = RawGraphFeatures(candidate_abi='semantic_v2')(boundary, decision)
        for key in ('graphnodes', 'graphmask', 'graphtypes', 'graphedges', 'edgemask', 'frameage'):
            np.testing.assert_array_equal(default[key], semantic[key])
        self.assertNotIn('candidates', semantic)
        self.assertNotIn('candidatecontext', semantic)
        self.assertEqual(semantic['candidate_semantics'].shape[:2], (64, 3))

    def test_noncanonical_graph_node_order_is_rejected_by_existing_contract(self):
        # The existing graph format requires sorted IDs. Do not weaken that
        # evidence contract merely to make a reorder test pass.
        with self.assertRaisesRegex(ValueError, 'unique and sorted'):
            captured_boundary(reverse_nodes=True)

    def test_env_records_version_references_and_executes_original_plan(self):
        class Provider:
            def reset(self):
                self.executed = None
                boundary, decision = captured_boundary()
                decision.admission_evidence = (
                    admission_record(decision.plan_menu[0], [check('support', True)]),)
                self.before = boundary
                return boundary, decision
            def execute(self, plan):
                self.executed = plan
                self.last_execution_evidence = dict(
                    episode_id=self.before.metadata['episode_id'],
                    observation_sha256=self.before.identity, plan_id=plan.plan_id,
                    stage='execution', outcome_label=1,
                    label_scope='observed_controller_segment_outcome')
                boundary, decision = captured_boundary(cutoff=2.)
                return boundary, decision, 2., True, False
            def close(self):
                pass
        with tempfile.TemporaryDirectory() as directory:
            provider = Provider()
            env = ObservedPlanEnv(provider, output=directory, candidate_abi='semantic_v2')
            observation = env.reset()
            expected_plan = env.decision.plan_menu[0]
            self.assertNotIn('feasibility_label', observation)
            result = env.step(dict(reset=False, plan=np.int32(0)))
            self.assertIs(provider.executed, expected_plan)
            self.assertEqual(result['reward'], 2.)
            manifest = json.loads((env.writer.directory / 'candidate_abi.json').read_text())
            self.assertEqual(manifest['abi_version'], 'semantic_v2')
            audits = [json.loads(line) for line in
                (env.writer.directory / 'candidate_audit.jsonl').read_text().splitlines()]
            self.assertEqual(len(audits), 2)
            self.assertNotEqual(audits[0]['observation_sha256'], audits[1]['observation_sha256'])
            self.assertEqual(audits[0]['candidates'][0]['controls'][0]['skill'], 'HOLD')
            self.assertEqual(audits[0]['precondition_label'][0], 1)
            self.assertEqual(audits[0]['feasibility_label'][0], -1)
            evidence = [json.loads(line) for line in
                (env.writer.directory / 'candidate_evidence.jsonl').read_text().splitlines()]
            self.assertEqual([row['stage'] for row in evidence], ['admission', 'execution'])
            self.assertEqual(evidence[0]['observation_sha256'], evidence[1]['observation_sha256'])
            self.assertNotIn('precondition_label', result)
            env.close()

    def test_execution_evidence_from_wrong_observation_is_rejected(self):
        class Provider:
            def reset(self):
                return captured_boundary()
            def execute(self, plan):
                self.last_execution_evidence = dict(
                    episode_id='C1_SYNTHETIC_ONLY', observation_sha256='wrong',
                    plan_id=plan.plan_id)
                boundary, decision = captured_boundary(cutoff=2.)
                return boundary, decision, 0., True, False
            def close(self):
                pass
        with tempfile.TemporaryDirectory() as directory:
            env = ObservedPlanEnv(Provider(), output=directory, candidate_abi='semantic_v2')
            env.reset()
            with self.assertRaisesRegex(ValueError, 'does not match'):
                env.step(dict(reset=False, plan=np.int32(0)))
            env.close()

    def test_unknown_version_rejected(self):
        with self.assertRaises(ValueError):
            RawGraphFeatures(candidate_abi='semantic_v999')


if __name__ == '__main__':
    unittest.main()
