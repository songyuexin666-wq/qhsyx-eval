"""Raw observed C3 graphs -> upstream Dreamer and actual PlanAction steps.

The provider owns Habitat, delivered perception, receipts and reward. It must
return (ObservedBoundary, ObservedDecision) from reset(), and
(boundary, decision, reward, terminated, truncated) from execute(plan).
There is no simulator-state or predicted-Q8 shortcut in this adapter.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

from ..planning.contracts import RequestArm
from ..planning.feasibility_evidence import EVIDENCE_SCHEMA
from .observations import ObservedEpisodeWriter
from .raw_graph import RawGraphFeatures


class ObservedPlanEnv:
    """One categorical action selects a complete, observed joint plan.

Slots are contextual: their current semantic embeddings are observations.
Padding is an explicit failed proposal: execute actual all-HOLD for one
segment and penalize it. Replay retains the requested slot, never a remapped
policy action. No future true menu is provided during imagination.
"""
    def __init__(self, provider, *, output, invalid_penalty=1.,
                 nsr_enabled=False, nsr_entity_capacity=128, kb_enabled=False,
                 condition_effect_targets=False,
                 condition_shape=(32, 4, 10, 3), **capacities):
        if type(nsr_enabled) is not bool:
            raise ValueError('nsr_enabled must be a boolean')
        if type(nsr_entity_capacity) is not int or nsr_entity_capacity < 1:
            raise ValueError('positive NSR entity capacity required')
        self.nsr_enabled = provider.nsr_enabled = nsr_enabled
        self.nsr_entity_capacity = nsr_entity_capacity
        self.nsr_batch = None
        if type(kb_enabled) is not bool or (kb_enabled and not nsr_enabled):
            raise ValueError("KB requires explicit NSR enablement")
        from .dynamic_semantic_kb import DynamicSemanticKB
        self.kb_enabled=kb_enabled
        self.kb=DynamicSemanticKB() if kb_enabled else None
        self.provider = provider
        self.encoder = RawGraphFeatures(kb_enabled=kb_enabled,kb_entity_capacity=nsr_entity_capacity,**capacities)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.invalid_penalty = float(invalid_penalty)
        if not np.isfinite(self.invalid_penalty) or self.invalid_penalty < 0:
            raise ValueError('invalid penalty')
        self.condition_effect_targets = bool(condition_effect_targets)
        self.condition_shape = tuple(int(value) for value in condition_shape)
        self.condition_batch = None
        self.condition_step = 0
        self.done = True
        self.boundary = self.decision = self.writer = None
        self.robot_ids = None

    def reset(self):
        if self.writer is not None:
            self._finalize_condition_manifest()
        self.boundary, self.decision = self.provider.reset()
        self.condition_batch = None
        self.condition_step = 0
        ids = tuple(self.boundary.metadata['robot_ids'])
        if self.robot_ids is not None and ids != self.robot_ids:
            raise ValueError('robot identity/order changed between episodes')
        self.robot_ids = ids
        # Unique directory independent of externally supplied episode IDs.
        import uuid
        self.writer = ObservedEpisodeWriter(self.output / uuid.uuid4().hex,
                                            self.boundary.metadata['episode_id'])
        self.writer.start(self.boundary)
        if self.kb is not None: self.kb.reset(self.boundary.metadata["episode_id"])
        self.nsr_batch = None
        self.candidate_manifest = None
        self.condition_records = []
        self.condition_previous_identity = None
        self.done = False
        return self._observation(0., True, False, False, False)

    def _observation(self, reward, first, last, terminal, invalid):
        obs = self.encoder(self.boundary, self.decision, kb=self.kb,
            condition_frame=getattr(self.provider, "nsr_frame", None))
        if self.condition_effect_targets:
            obs.update(self._condition_targets())
        batch = self.encoder.last_semantic_batch
        manifest = (batch.manifest if batch else
                    dict(abi_version=self.encoder.candidate_abi))
        if self.candidate_manifest is None:
            (self.writer.directory / 'candidate_abi.json').write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            self.candidate_manifest = manifest
        elif manifest != self.candidate_manifest:
            raise ValueError('candidate ABI/schema changed within an episode')
        if batch is not None:
            # Audit references and labels are never inserted into policy obs.
            with (self.writer.directory / 'candidate_audit.jsonl').open(
                    'a', encoding='utf-8') as stream:
                stream.write(json.dumps(dict(
                    observation_sha256=self.boundary.identity,
                    information_cutoff=self.boundary.metadata['information_cutoff'],
                    schema_sha256=batch.manifest['schema_sha256'],
                    feasibility_label=batch.labels['feasibility_label'].tolist(),
                    label_source=batch.labels['label_source'],
                    precondition_label=batch.labels['precondition_label'].tolist(),
                    precondition_scope=batch.labels['precondition_scope'],
                    feasibility_scope=batch.labels['feasibility_scope'],
                    **batch.audit), ensure_ascii=False) + '\n')
        rows = getattr(self.decision, 'admission_evidence', ())
        if rows:
            with (self.writer.directory / 'candidate_evidence.jsonl').open(
                    'a', encoding='utf-8') as stream:
                for row in rows:
                    stream.write(json.dumps(dict(
                        schema_version=EVIDENCE_SCHEMA,
                        episode_id=self.boundary.metadata['episode_id'],
                        observation_sha256=self.boundary.identity,
                        information_cutoff=self.boundary.metadata['information_cutoff'],
                        **row), ensure_ascii=False) + '\n')
        if self.nsr_enabled:
            obs.update(self._nsr_observation())
        obs.update(reward=np.asarray(reward, np.float32),
                   is_first=np.asarray(first, bool), is_last=np.asarray(last, bool),
                   is_terminal=np.asarray(terminal, bool),
                   **{'log/invalid_proposal': np.asarray(invalid, np.float32)})
        return obs


    def _nsr_observation(self):
        from ..planning.feasibility_tensor import tensorize_frame, write_record
        from .nsr_delivered import NSR_SCHEMA, candidate_mapping, frame_coverage, current_templates
        from .dynamic_semantic_kb import frame_kb_inputs
        frame = self.provider.nsr_frame
        snapshot = self.decision.planning_snapshot
        if (frame.boundary.episode_id != self.boundary.metadata['episode_id']
                or frame.boundary.step != self.writer.count
                or (frame.boundary.snapshot_id,frame.boundary.revision) !=
                   (snapshot.snapshot_id,snapshot.revision)
                or frame.robot_ids != self.robot_ids):
            raise ValueError('NSR producer does not match current boundary')
        if len(self.robot_ids) != 3:
            raise ValueError('NSR v1 requires the declared three-robot roster')
        batch = tensorize_frame(frame,entity_capacity=self.nsr_entity_capacity,robot_capacity=3)
        output = {'nsr_'+key:value for key,value in batch.current_inputs().items()}
        output.update(candidate_mapping(frame,self.decision.plan_menu,
                                        max_plans=self.encoder.max_plans))
        output.update(current_templates(snapshot,frame,entity_capacity=self.nsr_entity_capacity,
            goal_offsets=self.encoder.last_goal_offsets,
            skill_state=self.boundary.metadata.get('skill_state'),
            mission=self.decision.cycle_result.get('mission')))
        graph = self.encoder.last_graph
        def node(reference):
            found = [(kind,list(graph.node_sets[kind].ids).index(reference))
                     for kind in self.encoder.offsets
                     if reference in graph.node_sets[kind].ids]
            if len(found)>1:
                raise ValueError('ambiguous NSR graph node reference')
            return self.encoder.offsets[found[0][0]]+found[0][1] if found else -1
        e = self.nsr_entity_capacity
        from ..planning.feasibility_contract import SKILLS
        for key,refs in (
                ('nsr_context_node',[c.target_id for c in frame.contexts]),
                ('nsr_context_task_node',[c.task_id for c in frame.contexts])):
            values = np.full(e,-1,np.int32)
            values[:len(refs)] = [node(ref) if ref else -1 for ref in refs]
            output[key],output[key+'_valid'] = values,values>=0
        output['nsr_context_skill'] = np.full(e,-1,np.int32)
        output['nsr_context_skill'][:len(frame.contexts)] = [SKILLS.index(c.skill) for c in frame.contexts]
        output['nsr_robot_node'] = np.asarray([node(r) for r in frame.robot_ids],np.int32)
        directory = self.writer.directory/'nsr'
        directory.mkdir(exist_ok=True)
        self.nsr_directory = directory
        stress=getattr(self.provider,'nsr_stress',None)
        if stress is not None:
            (directory/'stress_faults.json').write_text(json.dumps(dict(
                protocol=stress.protocol,events=stress.rows))+'\n')
        if frame.boundary.step == 0 and self.kb is not None:
            (directory/'kb_reset.json').write_text(json.dumps(self.kb.state_dict())+'\n')
        from .dynamic_semantic_kb import KB_INPUT_SCHEMA
        manifest = dict(schema=KB_INPUT_SCHEMA if self.kb_enabled else NSR_SCHEMA,**batch.manifest,
                        current_fields={k:dict(shape=list(v.shape),dtype=v.dtype.str)
                                        for k,v in output.items()})
        if self.kb_enabled:
            manifest['kb_extension']=self.encoder.extension_manifest()
            manifest['current_fields'].update({k:dict(shape=list(v.shape),dtype=v.dtype.str)
                for k,v in frame_kb_inputs(self.kb,frame,self.boundary.metadata['robot_embodiments'],entity_capacity=e).items()})
        path = directory/'manifest.json'
        if not path.exists():
            path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        elif json.loads(path.read_text()) != manifest:
            raise ValueError('NSR observation schema changed within episode')
        write_record(directory/f'frame_{frame.boundary.step:06d}.npz',batch)
        from .symbolic_feasibility_explainer import SymbolicFeasibilityExplainer
        from dataclasses import asdict
        plans=[dict(plan_id=p.plan_id,controls=[asdict(c) for c in p.controls])
               for p in self.decision.plan_menu]
        (directory/f'menu_{frame.boundary.step:06d}.json').write_text(
            json.dumps(plans,ensure_ascii=False)+'\n')
        explainer=SymbolicFeasibilityExplainer()
        kb_facts=self.kb.facts(frame.boundary) if self.kb is not None else ()
        with (directory/f'explanations_{frame.boundary.step:06d}.jsonl').open('w') as stream:
            for plan in self.decision.plan_menu:
                stream.write(json.dumps(explainer.explain(frame,plan,kb_facts=kb_facts),
                                        ensure_ascii=False)+'\n')

        with (directory/'coverage.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(step=frame.boundary.step,
                **frame_coverage(batch,self.nsr_batch)))+'\n')
        self.nsr_batch = batch
        return output

    @staticmethod
    def _array_sha256(values):
        digest = hashlib.sha256()
        for key in sorted(values):
            array = np.ascontiguousarray(np.asarray(values[key]))
            digest.update(key.encode('utf-8'))
            digest.update(str(array.dtype).encode('ascii'))
            digest.update(str(array.shape).encode('ascii'))
            digest.update(array.tobytes())
        return digest.hexdigest()

    def _finalize_condition_manifest(self):
        if not getattr(self, 'condition_records', None) or self.writer is None:
            return
        path = self.writer.directory / 'condition_manifest.jsonl'
        payload = dict(
            schema='condition_manifest_v3',
            episode_id=self.writer.episode_id,
            steps=len(self.condition_records),
            records_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            record_sha256=[row['record_sha256'] for row in self.condition_records],
        )
        (self.writer.directory / 'condition_manifest.json').write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8')
        self.condition_records = []

    def _condition_targets(self):
        from ..planning.feasibility_delivery import delivered_condition_frame
        from ..planning.feasibility_tensor import tensorize_frame, transition_supervision
        from .candidate_feasibility import build_candidate_condition_map
        from .condition_effect_targets import entity_ids, query_ids, emit_targets, zero_targets

        frame, _ = delivered_condition_frame(
            self.boundary, self.decision, step=self.condition_step,
            include_task_goals=True, include_operator_queries=True)
        batch = tensorize_frame(frame)
        if (self.condition_batch is not None
                and self.condition_batch.audit['robot_ids'] != batch.audit['robot_ids']):
            raise ValueError('condition replay requires a stable ordered robot roster')
        if self.condition_batch is None:
            target, mask = zero_targets(self.condition_shape)
        else:
            supervision = transition_supervision(self.condition_batch, batch)
            target, mask = emit_targets(
                self.condition_batch, batch, supervision, self.condition_shape)
        identities = entity_ids(frame.contexts, self.condition_shape)
        semantic_ids = query_ids(frame.contexts, self.condition_shape)
        mapping = build_candidate_condition_map(
            self.decision.plan_menu, frame.contexts,
            self.boundary.metadata['robot_ids'], self.encoder.max_plans)
        capacity, robots = mapping.row.shape
        width = self.condition_shape[1]
        if robots > width:
            raise ValueError(
                f'candidate robot width {robots} exceeds condition width {width}')
        row = np.full((capacity, width), -1, np.int32)
        skill = np.full((capacity, width), -1, np.int32)
        required = np.zeros((capacity, width), bool)
        row[:, :robots] = mapping.row
        skill[:, :robots] = mapping.skill
        required[:, :robots] = mapping.required
        record = dict(
            condition_replay_schema=3,
            target_layout='current_contexts',
            operator_query_schema='persistent_observed_operator_queries_v1',
            entity_identity='sha256_int31_nonzero',
            step=self.condition_step,
            episode_id=self.boundary.metadata['episode_id'],
            observation_sha256=self.boundary.identity,
            previous_observation_sha256=self.condition_previous_identity,
            information_cutoff=self.boundary.metadata.get('information_cutoff'),
            target_sha256=self._array_sha256({'target': target, 'mask': mask}),
            entity_id_sha256=self._array_sha256({'entity_id': identities}),
            query_id_sha256=self._array_sha256({'query_id': semantic_ids}),
            candidate_mapping_sha256=self._array_sha256({
                'row': row, 'skill': skill, 'required': required,
                'hold_slot': mapping.hold_slot}),
        )
        record['record_sha256'] = hashlib.sha256(json.dumps(
            record, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
        with (self.writer.directory / 'condition_manifest.jsonl').open(
                'a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        self.condition_records.append(record)
        self.condition_previous_identity = self.boundary.identity
        self.condition_batch = batch
        self.condition_step += 1
        return {'condition_target': target, 'condition_mask': mask,
                'condition_entity_id': identities,
                'condition_query_id': semantic_ids,
                'condition_candidate_row': row,
                'condition_candidate_skill': skill,
                'condition_candidate_required': required,
                'condition_hold_slot': mapping.hold_slot.astype(bool)}

    def step(self, action):
        if bool(action['reset']) or self.done:
            return self.reset()
        raw_slot = np.asarray(action['plan'])
        if raw_slot.shape or not np.issubdtype(raw_slot.dtype, np.integer):
            raise ValueError('plan must be an integer scalar')
        slot = int(raw_slot)
        if not 0 <= slot < self.encoder.max_plans:
            raise ValueError('plan outside declared action space')
        invalid = slot >= len(self.decision.plan_menu)
        if invalid:
            holds = [p for p in self.decision.plan_menu if p.controls and
                     all(c.arm == RequestArm.HOLD for c in p.controls)]
            if not holds:
                raise ValueError('invalid proposal requires an executable all-HOLD plan')
            plan = holds[0]
        else:
            plan = self.decision.plan_menu[slot]
        before = self.boundary
        before_frame=getattr(self.provider,"nsr_frame",None)
        after, decision, reward, terminal, truncated = self.provider.execute(plan)
        evidence = getattr(self.provider, 'last_execution_evidence', None)
        if evidence is not None:
            if (evidence['observation_sha256'] != before.identity
                    or evidence['plan_id'] != plan.plan_id
                    or evidence['episode_id'] != before.metadata['episode_id']):
                raise ValueError('execution evidence does not match dispatched action')
            with (self.writer.directory / 'candidate_evidence.jsonl').open(
                    'a', encoding='utf-8') as stream:
                stream.write(json.dumps(evidence, ensure_ascii=False) + '\n')
        if self.kb is not None:
            from .dynamic_semantic_kb import execution_events,execution_target
            events=execution_events(before_frame,plan,before,after,self.provider.nsr_frame.boundary,
                getattr(self.provider,"last_execution_receipts",{}))
            for event in events: self.kb.update(event,self.provider.nsr_frame.boundary)
            target=execution_target(before_frame,plan,before,after,self.provider.nsr_frame.boundary,
                getattr(self.provider,'last_execution_receipts',{}),requested_slot=slot,invalid_proposal=invalid)
            (self.nsr_directory/f"execution_{before_frame.boundary.step:06d}.json").write_text(json.dumps(target)+"\n")
            with (self.writer.directory/"kb_audit.jsonl").open("a") as stream:
                stream.write(json.dumps(self.kb.state_dict())+"\n")
        reward = float(reward)
        self.writer.append(before=before, after=after, plan_id=plan.plan_id,
                           reward=reward, terminated=terminal, truncated=truncated)
        # Save both physical outcome reward and agent reward/action semantics.
        agent_reward = reward - self.invalid_penalty * invalid
        with (self.writer.directory / 'policy_actions.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(segment=self.writer.count - 1,
                observation_sha256=before.identity, requested_slot=slot,
                executed_plan_id=plan.plan_id, invalid_proposal=invalid,
                candidate_abi=self.encoder.candidate_abi,
                physical_reward=reward, agent_reward=agent_reward)) + '\n')
        self.boundary, self.decision = after, decision
        self.done = bool(terminal or truncated)
        return self._observation(agent_reward, False, self.done, terminal, invalid)

    def close(self):
        self._finalize_condition_manifest()
        self.provider.close()
