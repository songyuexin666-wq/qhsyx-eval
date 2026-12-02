"""Raw observed C3 graphs -> upstream Dreamer and actual PlanAction steps.

The provider owns Habitat, delivered perception, receipts and reward. It must
return (ObservedBoundary, ObservedDecision) from reset(), and
(boundary, decision, reward, terminated, truncated) from execute(plan).
There is no simulator-state or predicted-Q8 shortcut in this adapter.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from ..planning.contracts import RequestArm
from .observations import ObservedEpisodeWriter
from .raw_graph import RawGraphFeatures


class ObservedPlanEnv:
    """One categorical action selects a complete, observed joint plan.

Slots are contextual: their current semantic embeddings are observations.
Padding is an explicit failed proposal: execute actual all-HOLD for one
segment and penalize it. Replay retains the requested slot, never a remapped
policy action. No future true menu is provided during imagination.
"""
    def __init__(self, provider, *, output, invalid_penalty=1., **capacities):
        self.provider = provider
        self.encoder = RawGraphFeatures(**capacities)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.invalid_penalty = float(invalid_penalty)
        if not np.isfinite(self.invalid_penalty) or self.invalid_penalty < 0:
            raise ValueError('invalid penalty')
        self.done = True
        self.boundary = self.decision = self.writer = None
        self.robot_ids = None

    def reset(self):
        self.boundary, self.decision = self.provider.reset()
        ids = tuple(self.boundary.metadata['robot_ids'])
        if self.robot_ids is not None and ids != self.robot_ids:
            raise ValueError('robot identity/order changed between episodes')
        self.robot_ids = ids
        # Unique directory independent of externally supplied episode IDs.
        import uuid
        self.writer = ObservedEpisodeWriter(self.output / uuid.uuid4().hex,
                                            self.boundary.metadata['episode_id'])
        self.writer.start(self.boundary)
        self.done = False
        return self._observation(0., True, False, False, False)

    def _observation(self, reward, first, last, terminal, invalid):
        obs = self.encoder(self.boundary, self.decision)
        obs.update(reward=np.asarray(reward, np.float32),
                   is_first=np.asarray(first, bool), is_last=np.asarray(last, bool),
                   is_terminal=np.asarray(terminal, bool),
                   **{'log/invalid_proposal': np.asarray(invalid, np.float32)})
        return obs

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
        after, decision, reward, terminal, truncated = self.provider.execute(plan)
        reward = float(reward)
        self.writer.append(before=before, after=after, plan_id=plan.plan_id,
                           reward=reward, terminated=terminal, truncated=truncated)
        # Save both physical outcome reward and agent reward/action semantics.
        agent_reward = reward - self.invalid_penalty * invalid
        with (self.writer.directory / 'policy_actions.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(segment=self.writer.count - 1,
                observation_sha256=before.identity, requested_slot=slot,
                executed_plan_id=plan.plan_id, invalid_proposal=invalid,
                physical_reward=reward, agent_reward=agent_reward)) + '\n')
        self.boundary, self.decision = after, decision
        self.done = bool(terminal or truncated)
        return self._observation(agent_reward, False, self.done, terminal, invalid)

    def close(self):
        self.provider.close()
