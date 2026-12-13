"""Synthetic RGB-D interface fixture. NEVER a Habitat training result."""
import numpy as np
import os
import torch
from graph_scorer.c3.planning.bridge import PerceptionCapability
from graph_scorer.c3.planning.contracts import PlanControl, RequestArm
from graph_scorer.c3.world_model.decision import ObservedDecisionBuilder
from graph_scorer.c3.planning.habitat_rgbd_belief import DeliveredRgbdBeliefProducer
from graph_scorer.c3.planning.delivered_route_facts import DeliveredOccupancyRouteFactsBuilder
from graph_scorer.c3.world_model.observations import build_observed_boundary
from graph_scorer.c3.world_model.upstream_observed import ObservedPlanEnv


class FixtureProvider:
    def __init__(self, length=12, seed=20260909, episode_index_offset=0):
        if int(episode_index_offset) != episode_index_offset or episode_index_offset < 0:
            raise ValueError('episode_index_offset must be a nonnegative integer')
        self.length, self.episode = length, int(episode_index_offset)
        self.seed = seed
        self.robots = ('g1', 'go2', 'wheeled')

    def reset(self):
        self.episode += 1
        self.tick = 0
        self.producer = DeliveredRgbdBeliefProducer(origin_xy=(-4,-4), shape=(40,40),
                                                   resolution_m=.2, pixel_stride=2)
        self.runtime = ObservedDecisionBuilder('探索整栋建筑',
            {r: PerceptionCapability(True,False,False) for r in self.robots})
        return self.observe()

    def observe(self):
        t = float(self.tick + 1)
        for i, robot in enumerate(self.robots):
            transform = np.eye(4)
            transform[1,3] = 1.
            transform[0,3] = i * .2
            self.producer.ingest(robot_id=robot, frame_id=f'{robot}:{t}',
                rgb=np.full((24,32,3), i*40+self.tick, np.uint8),
                depth=np.full((24,32), 2.+.01*self.tick, np.float32),
                world_from_camera=transform, floor_y_m=0., capture_time=t,
                arrival_time=t, ready_time=t, delivery_time=t, information_cutoff=t)
        policy = self.producer.policy_input(information_cutoff=t,
            robot_rows=[(r,r,i*.2,0.,100.,True) for i,r in enumerate(self.robots)])
        policy['incumbent_controls'] = tuple(PlanControl(r, RequestArm.HOLD) for r in self.robots)
        kw = {k:v for k,v in policy.items() if k not in
              ('schema_version','provenance','route_facts_by_binding')}
        decision = self.runtime.decide(**kw, route_facts_builder=DeliveredOccupancyRouteFactsBuilder(
            required_clearance_m_by_robot={r:.05 for r in self.robots}))
        return build_observed_boundary(policy, decision,
            self.producer.delivered_rgbd(information_cutoff=t),
            episode_id=f'CONTRACT_FIXTURE:{self.seed}:{self.episode}'), decision

    def execute(self, plan):
        self.tick += 1
        boundary, decision = self.observe()
        # Deliberately marked synthetic; checks protocol, not task value learning.
        return boundary, decision, -.01, False, self.tick >= self.length

    def close(self):
        pass


def make_env(output, max_plans=64, max_nodes=32, max_topology=96, seed=20260909,
             candidate_abi='legacy_v1', episode_index_offset=0,
             condition_effect_targets=False, condition_shape=(32, 4, 10, 3)):
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','1')))
    return ObservedPlanEnv(FixtureProvider(seed=seed, episode_index_offset=episode_index_offset), output=output,
                          max_plans=max_plans,max_nodes=max_nodes,max_topology=max_topology,
                          candidate_abi=candidate_abi,
                          condition_effect_targets=condition_effect_targets,
                          condition_shape=condition_shape)
