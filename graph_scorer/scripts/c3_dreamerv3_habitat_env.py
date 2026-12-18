"""Observed Habitat provider for navigation and atomic task-level skills.

Three sensor-bearing agents execute delivered-map route macros. Optional simulator
target metadata becomes policy-visible only after a robot enters its detection
radius. Task skills commit observed semantic effects without arm control; door
and elevator effects are shared across robots and remain physically gated.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import uuid
import numpy as np
import torch
from copy import deepcopy
from dataclasses import replace

from graph_scorer.c3.planning.bridge import PerceptionCapability
from graph_scorer.c3.planning.contracts import (
    INTERACTION_REQUEST_ARMS, PlanControl, RequestArm)
from graph_scorer.c3.planning.action_space import explicit_plan_menu_digest
from graph_scorer.c3.planning.feasibility_evidence import (
    admission_record, check, execution_record, EVIDENCE_SCHEMA)
from graph_scorer.c3.world_model.decision import ObservedDecisionBuilder
from graph_scorer.c3.planning.canonical import sha256_hex
from graph_scorer.c3.planning.delivered_route_facts import (
    DeliveredOccupancyRouteFactsBuilder, build_delivered_astar_route)
from graph_scorer.c3.planning.closed_door_gate import GateAwareRouteFactsBuilder
from graph_scorer.c3.planning.habitat_rgbd_belief import DeliveredRgbdBeliefProducer
from graph_scorer.c3.world_state.traversed_topology import append_executed_route
from graph_scorer.c3.world_model.observations import build_observed_boundary
from graph_scorer.c3.world_model.upstream_observed import ObservedPlanEnv
from graph_scorer.c3.world_model.agentic_skills import (
    ROBOT_PROFILES, executor_skill_profile)
from graph_scorer.c3.world_model.high_level_skills import HighLevelSkillExecutor
from graph_scorer.c3.world_model.sim_semantics import (
    NoisySimulatorSemanticSensor, SemanticNoiseConfig)
from graph_scorer.c3.task_ir.pipeline import TaskIRPipeline
from graph_scorer.c3.task_ir.order import TaskOrderTracker
from graph_scorer.c3.world_state.types import GlobalSemanticTrack, TrackQueryAssociation


# Both the low-level move filter and the high-level route commit must reject
# the same off-floor NavMesh snap. Floor changes require an explicit skill.
_MAX_PLANAR_FLOOR_DEVIATION_M = .35
# A stalled episode must end with an explicit failure before the training
# driver's 20-menu data guard treats it as a broken worker.
_MAX_ONLY_HOLD_MENUS = 8
# Bound contact-driven detours inside one already admitted interaction macro.
_MAX_INTERACTION_DETOURS = 12
_OPEN_CONTACT_TTL = 8  # decision segments, within one episode


_TASK_REWARD_WEIGHTS = {
    'balanced': dict(task_completion=20.,task_failure=-20.,task_progress=6.,
                     coverage_m2=6.,decision_step=-2.,time_s=-1.,
                     collision_count=-.50,energy_wh=-.25,
                     communication_disconnect_ratio=-2.,
                     route_progress=.50,skill_success=3.,skill_failure=-2.,
                     manipulation_success=5.,manipulation_failure=-3.),
    'success_first': dict(task_completion=20.,task_failure=-20.,task_progress=6.,
                          coverage_m2=6.,decision_step=-2.,time_s=-1.,
                          collision_count=-.50,energy_wh=-.25,
                          communication_disconnect_ratio=-2.,
                          route_progress=.50,skill_success=3.,skill_failure=-2.,
                          manipulation_success=5.,manipulation_failure=-3.),
    'coverage_first': dict(task_completion=20.,task_failure=-20.,task_progress=6.,
                           coverage_m2=8.,decision_step=-2.,time_s=-1.,
                           collision_count=-.50,energy_wh=-.25,
                           communication_disconnect_ratio=-2.,
                           route_progress=.50,skill_success=3.,skill_failure=-2.,
                           manipulation_success=5.,manipulation_failure=-3.),
    'comm_first': dict(task_completion=20.,task_failure=-20.,task_progress=6.,
                       coverage_m2=6.,decision_step=-2.,time_s=-1.,
                       collision_count=-.50,energy_wh=-.25,
                       communication_disconnect_ratio=-4.,
                       route_progress=.50,skill_success=3.,skill_failure=-2.,
                       manipulation_success=5.,manipulation_failure=-3.),
    'time_first': dict(task_completion=20.,task_failure=-20.,task_progress=6.,
                       coverage_m2=6.,decision_step=-4.,time_s=-2.,
                       collision_count=-.50,energy_wh=-.25,
                       communication_disconnect_ratio=-2.,
                       route_progress=.50,skill_success=3.,skill_failure=-2.,
                       manipulation_success=5.,manipulation_failure=-3.),
    'energy_first': dict(task_completion=20.,task_failure=-20.,task_progress=6.,
                         coverage_m2=6.,decision_step=-2.,time_s=-1.,
                         collision_count=-.50,energy_wh=-.75,
                         communication_disconnect_ratio=-2.,
                         route_progress=.50,skill_success=3.,skill_failure=-2.,
                         manipulation_success=5.,manipulation_failure=-3.),
}


def _reward_weights(preference_profile, has_completion_task):
    """Resolve a policy-visible TaskIR profile to one stationary reward vector."""
    if preference_profile not in _TASK_REWARD_WEIGHTS:
        raise ValueError(f'unsupported TaskIR reward profile: {preference_profile}')
    result = dict(_TASK_REWARD_WEIGHTS[preference_profile])
    if not has_completion_task:
        result.update(task_completion=0.,task_failure=0.,task_progress=0.)
        # Pure exploration gets a stronger but still episode-bounded coverage
        # objective. Other profile preferences remain observable and active.
        result['coverage_m2'] = max(result['coverage_m2'], 6.)
    return result


def _distance_radio_evidence(positions, communication_range_m, cutoff):
    """Build directed delivered link rows from public team positions.

    This is a deterministic simulator radio proxy, not an RF propagation
    claim.  Multi-hop connectivity is evaluated separately below.
    """
    rows = []
    for source in sorted(positions):
        for target in sorted(positions):
            if source == target:
                continue
            distance = float(np.linalg.norm(
                np.asarray(positions[source],dtype=float)
                - np.asarray(positions[target],dtype=float)))
            available = distance <= float(communication_range_m)
            rows.append(dict(src_robot_id=source,dst_robot_id=target,
                available=available,rssi_dbm=0.,packet_loss=float(not available),
                bandwidth_mbps=float(available),latency_s=0.,
                capture_time=float(cutoff),delivery_time=float(cutoff),
                source='simulated_distance_radio_proxy_v1'))
    return tuple(rows)


def _communication_disconnect_ratio(positions, communication_range_m):
    """Fraction of robot pairs disconnected even through team relays."""
    ids = tuple(sorted(positions))
    if len(ids) < 2:
        return 0.
    neighbors = {robot:{robot} for robot in ids}
    for index, source in enumerate(ids):
        for target in ids[index+1:]:
            distance = np.linalg.norm(np.asarray(positions[source],dtype=float)
                                      - np.asarray(positions[target],dtype=float))
            if distance <= float(communication_range_m):
                neighbors[source].add(target)
                neighbors[target].add(source)
    disconnected = total = 0
    for index, source in enumerate(ids):
        reached, frontier = {source}, [source]
        while frontier:
            current = frontier.pop()
            unseen = neighbors[current]-reached
            reached.update(unseen)
            frontier.extend(unseen)
        for target in ids[index+1:]:
            total += 1
            disconnected += int(target not in reached)
    return disconnected/float(total)


def _coverage_utility(area_m2, target_m2):
    """Bound total episode coverage shaping while retaining an early signal."""
    if not np.isfinite(area_m2) or area_m2 < 0 or not np.isfinite(target_m2) or target_m2 <= 0:
        raise ValueError('coverage utility requires finite nonnegative area and positive target')
    return math.sqrt(min(float(area_m2)/float(target_m2), 1.))


def _frontier_endpoint_heading(path):
    """Face the unexplored side of the last nonzero frontier route segment."""
    points = tuple(np.asarray(point, dtype=float) for point in path)
    for start, end in zip(reversed(points[:-1]), reversed(points[1:])):
        delta = end - start
        if delta.shape == (2,) and np.isfinite(delta).all() and np.linalg.norm(delta) > 1e-6:
            return math.atan2(-float(delta[0]), -float(delta[1]))
    return None


def _navmesh_floor_support(pathfinder, floor_levels, resolution_m, anchor_xz):
    """Measure the reachable component of each floor at coverage resolution."""
    levels = tuple(float(value) for value in floor_levels)
    resolution = float(resolution_m)
    if not levels or not np.isfinite(resolution) or resolution <= 0:
        raise ValueError('floor area measurement requires declared levels')
    anchor = tuple(float(value) for value in anchor_xz)
    if len(anchor) != 2 or not all(map(np.isfinite,anchor)):
        raise ValueError('floor area measurement requires a finite X/Z anchor')
    lower,_ = pathfinder.get_bounds()
    result = {}
    for floor,height in enumerate(levels):
        view = np.asarray(pathfinder.get_topdown_view(resolution,height),dtype=bool)
        cells = np.argwhere(view)
        if not len(cells):
            raise ValueError(f'declared floor {floor} has no navigable raster cells')
        requested = np.asarray([
            int((anchor[1]-float(lower[2]))/resolution),
            int((anchor[0]-float(lower[0]))/resolution)],dtype=int)
        seed = tuple(cells[np.argmin(np.sum((cells-requested)**2,axis=1))])
        reached,frontier = {seed},[seed]
        while frontier:
            row,column = frontier.pop()
            for dr in (-1,0,1):
                for dc in (-1,0,1):
                    nxt=(row+dr,column+dc)
                    if ((dr or dc) and 0 <= nxt[0] < view.shape[0]
                            and 0 <= nxt[1] < view.shape[1]
                            and view[nxt] and nxt not in reached):
                        reached.add(nxt)
                        frontier.append(nxt)
        result[floor] = frozenset(reached)
    if any(not cells for cells in result.values()):
        raise ValueError('every declared floor requires positive navigable area')
    return result


def _navmesh_floor_areas(pathfinder, floor_levels, resolution_m, anchor_xz):
    support = _navmesh_floor_support(pathfinder,floor_levels,resolution_m,anchor_xz)
    return {floor:len(cells)*float(resolution_m)**2 for floor,cells in support.items()}


def _navmesh_extra_clearance(pathfinder, body_radius):
    """NavMesh boundary distance already includes its baked agent erosion."""
    settings=getattr(pathfinder,'nav_mesh_settings',None)
    baked=float(getattr(settings,'agent_radius',0.))
    if not np.isfinite(baked) or baked<0:
        raise ValueError('invalid baked NavMesh agent radius')
    return max(0.,float(body_radius)-baked)


def _same_floor_spawn(pathfinder, start, floor_y, occupied, index, seed,
                      required_clearance_m=0., required_island=None):
    """Find a stable same-floor spawn without relying on fragile near sampling."""
    phase = math.radians(int(seed) % 360) + index * 2.0 * math.pi / 3.0
    spacings = (.5, .35, .2, 0.)
    radii = (.15, .3, .6, .9, 1.2, 1.6, 2.2, 3.0, 4.0)
    for spacing in spacings:
        for radius in radii:
            for offset in range(24):
                angle = phase + offset * 2.0 * math.pi / 24.0
                proposal = np.asarray(start,dtype=float).copy()
                proposal[0] += radius * math.cos(angle)
                proposal[2] += radius * math.sin(angle)
                point = np.asarray(pathfinder.snap_point(proposal),dtype=float)
                if (np.isfinite(point).all() and abs(float(point[1])-floor_y) <= .15
                        and (required_island is None or pathfinder.get_island(point)==required_island)
                        and (required_clearance_m <= 0 or
                             pathfinder.distance_to_closest_obstacle(point,required_clearance_m)
                             >= required_clearance_m-.01)
                        and all(np.linalg.norm(point-other) >= spacing for other in occupied)):
                    return point
        # A whole-floor draw covers disconnected room shapes that cannot be
        # reached by snapping the local rings. It is still reset-only state.
        # On multilevel NavMeshes, the requested floor can account for less
        # than 1% of global samples. A small draw can then fail even when
        # valid same-floor points exist next to the chosen start.
        for _ in range(2048):
            point = np.asarray(pathfinder.get_random_navigable_point(),dtype=float)
            if (np.isfinite(point).all() and abs(float(point[1])-floor_y) <= .15
                    and (required_island is None or pathfinder.get_island(point)==required_island)
                        and (required_clearance_m <= 0 or
                         pathfinder.distance_to_closest_obstacle(point,required_clearance_m)
                         >= required_clearance_m-.01)
                    and all(np.linalg.norm(point-other) >= spacing for other in occupied)):
                return point
    raise ValueError('same-floor spawn point unavailable')


def _task_near_spawn(pathfinder, requested):
    """Resolve an annotated task point to the nearest sampled NavMesh floor."""
    if requested is None:
        point = np.asarray(pathfinder.get_random_navigable_point(),dtype=float)
        if np.isfinite(point).all():
            return point,0.
        raise ValueError('no navigable start')
    requested = np.asarray(requested,dtype=float)
    direct = np.asarray(pathfinder.snap_point(requested),dtype=float)
    if np.isfinite(direct).all():
        return direct,float(np.linalg.norm(direct-requested))
    candidates = []
    for _ in range(512):
        point = np.asarray(pathfinder.get_random_navigable_point(),dtype=float)
        if np.isfinite(point).all():
            planar = float(np.linalg.norm(point[[0,2]]-requested[[0,2]]))
            vertical = abs(float(point[1]-requested[1]))
            candidates.append((planar+2.*vertical,point))
    if not candidates:
        raise ValueError('no navigable start')
    _,point = min(candidates,key=lambda row:row[0])
    return point,float(np.linalg.norm(point-requested))


def _exploration_spawn(pathfinder, required_clearance_m=.36):
    """Avoid declaring building exploration complete on a tiny isolated island."""
    island=max(range(pathfinder.num_islands),key=pathfinder.island_area)
    for _ in range(512):
        point=np.asarray(pathfinder.get_random_navigable_point(),dtype=float)
        if (np.isfinite(point).all() and pathfinder.get_island(point)==island
                and (required_clearance_m<=0 or
                     pathfinder.distance_to_closest_obstacle(point,required_clearance_m)
                     >=required_clearance_m-.01)):
            return point,0.
    raise ValueError('main navigation island has no body-safe exploration spawn')


def _task_search_spawn(pathfinder, targets, seed, required_clearance_m=.36):
    """Reset-only curriculum: search on a task's reachable floor, off-target.

    Unconstrained random MP3D spawns can be several floors below the cup with
    no executable portal. Geometry is used only to construct a feasible task;
    neither the anchor nor the sampled island is exported to the policy.
    """
    anchor,_ = _task_near_spawn(pathfinder,targets[0]['position_xyz'])
    if abs(float(anchor[1])-float(targets[0]['position_xyz'][1])) > 1.5:
        raise ValueError('task target has no reachable same-floor approach')
    island = pathfinder.get_island(anchor)
    proposals = []
    for _ in range(512):
        point = np.asarray(pathfinder.get_random_navigable_point(),dtype=float)
        if (not np.isfinite(point).all() or abs(float(point[1]-anchor[1]))>.15
                or pathfinder.get_island(point)!=island
                or (required_clearance_m>0 and
                    pathfinder.distance_to_closest_obstacle(point,required_clearance_m)
                    <required_clearance_m-.01)):
            continue
        distance=float(np.linalg.norm(point[[0,2]]-anchor[[0,2]]))
        if distance >= 2.:
            proposals.append(point)
    if not proposals:
        raise ValueError('search task has no distinct body-safe spawn on the target floor')
    rng=np.random.default_rng(seed)
    return proposals[int(rng.integers(len(proposals)))],0.


class _CompiledTaskIR:
    def __init__(self, instruction, payload):
        self.instruction = str(instruction)
        self.result = TaskIRPipeline().compile_taskir(payload,self.instruction)

    def parse(self, instruction):
        if str(instruction) != self.instruction:
            raise ValueError('compiled TaskIR instruction changed')
        return self.result


class HabitatObservedProvider:
    robots = ('g1', 'go2', 'wheeled')
    # A static semantic binding is first a base-navigation goal.  This radius
    # is deliberately independent of manipulator reach: Go2 and the wheeled
    # base have zero arm reach but must still be able to approach a located
    # target.  Embodiment skill masks remain the authority for OPEN/PRESS/etc.
    navigation_goal_tolerance_m = .8

    def __init__(self, *, scene, navmesh, output, seed=20260909,
                 scene_dataset_config=None,
                 instruction='探索当前楼层', taskir=None, skill_targets=(),
                 spawn_center_xyz=None, task_variants=(), scene_schedule=(),
                 episode_index_offset=0, schedule_semantics="legacy_global_v1",
                 interaction_failure_probability=0., nsr_stress_protocol=None,
                 gpu_device_id=0,
                 max_plan_actions=64, max_atoms_per_robot=8,
                 episode_segments=128, segment_ticks=60, control_hz=10,
                 resolution_m=.2, map_cells=240,
                 frontier_min_cluster_size=2,
                 interaction_clearance_m=None,
                 open_contact_memory=False,
                 stop_stalled_forward=False,
                 record_route_progress=False, d1_repair=False,
                 rgbd_pixel_stride=4,
                 coverage_scale_m2=100., time_scale_s=6.,
                 collision_scale_count=100., energy_scale_wh=.2,
                 communication_range_m=8.,
                 semantic_miss_probability=.15, semantic_position_std_m=.08,
                 semantic_confidence_mean=.85, semantic_confidence_std=.08,
                 semantic_max_delay_segments=2, semantic_stale_after_segments=8,
                 emit_m2_evidence=False,
                 adaptive_history=False, history_budget_min=8,
                 history_budget_max=32):
        import habitat_sim as hs
        from habitat_sim.utils.common import quat_from_angle_axis, quat_rotate_vector
        self.hs, self.quat_rotate = hs, quat_rotate_vector
        self.quat_from_angle_axis = quat_from_angle_axis
        self.seed, self.output = seed, Path(output)
        if type(emit_m2_evidence) is not bool:
            raise ValueError('emit_m2_evidence must be bool')
        self.emit_m2_evidence=emit_m2_evidence
        self.gpu_device_id = int(gpu_device_id)
        if self.gpu_device_id < 0:
            raise ValueError('gpu_device_id must be nonnegative')
        self.base_assignment = dict(scene=str(scene),navmesh=str(navmesh),
            scene_dataset_config=scene_dataset_config,instruction=str(instruction),
            taskir=taskir,skill_targets=tuple(dict(row) for row in skill_targets),
            spawn_center_xyz=spawn_center_xyz,
            task_variants=tuple(deepcopy(dict(row)) for row in task_variants))
        self.scene_schedule = tuple(dict(row) for row in scene_schedule)
        if schedule_semantics not in ("legacy_global_v1", "benchmark_per_scene_v1"):
            raise ValueError("unknown scene schedule semantics")
        self.schedule_semantics = schedule_semantics
        self.nsr_stress=None
        if nsr_stress_protocol is not None:
            from c3_nsr_stress import PostAdmissionFault, validate_stress_assignment
            self.nsr_stress = PostAdmissionFault(nsr_stress_protocol)
            self.scene_schedule = deepcopy(self.scene_schedule)
            validate_stress_assignment(self.nsr_stress.protocol, self.base_assignment,
                self.scene_schedule, schedule_semantics, episode_index_offset,
                interaction_failure_probability, episode_segments)
        self.base_interaction_failure_probability = float(interaction_failure_probability)
        if not 0 <= self.base_interaction_failure_probability <= 1:
            raise ValueError("interaction failure probability must be in [0,1]")
        self.episode_index_offset = int(episode_index_offset)
        if self.episode_index_offset < 0:
            raise ValueError('episode_index_offset must be nonnegative')
        for row in self.scene_schedule:
            if not row.get('scene') or not row.get('navmesh'):
                raise ValueError('every scheduled scene requires scene and navmesh paths')
        self.semantic_noise = SemanticNoiseConfig(
            miss_probability=float(semantic_miss_probability),
            position_std_m=float(semantic_position_std_m),
            confidence_mean=float(semantic_confidence_mean),
            confidence_std=float(semantic_confidence_std),
            max_delay_segments=int(semantic_max_delay_segments),
            stale_after_segments=int(semantic_stale_after_segments)).validate()
        self.base_semantic_noise = self.semantic_noise
        self.adaptive_history = bool(adaptive_history)
        self.history_budget_min = max(1, int(history_budget_min))
        self.history_budget_max = max(
            self.history_budget_min, int(history_budget_max))
        self.semantic_sensor = NoisySimulatorSemanticSensor(self.semantic_noise)
        self.max_plan_actions,self.max_atoms_per_robot=(int(max_plan_actions),
                                                        int(max_atoms_per_robot))
        if min(self.max_plan_actions,self.max_atoms_per_robot)<1:
            raise ValueError('action proposal limits must be positive')
        if (isinstance(frontier_min_cluster_size, bool)
                or int(frontier_min_cluster_size) != frontier_min_cluster_size
                or int(frontier_min_cluster_size) < 1):
            raise ValueError('frontier minimum cluster size must be a positive integer')
        # A two-cell (0.4 m at the formal 0.2 m map resolution) frontier is
        # retained and then judged by each embodiment's delivered-route
        # clearance.  The old eight-cell filter removed valid late-episode
        # openings before route legality could evaluate them, leaving only
        # HOLD while the mission was still below 95 percent coverage.
        self.frontier_min_cluster_size = int(frontier_min_cluster_size)
        if (isinstance(rgbd_pixel_stride, bool)
                or int(rgbd_pixel_stride) != rgbd_pixel_stride
                or int(rgbd_pixel_stride) < 1):
            raise ValueError('RGB-D pixel stride must be a positive integer')
        # Six-pixel ray subsampling left only tens of observed free cells in
        # MP3D frames.  Frontier patches were present, but every clearance-aware
        # route vanished after two short moves and the joint menu collapsed to
        # HOLD.  Four keeps those routes without paying for dense per-pixel rays.
        self.rgbd_pixel_stride = int(rgbd_pixel_stride)
        if type(open_contact_memory) is not bool:
            raise ValueError('open_contact_memory must be boolean')
        self.open_contact_memory = open_contact_memory
        if type(stop_stalled_forward) is not bool:
            raise ValueError('stop_stalled_forward must be boolean')
        self.stop_stalled_forward = stop_stalled_forward
        if type(record_route_progress) is not bool:
            raise ValueError('record_route_progress must be boolean')
        self.record_route_progress = record_route_progress
        if type(d1_repair) is not bool:
            raise ValueError('d1_repair must be boolean')
        self.d1_repair = d1_repair
        if interaction_clearance_m is None:
            self.interaction_clearance_m = None
        else:
            value = float(interaction_clearance_m)
            if not np.isfinite(value) or value < 0:
                raise ValueError('interaction clearance must be nonnegative')
            self.interaction_clearance_m = value
        self.current_scene_assignment = None
        self._activate_scene(0)
        if min(episode_segments, segment_ticks, control_hz, resolution_m, map_cells) <= 0:
            raise ValueError('invalid environment dimensions')
        self.episode_segments, self.segment_ticks = int(episode_segments), int(segment_ticks)
        self.dt, self.resolution, self.map_cells = 1./control_hz, resolution_m, int(map_cells)
        self.reward_scales = dict(coverage_m2=float(coverage_scale_m2),
                                  time_s=float(time_scale_s),
                                  collision_count=float(collision_scale_count),
                                  energy_wh=float(energy_scale_wh),task_progress=1.,
                                  task_completion=1.,task_failure=1.,decision_step=1.,
                                  communication_disconnect_ratio=1.,route_progress=1.,
                                  skill_success=1.,skill_failure=1.,
                                  manipulation_success=1.,manipulation_failure=1.)
        self.coverage_scale_min_m2 = float(coverage_scale_m2)
        self.time_scale_min_s = float(time_scale_s)
        self.collision_scale_min_count = float(collision_scale_count)
        self.energy_scale_min_wh = float(energy_scale_wh)
        if not all(np.isfinite(value) and value > 0 for value in self.reward_scales.values()):
            raise ValueError('reward normalization scales must be finite and positive')
        self.communication_range_m = float(communication_range_m)
        if not np.isfinite(self.communication_range_m) or self.communication_range_m <= 0:
            raise ValueError('communication range must be finite and positive')
        self.sim = None
        self.episode_count = 0

    def _activate_scene(self, episode_index):
        absolute = self.episode_index_offset + int(episode_index)
        version = getattr(self, 'schedule_semantics', 'legacy_global_v1')
        scene_index = absolute if version == 'benchmark_per_scene_v1' else int(episode_index)
        assignment = (self.scene_schedule[scene_index % len(self.scene_schedule)]
                      if self.scene_schedule else self.base_assignment)
        assignment = deepcopy(dict(assignment))
        variants = tuple(assignment.get('task_variants', ()))
        if variants:
            index = absolute % len(variants)
            if version == 'benchmark_per_scene_v1':
                index = absolute // max(1, len(self.scene_schedule))
                if index >= len(variants):
                    raise ValueError('benchmark episode schedule exhausted')
            assignment.update(deepcopy(dict(variants[index])))
        if version == 'benchmark_per_scene_v1':
            if not variants:
                raise ValueError('benchmark schedule requires explicit variants')
            for name in ('reset_seed', 'semantic_seed', 'interaction_failure_seed'):
                value = assignment.get(name)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f'benchmark requires nonnegative integer {name}')
        noise = self.base_semantic_noise.canonical()
        noise.update({key: assignment['semantic_' + key] for key in noise
                      if 'semantic_' + key in assignment})
        self.semantic_noise = SemanticNoiseConfig(**noise).validate()
        self.semantic_sensor = NoisySimulatorSemanticSensor(self.semantic_noise)
        self.interaction_failure_probability = float(assignment.get(
            'interaction_failure_probability', self.base_interaction_failure_probability))
        if not 0 <= self.interaction_failure_probability <= 1:
            raise ValueError('interaction failure probability must be in [0,1]')
        base = self.base_assignment
        self.current_scene_assignment = dict(assignment)
        self.scene = Path(assignment.get('scene',base['scene'])).resolve()
        self.navmesh = Path(assignment.get('navmesh',base['navmesh'])).resolve()
        dataset = assignment.get('scene_dataset_config',base['scene_dataset_config'])
        self.scene_dataset_config = Path(dataset).resolve() if dataset else None
        self.instruction = str(assignment.get('instruction',base['instruction']))
        raw_taskir = assignment.get('taskir',base['taskir'])
        self.taskir = None if raw_taskir is None else dict(raw_taskir)
        targets = assignment.get('skill_targets',base['skill_targets'])
        self.skill_target_specs = tuple(dict(row) for row in targets)
        spawn = assignment.get('spawn_center_xyz',base['spawn_center_xyz'])
        self.spawn_center_xyz = None if spawn is None else np.asarray(spawn,dtype=float)
        if self.spawn_center_xyz is not None and (self.spawn_center_xyz.shape != (3,)
                or not np.isfinite(self.spawn_center_xyz).all()):
            raise ValueError('spawn_center_xyz must be a finite 3-vector')
        if (not self.scene.is_file() or not self.navmesh.is_file()
                or self.scene_dataset_config is not None
                and not self.scene_dataset_config.is_file()):
            raise FileNotFoundError('actual Habitat scene and navmesh are required')

    def reset(self):
        self.close()
        self._activate_scene(self.episode_count)
        hs = self.hs
        cfg = hs.SimulatorConfiguration()
        cfg.scene_id, cfg.enable_physics, cfg.create_renderer = str(self.scene), True, True
        cfg.gpu_device_id = self.gpu_device_id
        if self.scene_dataset_config is not None:
            cfg.scene_dataset_config_file = str(self.scene_dataset_config)
        configs = []
        for i, robot in enumerate(self.robots):
            profile = ROBOT_PROFILES[robot]
            agent = hs.agent.AgentConfiguration()
            agent.radius = profile['radius_m']
            agent.height = profile['body_height_m']
            for name, typ in [('rgb', hs.SensorType.COLOR), ('depth', hs.SensorType.DEPTH)]:
                sensor = hs.CameraSensorSpec()
                sensor.uuid, sensor.sensor_type = f'{robot}_{name}', typ
                sensor.resolution = [96,128]
                sensor.position = [0.,profile['camera_height_m'],0.]
                sensor.hfov = 90.
                agent.sensor_specifications.append(sensor)
            agent.action_space = {
                'move_forward': hs.agent.ActionSpec('move_forward', hs.agent.ActuationSpec(amount=.05)),
                'turn_left': hs.agent.ActionSpec('turn_left', hs.agent.ActuationSpec(amount=10.)),
                'turn_right': hs.agent.ActionSpec('turn_right', hs.agent.ActuationSpec(amount=10.)),
            }
            configs.append(agent)
        self.sim = hs.Simulator(hs.Configuration(cfg, configs))
        if not self.sim.pathfinder.load_nav_mesh(str(self.navmesh)):
            raise ValueError('failed to load collision navmesh')
        episode_seed = int(self.current_scene_assignment.get('reset_seed',
            int(np.random.SeedSequence(
                [int(self.seed), self.episode_index_offset+self.episode_count]).generate_state(1)[0])))
        self.semantic_seed = int(self.current_scene_assignment.get('semantic_seed', episode_seed))
        self.interaction_failure_seed = int(self.current_scene_assignment.get(
            'interaction_failure_seed', episode_seed))
        self.interaction_failure_rng = np.random.default_rng(np.random.SeedSequence(
            [self.interaction_failure_seed, 0xC3FA17]))
        self.sim.pathfinder.seed(episode_seed)
        self.episode_count += 1
        self.episode_seed = episode_seed
        self.episode_id = getattr(self, 'frozen_reset_id', None) or f'habitat-observed:{uuid.uuid4().hex}'
        self.tick = self.segment = 0
        self._open_contacts = {}
        self._nav_contacts = {}
        self._nav_goals = {}
        self._restored_tasks = []
        if getattr(self,'nsr_stress',None) is not None: self.nsr_stress.reset()
        self.only_hold_streak = 0
        self.agents = {r: self.sim.initialize_agent(i) for i,r in enumerate(self.robots)}
        spawn_clearance = _navmesh_extra_clearance(
            self.sim.pathfinder,ROBOT_PROFILES['g1']['radius_m'])
        search_targets = [t for t in self.skill_target_specs
                          if t.get('kind')=='object' and 'facility' not in t]
        if self.spawn_center_xyz is None and search_targets:
            start,self.spawn_resolution_distance_m = _task_search_spawn(
                self.sim.pathfinder,search_targets,episode_seed,spawn_clearance)
        elif self.spawn_center_xyz is None:
            start,self.spawn_resolution_distance_m = _exploration_spawn(self.sim.pathfinder,spawn_clearance)
        else:
            start,self.spawn_resolution_distance_m = _task_near_spawn(
                self.sim.pathfinder,self.spawn_center_xyz)
        radius = spawn_clearance
        if radius>0 and self.sim.pathfinder.distance_to_closest_obstacle(start,radius) < radius-.01:
            start = _same_floor_spawn(self.sim.pathfinder,start,float(start[1]),[],0,
                                     episode_seed,required_clearance_m=radius,
                                     required_island=self.sim.pathfinder.get_island(start))
            if self.spawn_center_xyz is not None:
                self.spawn_resolution_distance_m = float(np.linalg.norm(start-self.spawn_center_xyz))
        self.floor_y = float(start[1])
        self.robot_floor_y = {robot:self.floor_y for robot in self.robots}
        self.robot_floor_id = {robot:0 for robot in self.robots}
        # Scene geometry is used only for reset and low-level collision checks.
        # Never export its bounds, floor samples or PathFinder routes to policy.
        spawned = []
        for i, (robot, agent) in enumerate(self.agents.items()):
            state = agent.get_state()
            point = (start.copy() if i == 0 else _same_floor_spawn(
                self.sim.pathfinder,start,self.floor_y,spawned,i,episode_seed,
                required_clearance_m=_navmesh_extra_clearance(
                    self.sim.pathfinder,ROBOT_PROFILES[robot]['radius_m']),
                required_island=self.sim.pathfinder.get_island(start)))
            spawned.append(point)
            state.position = point
            agent.set_state(state)
            radius = float(configs[i].radius)
            def filter_move(a, b, radius=radius, robot=robot):
                target = self.sim.pathfinder.try_step(a, b)
                # Some delivered navmeshes place the initial snapped pose up
                # to 0.15 m above the following try_step surface. Use the same
                # audited same-floor tolerance as spawn/portal validation so a
                # floating-point boundary cannot reject every planar move.
                if abs(float(target[1])-self.robot_floor_y[robot]) > _MAX_PLANAR_FLOOR_DEVIATION_M:
                    return a
                if self._closed_door_blocks(a,target,radius):
                    return a
                extra = _navmesh_extra_clearance(self.sim.pathfinder,radius)
                if extra>0 and self.sim.pathfinder.distance_to_closest_obstacle(target,extra)<extra-.01:
                    return a
                return target
            agent.controls.move_filter_fn = filter_move
        half = self.map_cells * self.resolution / 2
        self.producer = DeliveredRgbdBeliefProducer(
            origin_xy=(float(start[0])-half,float(start[2])-half),
            shape=(self.map_cells,self.map_cells), resolution_m=self.resolution,
            pixel_stride=self.rgbd_pixel_stride)
        self.floor_producers = {0:self.producer}
        self.battery_wh = {r: 100. for r in self.robots}
        self.skills = HighLevelSkillExecutor(self.skill_target_specs)
        self.actual_spawn_center_xyz = [float(v) for v in start]
        self.robot_spawns_xyz = {robot: [float(v) for v in agent.get_state().position]
                                 for robot, agent in self.agents.items()}
        self.semantic_sensor.reset(self.semantic_seed)
        task_ir_pipeline = None if self.taskir is None else _CompiledTaskIR(self.instruction,self.taskir)
        self.runtime = ObservedDecisionBuilder(self.instruction, {
            robot:PerceptionCapability(True,robot=='g1',robot=='g1',
                manip_reach=ROBOT_PROFILES[robot]['continuous_capability'][4],
                skill_profile=executor_skill_profile(robot),
                roles=frozenset({'executor'}),
                continuous_capability=ROBOT_PROFILES[robot]['continuous_capability'],
                sensor_profile=(128.,96.,90.,float(1./self.dt)))
            for robot in self.robots},task_ir_pipeline=task_ir_pipeline,
            max_plan_actions=self.max_plan_actions,
            max_atoms_per_robot=self.max_atoms_per_robot,
            adaptive_history=self.adaptive_history,
            history_budget_min=self.history_budget_min,
            history_budget_max=self.history_budget_max)
        self.task_order = TaskOrderTracker(
            self.runtime.parse_result.mission,
            self.runtime.parse_result.requirement)
        navigable_area = float(self.sim.pathfinder.navigable_area)
        if not np.isfinite(navigable_area) or navigable_area <= 0:
            raise ValueError('loaded NavMesh must report positive navigable area')
        # The configured scale is a lower bound for tiny assets. For ordinary
        # scenes the actual NavMesh area is the privileged reward denominator;
        # it is never exported as a policy observation.
        self.reward_scales['coverage_m2'] = max(
            self.coverage_scale_min_m2, navigable_area)
        facilities = tuple(self.skills.facilities.values())
        if facilities:
            floor_levels = facilities[0]['floor_levels_m']
            if any(row['floor_levels_m'] != floor_levels for row in facilities[1:]):
                raise ValueError('one episode cannot mix incompatible floor systems')
            self.coverage_floor_support = _navmesh_floor_support(
                self.sim.pathfinder,floor_levels,self.resolution,
                facilities[0]['portal_xz'])

        else:
            self.coverage_floor_support = _navmesh_floor_support(
                self.sim.pathfinder,(self.floor_y,),self.resolution,
                (float(start[0]),float(start[2])))
        self.coverage_grid_origin = np.asarray(self.sim.pathfinder.get_bounds()[0])[[0,2]]
        self.coverage_floor_denominators_m2 = {
            floor:len(cells)*self.resolution**2
            for floor,cells in self.coverage_floor_support.items()}
        self.coverage_target_denominator_m2 = sum(self.coverage_floor_denominators_m2.values())
        # Normalize secondary costs by the complete episode budget. Their
        # cumulative magnitude stays stable when the horizon changes, while
        # decision_step explicitly rewards fewer high-level decisions.
        duration_budget = self.episode_segments*self.segment_ticks*self.dt
        self.reward_scales['decision_step'] = float(self.episode_segments)
        self.reward_scales['time_s'] = max(self.time_scale_min_s,duration_budget)
        self.reward_scales['collision_count'] = max(
            self.collision_scale_min_count,
            self.collision_scale_min_count*self.episode_segments)
        self.reward_scales['energy_wh'] = max(
            self.energy_scale_min_wh,
            self.energy_scale_min_wh*self.episode_segments)
        self.reward_scales['communication_disconnect_ratio'] = float(
            self.episode_segments)
        self.covered_cells = set()
        self.floor_coverage_area_m2 = {}
        self.capture()
        boundary,decision = self.observe()
        self.covered_cells = self._coverage_cells(boundary)
        self.coverage_area_m2 = len(self.covered_cells)*self.resolution**2
        for floor,_,_ in self.covered_cells:
            self.floor_coverage_area_m2[floor] = (
                self.floor_coverage_area_m2.get(floor,0.)+self.resolution**2)
        self.coverage_potential = _coverage_utility(
            self.coverage_area_m2,self.reward_scales['coverage_m2'])
        return boundary,decision

    def _closed_door_blocks(self, start, end, radius):
        """Apply a task-level gate where the static NavMesh cannot encode a door."""
        skills = getattr(self, 'skills', None)
        if skills is None:
            return False
        axes = {'x':0,'y':1,'z':2}
        start,end = np.asarray(start,dtype=float),np.asarray(end,dtype=float)
        for target in skills.targets.values():
            physical = target.get('physical',{})
            axis_name = str(physical.get('gate_axis',''))
            span_name = str(physical.get('gate_span_axis',''))
            if target.get('kind') != 'door' or target.get('opened'):
                continue
            if axis_name not in axes or span_name not in axes:
                continue
            axis,span_axis = axes[axis_name],axes[span_name]
            coordinate = float(physical['gate_coordinate'])
            low,high = map(float,physical['gate_span'])
            delta = float(end[axis]-start[axis])
            if abs(delta) < 1e-9:
                continue
            fraction = (coordinate-float(start[axis]))/delta
            if not 0. <= fraction <= 1.:
                continue
            crossing = float(start[span_axis] + fraction*(end[span_axis]-start[span_axis]))
            if low-float(radius) <= crossing <= high+float(radius):
                return True
        return False

    def capture(self):
        time = (self.tick + 1) * self.dt
        for i, (robot, agent) in enumerate(self.agents.items()):
            position = np.asarray(agent.get_state().position, dtype=float)
            if (not np.isfinite(position).all() or
                    abs(float(position[1]) - self.robot_floor_y[robot]) >
                    _MAX_PLANAR_FLOOR_DEVIATION_M):
                raise ValueError(
                    f'{robot} pose is off its declared floor; a portal skill is required')
            sensors = self.sim.get_sensor_observations(i)
            transform = np.asarray(agent._sensors[f'{robot}_depth'].node.absolute_transformation(), dtype=float)
            self.producer.ingest(robot_id=robot, frame_id=f'{self.episode_id}:{robot}:{self.tick}',
                rgb=np.asarray(sensors[f'{robot}_rgb'][...,:3], np.uint8),
                depth=np.asarray(sensors[f'{robot}_depth'], np.float32),
                world_from_camera=transform, floor_y_m=self.robot_floor_y[robot],
                capture_time=time, arrival_time=time, ready_time=time,
                delivery_time=time, information_cutoff=time)

    def observe(self):
        cutoff = (self.tick + 1)*self.dt
        rows = []
        positions = {}
        for robot, agent in self.agents.items():
            p = agent.get_state().position
            positions[robot] = tuple(map(float,p))
            rows.append((robot,robot,float(p[0]),float(p[2]),self.battery_wh[robot],True))
        self.skills.update_robot_state(positions)
        semantic_rows,_ = self.semantic_sensor.observe(
            self.skills.targets,positions,segment=self.segment,capture_time=cutoff)
        reducer = self.runtime.cycle.reducer.state
        query_generation = (reducer.query_set_generation if reducer.current_query_ids
                            else reducer.query_set_generation + 1)
        detected_tracks = []
        for semantic in semantic_rows:
            detected_tracks.append(GlobalSemanticTrack(
                global_track_id=semantic['global_track_id'],
                track_version=semantic['track_version'],
                canonical_label=semantic['canonical_label'],
                pose_xy=semantic['pose_xy'],confidence=semantic['confidence'],
                status=semantic['status'],
                first_capture_time=semantic['first_capture_time'],
                last_capture_time=semantic['last_capture_time'],
                evidence_refs=semantic['evidence_refs'],
                observer_ids=semantic['observer_ids']))
        # The proximity teacher must not reveal a target through an occluder or
        # outside the delivered navigation belief. Keep such detections inside
        # the teacher until RGB-D occupancy contains a legal approach route;
        # world-state can then continue frontier search instead of deadlocking on an
        # associated static goal with no executable route.
        tracks = [track for track in detected_tracks
                  if self._track_has_delivered_route(track,positions)]
        # Freeze the noisy, delivered target pose for this decision. Contact
        # recovery may use it, but must never steer toward simulator truth.
        self.delivered_track_xy = {
            track.global_track_id: tuple(map(float,track.pose_xy))
            for track in tracks}
        for track in tracks:
            if track.status in {'CONFIRMED','ATTACHED'} and track.observer_ids:
                target = self.skills.internal_target(track.global_track_id)
                if not target['observed']:
                    self.skills.admit_observed(
                        track.global_track_id,track.observer_ids)
        self._admit_perception_completions(tracks)
        # Coverage uses only the delivered map and previously credited cells.
        # Record it before building the next menu so dependent tasks become
        # legal at the next actual decision boundary.
        visible_coverage = getattr(self, 'covered_cells', set()) | self._current_coverage_cells()
        visible_floor_area = {}
        for floor, _, _ in visible_coverage:
            visible_floor_area[floor] = (
                visible_floor_area.get(floor, 0.) + self.resolution**2)
        for task in self.runtime.parse_result.mission.subtasks:
            if (task.task_type == 'coverage'
                    and self._coverage_task_done(task, visible_floor_area)
                    and task.task_id not in self.task_order.completed_task_ids):
                self.task_order.admit_coverage(task.task_id)
        associations = []
        for query in self.runtime.parse_result.requirement.semantic_queries:
            if reducer.query_status.get(query.query_id) in {'DONE','CANCELLED','FAILED'}:
                continue
            for track in tracks:
                if (track.status == 'CONFIRMED'
                        and track.canonical_label == query.canonical_label):
                    associations.append(TrackQueryAssociation(
                        query_id=query.query_id,query_set_generation=query_generation,
                        search_epoch=reducer.search_epoch,
                        perception_route_generation=reducer.perception_route_generation,
                        query_prompt_sha256=self.runtime.parse_result.requirement.query_prompt_sha256,
                        global_track_id=track.global_track_id,association_status='CONFIRMED'))
        readiness = {query.query_id:True
                     for query in self.runtime.parse_result.requirement.semantic_queries}
        pair_links = _distance_radio_evidence(
            positions,self.communication_range_m,cutoff)
        policy = self.producer.policy_input(information_cutoff=cutoff, robot_rows=rows,
            capability_route_ready=readiness,tracks=tracks,associations=associations,
            semantic_revision=self.segment,pair_link_evidence=pair_links)
        policy['provenance']['semantic_evidence_source'] = self.semantic_sensor.schema_version
        policy['provenance']['semantic_training_teacher'] = True
        policy['provenance']['semantic_direct_annotation_pose_exposed'] = False
        policy['provenance']['semantic_noise'] = self.semantic_noise.canonical()
        policy['delivered_watermarks'] = {r:self.segment for r in self.robots}
        # Fixed-duration macros stop at the boundary. Never inherit the unused
        # Q8 scorer's proposed incumbent as though Dreamer had executed it.
        policy['incumbent_controls'] = tuple(PlanControl(r, RequestArm.HOLD) for r in self.robots)
        kw = {k:v for k,v in policy.items() if k not in ('schema_version','provenance','route_facts_by_binding')}
        self.decision = self.runtime.decide(
            **kw,
            # If the regular menu ran out, retry small delivered frontier
            # clusters without relaxing robot, obstacle or task requirements.
            frontier_min_cluster_size=(1 if self.d1_repair and self.only_hold_streak
                                       else self.frontier_min_cluster_size),
            completed_task_ids=self.task_order.completed_task_ids,
            static_hints=tuple(self.skill_target_specs),
            route_facts_builder=GateAwareRouteFactsBuilder(
            collect_blockage_certificates=self.emit_m2_evidence,
            door_targets=lambda: self.skills.targets.values(),
            required_clearance_m_by_robot={r:ROBOT_PROFILES[r]['radius_m'] for r in self.robots},
            frontier_goal_tolerance_m=.6,
            # Route planning and task-level skill reach both use X/Z distance.
            # The 0.8 m arrival tolerance leaves margin below G1's 1.3 m
            # interaction radius for map and pose error; target height is not
            # an interaction precondition. Floor/portal gates remain separate.
            static_goal_tolerance_m_by_robot={
                r:self.navigation_goal_tolerance_m
                for r in self.robots}))
        # Inventory/facility predicates remain hard legality gates beside the
        # static embodiment mask. Navigation to a confirmed target is encoded
        # in the binding route and the atomic effect is committed on arrival.
        decision_routes = {
            (row.robot_id,row.binding_id):row.route
            for row in self.decision.planning_snapshot.robot_binding_routes}
        active_checks = []
        def admissible(control):
            checks = self.skills.admissibility_checks(
                control.robot_id, control.arm, control.target_id)
            active_checks.extend(dict(row, robot_id=control.robot_id) for row in checks)
            if not all(row['passed'] for row in checks):
                return False
            if control.arm is not RequestArm.PRESS or not control.target_id:
                return True
            target = self.skills.internal_target(control.target_id)
            threshold = float(target.get('minimum_departure_coverage_pct',0.))
            if target.get('facility_action') != 'SELECT' or threshold <= 0:
                coverage_ready = True
            else:
                current_floor = self.robot_floor_id[control.robot_id]
                visible = getattr(self,'covered_cells',set()) | self._current_coverage_cells()
                area = sum(1 for floor,_,_ in visible if floor == current_floor)*self.resolution**2
                denominator = self.coverage_floor_denominators_m2[current_floor]
                coverage_ready = 100.*area/denominator >= threshold
            active_checks.append(check('departure_coverage', coverage_ready,
                robot_id=control.robot_id, target_id=control.target_id,
                threshold_pct=threshold,
                measured_pct=(100.*area/denominator
                              if target.get('facility_action') == 'SELECT' and threshold > 0
                              else None)))
            if target.get('facility_action') != 'SELECT' or not coverage_ready:
                return coverage_ready
            facility = self.skills.facilities[target['facility_id']]
            # SELECT is one team-level macro: every required passenger must
            # have an observed, clearance-valid route to the boarding anchor.
            passenger_routes = {
                robot: bool(decision_routes.get((robot,control.binding_id),None)
                            and decision_routes[(robot,control.binding_id)].world_waypoints_xy)
                for robot in facility['required_occupants']}
            active_checks.append(check('passenger_boarding_routes', all(passenger_routes.values()),
                                       robot_id=control.robot_id, target_id=control.target_id,
                                       passenger_routes=passenger_routes))
            return all(
                bool(decision_routes.get((robot,control.binding_id),None)
                     and decision_routes[(robot,control.binding_id)].world_waypoints_xy)
                for robot in facility['required_occupants'])
        def plan_admissible(plan):
            if not all(admissible(control) for control in plan.controls):
                return False
            controls = {control.robot_id:control for control in plan.controls}
            for control in plan.controls:
                if control.arm is not RequestArm.PRESS or not control.target_id:
                    continue
                target = self.skills.internal_target(control.target_id)
                if target.get('facility_action') != 'SELECT':
                    continue
                facility = self.skills.facilities[target['facility_id']]
                passenger_hold = not any(robot != control.robot_id
                       and controls[robot].arm is not RequestArm.HOLD
                       for robot in facility['required_occupants'])
                active_checks.append(check('passenger_joint_controls', passenger_hold,
                    requester=control.robot_id,
                    controls={robot: controls[robot].arm.value
                              for robot in facility['required_occupants']}))
                if not passenger_hold:
                    return False
            return True
        evidence = []
        def admit(plan):
            active_checks.clear()
            admitted = plan_admissible(plan)
            row = admission_record(plan, active_checks)
            if row['admitted'] != admitted:
                raise AssertionError('admission evidence disagrees with hard gate')
            evidence.append(row)
            return admitted
        proposed = self.decision.plan_menu
        menu = [plan for plan in proposed if admit(plan)]
        # Keep the original frozen initial observation byte-for-byte.
        if self.d1_repair and self.segment > 0:
            from c3_d1_repair import restore_task_atoms
            menu, self._restored_tasks = restore_task_atoms(
                self.decision.planning_snapshot, proposed, menu, self.max_plan_actions, admit)
        menu = tuple(menu)
        if not menu:
            raise ValueError('skill-state legality removed every joint plan')
        self.decision = replace(self.decision,plan_menu=menu,
                                action_table_sha256=explicit_plan_menu_digest(menu),
                                admission_evidence=tuple(evidence))
        self.boundary = build_observed_boundary(policy, self.decision,
            self.producer.delivered_rgbd(information_cutoff=cutoff), episode_id=self.episode_id,
            skill_state=self.skills.policy_state(),typed_semantics=[dict(
                target_id=row['global_track_id'],kind=row['target_kind'],
                track_version=row['track_version'],capture_time=row['last_capture_time'],
                evidence_refs=row['evidence_refs']) for row in semantic_rows
                if row['global_track_id'] in {t.global_track_id for t in tracks}
                and row['status'] in ('CONFIRMED','ATTACHED')] if self.emit_m2_evidence else None)
        if getattr(self, 'nsr_enabled', False):
            from graph_scorer.c3.planning.feasibility_contract import Boundary
            from graph_scorer.c3.world_model.nsr_delivered import delivered_frame
            snapshot = self.decision.planning_snapshot
            nsr_boundary = Boundary(self.episode_id,self.segment,
                                    snapshot.snapshot_id,snapshot.revision)
            declarations = {}
            for robot,capability in self.runtime.perception_capabilities.items():
                declarations[robot] = dict(
                    navigation_supported=True,
                    skill_profile=sorted(capability.skill_profile),
                    capability_values=dict(roles=sorted(capability.roles),
                        supports_open_vocab_instance=capability.supports_open_vocab_instance,
                        supports_dual_arm_grasp=capability.supports_dual_arm_grasp,
                        manip_reach=capability.manip_reach))
            # All three agents were initialized in reset and are alive in the
            # delivered telemetry rows. No dataclass default is used as proof.
            self.nsr_frame = delivered_frame(snapshot,nsr_boundary,
                robot_ids=self.robots,
                telemetry={row[0]:dict(alive=row[5]) for row in rows},
                robot_manifest=declarations,
                compiler_receipt=dict(boundary=nsr_boundary,
                    mission=self.runtime.parse_result.mission,
                    completed_task_ids=sorted(self.task_order.completed_task_ids)),
                delivered_tracks=[row for row in semantic_rows
                                  if row['global_track_id'] in self.delivered_track_xy],
                skill_state=self.boundary.metadata['skill_state'],
                information_cutoff=cutoff,
                route_receipt=dict(boundary=nsr_boundary,
                    contract_version=snapshot.route_contract_version,
                    routes=snapshot.robot_binding_routes,
                    map_evidence_id=self.decision.cycle_result['map_evidence'].map_evidence_id,
                    map_revision=self.decision.cycle_result['map_evidence'].revision))
        return self.boundary, self.decision

    def observed_teacher_plan(self, *, seed, step):
        """Choose the next task-progress plan from the delivered action menu.

        The task identities, predecessor state, and complete plan menu are all
        present in the observed graph/boundary.  This helper reads the same
        delivered decision state directly so offline demonstration collection
        does not have to reverse engineer public IDs from padded tensors.
        """
        if self.decision is None:
            raise ValueError('teacher requires an observed decision boundary')
        bindings = {row.binding_id: row for row in
                    self.decision.planning_snapshot.bindings}
        completed = self.task_order.completed_task_ids
        task_position = {task.task_id: index for index, task in enumerate(
            self.runtime.parse_result.mission.subtasks)}

        plan_tasks = []
        for plan in self.decision.plan_menu:
            tasks = set()
            for control in plan.controls:
                binding = bindings.get(control.binding_id)
                task_id = getattr(binding, 'source_task_id', '')
                if (task_id and task_id not in completed
                        and self.task_order.ready(task_id)):
                    tasks.add(task_id)
            plan_tasks.append(tasks)
        available = set().union(*plan_tasks) if plan_tasks else set()
        target_task = min(available, key=task_position.__getitem__) if available else None

        if target_task is not None:
            choices = [index for index, tasks in enumerate(plan_tasks)
                       if target_task in tasks]
        else:
            choices = list(range(len(self.decision.plan_menu)))
        if not choices:
            raise ValueError('teacher received no observed legal plan')

        def utility(index):
            controls = self.decision.plan_menu[index].controls
            desired = sum(
                getattr(bindings.get(control.binding_id), 'source_task_id', '')
                == target_task for control in controls) if target_task else 0
            frontier = sum(control.arm is RequestArm.ASSIGN_FRONTIER
                           for control in controls)
            other_interaction = sum(
                control.arm in INTERACTION_REQUEST_ARMS
                and getattr(bindings.get(control.binding_id), 'source_task_id', '')
                    != target_task for control in controls)
            moving = sum(control.arm not in (RequestArm.HOLD, RequestArm.KEEP)
                         for control in controls)
            return desired, frontier, moving, -other_interaction

        best_utility = max(map(utility, choices))
        choices = [index for index in choices if utility(index) == best_utility]
        # Plan IDs are content hashes. Hashing the caller's explicit tie seed,
        # step, and plan ID makes the result stable across Python/NumPy builds.
        return min(choices, key=lambda index: hashlib.sha256(
            f'{int(seed)}|{int(step)}|{self.decision.plan_menu[index].plan_id}'.encode()
        ).digest())

    def _current_coverage_cells(self):
        """Return global floor-aware keys from the current delivered map."""
        floors = set(self.robot_floor_id.values())
        if len(floors) != 1:
            raise ValueError('one floor-local occupancy tensor cannot cover a split-floor team')
        floor = next(iter(floors))
        free = self.producer.grid == 0
        rows,columns = np.nonzero(free)
        origin = self.producer.origin_xy
        # Count exactly the same reachable raster cells as the denominator.
        # The delivered map may have a different origin; projecting its cells
        # to this reward-only support also prevents duplicate shifted cells.
        result = set()
        support = self.coverage_floor_support[floor]
        for row,column in zip(rows,columns):
            center = np.asarray([origin[0]+(column+.5)*self.resolution,
                                 origin[1]+(row+.5)*self.resolution])
            c,r = np.floor((center-self.coverage_grid_origin)/self.resolution).astype(int)
            if (int(r),int(c)) in support:
                result.add((int(floor),int(r),int(c)))
        return result

    def _coverage_cells(self, boundary):
        expected = boundary.tensors['occupancy'] == 0
        if not np.array_equal(expected,self.producer.grid == 0):
            raise ValueError('coverage boundary differs from delivered occupancy')
        return self._current_coverage_cells()

    def _coverage_task_done(self, task, floor_area):
        if task.task_type != 'coverage':
            raise ValueError('coverage completion requires a coverage task')
        floors = (tuple(self.coverage_floor_denominators_m2) if task.floor is None
                  else (int(task.floor),))
        return all(100.*floor_area.get(floor,0.)/
                   self.coverage_floor_denominators_m2[floor]
                   >= float(task.coverage_target_pct) for floor in floors)

    def _only_hold_dead_end(self, decision, task_done):
        actionable = any(
            any(control.arm != RequestArm.HOLD for control in plan.controls)
            for plan in decision.plan_menu)
        self.only_hold_streak = (0 if task_done or actionable
                                 else self.only_hold_streak + 1)
        return self.only_hold_streak >= _MAX_ONLY_HOLD_MENUS

    def _track_has_delivered_route(self, track, positions):
        """Materialize a static goal only after delivered occupancy can reach it."""
        target = self.skills.internal_target(track.global_track_id)
        point = np.asarray(target['position_xyz'],dtype=float)
        tolerance = {robot:self.navigation_goal_tolerance_m
                     for robot in self.robots}
        for robot,position in positions.items():
            if abs(float(position[1])-float(point[1])) > 1.5:
                continue
            route = build_delivered_astar_route(
                self.producer.grid,start_xy=(position[0],position[2]),
                goal_xy=track.pose_xy,origin_xy=self.producer.origin_xy,
                resolution_m=self.producer.resolution_m,
                required_clearance_m=ROBOT_PROFILES[robot]['radius_m'],
                map_evidence_id=f'route-readiness:{self.producer.map_revision}',
                map_revision=self.producer.map_revision,robot_id=robot,
                binding_id=f'route-readiness:{track.global_track_id}',
                goal_tolerance_m=tolerance[robot])
            if route.world_waypoints_xy:
                return True
        return False

    def _admit_perception_completions(self, tracks):
        """Complete perception-only TaskIR goals from confirmed observations."""
        reducer = self.runtime.cycle.reducer
        status = reducer.state.query_status
        queries = tuple(self.runtime.parse_result.requirement.semantic_queries)
        for query in queries:
            if (status.get(query.query_id) != 'ACTIVE'
                    or query.operation not in {'locate', 'identify', 'verify', 'inspect'}
                    or not self.task_order.ready(query.source_task_id)):
                continue
            matches = [track for track in tracks
                       if (track.status == 'CONFIRMED'
                           and track.canonical_label == query.canonical_label)]
            if not matches:
                continue
            if any(self._completion_robot_reached(track) for track in matches):
                reducer.admit_done(query.query_id)
                self.task_order.admit_query(query.query_id, status)

    def _completion_robot_reached(self, track):
        """Enforce optional cross-robot task completion without exposing it."""
        target = self.skills.internal_target(track.global_track_id)
        robot_id = target.get('completion_robot_id', '')
        if not robot_id:
            return True
        position = self._team_positions().get(robot_id)
        if position is None:
            return False
        point = np.asarray(target['position_xyz'],dtype=float)
        robot = np.asarray(position,dtype=float)
        radius = float(target['completion_radius_m'])
        return (abs(float(robot[1]-point[1])) <= max(1.5,radius)
                and np.linalg.norm(robot[[0,2]]-point[[0,2]]) <= radius)

    def _team_positions(self):
        return {robot:tuple(map(float,agent.get_state().position))
                for robot,agent in self.agents.items()}

    def _apply_door_articulation(self, target_id, opened):
        """Mirror a high-level OPEN/CLOSE effect to the loaded ReplicaCAD AO."""
        target = self.skills.internal_target(target_id)
        physical = target.get('physical', {})
        template = str(physical.get('articulated_template', '')).strip()
        if not template:
            return dict(source='semantic_facility_state', articulated=False)
        manager = self.sim.get_articulated_object_manager()
        candidates = manager.get_objects_by_handle_substring(template)
        objects = list(candidates.values()) if isinstance(candidates,dict) else list(candidates)
        if len(objects) != 1:
            raise ValueError(f'expected one articulated {template}, found {len(objects)}')
        obj = objects[0]
        positions = np.asarray(obj.joint_positions,dtype=float).copy()
        if not len(positions):
            raise ValueError(f'articulated {template} has no writable joint')
        offset = int(physical.get('joint_position_offset',0))
        if offset not in range(len(positions)):
            raise ValueError(f'articulated {template} joint offset is invalid')
        before = float(positions[offset])
        requested = physical.get('open_joint_position' if opened else
                                 'closed_joint_position')
        if requested is None:
            limits = np.asarray(obj.joint_position_limits,dtype=float)
            if limits.shape != (2,len(positions)):
                raise ValueError(f'articulated {template} joint limits are invalid')
            requested = limits[0,offset] if opened else limits[1,offset]
        positions[offset] = float(requested)
        try:
            obj.joint_positions = positions
            after = float(np.asarray(obj.joint_positions,dtype=float)[offset])
            if abs(after-before) < .05:
                raise ValueError(f'articulated {template} did not change door state')
        except BaseException:
            positions[offset] = before
            obj.joint_positions = positions
            raise
        return dict(source='habitat_articulated_object',articulated=True,
                    template=template,joint_offset=offset,
                    joint_before=before,joint_after=after)

    def _apply_elevator_transition(self, receipt, traces):
        moved = tuple(receipt.get('moved_robots',()))
        if not moved:
            return
        departure_floors = {self.robot_floor_id[robot] for robot in moved}
        if len(departure_floors) != 1:
            raise ValueError('shared elevator transition requires one departure floor')
        departure_floor = next(iter(departure_floors))
        facility = self.skills.facilities[str(receipt['facility_id'])]
        floor = int(receipt['arrival_floor'])
        level = float(facility['floor_levels_m'][floor])
        portal = facility['portal_xz']
        destinations = {}
        for index,robot in enumerate(moved):
            proposal = np.asarray([
                portal[0]+(index-(len(moved)-1)/2.)*.45,level,portal[1]],dtype=float)
            point = np.asarray(self.sim.pathfinder.snap_point(proposal),dtype=float)
            if not np.isfinite(point).all() or abs(float(point[1])-level) > .35:
                raise ValueError(f'elevator arrival portal is not navigable for {robot}')
            destinations[robot] = point
        # Validate every arrival before mutating any agent, so a failed cabin
        # transfer cannot strand only part of the team on another floor.
        for robot,point in destinations.items():
            state = self.agents[robot].get_state()
            state.position = point
            self.agents[robot].set_state(state)
            self.robot_floor_y[robot] = level
            self.robot_floor_id[robot] = floor
            traces[robot].append(point.tolist())
        self.skills.update_robot_state(self._team_positions())
        # Occupancy is floor-local. Preserve each delivered RGB-D belief so a
        # return trip can reuse observed routes without overlaying equal X/Z
        # cells from different floors. Executed history and BFS topology retain
        # the cross-floor connection itself.
        self.floor_producers[departure_floor] = self.producer
        if floor not in self.floor_producers:
            half = self.map_cells * self.resolution / 2
            self.floor_producers[floor] = DeliveredRgbdBeliefProducer(
                origin_xy=(float(portal[0])-half,float(portal[1])-half),
                shape=(self.map_cells,self.map_cells), resolution_m=self.resolution,
                pixel_stride=self.rgbd_pixel_stride)
        self.producer = self.floor_producers[floor]
        self.producer.map_revision = max(
            row.map_revision for row in self.floor_producers.values())+1
        # The next decision must receive post-arrival RGB-D, not the last frame
        # captured on the departure floor.
        self.capture()

    def _boarding_path(self, control, passenger, path, facility):
        """Approach the delivered SELECT anchor, not a shared exact waypoint.

        Stay on the admitted polyline. Arrival is independently checked by
        the facility and by the operator's actual button reach at execution.
        """
        anchor = self.delivered_track_xy.get(control.target_id)
        if anchor is None:
            return path
        robot = passenger.robot_id
        radius = float(facility['boarding_radius_m'])
        if robot == control.robot_id:
            radius = min(radius, float(ROBOT_PROFILES[robot]['continuous_capability'][4]))
        # Leave room for noisy localization. Never enlarge the skill radius.
        tolerance = max(0., min(1.5, radius - .2))
        # Only shorten the final contiguous approach. A nearby point on
        # the far side of a wall can still require a long delivered detour.
        index = len(path)
        while index and math.dist(path[index-1],anchor) <= tolerance:
            index -= 1
        here = self.agents[robot].get_state().position
        if index == 0 and math.dist((here[0],here[2]),anchor) <= tolerance:
            return [(float(here[0]),float(here[2]))]
        return path[:index+1]

    def _boarding_shortfall(self, robot, facility):
        """Only forgive a terminal grid miss at a clear, connected entrance.

        The projected portal is a collision probe only. Never use it as a pose,
        a planning target or an observation. Full team checks still follow.
        """
        detail = self.route_execution_details[robot]
        if (detail.get('last_block_reason') not in
                ('endpoint_shortfall', 'floor_or_navmesh', 'navmesh_step_shortfall')
                or not 0 <= detail.get('endpoint_gap_m', math.inf) <= .35):
            return False
        xyz = np.asarray(self.agents[robot].get_state().position, dtype=float)
        floor = facility['current_floor']
        level = facility['floor_levels_m'][floor]
        if (self.robot_floor_id[robot] != floor or not np.isfinite(xyz).all()
                or abs(xyz[1]-level) > .35):
            return False
        x,z = facility['portal_xz']
        portal = np.array([x,level,z])
        radius = ROBOT_PROFILES[robot]['radius_m']
        pf = self.sim.pathfinder
        if (math.dist(xyz[[0,2]], (x,z)) > facility['boarding_radius_m']
                or self._closed_door_blocks(xyz,portal,radius)
                or not pf.is_navigable(xyz)):
            return False
        extra = _navmesh_extra_clearance(pf,radius)
        if extra > 0 and pf.distance_to_closest_obstacle(xyz,extra) < extra-.01:
            return False
        entrance = np.asarray(pf.snap_point(portal),dtype=float)
        if (not np.isfinite(entrance).all() or abs(entrance[1]-level) > .35
                or math.dist(entrance[[0,2]],(x,z)) > facility['boarding_radius_m']
                or self._closed_door_blocks(xyz,entrance,radius)):
            return False
        reached = np.asarray(pf.try_step(xyz,entrance),dtype=float)
        return bool(np.linalg.norm(reached-entrance) <= .05)

    def _boarding_failure(self, target, operator):
        """Check actual passengers without moving them to privileged poses."""
        facility = self.skills.facilities[target['facility_id']]
        floor = int(facility['current_floor'])
        level = float(facility['floor_levels_m'][floor])
        portal = facility['portal_xz']
        center = np.asarray([portal[0],level,portal[1]], dtype=float)
        for robot in facility['required_occupants']:
            xyz = self.agents[robot].get_state().position
            if (self.robot_floor_id[robot] != floor or not np.isfinite(xyz).all()
                    or abs(float(xyz[1])-level) > .35):
                return robot, 'boarding_floor_mismatch'
            dist = min(math.dist((xyz[0],xyz[2]), facility[key])
                       for key in ('portal_xz','cabin_xz'))
            if dist > facility['boarding_radius_m']:
                return robot, 'outside_boarding_region'
            if self._closed_door_blocks(xyz, center, ROBOT_PROFILES[robot]['radius_m']):
                return robot, 'boarding_door_blocked'
        xyz = self.agents[operator].get_state().position
        if not self.skills.admissible(operator, RequestArm.PRESS, target['target_id'],robot_xyz=xyz):
            return operator, 'boarding_operator_precondition'
        return None

    def _stage_elevator_passengers(self, target, traces):
        """Commit the endpoint of a delivered team boarding macro."""
        facility = self.skills.facilities[target['facility_id']]
        floor = int(facility['current_floor'])
        level = float(facility['floor_levels_m'][floor])
        portal = facility['portal_xz']
        robots = tuple(facility['required_occupants'])
        staged = {}
        for index,robot in enumerate(robots):
            proposal = np.asarray([
                portal[0]+(index-(len(robots)-1)/2.)*.45,
                level,portal[1]],dtype=float)
            snapped = np.asarray(self.sim.pathfinder.snap_point(proposal),dtype=float)
            on_floor = np.isfinite(snapped).all() and abs(float(snapped[1])-level) <= .35
            repair = getattr(self, 'd1_repair', False)
            if repair and not on_floor:
                return False
            point = snapped if on_floor else proposal
            if self._closed_door_blocks(
                    self.agents[robot].get_state().position,point,
                    ROBOT_PROFILES[robot]['radius_m']):
                if repair:
                    return False
                raise ValueError(f'elevator boarding route is physically blocked for {robot}')
            staged[robot] = point
        # Check the entire boarding group before moving any passenger.
        for robot,point in staged.items():
            state = self.agents[robot].get_state()
            state.position = point
            self.agents[robot].set_state(state)
            self.robot_floor_y[robot] = level
            self.robot_floor_id[robot] = floor
            traces[robot].append(point.tolist())
            self.skills.sync_carried(robot,robot,point)
        self.skills.update_robot_state(self._team_positions())
        self.capture()
        return True

    @staticmethod
    def _advance_waypoint(agent, point, action, streak):
        """Count only consecutive forward contacts without measurable translation."""
        hit = bool(agent.act(action))
        if (hit and action == 'move_forward'
                and np.linalg.norm(agent.get_state().position - point) < 1e-4):
            return hit, streak + 1
        return hit, 0

    def _open_key(self, control):
        return (control.robot_id, self.robot_floor_id[control.robot_id], control.target_id)

    def _open_cell(self, xz):
        origin = self.producer.origin_xy
        resolution = self.producer.resolution_m
        return (math.floor((xz[1]-origin[1])/resolution),
                math.floor((xz[0]-origin[0])/resolution))

    def _remember_open_contact(self, control, sample, requested):
        height, width = self.producer.grid.shape
        cell = self._open_cell(sample[[0, 2]])
        if 0 <= cell[0] < height and 0 <= cell[1] < width:
            contacts = self._open_contacts.setdefault(self._open_key(control), {})
            exit_cell = self._open_cell(requested[[0, 2]])
            contacts[cell, exit_cell] = self.segment

    def _open_retry_path(self, control, path):
        """Try another delivered approach before locomotion, without changing admission."""
        robot = control.robot_id
        key = self._open_key(control)
        recent = {cell: when for cell, when in self._open_contacts.get(key, {}).items()
                  if self.segment - when <= _OPEN_CONTACT_TTL}
        if not recent:
            self._open_contacts.pop(key, None)
            return ()
        self._open_contacts[key] = recent
        start = np.asarray(self.agents[robot].get_state().position, dtype=float)
        here = self._open_cell(start[[0,2]])
        # A 5 cm contact sample can still fall in the starting cell.
        # Exclude the failed exit, never the robot's own position.
        avoid = {exit_cell if cell == here else cell for cell, exit_cell in recent}
        avoid.discard(here)
        if not avoid:
            return ()
        grid = self.producer.grid.copy()
        for bad in avoid:
            if (0 <= bad[0] < grid.shape[0] and 0 <= bad[1] < grid.shape[1]
                    and grid[bad] == 0):
                # A failed body-centre sample is not a wall. Exclude the
                # centre without inflating the robot radius a second time.
                grid[bad] = -1
        observed = self.delivered_track_xy.get(control.target_id)
        reach = float(ROBOT_PROFILES[robot]['continuous_capability'][4])
        goal = observed if observed is not None else path[-1]
        tolerance = max(0., min(1.15, reach-.15)) if observed is not None else .35
        return self._search_interaction_approach(
            grid, robot, start, goal, control.binding_id, tolerance)

    def _navigation_retry(self, control, path, *, start=None, blocked=None):
        # Spatial memory survives a changing frontier ID. Never change the
        # original destination, use a simulator route, or mark the map itself.
        robot = control.robot_id
        key = (robot, self.robot_floor_id[robot])
        recent = {xy: t for xy,t in self._nav_contacts.get(key,{}).items()
                  if 0 <= self.segment-t <= _OPEN_CONTACT_TTL}
        self._nav_contacts[key] = recent
        if not recent:
            return ()
        cells = {self._open_cell(xy) for xy in recent}
        if start is None:
            start = np.asarray(self.agents[robot].get_state().position,dtype=float)
        cells.discard(self._open_cell(start[[0,2]]))
        # A blocked endpoint may only be replaced within its original tolerance.
        if blocked is not None:
            if self._open_cell(blocked) not in cells:
                return ()
        elif not any(self._open_cell(p) in cells for p in path):
            return ()
        grid = self.producer.grid.copy()
        for r,c in cells:
            if 0<=r<grid.shape[0] and 0<=c<grid.shape[1] and grid[r,c]==0:
                grid[r,c] = -1
        alternate = self._search_interaction_approach(
            grid, robot, start, path[-1], control.binding_id, .15)
        if not alternate or np.linalg.norm(np.asarray(alternate[-1])-path[-1]) > .15:
            return ()
        return alternate

    def _delivered_interaction_detour(self, robot, start, goal_xz,
                                      blocked_xz, blocked_cells, binding_id,
                                      goal_tolerance_m):
        """Avoid a witnessed physical blockage using delivered cells only.

        The accepted plan still comes from the frozen delivered route. This is
        an execution-only correction after contact, never a policy-visible
        NavMesh route or a newly admitted plan.
        """
        grid = self.producer.grid.copy()
        origin = self.producer.origin_xy
        resolution = self.producer.resolution_m
        column = int(math.floor((float(blocked_xz[0])-origin[0])/resolution))
        row = int(math.floor((float(blocked_xz[1])-origin[1])/resolution))
        start_xy = (float(start[0]), float(start[2]))
        start_column = int(math.floor((start_xy[0]-origin[0])/resolution))
        start_row = int(math.floor((start_xy[1]-origin[1])/resolution))
        if (row, column) == (start_row, start_column):
            # A contact sample can fall inside the cell that contains the
            # current pose.  Marking that cell would block A* at its start and
            # make every retry fail.  The witnessed obstacle lies beyond the
            # sample along the attempted motion, so exclude the exit cell one
            # delivered-map resolution ahead instead.
            dx = float(blocked_xz[0])-start_xy[0]
            dz = float(blocked_xz[1])-start_xy[1]
            norm = math.hypot(dx, dz)
            if norm < 1e-9:
                # Degenerate sample at the pose; use the admitted goal
                # direction without compressing the exact vector to zero.
                dx = float(goal_xz[0])-start_xy[0]
                dz = float(goal_xz[1])-start_xy[1]
                norm = math.hypot(dx, dz)
            if norm < 1e-9:
                return ()
            ahead = (float(blocked_xz[0]) + resolution*dx/norm,
                     float(blocked_xz[1]) + resolution*dz/norm)
            column = int(math.floor((ahead[0]-origin[0])/resolution))
            row = int(math.floor((ahead[1]-origin[1])/resolution))
            if (row, column) == (start_row, start_column):
                return ()
        cell = (row,column)
        if (cell in blocked_cells or not 0 <= row < grid.shape[0]
                or not 0 <= column < grid.shape[1]):
            return ()
        blocked_cells.add(cell)
        for bad_row,bad_column in blocked_cells:
            grid[bad_row,bad_column] = 1
        return self._search_interaction_approach(
            grid, robot, start, goal_xz, binding_id, goal_tolerance_m)

    def _search_interaction_approach(self, grid, robot, start, goal_xz,
                                     binding_id, goal_tolerance_m):
        origin = self.producer.origin_xy
        resolution = self.producer.resolution_m
        # Prefer a closer approach when the delivered map permits one. A
        # wide tolerance alone can return the current pose immediately even
        # though a slightly longer free route would leave more margin for
        # semantic-pose noise and the true arm-reach check.
        tolerances = tuple(dict.fromkeys((min(.7,goal_tolerance_m),
                                          goal_tolerance_m)))
        for tolerance in tolerances:
            route = build_delivered_astar_route(
                grid,start_xy=(float(start[0]),float(start[2])),goal_xy=goal_xz,
                origin_xy=origin,resolution_m=resolution,
                required_clearance_m=ROBOT_PROFILES[robot]['radius_m'],
                map_evidence_id=f'contact-detour:{self.producer.map_revision}',
                map_revision=self.producer.map_revision,robot_id=robot,
                binding_id=f'contact-detour:{binding_id}',
                floor_id=self.robot_floor_id[robot],
                goal_tolerance_m=tolerance)
            if route.world_waypoints_xy:
                return tuple(route.world_waypoints_xy)
        return ()

    def _commit_high_level_route_endpoints(
            self, plan, paths, traces, *, atomic_endpoint_robots=(), progress_indices=None):
        """Finish observed A* routes as task-level navigation macros.

        Low-level locomotion is outside this task-level learner. The delivered
        occupancy route remains the feasibility authority. Closed task doors
        still stop a macro at the last safe waypoint.
        """
        changed = False
        failures = {}
        self.route_execution_details = {}
        atomic_endpoint_robots = set(atomic_endpoint_robots)
        for control in plan.controls:
            path = paths.get(control.robot_id, ())
            if not path:
                continue
            robot = control.robot_id
            point = np.asarray(self.agents[robot].get_state().position,dtype=float)
            # Continue after the low-level prefix; replaying its start would
            # undo real motion before hitting the same blocked waypoint again.
            index = int((progress_indices or {}).get(robot,0))
            original_goal = np.asarray(path[-1],dtype=float)
            repair = getattr(self,'d1_repair',False)
            boarding = repair and robot in atomic_endpoint_robots
            navigation = boarding or (repair and control.arm in (
                RequestArm.ASSIGN_STATIC,RequestArm.ASSIGN_FRONTIER))
            if navigation:
                original_goal = np.asarray(self._nav_goals.get(robot,path[-1]),dtype=float)
            interaction = (control.arm in INTERACTION_REQUEST_ARMS
                           and robot not in atomic_endpoint_robots)
            observed_goal = getattr(self,'delivered_track_xy',{}).get(
                control.target_id)
            # An interaction can finish at any delivered approach point within
            # reach of the noisy observed target. The original endpoint need
            # not remain the goal once physical contact disproves its route.
            detour_goal = (observed_goal if observed_goal is not None
                           else original_goal)
            reach = float(ROBOT_PROFILES[robot]['continuous_capability'][4])
            detour_tolerance = (max(0.,min(1.15,reach-.15))
                                if observed_goal is not None else .35)
            blocked_cells = set()
            blocked = None
            detours = 0
            active_path = path
            committed_points = []
            while True:
                blocked = None
                for waypoint in active_path[index:]:
                    requested = np.asarray(
                        [float(waypoint[0]),float(point[1]),float(waypoint[1])],
                        dtype=float)
                    candidate = np.asarray(
                        self.sim.pathfinder.try_step(point,requested),dtype=float)
                    # A planar macro never becomes an implicit stair skill.
                    invalid_step = (not np.isfinite(candidate).all()
                        or abs(float(candidate[1])-self.robot_floor_y[robot])
                            > _MAX_PLANAR_FLOOR_DEVIATION_M
                        or (robot in atomic_endpoint_robots
                            and np.linalg.norm(candidate[[0,2]]-point[[0,2]]) < 1e-6
                            and np.linalg.norm(requested[[0,2]]-point[[0,2]]) > 1e-6))
                    if invalid_step and robot in atomic_endpoint_robots and not boarding:
                        # Team boarding already has an admitted delivered
                        # same-floor route; preserve that explicit macro.
                        candidate = requested
                        invalid_step = False
                    if invalid_step:
                        blocked = ('floor_or_navmesh',requested)
                        break
                    if self._closed_door_blocks(
                            point,candidate,ROBOT_PROFILES[robot]['radius_m']):
                        blocked = ('closed_door',requested)
                        break
                    radius = _navmesh_extra_clearance(
                        self.sim.pathfinder,ROBOT_PROFILES[robot]['radius_m'])
                    if ((interaction or navigation) and np.linalg.norm(candidate[[0,2]]
                            - requested[[0,2]]) > .15):
                        blocked = ('navmesh_step_shortfall',requested)
                        break
                    # A waypoint's centre can be clear while its incoming
                    # segment clips a wall. Check the full body-width segment
                    # before committing any high-level interaction motion.
                    travel = np.linalg.norm(candidate[[0,2]]-point[[0,2]])
                    required_clearance = (radius - .01
                        if self.interaction_clearance_m is None
                        else self.interaction_clearance_m)
                    if (interaction or boarding) and radius>0 and travel>1e-6:
                        samples = int(math.ceil(travel/.05))
                        previous = point
                        for fraction in range(1,samples+1):
                            sample = point+(candidate-point)*(fraction/samples)
                            stepped = np.asarray(
                                self.sim.pathfinder.try_step(previous,sample),
                                dtype=float)
                            if (not np.isfinite(stepped).all()
                                    or np.linalg.norm(stepped-sample) > .025):
                                blocked = ('navmesh_step_shortfall',sample)
                                break
                            if self.sim.pathfinder.distance_to_closest_obstacle(
                                    stepped,radius) < required_clearance:
                                blocked = ('body_clearance',sample)
                                break
                            previous = stepped
                        if blocked is not None:
                            break
                    elif radius>0 and self.sim.pathfinder.distance_to_closest_obstacle(
                            candidate,radius) < required_clearance:
                        blocked = ('body_clearance',requested)
                        break
                    if np.linalg.norm(candidate-point) > 1e-6:
                        committed_points.append(candidate.tolist())
                    point = candidate
                if navigation and blocked is not None:
                    xy = tuple(map(float,blocked[1][[0,2]]))
                    key = (robot,self.robot_floor_id[robot])
                    self._nav_contacts.setdefault(key,{})[xy] = self.segment
                    if (blocked[0] != 'closed_door' and detours < 2
                            and xy not in blocked_cells and hasattr(self,'producer')):
                        blocked_cells.add(xy)
                        alternate = self._navigation_retry(control, (original_goal,),
                                                           start=point, blocked=xy)
                        if alternate:
                            active_path, index = alternate, 0
                            detours += 1
                            continue
                if (interaction and (control.arm is RequestArm.OPEN or repair)
                        and getattr(self, 'open_contact_memory', False)
                        and blocked is not None and (blocked[0] == 'body_clearance'
                            or (repair and blocked[0] == 'navmesh_step_shortfall'))):
                    self._remember_open_contact(control, blocked[1], requested)
                if (not interaction or blocked is None
                        or detours >= _MAX_INTERACTION_DETOURS):
                    break
                alternate = self._delivered_interaction_detour(
                    robot,point,detour_goal,blocked[1][[0,2]],
                    blocked_cells,control.binding_id,detour_tolerance)
                if not alternate:
                    break
                active_path = alternate
                index = 0
                detours += 1
            if ((control.arm in {RequestArm.ASSIGN_FRONTIER,RequestArm.ASSIGN_STATIC} or boarding)
                    and (np.linalg.norm(point[[0,2]]-original_goal) > .15
                         or (boarding and blocked is not None))):
                failures[robot] = 'physical_route_endpoint_blocked'
                if getattr(self, 'stop_stalled_forward', False):
                    self.route_execution_details[robot] = dict(
                        last_block_reason=blocked[0] if blocked else 'endpoint_shortfall',
                        last_blocked_waypoint_xyz=blocked[1].tolist() if blocked else None,
                        endpoint_gap_m=float(np.linalg.norm(point[[0,2]]-original_goal)))
            if interaction:
                target = self.skills.internal_target(control.target_id)
                target_xy = np.asarray(target['position_xyz'],dtype=float)[[0,2]]
                distance = float(np.linalg.norm(point[[0,2]]-target_xy))
                if distance > reach:
                    reason = blocked[0] if blocked else 'endpoint_shortfall'
                    failures[robot] = f'physical_interaction_route_{reason}'
                self.route_execution_details[robot] = dict(
                    planned_endpoint_xz=original_goal.tolist(),
                    observed_target_xz=(list(observed_goal)
                                        if observed_goal is not None else None),
                    executed_endpoint_xyz=point.tolist(),
                    target_distance_m=distance,reach_m=reach,
                    contact_detours=detours,
                    last_block_reason=(blocked[0] if blocked else ''),
                    last_blocked_waypoint_xyz=(blocked[1].tolist()
                                               if blocked else None))
            if navigation and detours:
                self.route_execution_details.setdefault(robot, {}).update(
                    navigation_replanned=True, immediate_detours=detours)
            self.route_execution_details.setdefault(robot,{})["endpoint_completed"] = bool(
                (control.arm in {RequestArm.ASSIGN_FRONTIER,RequestArm.ASSIGN_STATIC} or boarding)
                and robot not in failures and np.linalg.norm(point[[0,2]]-original_goal)<=.15)
            state = self.agents[robot].get_state()
            moved = np.linalg.norm(
                np.asarray(state.position,dtype=float)-point) > 1e-6
            if moved:
                state.position = point
            oriented = False
            heading = None
            if control.arm in INTERACTION_REQUEST_ARMS and control.target_id:
                target = self.skills.internal_target(control.target_id)
                delta = np.asarray(target['position_xyz'],dtype=float)[[0,2]]-point[[0,2]]
                if np.linalg.norm(delta) > 1e-6:
                    heading = math.atan2(-float(delta[0]),-float(delta[1]))
            elif control.arm is RequestArm.ASSIGN_FRONTIER:
                # The high-level GOTO macro commits the final delivered route
                # endpoint even when the low-level prefix used its whole time
                # budget.  Preserve its final travel direction so the one
                # post-endpoint RGB-D capture actually observes across the
                # frontier instead of keeping an unrelated stale heading.
                patch = next((p for p in self.decision.cycle_result['frontier_patches']
                              if p.patch_id == control.target_id),None)
                delta = None if patch is None else np.asarray(patch.centroid_xy)-point[[0,2]]
                heading = (math.atan2(-float(delta[0]),-float(delta[1]))
                           if delta is not None and np.linalg.norm(delta)>1e-6
                           else _frontier_endpoint_heading(path))
            if heading is not None:
                state.rotation = self.quat_from_angle_axis(
                    heading,np.asarray([0.,1.,0.],dtype=float))
                oriented = True
            if not moved and not oriented:
                continue
            self.agents[robot].set_state(state)
            if moved:
                traces[robot].extend(committed_points or [point.tolist()])
                self.skills.sync_carried(robot,robot,point)
            changed = True
        if changed:
            self.capture()
        return failures

    def _observe_frontier_arrivals(self, plan, traces, energy):
        """GOTO(frontier) includes a costed four-view observation at arrival.

        All views are actually rendered after physical yaw changes. HOLD and
        interaction robots retain their poses. This prevents a single forward
        view at a wall from permanently hiding the remaining room behind us.
        """
        robots = [c.robot_id for c in plan.controls if c.arm is RequestArm.ASSIGN_FRONTIER]
        if not robots:
            return
        initial = {r:self.agents[r].get_state().rotation for r in robots}
        ticks_per_view = max(1,int(math.ceil(.9/self.dt)))
        for view in range(1,5):
            for robot in robots:
                state = self.agents[robot].get_state()
                state.rotation = self.quat_from_angle_axis(
                    view*math.pi/2,np.asarray([0.,1.,0.]))*initial[robot]
                self.agents[robot].set_state(state)
            for _ in range(ticks_per_view):
                self.sim.step_physics(self.dt)
                self.tick += 1
            for robot in self.robots:
                energy[robot] += (35. if robot in robots else 5.)*ticks_per_view*self.dt/3600.
                traces[robot].append(self.agents[robot].get_state().position.tolist())
            self.capture()

    @staticmethod
    def _route_progress_delta(start_xz, end_xyz, goal_xz):
        """Signed reduction in distance to the admitted goal, in metres."""
        if goal_xz is None:
            return 0.
        goal = np.asarray(goal_xz, dtype=float)
        return float(np.linalg.norm(np.asarray(start_xz)-goal)
                     - np.linalg.norm(np.asarray(end_xyz)[[0,2]]-goal))

    def execute(self, plan):
        if plan not in self.decision.plan_menu:
            raise ValueError('stale or foreign plan')
        before = self.boundary
        done_before = {query_id for query_id,status in
                       self.runtime.cycle.reducer.state.query_status.items()
                       if status == 'DONE'}
        coverage_tasks = tuple(task for task in self.runtime.parse_result.mission.subtasks
                               if task.task_type == 'coverage')
        coverage_done_before = {task.task_id for task in coverage_tasks
                                if (self._coverage_task_done(
                                        task,self.floor_coverage_area_m2)
                                    and task.task_id in
                                    self.task_order.completed_task_ids)}
        queries = tuple(self.runtime.parse_result.requirement.semantic_queries)
        total_task_units = len(queries) + len(coverage_tasks)
        task_done_before = bool(total_task_units
            and all(query.query_id in done_before for query in queries)
            and len(coverage_done_before) == len(coverage_tasks)
            and self.task_order.order_valid())
        routes = {(r.robot_id,r.binding_id):r.route for r in self.decision.planning_snapshot.robot_binding_routes}
        paths, indices = {}, {}
        interaction = any(control.arm in INTERACTION_REQUEST_ARMS for control in plan.controls)
        execution_ticks = self.segment_ticks
        elevator_selects = []
        elevator_passengers = set()
        open_retries = {}
        self._nav_goals = {}
        if self.d1_repair:
            from c3_d1_repair import task_audit, frontier_lineages
            pending = {q.source_task_id for q in queries if q.query_id not in done_before}
            audit = task_audit(self.decision.planning_snapshot,self.decision.plan_menu,
                               self.decision.admission_evidence,self._restored_tasks,pending,plan)
            self.output.mkdir(parents=True,exist_ok=True)
            with (self.output/'d1_tasks.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(episode_id=self.episode_id,step=self.segment+1,**audit))+'\n')
        for control in plan.controls:
            route = routes.get((control.robot_id,control.binding_id))
            if route is not None and control.arm != RequestArm.HOLD:
                path = route.world_waypoints_xy
                if (path and (control.arm is RequestArm.OPEN
                              or (self.d1_repair and control.arm in INTERACTION_REQUEST_ARMS))
                        and getattr(self, 'open_contact_memory', False)):
                    alternate = self._open_retry_path(control, path)
                    open_retries[control.robot_id] = (path[-1], bool(alternate))
                    if alternate:
                        path = alternate
                if self.d1_repair and path and control.arm in (
                        RequestArm.ASSIGN_FRONTIER,RequestArm.ASSIGN_STATIC):
                    alternate = self._navigation_retry(control,path)
                    if alternate:
                        self._nav_goals[control.robot_id] = path[-1]
                        path = alternate
                paths[control.robot_id] = list(path)
                indices[control.robot_id] = 0
                if interaction:
                    execution_ticks = max(execution_ticks,int(route.max_horizon_steps))
            if control.arm is RequestArm.PRESS and control.target_id:
                target = self.skills.internal_target(control.target_id)
                if target.get('facility_action') == 'SELECT':
                    elevator_selects.append((control,target))
        # Override HOLD passenger paths only after reading every explicit
        # control, so loop order cannot replace the boarding routes.
        for control,target in elevator_selects:
            facility = self.skills.facilities[target['facility_id']]
            for robot in facility['required_occupants']:
                passenger_route = routes.get((robot,control.binding_id))
                if passenger_route is None or not passenger_route.world_waypoints_xy:
                    raise ValueError('admitted elevator macro lost a passenger route')
                path = passenger_route.world_waypoints_xy
                if self.d1_repair:
                    passenger = next(c for c in plan.controls if c.robot_id==robot)
                    path = self._boarding_path(control, passenger, path, facility)
                    alternate = self._navigation_retry(passenger,path)
                    if alternate:
                        self._nav_goals[robot] = path[-1]
                        path = alternate
                paths[robot] = list(path)
                elevator_passengers.add(robot)
                indices[robot] = 0
                execution_ticks = max(
                    execution_ticks,int(passenger_route.max_horizon_steps))
        traces = {r:[np.asarray(a.get_state().position).astype(float).tolist()] for r,a in self.agents.items()}
        start_positions = {
            r: np.asarray(a.get_state().position, dtype=float)[[0, 2]]
            for r, a in self.agents.items()}
        collisions = {r:0 for r in self.robots}
        energy = {r:0. for r in self.robots}
        floor_begin = dict(self.robot_floor_id)
        start_tick = self.tick
        # A stationary robot still pays idle power and consumes the full scheduled
        # time. Keep physical contacts, the macro checks and all peer actions.
        stalls = {c.robot_id: 0 for c in plan.controls
                  if getattr(self, 'stop_stalled_forward', False)
                  and ((c.arm in (RequestArm.OPEN, RequestArm.ASSIGN_FRONTIER, RequestArm.ASSIGN_STATIC)
                        and c.robot_id not in elevator_passengers)
                       or (self.d1_repair and (c.arm in INTERACTION_REQUEST_ARMS
                                               or c.robot_id in elevator_passengers)))}
        progress = {}
        if self.d1_repair:
            from c3_d1_repair import WaypointProgress
            progress = {r:WaypointProgress() for r in stalls}
        stopped = set()
        skipped = {r: 0 for r in stalls}
        record_progress = getattr(self, 'record_route_progress', False)
        immobile = {r: 0 for r in self.robots}
        goals = {r: open_retries[r][0] if r in open_retries else path[-1]
                 for r, path in paths.items() if path and r not in elevator_passengers}
        goals.update(self._nav_goals)
        for _ in range(execution_ticks):
            for robot, agent in self.agents.items():
                point = np.asarray(agent.get_state().position)
                path, index = paths.get(robot, []), indices.get(robot, 0)
                while index < len(path) and np.linalg.norm(point[[0,2]]-path[index]) < .15:
                    index += 1
                indices[robot] = index
                action = None
                if stalls.get(robot, 0) >= 3:
                    skipped[robot] += 1
                elif index < len(path):
                    delta = np.asarray(path[index])-point[[0,2]]
                    forward = self.quat_rotate(agent.get_state().rotation, np.array([0.,0.,-1.]))
                    heading = math.atan2(-forward[0], -forward[2])
                    desired = math.atan2(-delta[0], -delta[1])
                    error = (desired-heading+math.pi)%(2*math.pi)-math.pi
                    action = ('turn_left' if error > 0 else 'turn_right') if abs(error) > .15 else 'move_forward'
                    if record_progress and action == 'move_forward':
                        prior_position = point.copy()
                    if robot in stalls:
                        hit, stalls[robot] = self._advance_waypoint(
                            agent, point.copy(), action, stalls[robot])
                        collisions[robot] += int(hit)
                        if robot in progress and action == 'move_forward':
                            after = np.asarray(agent.get_state().position)[[0,2]]
                            distance = float(np.linalg.norm(after-path[index]))
                            if progress[robot].blocked(index,float(np.linalg.norm(delta)),distance,hit):
                                stalls[robot] = 3
                                stopped.add(robot)
                    else:
                        collisions[robot] += int(bool(agent.act(action)))
                    if (record_progress and action == 'move_forward'
                            and np.linalg.norm(agent.get_state().position - prior_position) < 1e-4):
                        immobile[robot] += 1
                # Explicit simulated power model, not measured hardware energy.
                power = (35. if action else 5.)
                energy[robot] += power*self.dt/3600.
                traces[robot].append(np.asarray(agent.get_state().position).astype(float).tolist())
                self.skills.sync_carried(robot,robot,agent.get_state().position)
            self.sim.step_physics(self.dt)
            self.tick += 1
            if self.tick % 10 == 0:
                self.capture()
        navigation_failures = self._commit_high_level_route_endpoints(
            plan,paths,traces,atomic_endpoint_robots=elevator_passengers,
            progress_indices=indices)
        for robot, goal in self._nav_goals.items():
            self.route_execution_details.setdefault(robot,{}).update(
                navigation_replanned=True,admitted_endpoint_xz=list(map(float,goal)))
        for robot, count in skipped.items():
            details = self.route_execution_details.setdefault(robot,{})
            details['stalled_idle_ticks'] = count
            if self.d1_repair:
                details['progress_stop'] = robot in stopped
                details['boarding_passenger'] = robot in elevator_passengers
            if (self.d1_repair and stalls[robot]>=3 and robot in navigation_failures
                    and indices[robot]<len(paths.get(robot,()))
                    and details.get('last_block_reason')=='endpoint_shortfall'):
                # A failed physical prefix may have no explicit macro blockage.
                # Store only the witnessed exit and only for a failed dispatch.
                xy = tuple(map(float,paths[robot][indices[robot]]))
                key = (robot,self.robot_floor_id[robot])
                self._nav_contacts.setdefault(key,{})[xy] = self.segment
                details.update(last_block_reason='stalled_forward',stalled_waypoint_xz=xy)
        for robot, (original, changed) in open_retries.items():
            self.route_execution_details[robot].update(
                admitted_endpoint_xz=list(original), open_retry_replanned=changed)
        self._observe_frontier_arrivals(plan,traces,energy)
        if self.d1_repair:
            for robot in self.robots:
                self.route_execution_details.setdefault(robot,{})['segment_energy_wh'] = float(energy[robot])
        for _control,target in elevator_selects:
            if self.d1_repair:
                required = self.skills.facilities[target['facility_id']]['required_occupants']
                failed = [r for r in required if r in navigation_failures]
                details = self.route_execution_details.setdefault(_control.robot_id,{})
                details['boarding_attempt'] = True
                facility = self.skills.facilities[target['facility_id']]
                if (failed and all(navigation_failures[r] == 'physical_route_endpoint_blocked'
                                   and self._boarding_shortfall(r,facility) for r in failed)
                        and self._boarding_failure(target,_control.robot_id) is None):
                    details['boarding_region_accepted'] = list(failed)
                    for r in failed:
                        del navigation_failures[r]
                    failed = []
                if failed:
                    details.update(boarding_blockers=failed,boarding_reason='passenger_route_blocked')
                    navigation_failures.setdefault(_control.robot_id,'passenger_route_blocked')
                    continue
                failure = self._boarding_failure(target, _control.robot_id)
                if failure:
                    robot, reason = failure
                    details.update(boarding_blockers=[robot],boarding_reason=reason)
                    navigation_failures[_control.robot_id] = reason
                # The skill executor consumes actual team positions. Never
                # relocate a blocked passenger or use portal geometry to steer.
                continue
            if self._stage_elevator_passengers(target,traces) is False:
                navigation_failures.setdefault(_control.robot_id,'passenger_route_blocked')
        self.capture()
        self.segment += 1
        cutoff = (self.tick+1)*self.dt
        completed_queries = set()
        skill_receipts = {}
        native_skill_status = {}
        binding_by_id = {row.binding_id:row for row in self.decision.planning_snapshot.bindings}
        for control in plan.controls:
            position = self.agents[control.robot_id].get_state().position
            public_skill = {
                RequestArm.ASSIGN_FRONTIER: 'GOTO',
                RequestArm.ASSIGN_STATIC: 'GOTO',
                RequestArm.KEEP: 'GOTO',
                RequestArm.HOLD: 'HOLD',
                RequestArm.TRAVERSE_STAIR: 'CLIMB_STAIRS',
                RequestArm.PRESS: 'PRESS_BUTTON',
                RequestArm.OPEN: 'OPEN',
                RequestArm.CLOSE: 'CLOSE',
                RequestArm.PICK: 'PICK',
                RequestArm.PLACE: 'PLACE',
            }[control.arm]
            if control.arm not in INTERACTION_REQUEST_ARMS:
                failed_reason = navigation_failures.get(control.robot_id, '')
                skill_receipts[control.robot_id] = dict(
                    robot_id=control.robot_id, embodiment=control.robot_id,
                    skill=public_skill, target_id=control.target_id,
                    effect='' if failed_reason else 'route_completed',
                    controller='observed_astar_waypoint',
                    status='failed' if failed_reason else 'completed',
                    failure_reason=failed_reason)
                continue
            skill_checkpoint = deepcopy(self.skills)
            binding = binding_by_id[control.binding_id]
            execution_checks = []
            try:
                ready = self.task_order.ready(binding.source_task_id)
                execution_checks.append(check('task_precedence', ready,
                    task_id=binding.source_task_id))
                if not ready:
                    raise ValueError('task_precedence_not_met')
                execution_checks.append(check('navigation_execution',
                    control.robot_id not in navigation_failures,
                    failure_reason=navigation_failures.get(control.robot_id, '')))
                if control.robot_id in navigation_failures:
                    raise ValueError(navigation_failures[control.robot_id])
                endpoint_checks = self.skills.admissibility_checks(
                    control.robot_id, control.arm, control.target_id, robot_xyz=position)
                execution_checks.extend(endpoint_checks)
                if not all(row['passed'] for row in endpoint_checks):
                    raise ValueError('navigation_endpoint_outside_skill_precondition')
                if getattr(self,'nsr_stress',None) is not None:
                    injected=self.nsr_stress.decide(control.robot_id,control.arm.value,control.target_id,self.segment-1)
                    (self.output/'nsr_stress_faults.json').write_text(json.dumps(dict(
                        protocol=self.nsr_stress.protocol,events=self.nsr_stress.rows))+'\n')
                    if injected: raise ValueError('injected_interaction_failure')
                if (self.interaction_failure_probability > 0 and
                        self.interaction_failure_rng.random() < self.interaction_failure_probability):
                    raise ValueError('injected_interaction_failure')
                receipt = self.skills.execute(
                    control.robot_id,control.robot_id,control.arm,control.target_id,position,
                    team_robot_positions=self._team_positions())
                if receipt['effect'] in {'shared_door_route_enabled',
                                          'shared_door_route_disabled'}:
                    receipt['physical_effect'] = self._apply_door_articulation(
                        control.target_id,
                        receipt['effect']=='shared_door_route_enabled')
                if receipt['effect'] == 'shared_elevator_floor_transition':
                    self._apply_elevator_transition(receipt,traces)
                    if self.d1_repair:
                        self.route_execution_details[control.robot_id]['boarding_transition'] = True
                if self.d1_repair and receipt['effect'] in {
                        'shared_door_route_enabled','shared_door_route_disabled',
                        'shared_elevator_floor_transition'}:
                    self._nav_contacts.clear()
                # Explicit completion attestation at the successful commit branch.
                native_skill_status[control.robot_id]='completed'
                if (control.arm is RequestArm.OPEN or self.d1_repair) and getattr(self, 'open_contact_memory', False):
                    self._open_contacts.pop(self._open_key(control), None)
            except ValueError as error:
                self.skills = skill_checkpoint
                native_skill_status[control.robot_id]='failed'
                receipt = dict(robot_id=control.robot_id,embodiment=control.robot_id,
                    skill=public_skill,target_id=control.target_id,effect='',
                    controller='atomic_high_level_skill',status='failed',
                    failure_reason=str(error))
            receipt['precondition_checks'] = execution_checks
            skill_receipts[control.robot_id] = receipt
            if binding.semantic_query is not None and receipt.get('effect'):
                completed_queries.add(binding.semantic_query.query_id)
        for query_id in sorted(completed_queries):
            self.runtime.cycle.reducer.admit_done(query_id)
            self.task_order.admit_query(
                query_id, self.runtime.cycle.reducer.state.query_status)
        if skill_receipts:
            self.output.mkdir(parents=True,exist_ok=True)
            with (self.output/'skill_receipts.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(episode_id=self.episode_id,segment=self.segment,
                                             receipts=skill_receipts))+'\n')
        self.last_execution_receipts={}
        for control in plan.controls:
            robot = control.robot_id
            self.battery_wh[robot] = max(0., self.battery_wh[robot]-energy[robot])
            receipt = dict(episode_id=self.episode_id, robot_id=robot, plan_id=plan.plan_id,
                           points_xyz=traces[robot], physics_tick_begin=start_tick,
                           physics_tick_end=self.tick, collision_count=collisions[robot],
                           episode_seed=self.episode_seed,
                           high_level_skill=skill_receipts.get(robot),
                           navigation_failure=navigation_failures.get(robot,''),
                           route_execution=self.route_execution_details.get(robot))
            native=skill_receipts.get(robot,{})
            nav= self.route_execution_details.get(robot,{})
            native_status=(native_skill_status.get(robot,"unknown") if control.arm in INTERACTION_REQUEST_ARMS
                else "failed" if robot in navigation_failures
                else "completed" if nav.get("endpoint_completed") is True else "unknown")
            delivered=dict(episode_id=self.episode_id,robot_id=robot,plan_id=plan.plan_id,
                binding_id=control.binding_id,target_id=control.target_id,skill=control.arm.value,observation_sha256=before.identity,
                before_step=self.segment-1,delivered_step=self.segment,
                receipt_id=f"{self.episode_id}:{self.segment}:{robot}",capture_time=cutoff,
                status=native_status,failure_reason=navigation_failures.get(robot) or native.get("failure_reason",""),
                collision_count=int(collisions[robot]),native_receipt=receipt)
            self.last_execution_receipts[robot]=dict(delivered,receipt_sha256=sha256_hex(delivered))
            receipt_sha = sha256_hex(receipt)
            progress = 0.
            if record_progress and floor_begin[robot] == self.robot_floor_id[robot]:
                progress = self._route_progress_delta(
                    start_positions[robot], self.agents[robot].get_state().position, goals.get(robot))
            row = dict(run_id=self.episode_id, scene_id=str(self.scene), episode_id=self.episode_id,
                segment_instance_id=f'{self.episode_id}:{self.segment}', decision_tick_id=self.segment,
                physics_tick_begin=start_tick, physics_tick_end=self.tick, robot_id=robot,
                embodiment_provider_sha256='habitat_sensor_agent_same_floor_v1',
                controller_mode='observed_astar_waypoint', intended_binding_id=control.binding_id,
                plan_id=plan.plan_id, admission_id=before.identity, receipt_sha256=receipt_sha,
                map_evidence_id_at_dispatch=before.metadata['hetero_graph']['provenance']['map_evidence_id'],
                topology_edge_ids=[], delivered_coverage_delta_m2=0.,
                frontier_lineage_ids=(frontier_lineages(self.decision,control) if self.d1_repair else []),
                energy_delta=energy[robot], comm_event_delta=0, min_body_clearance_m=0.,
                mean_body_clearance_m=0., unknown_path_ratio=0., contact_count=collisions[robot],
                nonzero_control_zero_motion_s=immobile[robot]*self.dt, goal_progress_delta_m=progress,
                status=('failed' if robot in navigation_failures or
                        skill_receipts.get(robot,{}).get('status')=='failed'
                        else 'completed'),
                failure_reason=(navigation_failures.get(robot) or
                    skill_receipts.get(robot,{}).get('failure_reason','')),
                capture_time=cutoff, local_commit_time=cutoff)
            floor_ids=[floor_begin[robot]]*len(traces[robot])
            floor_ids[-1]=self.robot_floor_id[robot]
            append_executed_route(self.runtime.cycle.ledger_for(robot), points_xyz=traces[robot],
                                 floor_ids=floor_ids, row=row)
            self.output.mkdir(parents=True, exist_ok=True)
            with (self.output/'execution_receipts.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(**receipt, receipt_sha256=receipt_sha))+'\n')
        if getattr(self,'nsr_enabled',False):
            with (self.output/'nsr_native_receipts.jsonl').open('a') as stream:
                for delivered_receipt in self.last_execution_receipts.values():
                    stream.write(json.dumps(delivered_receipt)+'\n')
        self.last_execution_evidence = dict(
            schema_version=EVIDENCE_SCHEMA, episode_id=self.episode_id,
            observation_sha256=before.identity,
            information_cutoff=before.metadata['information_cutoff'],
            execution_end_time=cutoff,
            **execution_record(plan, tuple(c.robot_id for c in plan.controls),
                               skill_receipts, collisions))
        after, decision = self.observe()
        done_after = {query_id for query_id,status in
                      self.runtime.cycle.reducer.state.query_status.items()
                      if status == 'DONE'}
        observed_cells = self._coverage_cells(after)
        new_cells = len(observed_cells-self.covered_cells)
        new_coverage_cells = observed_cells-self.covered_cells
        self.covered_cells.update(observed_cells)
        for floor,_,_ in new_coverage_cells:
            self.floor_coverage_area_m2[floor] = (
                self.floor_coverage_area_m2.get(floor,0.)+self.resolution**2)
        previous_coverage_potential = self.coverage_potential
        self.coverage_area_m2 += new_cells*self.resolution**2
        self.coverage_potential = _coverage_utility(
            self.coverage_area_m2,self.reward_scales['coverage_m2'])
        elapsed = (self.tick-start_tick)*self.dt
        total_queries = len(queries)
        coverage_done_after = {task.task_id for task in coverage_tasks
                               if (self._coverage_task_done(
                                       task,self.floor_coverage_area_m2)
                                   and task.task_id in
                                   self.task_order.completed_task_ids)}
        task_done = bool(total_task_units
            and all(query.query_id in done_after for query in queries)
            and len(coverage_done_after) == len(coverage_tasks)
            and self.task_order.order_valid())
        new_done = (len(done_after-done_before)
                    + len(coverage_done_after-coverage_done_before))
        disconnect_ratio = _communication_disconnect_ratio(
            self._team_positions(),self.communication_range_m)
        battery_depleted = any(v <= 0 for v in self.battery_wh.values())
        dead_end = self._only_hold_dead_end(decision,task_done)
        truncated = self.segment >= self.episode_segments
        failed = bool(total_task_units and not task_done
                      and (truncated or battery_depleted or dead_end))
        route_progress_numerator = 0.0
        route_progress_denominator = 0.0
        for robot, path in paths.items():
            if not path:
                continue
            # The execution-only retry must not silently change the reward goal.
            goal = np.asarray(goals.get(robot, path[-1]), dtype=float)
            before_distance = float(np.linalg.norm(start_positions[robot] - goal))
            end_position = np.asarray(
                self.agents[robot].get_state().position, dtype=float)[[0, 2]]
            after_distance = float(np.linalg.norm(end_position - goal))
            route_progress_numerator += max(0.0, before_distance - after_distance)
            route_progress_denominator += max(before_distance, 0.25)
        route_progress = min(
            route_progress_numerator / max(route_progress_denominator, 1e-6), 1.0)
        interaction_controls = [
            control for control in plan.controls
            if control.arm in INTERACTION_REQUEST_ARMS]
        interaction_receipts = [
            skill_receipts[control.robot_id] for control in interaction_controls]
        successful_skills = sum(
            bool(receipt.get('effect')) and receipt.get('status', 'completed') != 'failed'
            for receipt in interaction_receipts)
        failed_skills = sum(
            receipt.get('status') == 'failed'
            for receipt in interaction_receipts)
        interaction_count = max(1, len(interaction_receipts))
        manipulation_receipts = [
            receipt for receipt in interaction_receipts
            if str(receipt.get('skill', '')).upper() in ('PICK', 'PLACE')]
        manipulation_count = max(1, len(manipulation_receipts))
        successful_manipulations = sum(
            bool(receipt.get('effect'))
            and receipt.get('status', 'completed') != 'failed'
            for receipt in manipulation_receipts)
        failed_manipulations = sum(
            receipt.get('status') == 'failed'
            for receipt in manipulation_receipts)
        raw_terms = dict(coverage_m2=new_cells*self.resolution**2,
                         decision_step=1.,time_s=elapsed,
                         collision_count=float(sum(collisions.values())),
                         energy_wh=float(sum(energy.values())),
                         task_progress=(new_done/float(total_task_units)
                                        if total_task_units else 0.),
                         communication_disconnect_ratio=disconnect_ratio,
                         route_progress=route_progress,
                         skill_success=successful_skills/float(interaction_count),
                         skill_failure=failed_skills/float(interaction_count),
                         manipulation_success=(successful_manipulations /
                                               float(manipulation_count)),
                         manipulation_failure=(failed_manipulations /
                                               float(manipulation_count)),
                         task_completion=float(task_done and not task_done_before),
                         task_failure=float(failed))
        normalized = {name:min(value/self.reward_scales[name], 1.)
                      for name,value in raw_terms.items()}
        # Coverage is a potential difference, so all positive coverage shaping
        # across one episode sums to at most one before its profile weight.
        normalized['coverage_m2'] = max(
            0.,self.coverage_potential-previous_coverage_potential)
        profile = self.runtime.parse_result.mission.preference_profile
        weights = _reward_weights(profile,total_task_units > 0)
        reward = sum(weights[name]*normalized[name] for name in raw_terms)
        with (self.output/'segment_rewards.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(episode_id=self.episode_id,segment=self.segment,
                reward_version='skill_dense_v3_manipulation',
                raw=raw_terms,scales=self.reward_scales,normalized=normalized,
                weights=weights,preference_profile=profile,
                mode=('task_execution_with_exploration' if total_task_units
                      else 'autonomous_exploration'),
                coverage_area_m2=self.coverage_area_m2,
                coverage_fraction=min(self.coverage_area_m2/
                                      self.coverage_target_denominator_m2,1.),
                coverage_reward_fraction=min(self.coverage_area_m2/
                                             self.reward_scales['coverage_m2'],1.),
                floor_coverage_fraction={str(floor):min(
                    self.floor_coverage_area_m2.get(floor,0.)/denominator,1.)
                    for floor,denominator in self.coverage_floor_denominators_m2.items()},
                minimum_floor_coverage_fraction=min(
                    self.floor_coverage_area_m2.get(floor,0.)/denominator
                    for floor,denominator in self.coverage_floor_denominators_m2.items()),
                # Ledger only. Never feed completion labels into the policy.
                pending_queries=[q.query_id for q in queries if q.query_id not in done_after],
                pending_coverage=[dict(task_id=t.task_id, floor=t.floor,
                    required_pct=float(t.coverage_target_pct),
                    reached=bool(self._coverage_task_done(t,self.floor_coverage_area_m2)),
                    order_recorded=t.task_id in self.task_order.completed_task_ids)
                    for t in coverage_tasks if t.task_id not in coverage_done_after],
                task_completion_order=dict(self.task_order.completed_at),
                task_order_valid=self.task_order.order_valid(),
                task_order_rejected=sorted(self.task_order.rejected),
                failure_reason=('no_executable_plan' if dead_end else
                                'battery_depleted' if battery_depleted else
                                'episode_horizon' if failed else ''),
                communication_range_m=self.communication_range_m,
                reward=reward))+'\n')
        terminal = task_done or battery_depleted or dead_end
        return after, decision, reward, terminal, truncated

    def close(self):
        if self.sim is not None:
            self.sim.close()
            self.sim = None


def make_env(*, output, scene, navmesh, max_plans=64, max_nodes=32,
             max_frontiers=256, max_edges=4096, max_topology=192,
             candidate_abi='legacy_v1', nsr_enabled=False, nsr_entity_capacity=128, kb_enabled=False,
             condition_effect_targets=False, condition_shape=(32, 4, 10, 3),
             memory_ablation=None,
             include_history=None, include_topology=None,
             adaptive_history_enabled=None, adaptive_history=None,
             history_budget_min=8, history_budget_max=32, **kwargs):
    if adaptive_history is not None and adaptive_history_enabled is not None and adaptive_history != adaptive_history_enabled:
        raise ValueError('adaptive_history alias contradicts adaptive_history_enabled')
    adaptive = bool(adaptive_history if adaptive_history_enabled is None else adaptive_history_enabled)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','1')))
    if condition_effect_targets:
        if kwargs.get('emit_m2_evidence') is False:
            raise ValueError('condition targets require delivered M2 evidence')
        kwargs['emit_m2_evidence'] = True
    provider = HabitatObservedProvider(scene=scene,navmesh=navmesh,output=output,
        max_plan_actions=max_plans,**kwargs)
    return ObservedPlanEnv(provider, output=Path(output)/'episodes',
        nsr_enabled=nsr_enabled,nsr_entity_capacity=nsr_entity_capacity,kb_enabled=kb_enabled,
        condition_effect_targets=condition_effect_targets, condition_shape=condition_shape,
        max_plans=max_plans,max_nodes=max_nodes,max_frontiers=max_frontiers,
        max_edges=max_edges,max_topology=max_topology,candidate_abi=candidate_abi,
        memory_ablation=memory_ablation, include_history=include_history,
        include_topology=include_topology, adaptive_history_enabled=adaptive,
        history_budget_min=history_budget_min, history_budget_max=history_budget_max)
