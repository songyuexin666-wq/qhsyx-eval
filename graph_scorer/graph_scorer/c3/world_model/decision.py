"""Build observed graphs and legal joint actions without a learned scorer."""
from dataclasses import dataclass, replace
from typing import Any
from graph_scorer.c3.task_ir.pipeline import TaskIRPipeline
from graph_scorer.c3.world_state.snapshot import WorldStateAssembler
from ..planning.bridge import build_planning_snapshot
from ..planning.hetero_graph import build_plan_hetero_graph
from ..planning.action_space import build_plan_menu, explicit_plan_menu_digest
from ..planning.feasibility_delivery import capture_planning_sources


@dataclass(frozen=True)
class ObservedDecision:
    cycle_result: Any
    planning_snapshot: Any
    plan_menu: tuple
    action_table_sha256: str
    hetero_graph_payload: dict
    admission_evidence: tuple = ()
    condition_sources: Any = None


class ObservedDecisionBuilder:
    def __init__(self, instruction, perception_capabilities, *, max_plan_actions=64,
                 max_atoms_per_robot=8, task_ir_pipeline=None,
                 adaptive_history=False, history_budget_min=8,
                 history_budget_max=None):
        self.parse_result = (task_ir_pipeline or TaskIRPipeline()).parse(instruction)
        self.perception_capabilities = perception_capabilities
        self.cycle = WorldStateAssembler(
            adaptive_history=adaptive_history,
            history_budget_min=history_budget_min,
            history_budget_max=history_budget_max)
        self.max_plan_actions = max_plan_actions
        self.max_atoms_per_robot = max_atoms_per_robot
        if min(int(max_plan_actions),int(max_atoms_per_robot))<1:
            raise ValueError('world-model action proposal limits must be positive')

    def decide(self, *, information_cutoff, grid, resolution_m, origin_xy, map_revision,
               robot_rows, capability_route_ready, delivered_watermarks,
               route_facts_builder, incumbent_controls, tracks=(), associations=(),
               room_hypotheses=(), stair_portals=(), semantic_revision=0, frames=None,
               frontier_floor=0, frontier_min_cluster_size=8,
               pair_link_evidence=None, completed_task_ids=None,
               static_hints=()):
        result = self.cycle.run(information_cutoff=information_cutoff, grid=grid,
            resolution_m=resolution_m, origin_xy=origin_xy, map_revision=map_revision,
            robot_rows=robot_rows, mission=self.parse_result.mission,
            requirement=self.parse_result.requirement,
            capability_route_ready=dict(capability_route_ready),
            delivered_watermarks=dict(delivered_watermarks), tracks=tracks,
            associations=associations,room_hypotheses=room_hypotheses,
            stair_portals=stair_portals,frontier_floor=frontier_floor,
            frontier_min_cluster_size=frontier_min_cluster_size,
            semantic_revision=semantic_revision,frames=frames,
            static_hints=static_hints)
        if pair_link_evidence is not None:
            result['pair_link_evidence'] = tuple(
                dict(row) for row in pair_link_evidence)
        snapshot = build_planning_snapshot(observed_world_state=result['decision_snapshot'],
            robot_snapshot=result['robot_snapshot'],bindings=result['bindings'],
            patches=result['frontier_patches'],semantic_belief=result['semantic_belief'],
            requirement=self.parse_result.requirement,reducer=self.cycle.reducer,
            mission=self.parse_result.mission,perception_capabilities=self.perception_capabilities,
            route_facts_by_binding=route_facts_builder(result),
            completed_task_ids=completed_task_ids,production=False)
        alive = {r.robot_id for r in snapshot.robots if r.alive}
        if len(incumbent_controls)!=len(alive) or {c.robot_id for c in incumbent_controls}!=alive:
            raise ValueError('actual incumbent controls must cover the alive roster')
        snapshot = replace(snapshot,incumbent_controls=tuple(incumbent_controls))
        graph = build_plan_hetero_graph(snapshot,result,mission=self.parse_result.mission)
        menu = tuple(build_plan_menu(snapshot,max_plan_actions=self.max_plan_actions,
                                     max_atoms_per_robot=self.max_atoms_per_robot))
        if not menu:
            raise ValueError('empty observed action menu')
        result['model_history_rows'] = {robot: [dict(row) for row in ledger.rows
            if int(row['decision_tick_id']) <= int(delivered_watermarks.get(robot, -1))
            and float(row['capture_time']) <= float(information_cutoff)
            and float(row['local_commit_time']) <= float(information_cutoff)]
            for robot, ledger in self.cycle.ledgers.items()}
        sources = capture_planning_sources(snapshot,mission=self.parse_result.mission,
            perception_capabilities=self.perception_capabilities,
            completed_task_ids=completed_task_ids,information_cutoff=information_cutoff)
        return ObservedDecision(result,snapshot,menu,explicit_plan_menu_digest(menu),
                                graph.to_payload(),condition_sources=sources)
