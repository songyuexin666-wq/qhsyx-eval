"""Parameter-free joint action tensorization shared by graph consumers."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple
import torch
from .contracts import REQUEST_ARM_INDEX, REQUEST_ARM_ORDER, request_arm_feature_index, PlanAction, RequestArm
from .hetero_graph import BINDING_FEATURE_LAYOUT
BINDING_FEATURE_DIM = len(BINDING_FEATURE_LAYOUT)
CONTROL_ARM_DIM = len(REQUEST_ARM_ORDER)

@dataclass(frozen=True)
class PlanActionTensor:
    """Ragged, hierarchical representation of complete legal plans.

    Atomic assignments are first pooled by ``assignment_hyperedge_index``;
    coalition members sharing one binding therefore form one hyperedge.  The
    resulting hyperedges are then pooled by ``hyperedge_plan_index`` into a
    complete joint ``PlanAction``.  No validity mask is represented here:
    illegal plans must never enter this object.
    """

    plan_graph_index: torch.Tensor
    assignment_plan_index: torch.Tensor
    assignment_hyperedge_index: torch.Tensor
    hyperedge_plan_index: torch.Tensor
    robot_index: torch.Tensor
    target_types: Tuple[str, ...]
    target_index: torch.Tensor
    task_types: Tuple[str, ...]
    task_index: torch.Tensor
    task_valid: torch.Tensor
    role_features: torch.Tensor
    assignment_features: torch.Tensor
    binding_features: torch.Tensor
    route_features: torch.Tensor
    route_valid: torch.Tensor
    assignment_portal_assignment_index: torch.Tensor
    assignment_portal_index: torch.Tensor
    control_plan_index: torch.Tensor
    control_robot_index: torch.Tensor
    control_target_types: Tuple[str, ...]
    control_target_index: torch.Tensor
    control_target_valid: torch.Tensor
    control_task_types: Tuple[str, ...]
    control_task_index: torch.Tensor
    control_task_valid: torch.Tensor
    control_arm_features: torch.Tensor
    control_binding_features: torch.Tensor
    control_route_features: torch.Tensor
    control_route_valid: torch.Tensor
    control_portal_control_index: torch.Tensor
    control_portal_index: torch.Tensor
    plan_features: torch.Tensor
    hyperedge_features: torch.Tensor

    @property
    def num_plans(self) -> int:
        return int(self.plan_graph_index.shape[0])

    @property
    def num_assignments(self) -> int:
        return int(self.robot_index.shape[0])

    @property
    def num_hyperedges(self) -> int:
        return int(self.hyperedge_plan_index.shape[0])

    @property
    def num_controls(self) -> int:
        return int(self.control_robot_index.shape[0])

    def to(self, *, device: torch.device, dtype: torch.dtype) -> "PlanActionTensor":
        return PlanActionTensor(
            plan_graph_index=self.plan_graph_index.to(device=device, dtype=torch.long),
            assignment_plan_index=self.assignment_plan_index.to(device=device, dtype=torch.long),
            assignment_hyperedge_index=self.assignment_hyperedge_index.to(device=device, dtype=torch.long),
            hyperedge_plan_index=self.hyperedge_plan_index.to(device=device, dtype=torch.long),
            robot_index=self.robot_index.to(device=device, dtype=torch.long),
            target_types=self.target_types,
            target_index=self.target_index.to(device=device, dtype=torch.long),
            task_types=self.task_types,
            task_index=self.task_index.to(device=device, dtype=torch.long),
            task_valid=self.task_valid.to(device=device, dtype=torch.bool),
            role_features=self.role_features.to(device=device, dtype=dtype),
            assignment_features=self.assignment_features.to(device=device, dtype=dtype),
            binding_features=self.binding_features.to(device=device, dtype=dtype),
            route_features=self.route_features.to(device=device, dtype=dtype),
            route_valid=self.route_valid.to(device=device, dtype=torch.bool),
            assignment_portal_assignment_index=self.assignment_portal_assignment_index.to(
                device=device, dtype=torch.long
            ),
            assignment_portal_index=self.assignment_portal_index.to(
                device=device, dtype=torch.long
            ),
            control_plan_index=self.control_plan_index.to(device=device, dtype=torch.long),
            control_robot_index=self.control_robot_index.to(device=device, dtype=torch.long),
            control_target_types=self.control_target_types,
            control_target_index=self.control_target_index.to(device=device, dtype=torch.long),
            control_target_valid=self.control_target_valid.to(device=device, dtype=torch.bool),
            control_task_types=self.control_task_types,
            control_task_index=self.control_task_index.to(device=device, dtype=torch.long),
            control_task_valid=self.control_task_valid.to(device=device, dtype=torch.bool),
            control_arm_features=self.control_arm_features.to(device=device, dtype=dtype),
            control_binding_features=self.control_binding_features.to(device=device, dtype=dtype),
            control_route_features=self.control_route_features.to(device=device, dtype=dtype),
            control_route_valid=self.control_route_valid.to(device=device, dtype=torch.bool),
            control_portal_control_index=self.control_portal_control_index.to(
                device=device, dtype=torch.long
            ),
            control_portal_index=self.control_portal_index.to(
                device=device, dtype=torch.long
            ),
            plan_features=self.plan_features.to(device=device, dtype=dtype),
            hyperedge_features=self.hyperedge_features.to(device=device, dtype=dtype),
        )


def _node_lookup(graph: Any) -> Dict[str, Dict[str, int]]:
    """Return ``node_type -> public_id -> typed index`` from builder authority."""
    lookup: Dict[str, Dict[str, int]] = {}
    raw = getattr(graph, "id_to_index", None)
    if isinstance(raw, Mapping):
        # Preferred builder shape: {node_type: {public_id: typed_index}}.
        if all(isinstance(value, Mapping) for value in raw.values()):
            for node_type, values in raw.items():
                lookup[str(node_type)] = {str(key): int(index) for key, index in values.items()}
        # Also accept {(node_type, public_id): typed_index}.
        elif all(isinstance(key, tuple) and len(key) == 2 for key in raw):
            for (node_type, public_id), index in raw.items():
                lookup.setdefault(str(node_type), {})[str(public_id)] = int(index)
    if lookup:
        return lookup

    node_sets = getattr(graph, "node_sets", None)
    if not isinstance(node_sets, Mapping):
        raise ValueError("PlanHeteroGraph must expose id_to_index or typed node ids")
    for node_type, node_set in node_sets.items():
        ids = getattr(node_set, "ids", None)
        if ids is None and isinstance(node_set, Mapping):
            ids = node_set.get("ids")
        if ids is None:
            continue
        lookup[str(node_type)] = {str(public_id): index for index, public_id in enumerate(ids)}
    return lookup


def _resolve_node(
    lookup: Mapping[str, Mapping[str, int]], public_ids: Iterable[str], *, robot: bool
) -> Tuple[str, int]:
    candidates = []
    for public_id in public_ids:
        for node_type, typed_ids in lookup.items():
            is_robot_type = node_type == "robot"
            if is_robot_type != robot:
                continue
            if public_id in typed_ids:
                candidates.append((node_type, int(typed_ids[public_id])))
        if candidates:
            break
    if len(candidates) != 1:
        kind = "robot" if robot else "target"
        raise ValueError(f"could not resolve unique {kind} node for ids={tuple(public_ids)!r}: {candidates!r}")
    return candidates[0]


def _role_features(role: str, width: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if width <= 0:
        return torch.empty(0, device=device, dtype=dtype)
    # Stable feature hashing handles closed common roles and fails neither on a
    # new robot platform nor on a newly introduced coalition role.
    digest = hashlib.sha256(role.encode("utf-8")).digest()
    index = int.from_bytes(digest[:8], "big") % width
    result = torch.zeros(width, device=device, dtype=dtype)
    result[index] = 1.0
    return result


def _assignment_feature_value(
    source: Mapping[Any, Any], plan_id: str, robot_id: str, binding_id: str
) -> Any:
    keys = (
        (plan_id, robot_id, binding_id),
        (robot_id, binding_id),
        f"{plan_id}|{robot_id}|{binding_id}",
        f"{robot_id}|{binding_id}",
    )
    for key in keys:
        if key in source:
            return source[key]
    raise KeyError((plan_id, robot_id, binding_id))


def _binding_context(graph: Any, binding_id: str) -> Mapping[str, Any]:
    contexts = getattr(graph, "binding_contexts", None)
    if isinstance(contexts, Mapping):
        value = contexts.get(binding_id)
        if isinstance(value, Mapping):
            return value
        if value is not None:
            return {
                "source_task_id": getattr(value, "source_task_id", ""),
                "target_type": getattr(value, "target_type", ""),
                "target_id": getattr(value, "target_id", ""),
                "x": getattr(value, "x", None),
            }
    return {}


def _binding_features(
    graph: Any, binding_id: str, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    value = _binding_context(graph, binding_id).get("x")
    if value is None:
        return torch.zeros(BINDING_FEATURE_DIM, device=device, dtype=dtype)
    row = torch.as_tensor(value, device=device, dtype=dtype).flatten()
    if row.numel() != BINDING_FEATURE_DIM:
        raise ValueError(
            f"binding feature width {row.numel()} != {BINDING_FEATURE_DIM}"
        )
    return row


def _resolve_task_for_binding(
    lookup: Mapping[str, Mapping[str, int]], graph: Any, binding_id: str
) -> Tuple[str, int, bool]:
    context = _binding_context(graph, binding_id)
    candidates = (
        str(context.get("source_task_id", "")),
        str(context.get("task_id", "")),
        str(binding_id),
    )
    task_types = tuple(
        node_type
        for node_type in lookup
        if node_type in {"task", "mission_task"} or "task" in node_type
    )
    matches = []
    for public_id in candidates:
        if not public_id:
            continue
        for node_type in task_types:
            if public_id in lookup[node_type]:
                matches.append((node_type, int(lookup[node_type][public_id])))
        if matches:
            break
    if len(matches) == 1:
        return matches[0][0], matches[0][1], True
    return "", -1, False


def _arm_features(
    arm: RequestArm, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    result = torch.zeros(CONTROL_ARM_DIM, device=device, dtype=dtype)
    result[request_arm_feature_index(RequestArm(arm))] = 1.0
    return result


def _padded_feature(
    value: Any, width: int, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    row = torch.as_tensor(value, device=device, dtype=dtype).flatten()
    if row.numel() > width:
        raise ValueError(f"route feature width {row.numel()} exceeds configured {width}")
    result = torch.zeros(width, device=device, dtype=dtype)
    if row.numel():
        result[: row.numel()] = row
    return result


def tensorize_plan_actions(
    graph: Any,
    plans: Sequence[PlanAction],
    *,
    role_dim: int,
    assignment_dim: int,
    route_feature_dim: int,
    plan_feature_dim: int,
    hyperedge_feature_dim: int,
    assignment_features: Optional[Mapping[Any, Any]] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> PlanActionTensor:
    """Build hierarchical plan tensors from legal domain ``PlanAction`` objects.

    ``assignment_features`` is deliberately keyed per robot and binding.  It is
    where the builder supplies robot-specific route distance, clearance,
    repeat/backtrack ratios and stall/deadlock evidence.  Binding-global route
    features are not accepted as a substitute.
    """
    device = device or torch.device("cpu")
    lookup = _node_lookup(graph)
    source = assignment_features
    if source is None:
        candidate = getattr(graph, "assignment_features", None)
        if isinstance(candidate, Mapping):
            source = candidate
    route_source = getattr(graph, "assignment_route_features", None)
    if not isinstance(route_source, Mapping):
        # Probe/legacy graphs carry the selected route subset in the old
        # assignment feature mapping.  It is padded, never treated as formal
        # complete route evidence.
        route_source = source
    topology_source = getattr(graph, "assignment_topology_refs", None)
    if not isinstance(topology_source, Mapping):
        topology_source = {}

    plan_graph = []
    assignment_plan = []
    assignment_hyperedge = []
    hyperedge_plan = []
    robot_indices = []
    target_types = []
    target_indices = []
    task_types = []
    task_indices = []
    task_valid = []
    roles = []
    assignment_rows = []
    binding_rows = []
    route_rows = []
    route_valid = []
    assignment_portal_assignment = []
    assignment_portal = []
    control_plan = []
    control_robot = []
    control_target_types = []
    control_target_indices = []
    control_target_valid = []
    control_task_types = []
    control_task_indices = []
    control_task_valid = []
    control_arms = []
    control_binding_rows = []
    control_route_rows = []
    control_route_valid = []
    control_portal_control = []
    control_portal = []
    plan_rows = []
    hyperedge_rows = []

    graph_index = int(getattr(graph, "graph_index", 0))
    for plan_index, plan in enumerate(plans):
        plan_graph.append(graph_index)
        plan_row = torch.zeros(plan_feature_dim, device=device, dtype=dtype)
        if plan_feature_dim:
            plan_row[0] = float(plan.status_quo)
        plan_rows.append(plan_row)

        grouped: Dict[str, list[Any]] = {}
        for member in plan.members:
            grouped.setdefault(member.binding_id, []).append(member)
        for binding_id in sorted(grouped):
            hyperedge_index = len(hyperedge_plan)
            hyperedge_plan.append(plan_index)
            hyperedge_rows.append(torch.zeros(hyperedge_feature_dim, device=device, dtype=dtype))
            for member in sorted(grouped[binding_id], key=lambda value: (value.robot_id, value.role)):
                _, robot_index = _resolve_node(lookup, (member.robot_id,), robot=True)
                target_type, target_index = _resolve_node(
                    lookup, (member.target_id, member.binding_id), robot=False
                )
                assignment_plan.append(plan_index)
                assignment_hyperedge.append(hyperedge_index)
                robot_indices.append(robot_index)
                target_types.append(target_type)
                target_indices.append(target_index)
                task_type, task_index, has_task = _resolve_task_for_binding(
                    lookup, graph, member.binding_id
                )
                task_types.append(task_type)
                task_indices.append(task_index)
                task_valid.append(has_task)
                roles.append(_role_features(member.role, role_dim, device=device, dtype=dtype))
                if assignment_dim:
                    if source is None:
                        raise ValueError(
                            "per-robot assignment_features are required when assignment_dim > 0"
                        )
                    try:
                        value = _assignment_feature_value(
                            source, plan.plan_id, member.robot_id, member.binding_id
                        )
                    except KeyError as error:
                        raise ValueError(
                            "missing per-robot route features for "
                            f"plan={plan.plan_id!r}, robot={member.robot_id!r}, "
                            f"binding={member.binding_id!r}"
                        ) from error
                    row = torch.as_tensor(value, device=device, dtype=dtype).flatten()
                    if row.numel() != assignment_dim:
                        raise ValueError(
                            f"assignment feature width {row.numel()} != configured {assignment_dim}"
                        )
                else:
                    row = torch.empty(0, device=device, dtype=dtype)
                assignment_rows.append(row)
                binding_rows.append(
                    _binding_features(
                        graph, member.binding_id, device=device, dtype=dtype
                    )
                )
                if route_feature_dim:
                    if route_source is None:
                        route_rows.append(
                            torch.zeros(route_feature_dim, device=device, dtype=dtype)
                        )
                        route_valid.append(False)
                    else:
                        try:
                            route_value = _assignment_feature_value(
                                route_source,
                                plan.plan_id,
                                member.robot_id,
                                member.binding_id,
                            )
                        except KeyError:
                            route_rows.append(
                                torch.zeros(route_feature_dim, device=device, dtype=dtype)
                            )
                            route_valid.append(False)
                        else:
                            route_rows.append(
                                _padded_feature(
                                    route_value,
                                    route_feature_dim,
                                    device=device,
                                    dtype=dtype,
                                )
                            )
                            route_valid.append(True)
                assignment_ordinal = len(robot_indices) - 1
                refs = topology_source.get((member.robot_id, member.binding_id), ())
                for portal_id in sorted(str(value) for value in refs):
                    matches = [
                        (node_type, ids[portal_id])
                        for node_type, ids in lookup.items()
                        if (node_type == "portal" or "topology" in node_type)
                        and portal_id in ids
                    ]
                    if len(matches) == 1:
                        assignment_portal_assignment.append(assignment_ordinal)
                        assignment_portal.append(int(matches[0][1]))

        # Controls close the residual action for every alive robot.  They are
        # encoded independently of ``members`` so status quo KEEP/HOLD state
        # is no longer represented by an empty-plan shortcut.
        for control in sorted(
            tuple(getattr(plan, "controls", ()) or ()), key=lambda value: value.robot_id
        ):
            _, robot_index = _resolve_node(lookup, (control.robot_id,), robot=True)
            control_plan.append(plan_index)
            control_robot.append(robot_index)
            control_arms.append(_arm_features(control.arm, device=device, dtype=dtype))
            control_binding_rows.append(
                _binding_features(
                    graph, control.binding_id, device=device, dtype=dtype
                )
            )
            if control.target_id:
                try:
                    target_type, target_index = _resolve_node(
                        lookup,
                        (control.target_id, control.binding_id),
                        robot=False,
                    )
                except ValueError:
                    target_type, target_index, has_target = "", -1, False
                else:
                    has_target = True
            else:
                target_type, target_index, has_target = "", -1, False
            control_target_types.append(target_type)
            control_target_indices.append(target_index)
            control_target_valid.append(has_target)
            task_type, task_index, has_task = _resolve_task_for_binding(
                lookup, graph, control.binding_id
            ) if control.binding_id else ("", -1, False)
            control_task_types.append(task_type)
            control_task_indices.append(task_index)
            control_task_valid.append(has_task)
            if route_feature_dim and control.binding_id and route_source is not None:
                try:
                    route_value = _assignment_feature_value(
                        route_source,
                        plan.plan_id,
                        control.robot_id,
                        control.binding_id,
                    )
                except KeyError:
                    control_route_rows.append(
                        torch.zeros(route_feature_dim, device=device, dtype=dtype)
                    )
                    control_route_valid.append(False)
                else:
                    control_route_rows.append(
                        _padded_feature(
                            route_value,
                            route_feature_dim,
                            device=device,
                            dtype=dtype,
                        )
                    )
                    control_route_valid.append(True)
            else:
                control_route_rows.append(
                    torch.zeros(route_feature_dim, device=device, dtype=dtype)
                )
                control_route_valid.append(False)
            control_ordinal = len(control_robot) - 1
            refs = topology_source.get((control.robot_id, control.binding_id), ())
            for portal_id in sorted(str(value) for value in refs):
                matches = [
                    (node_type, ids[portal_id])
                    for node_type, ids in lookup.items()
                    if (node_type == "portal" or "topology" in node_type)
                    and portal_id in ids
                ]
                if len(matches) == 1:
                    control_portal_control.append(control_ordinal)
                    control_portal.append(int(matches[0][1]))

    def stack_or_empty(rows: Sequence[torch.Tensor], width: int) -> torch.Tensor:
        if rows:
            return torch.stack(tuple(rows))
        return torch.empty((0, width), device=device, dtype=dtype)

    return PlanActionTensor(
        plan_graph_index=torch.tensor(plan_graph, device=device, dtype=torch.long),
        assignment_plan_index=torch.tensor(assignment_plan, device=device, dtype=torch.long),
        assignment_hyperedge_index=torch.tensor(assignment_hyperedge, device=device, dtype=torch.long),
        hyperedge_plan_index=torch.tensor(hyperedge_plan, device=device, dtype=torch.long),
        robot_index=torch.tensor(robot_indices, device=device, dtype=torch.long),
        target_types=tuple(target_types),
        target_index=torch.tensor(target_indices, device=device, dtype=torch.long),
        task_types=tuple(task_types),
        task_index=torch.tensor(task_indices, device=device, dtype=torch.long),
        task_valid=torch.tensor(task_valid, device=device, dtype=torch.bool),
        role_features=stack_or_empty(roles, role_dim),
        assignment_features=stack_or_empty(assignment_rows, assignment_dim),
        binding_features=stack_or_empty(binding_rows, BINDING_FEATURE_DIM),
        route_features=stack_or_empty(route_rows, route_feature_dim),
        route_valid=torch.tensor(route_valid, device=device, dtype=torch.bool),
        assignment_portal_assignment_index=torch.tensor(
            assignment_portal_assignment, device=device, dtype=torch.long
        ),
        assignment_portal_index=torch.tensor(
            assignment_portal, device=device, dtype=torch.long
        ),
        control_plan_index=torch.tensor(control_plan, device=device, dtype=torch.long),
        control_robot_index=torch.tensor(control_robot, device=device, dtype=torch.long),
        control_target_types=tuple(control_target_types),
        control_target_index=torch.tensor(control_target_indices, device=device, dtype=torch.long),
        control_target_valid=torch.tensor(control_target_valid, device=device, dtype=torch.bool),
        control_task_types=tuple(control_task_types),
        control_task_index=torch.tensor(control_task_indices, device=device, dtype=torch.long),
        control_task_valid=torch.tensor(control_task_valid, device=device, dtype=torch.bool),
        control_arm_features=stack_or_empty(control_arms, CONTROL_ARM_DIM),
        control_binding_features=stack_or_empty(
            control_binding_rows, BINDING_FEATURE_DIM
        ),
        control_route_features=stack_or_empty(control_route_rows, route_feature_dim),
        control_route_valid=torch.tensor(control_route_valid, device=device, dtype=torch.bool),
        control_portal_control_index=torch.tensor(
            control_portal_control, device=device, dtype=torch.long
        ),
        control_portal_index=torch.tensor(
            control_portal, device=device, dtype=torch.long
        ),
        plan_features=stack_or_empty(plan_rows, plan_feature_dim),
        hyperedge_features=stack_or_empty(hyperedge_rows, hyperedge_feature_dim),
    )
