from __future__ import annotations
import itertools
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from .canonical import sha256_hex
from .contracts import (
    AtomicAssignment, PlanningSnapshot, INTERACTION_REQUEST_ARMS,
    PlanAction, PlanControl, RequestArm,
    RobotCapability, SpatialBindingV3, STATUS_REQUEST_ARMS
)
from .precedence import filter_precedence_ready
from .semantic import check_semantic_gate
from .route import check_route_gate

def _robot_map(snapshot: PlanningSnapshot) -> Dict[str, RobotCapability]:
    return {r.robot_id: r for r in snapshot.robots}

def legal_atomic_assignments(snapshot: PlanningSnapshot) -> List[AtomicAssignment]:
    atoms: List[AtomicAssignment] = []
    for b in filter_precedence_ready(snapshot.bindings):
        for robot in snapshot.robots:
            if not robot.alive:
                continue
            route = snapshot.route_for(robot.robot_id, b.binding_id)
            if route is None:
                # A production per-robot route table is fail-closed.  The
                # legacy probe contract is handled by route_for itself.
                continue
            route_ok, _ = check_route_gate(
                b, snapshot.reservations, route_override=route
            )
            if not route_ok:
                continue
            sem_ok, _ = check_semantic_gate(robot, b)
            if not sem_ok:
                continue
            atoms.append(
                AtomicAssignment(
                    robot_id=robot.robot_id,
                    binding_id=b.binding_id,
                    target_id=b.target_id,
                    request_arm=b.request_arm,
                    role=b.required_role,
                )
            )
    return atoms

def _binding_by_id(snapshot: PlanningSnapshot) -> Dict[str, SpatialBindingV3]:
    return {b.binding_id: b for b in snapshot.bindings}


def _incumbent_by_robot(snapshot: PlanningSnapshot) -> Dict[str, PlanControl]:
    """Validate externally witnessed residual controls without inventing work."""
    robot_ids = {robot.robot_id for robot in snapshot.robots}
    incumbents: Dict[str, PlanControl] = {}
    for control in snapshot.incumbent_controls:
        if control.robot_id not in robot_ids:
            raise ValueError("incumbent control references unknown robot")
        if control.robot_id in incumbents:
            raise ValueError("duplicate incumbent control for robot")
        if control.arm not in STATUS_REQUEST_ARMS:
            raise ValueError("snapshot incumbent must be KEEP or HOLD")
        incumbents[control.robot_id] = control
    return incumbents


def _complete_controls(
    snapshot: PlanningSnapshot, members: Sequence[AtomicAssignment]
) -> Tuple[PlanControl, ...]:
    """Materialize one ASSIGN/KEEP/HOLD row for every alive robot."""
    assigned = {member.robot_id: member for member in members}
    incumbents = _incumbent_by_robot(snapshot)
    controls: List[PlanControl] = []
    for robot in sorted(snapshot.robots, key=lambda value: value.robot_id):
        if not robot.alive:
            continue
        member = assigned.get(robot.robot_id)
        if member is not None:
            controls.append(
                PlanControl(
                    robot_id=robot.robot_id,
                    arm=member.request_arm,
                    binding_id=member.binding_id,
                    target_id=member.target_id,
                )
            )
            continue
        incumbent = incumbents.get(robot.robot_id)
        controls.append(
            incumbent
            if incumbent is not None
            else PlanControl(robot_id=robot.robot_id, arm=RequestArm.HOLD)
        )
    return tuple(controls)

def _plan_conflicts(snapshot: PlanningSnapshot, members: Sequence[AtomicAssignment]) -> bool:
    # one assignment per robot
    if len({m.robot_id for m in members}) != len(members):
        return True
    bmap = _binding_by_id(snapshot)
    groups: Dict[str, List[AtomicAssignment]] = {}
    for member in members:
        groups.setdefault(member.binding_id, []).append(member)
    for binding_id, group in groups.items():
        if len(group) == 1:
            continue
        binding = bmap[binding_id]
        if len(group) != 2 or not binding.coalition_required:
            return True
    # Conflict keys are exclusive across different hyperedges.  Two members
    # of the same bounded-pair coalition consume one key together.
    key_owner: Dict[str, str] = {}
    for binding_id in groups:
        key = bmap[binding_id].conflict_key
        if not key:
            continue
        if key in key_owner and key_owner[key] != binding_id:
            return True
        key_owner[key] = binding_id
    return False


def _make_plan(
    snapshot: PlanningSnapshot, members: Sequence[AtomicAssignment]
) -> PlanAction:
    ordered = tuple(sorted(members, key=lambda m: (m.robot_id, m.binding_id)))
    bmap = _binding_by_id(snapshot)
    keys = tuple(sorted({bmap[member.binding_id].conflict_key for member in ordered}))
    controls = _complete_controls(snapshot, ordered)
    body = {
        "members": [
        {
            "robot_id": member.robot_id,
            "binding_id": member.binding_id,
            "target_id": member.target_id,
            "request_arm": member.request_arm.value,
            "role": member.role,
        }
        for member in ordered
        ],
        "controls": [
            {
                "robot_id": control.robot_id,
                "arm": control.arm.value,
                "binding_id": control.binding_id,
                "target_id": control.target_id,
            }
            for control in controls
        ],
    }
    return PlanAction(
        plan_id="plan:" + sha256_hex(body),
        members=ordered,
        conflict_keys=keys,
        controls=controls,
    )


def _make_status_quo_plan(snapshot: PlanningSnapshot) -> PlanAction:
    controls = _complete_controls(snapshot, ())
    return PlanAction(
        plan_id="status_quo:"
        + sha256_hex(
            [
                {
                    "robot_id": control.robot_id,
                    "arm": control.arm.value,
                    "binding_id": control.binding_id,
                    "target_id": control.target_id,
                }
                for control in controls
            ]
        ),
        members=tuple(),
        conflict_keys=tuple(),
        status_quo=True,
        controls=controls,
    )


def build_plan_from_members(
    snapshot: PlanningSnapshot,
    members: Sequence[AtomicAssignment],
) -> PlanAction:
    """Build one canonical, hard-legal plan from externally selected atoms.

    Candidate generators are not an authority over action legality.  This
    public builder rechecks every selected atom against the exact snapshot and
    applies the same coalition/conflict rules as exhaustive menu generation.
    An empty selection denotes the explicit KEEP/HOLD status quo.
    """

    selected = tuple(members)
    if not selected:
        return _make_status_quo_plan(snapshot)
    legal = set(legal_atomic_assignments(snapshot))
    unknown = [member for member in selected if member not in legal]
    if unknown:
        raise ValueError("proposal selected an atom outside the hard-legal action set")
    if _plan_conflicts(snapshot, selected):
        raise ValueError("proposal selected mutually conflicting assignments")
    binding_map = _binding_by_id(snapshot)
    group_sizes: Dict[str, int] = {}
    for member in selected:
        group_sizes[member.binding_id] = group_sizes.get(member.binding_id, 0) + 1
    for binding_id, count in group_sizes.items():
        binding = binding_map[binding_id]
        if binding.coalition_required and count != 2:
            raise ValueError("hard coalition binding requires exactly two members")
    return _make_plan(snapshot, selected)


def validate_plan_action(
    snapshot: PlanningSnapshot,
    plan: PlanAction,
) -> None:
    """Fail closed unless ``plan`` is the canonical plan for this snapshot."""

    canonical = build_plan_from_members(snapshot, plan.members)
    if plan != canonical:
        raise ValueError("PlanAction differs from the canonical hard-legal plan")


def explicit_plan_menu_digest(
    plans: Sequence[PlanAction],
    *,
    provenance: Optional[Mapping[str, Any]] = None,
) -> str:
    """Hash the menu that was actually scored, including proposal provenance."""

    if not plans:
        raise ValueError("explicit plan menu cannot be empty")
    return sha256_hex(
        {
            "plans": tuple(plans),
            "provenance": dict(sorted((provenance or {}).items())),
        }
    )

def build_plan_menu(
    snapshot: PlanningSnapshot,
    max_pair_coalition: int = 2,
    max_plan_actions: int = 64,
    max_atoms_per_robot: Optional[int] = None,
) -> List[PlanAction]:
    atoms = legal_atomic_assignments(snapshot)
    if max_atoms_per_robot is not None:
        if isinstance(max_atoms_per_robot,bool) or int(max_atoms_per_robot)<1:
            raise ValueError('max_atoms_per_robot must be positive')
        bmap=_binding_by_id(snapshot)
        selected=[]
        for robot in sorted({atom.robot_id for atom in atoms}):
            rows=[atom for atom in atoms if atom.robot_id==robot]
            def priority(atom):
                binding=bmap[atom.binding_id]
                route=snapshot.route_for(atom.robot_id,atom.binding_id)
                return (0 if binding.coalition_required else
                        1 if atom.request_arm in INTERACTION_REQUEST_ARMS else 2,
                        float(route.distance_m),sha256_hex(atom))
            selected.extend(sorted(rows,key=priority)[:int(max_atoms_per_robot)])
        atoms=selected

    plans: List[PlanAction] = [_make_status_quo_plan(snapshot)]

    # Singles. A hard coalition binding is never silently downgraded to solo.
    bmap = _binding_by_id(snapshot)
    for a in atoms:
        b = bmap[a.binding_id]
        if not b.coalition_required:
            plans.append(_make_plan(snapshot, (a,)))

    # Complete conflict-free joint plans for the alive roster.  A hyperedge
    # may contain at most two robots, while a whole plan may contain several
    # independent hyperedges (e.g. three robots on three frontier patches).
    max_members = sum(1 for robot in snapshot.robots if robot.alive)
    if max_members >= 2:
        for size in range(2, max_members + 1):
          for members in itertools.combinations(atoms, size):
            if _plan_conflicts(snapshot, members):
              continue
            group_sizes: Dict[str, int] = {}
            for member in members:
              group_sizes[member.binding_id] = group_sizes.get(member.binding_id, 0) + 1
            if any(count > max_pair_coalition for count in group_sizes.values()):
              continue
            plans.append(_make_plan(snapshot, members))

    # Keep every bounded atomic treatment representable before spending the
    # remaining slots on combinatorial joint plans.  Hash-only truncation can
    # otherwise fill the menu with frontier combinations and remove a rare
    # legal interaction such as elevator SELECT entirely.
    unique = {sha256_hex(p): p for p in plans}
    def menu_priority(plan: PlanAction) -> Tuple[int, str]:
        if plan.status_quo:
            group = 0
        elif len(plan.members) == 1:
            group = 1 if plan.members[0].request_arm in INTERACTION_REQUEST_ARMS else 2
        else:
            group = 3 if any(member.request_arm in INTERACTION_REQUEST_ARMS
                             for member in plan.members) else 4
        return group, sha256_hex(plan)
    ordered = sorted(unique.values(), key=menu_priority)
    if max_plan_actions <= 0:
        raise ValueError("max_plan_actions must be positive")
    return ordered[: int(max_plan_actions)]


def build_exhaustive_collection_menu(
    snapshot: PlanningSnapshot,
    *,
    include_sparse_joint: bool = True,
    max_joint_members: int = 3,
) -> List[PlanAction]:
    """Build the untruncated formal collection menu for one before-state."""
    if isinstance(max_joint_members, bool) or int(max_joint_members) < 2:
        raise ValueError("max_joint_members must be at least two")

    bmap = _binding_by_id(snapshot)
    # Formal collection includes every hard-legal treatment.  Restricting
    # this menu to frontiers would make interaction controls representable
    # online but impossible to supervise from exact-before-state branches.
    atoms = list(legal_atomic_assignments(snapshot))
    atoms.sort(
        key=lambda atom: (
            str(atom.target_id), str(atom.robot_id), str(atom.binding_id)
        )
    )

    plans: List[PlanAction] = [_make_status_quo_plan(snapshot)]

    # Retain every hard-reachable robot/frontier pair exactly once.
    for atom in atoms:
        plans.append(_make_plan(snapshot, (atom,)))

    if include_sparse_joint and len(atoms) >= 2:
        alive_count = sum(1 for robot in snapshot.robots if robot.alive)
        upper = min(int(max_joint_members), alive_count)
        for size in range(2, upper + 1):
            for members in itertools.combinations(atoms, size):
                if len({member.robot_id for member in members}) != size:
                    continue
                if len({member.target_id for member in members}) == 1 and not all(
                    bmap[member.binding_id].coalition_required for member in members
                ):
                    continue
                if _plan_conflicts(snapshot, members):
                    continue
                plans.append(_make_plan(snapshot, members))

    unique = {sha256_hex(plan): plan for plan in plans}
    return sorted(
        unique.values(),
        key=lambda plan: (
            not plan.status_quo,
            tuple(
                (control.robot_id, control.arm.value, control.binding_id)
                for control in plan.controls
            ),
            plan.plan_id,
        ),
    )

def menu_digest(
    snapshot: PlanningSnapshot,
    max_pair_coalition: int = 2,
    max_plan_actions: int = 64,
    *,
    collection_mode: bool = False,
) -> str:
    menu = (
        build_exhaustive_collection_menu(snapshot)
        if collection_mode
        else build_plan_menu(
            snapshot,
            max_pair_coalition=max_pair_coalition,
            max_plan_actions=max_plan_actions,
        )
    )
    return sha256_hex(
        menu
    )
