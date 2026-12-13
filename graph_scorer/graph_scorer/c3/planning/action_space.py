from __future__ import annotations
import itertools
import math
from dataclasses import dataclass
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

MENU_CONTRACT_VERSION = "strict_legal_diverse_menu_v2"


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
    snapshot: PlanningSnapshot, members: Sequence[AtomicAssignment], incumbents=None
) -> Tuple[PlanControl, ...]:
    """Materialize one ASSIGN/KEEP/HOLD row for every alive robot."""
    assigned = {member.robot_id: member for member in members}
    incumbents = _incumbent_by_robot(snapshot) if incumbents is None else incumbents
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

def _plan_conflicts(snapshot: PlanningSnapshot, members: Sequence[AtomicAssignment], bmap=None) -> bool:
    # one assignment per robot
    if len({m.robot_id for m in members}) != len(members):
        return True
    bmap = _binding_by_id(snapshot) if bmap is None else bmap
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
    snapshot: PlanningSnapshot, members: Sequence[AtomicAssignment], bmap=None, incumbents=None
) -> PlanAction:
    ordered = tuple(sorted(members, key=lambda m: (m.robot_id, m.binding_id)))
    bmap = _binding_by_id(snapshot) if bmap is None else bmap
    keys = tuple(sorted({bmap[member.binding_id].conflict_key for member in ordered}))
    controls = _complete_controls(snapshot, ordered, incumbents)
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


class _LegalPlanBuilder:
    """Snapshot-local legality cache shared by proposals and menu enumeration."""
    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.atoms = frozenset(legal_atomic_assignments(snapshot))
        self.bindings = _binding_by_id(snapshot)
        self.incumbents = _incumbent_by_robot(snapshot)

    def build(self, members):
        selected = tuple(members)
        if not selected:
            return _make_status_quo_plan(self.snapshot)
        if any(member not in self.atoms for member in selected):
            raise ValueError("proposal selected an atom outside the hard-legal action set")
        if _plan_conflicts(self.snapshot, selected, self.bindings):
            raise ValueError("proposal selected mutually conflicting assignments")
        counts = {}
        for member in selected:
            counts[member.binding_id] = counts.get(member.binding_id, 0) + 1
        if any(self.bindings[key].coalition_required and count != 2
               for key, count in counts.items()):
            raise ValueError("hard coalition binding requires exactly two members")
        return _make_plan(self.snapshot, selected, self.bindings, self.incumbents)


def build_plan_from_members(snapshot, members):
    """Build a canonical hard-legal proposal; empty means witnessed KEEP/HOLD."""
    return _LegalPlanBuilder(snapshot).build(members)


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
            "menu_contract_version": MENU_CONTRACT_VERSION,
            "plans": tuple(plans),
            "provenance": dict(sorted((provenance or {}).items())),
        }
    )

class MenuEnumerationIncomplete(ValueError):
    """A capped prefix must never masquerade as an exhaustive menu."""


def _positive_limit(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(name + " must be a positive integer")
    return value


def _diverse_order(rows, arms, targets, distance, identity, status=lambda row: False, tier=lambda row: 0):
    """Cover interaction arms, then targets, then shortest actual route."""
    remaining = list(rows)
    seen_arms, seen_targets = set(), set()
    facts = {id(row): (set(arms(row)), set(targets(row)), distance(row), identity(row))
             for row in remaining}
    if any(not math.isfinite(fact[2]) or fact[2] < 0 for fact in facts.values()):
        raise ValueError('menu route distance must be finite and nonnegative')
    all_arms = set().union(*(fact[0] for fact in facts.values()))
    all_targets = set().union(*(fact[1] for fact in facts.values()))
    while remaining:
        if seen_arms == all_arms and seen_targets == all_targets:
            yield from sorted(remaining, key=lambda row: (
                not status(row), tier(row), facts[id(row)][2], facts[id(row)][3]))
            return
        def priority(row):
            arm_set, target_set, length, tie = facts[id(row)]
            return (not status(row), not bool(arm_set - seen_arms), tier(row),
                    not bool(target_set - seen_targets), length, tie)
        row = min(remaining, key=priority)
        remaining.remove(row)
        arm_set, target_set, _, _ = facts[id(row)]
        seen_arms.update(arm_set)
        seen_targets.update(target_set)
        yield row


def _pruned_atoms(builder, max_atoms_per_robot):
    if max_atoms_per_robot is not None:
        _positive_limit(max_atoms_per_robot, 'max_atoms_per_robot')
    by_robot = {}
    for atom in builder.atoms:
        by_robot.setdefault(atom.robot_id, []).append(atom)
    for robot, rows in by_robot.items():
        ordered = _diverse_order(rows,
            arms=lambda a: [a.request_arm] if a.request_arm in INTERACTION_REQUEST_ARMS else [],
            targets=lambda a: [a.target_id],
            distance=lambda a: float(builder.snapshot.route_for(a.robot_id, a.binding_id).distance_m),
            identity=sha256_hex)
        by_robot[robot] = list(itertools.islice(ordered, max_atoms_per_robot))
    return by_robot


def _iter_builder_plans(builder, by_robot, max_pair_coalition):
    yield builder.build(())
    robots = sorted(by_robot)
    for size in range(1, len(robots) + 1):
        for selected_robots in itertools.combinations(robots, size):
            for members in itertools.product(*(by_robot[r] for r in selected_robots)):
                if max_pair_coalition < 2 and any(builder.bindings[m.binding_id].coalition_required for m in members):
                    continue
                try:
                    plan = builder.build(members)
                except ValueError:
                    continue
                yield plan


def iter_legal_plans(snapshot, *, max_atoms_per_robot=None, max_candidates=None,
                     max_pair_coalition=2):
    """Shared strict domain; cap raises after yielding the allowed prefix.

    None disables atomic pruning, as required by the exhaustive oracle.
    """
    if max_candidates is not None:
        _positive_limit(max_candidates, 'max_candidates')
    _positive_limit(max_pair_coalition, 'max_pair_coalition')
    builder = _LegalPlanBuilder(snapshot)
    atoms = _pruned_atoms(builder, max_atoms_per_robot)
    for count, plan in enumerate(_iter_builder_plans(builder, atoms, max_pair_coalition)):
        if max_candidates is not None and count >= max_candidates:
            raise MenuEnumerationIncomplete('max_candidates reached; full denominator unknown')
        yield plan


@dataclass(frozen=True)
class LegalPlanEnumeration:
    plans: Tuple[PlanAction, ...]
    complete: bool
    observed_candidates: int
    total_candidates: Optional[int]
    menu_contract_version: str = MENU_CONTRACT_VERSION


def enumerate_legal_plans(snapshot, *, max_atoms_per_robot=None, max_candidates=None,
                          max_pair_coalition=2):
    plans = []
    try:
        plans.extend(iter_legal_plans(snapshot, max_atoms_per_robot=max_atoms_per_robot,
            max_candidates=max_candidates, max_pair_coalition=max_pair_coalition))
    except MenuEnumerationIncomplete:
        return LegalPlanEnumeration(tuple(plans), False, len(plans) + 1, None)
    return LegalPlanEnumeration(tuple(plans), True, len(plans), len(plans))


def rank_plan_menu(snapshot, plans):
    """Deterministic ordering is a versioned contract, not a slot identity."""
    routes = {(m.robot_id, m.binding_id): snapshot.route_for(m.robot_id, m.binding_id)
              for p in plans for m in p.members}
    return list(_diverse_order(plans,
        arms=lambda p: [m.request_arm for m in p.members if m.request_arm in INTERACTION_REQUEST_ARMS],
        targets=lambda p: [m.target_id for m in p.members],
        distance=lambda p: sum(float(routes[m.robot_id, m.binding_id].distance_m) for m in p.members),
        identity=sha256_hex, status=lambda p: p.status_quo,
        # Keep all bounded atomic treatments representable before spending
        # slots on independent joint combinations. A hard pair is one treatment.
        tier=lambda p: len({m.binding_id for m in p.members}) > 1))


def build_plan_menu(snapshot, max_pair_coalition=2, max_plan_actions=64,
                    max_atoms_per_robot=None, *, max_candidates=None):
    _positive_limit(max_plan_actions, 'max_plan_actions')
    plans = list(iter_legal_plans(snapshot, max_atoms_per_robot=max_atoms_per_robot,
        max_candidates=max_candidates, max_pair_coalition=max_pair_coalition))
    return rank_plan_menu(snapshot, plans)[:max_plan_actions]


def build_exhaustive_collection_menu(snapshot, *, include_sparse_joint=True,
                                     max_joint_members=None, max_candidates=None):
    """Strict untruncated online domain; former sparse approximations rejected."""
    alive = sum(robot.alive for robot in snapshot.robots)
    if not include_sparse_joint or (max_joint_members is not None and max_joint_members < alive):
        raise ValueError('exhaustive collection cannot restrict the legal joint domain')
    return rank_plan_menu(snapshot, list(iter_legal_plans(snapshot, max_candidates=max_candidates)))


def menu_digest(snapshot, max_pair_coalition=2, max_plan_actions=64, *, collection_mode=False):
    menu = (build_exhaustive_collection_menu(snapshot) if collection_mode else
            build_plan_menu(snapshot, max_pair_coalition=max_pair_coalition,
                            max_plan_actions=max_plan_actions))
    return explicit_plan_menu_digest(menu)
