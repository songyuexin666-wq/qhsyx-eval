"""Evidence-only M2 adapter over a frozen delivered PlanningSnapshot.

No menu or simulator object is accepted. Producers attest individual facts;
plain dataclass defaults never silently become supervised truth.
"""
from dataclasses import dataclass
import math

from .canonical import canonical_bytes, sha256_hex
from .contracts import (BindingKind, QueryStatus, TrackStatus, RouteStatus,
                        SKILL_NAME_BY_REQUEST_ARM, RequestArm)
from .feasibility_contract import (
    Boundary, Check, Condition, EntityContext, Fact, FactSource, SKILLS,
    CHANNELS, INTERACTION_SKILLS, TARGETLESS_SKILLS, CONTEXT_VERSION, conjunction,
)
from .closed_door_gate import closed_door_clear_check


_MISSING = object()
OBSERVED = (FactSource.OBSERVATION, FactSource.RULE)
COMPILER = (FactSource.COMPILER,)
MANIFEST = (FactSource.MANIFEST,)


class EvidenceBook:
    """Producer boundary is explicit; wrong-time facts fail closed."""
    def __init__(self, boundary, facts=()):
        if not isinstance(boundary, Boundary):
            raise ValueError('Boundary required')
        self.boundary = boundary
        self._facts = {}
        self._used = set()
        for fact in facts:
            if not isinstance(fact, Fact):
                raise ValueError('only delivered Facts accepted, never Forecasts')
            if fact.boundary != boundary:
                raise ValueError('fact belongs to another decision boundary')
            self._facts.setdefault(fact.path, []).append(fact)

    def resolve(self, path, *, expected=_MISSING, sources=(), scope):
        rows = self._facts.get(tuple(path), ())
        if not rows:
            return _MISSING, (), 'missing_evidence'
        self._used.add(tuple(path))
        if any(row.source not in sources or row.scope != scope for row in rows):
            return _MISSING, (), 'incorrect_evidence_source_or_scope'
        if len({row.payload for row in rows}) != 1:
            return _MISSING, tuple(row.evidence_sha256 for row in rows), 'conflicting_evidence'
        value = rows[0].value
        if expected is not _MISSING and canonical_bytes(value) != canonical_bytes(expected):
            raise ValueError('delivered evidence disagrees with snapshot: ' + '/'.join(path))
        return value, tuple(sorted({row.evidence_sha256 for row in rows})), ''

    def used_facts(self):
        return tuple(row for path in sorted(self._used) for row in self._facts[path])

    def has(self,path):
        return tuple(path) in self._facts

    def check(self, path, predicate, *, expected=_MISSING, sources=OBSERVED, scope):
        value, hashes, reason = self.resolve(path, expected=expected, sources=sources, scope=scope)
        if value is _MISSING:
            return Check('/'.join(path), None, hashes, reason)
        answer = predicate(value)
        if answer is None:
            return Check('/'.join(path), None, hashes, 'insufficient_evidence')
        if type(answer) is not bool:
            raise ValueError('evidence predicate must return bool or None')
        return Check('/'.join(path), answer, hashes, '' if answer else 'explicit_blocker')


@dataclass(frozen=True)
class ConditionFrame:
    boundary: Boundary
    robot_ids: tuple
    contexts: tuple
    conditions: dict
    skills: dict
    facts: tuple


def _is_true(value):
    if type(value) is not bool:
        raise ValueError('boolean fact required')
    return value


def _numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def _context(boundary, binding, book):
    path = ('binding', binding.binding_id, 'entity_identity')
    if binding.conflict_key.startswith('static_hint:'):
        identity, _, _ = book.resolve(path, sources=COMPILER, scope='declared_target_identity')
    else:
        identity, _, _ = book.resolve(path, sources=OBSERVED, scope='target_identity')
    matchable = identity is not _MISSING
    if matchable:
        if (not isinstance(identity, dict) or set(identity) != {'target_id', 'identity', 'generation'}
                or identity['target_id'] != binding.target_id
                or not isinstance(identity['identity'], str) or not identity['identity']
                or type(identity['generation']) is not int or identity['generation'] < 0):
            raise ValueError('invalid delivered entity identity')
        # target_id is a routing reference, not persistent physical identity.
        # In particular frontier patch ids include the current map hash.
        identity = dict(identity=identity['identity'],generation=identity['generation'])
    else:
        # Current-frame labels remain usable, but no transition identity is invented.
        identity = dict(local_snapshot=boundary.snapshot_id, revision=boundary.revision,
                        binding=binding.binding_id, unmatchable=True)
    parameters = dict(skill=binding.request_arm.value, kind=binding.kind.value,
                      required_role=binding.required_role,
                      requires_open_vocab=binding.requires_open_vocab,
                      requires_dual_arm_grasp=binding.requires_dual_arm_grasp,
                      min_manip_reach=binding.min_manip_reach,
                      coalition_required=binding.coalition_required)
    # PLACE/compound target parameters not carried by binding are mandatory
    # explicit identity metadata, otherwise cross-time pairing stays disabled.
    extra, _, _ = book.resolve(('binding', binding.binding_id, 'parameters'),
                               sources=COMPILER, scope='context_parameters')
    if extra is _MISSING:
        matchable = False
    else:
        if (not isinstance(extra, dict) or set(extra) != {'complete','values'}
                or type(extra['complete']) is not bool or not isinstance(extra['values'],dict)):
            raise ValueError('context parameters require explicit completeness and values')
        if not extra['complete']:
            matchable = False
        if binding.request_arm == RequestArm.PLACE:
            if any(not isinstance(extra['values'].get(k),str) or not extra['values'][k]
                   for k in ('object_identity','destination_identity')):
                matchable = False
        parameters['executor_parameters'] = extra['values']
    key = sha256_hex(dict(version=CONTEXT_VERSION,
                          episode=boundary.episode_id, identity=identity,
                          task=binding.source_task_id, predicate=binding.completion_predicate_id,
                          parameters=parameters))
    return EntityContext(key, binding.target_id, binding.binding_id,
                         binding.source_task_id, binding.completion_predicate_id,
                         binding.request_arm.value, matchable)


def _skill_support(robot, arm, snapshot, book):
    prefix = ('robot', robot.robot_id)
    checks = [book.check(prefix + ('alive',), _is_true, expected=robot.alive,
                         sources=OBSERVED + MANIFEST, scope='robot_state')]
    if arm == RequestArm.HOLD:
        return conjunction(checks, 'robot_local_support')
    if arm == RequestArm.KEEP:
        incumbent = next((c for c in snapshot.incumbent_controls
                          if c.robot_id == robot.robot_id), None)
        checks.append(book.check(prefix + ('incumbent',),
                                  lambda v: v is not None and v['arm'] == 'KEEP',
                                  expected=incumbent, scope='incumbent_controls_complete'))
        return conjunction(checks, 'robot_local_support')
    required = SKILL_NAME_BY_REQUEST_ARM.get(arm)
    if required is None:
        # Plain navigation support is not inferred from an empty skill profile.
        checks.append(book.check(prefix + ('navigation_supported',), _is_true,
                                  sources=MANIFEST, scope='robot_capabilities'))
    else:
        checks.append(book.check(prefix + ('skill_profile',),
                                  lambda v: required in v,
                                  expected=sorted(robot.skill_profile),
                                  sources=MANIFEST, scope='robot_capabilities_complete'))
    return conjunction(checks, 'robot_local_support')


def _reachable(snapshot, binding, robot, book):
    scope = 'delivered_robot_route_admission'
    if snapshot.route_contract_version == 'legacy_binding_route_probe_v1':
        return Condition('unknown_value', scope, reason='legacy_route_not_robot_specific')
    route = snapshot.route_for(robot.robot_id, binding.binding_id)
    if route is None:
        return Condition('unknown_value', scope, reason='missing_robot_route')
    prefix = ('route', robot.robot_id, binding.binding_id)
    provenance = [
        book.check(prefix + ('delivered',), _is_true, expected=route.delivered, scope='route_admission'),
        book.check(prefix + ('route_sha256',),
                   lambda v: isinstance(v, str) and len(v) == 64 and all(c in '0123456789abcdef' for c in v),
                   expected=route.route_sha256, scope='route_admission'),
        book.check(prefix + ('map_evidence_id',), lambda v: bool(v),
                   expected=route.map_evidence_id, scope='route_admission'),
        book.check(prefix + ('map_revision',), lambda v: type(v) is int and v >= 0,
                   expected=route.map_revision, scope='route_admission'),
        book.check(('map', route.map_evidence_id or 'missing', 'revision'),
                   lambda v: type(v) is int and v == route.map_revision,
                   scope='delivered_map_revision'),
    ]
    if any(c.value is not True for c in provenance):
        return Condition('unknown_value', scope, tuple(provenance), 'route_provenance_incomplete')
    checks = list(provenance)
    if book.has(prefix+('observed_blockage_clear',)):
        checks.append(book.check(prefix+('observed_blockage_clear',),_is_true,scope='route_admission'))
    gate_check=closed_door_clear_check(book,prefix)
    if gate_check is not None:
        checks.append(gate_check)
    def clearance(values):
        if not all(_numeric(v) and v >= 0 for v in values):
            raise ValueError('invalid route clearance')
        return values[0] >= values[1]
    checks.extend([
        book.check(prefix + ('clearance',), clearance,
                   expected=[route.clearance_m, route.required_clearance_m], scope='route_admission'),
        book.check(prefix + ('discovered_portal',), _is_true,
                   expected=route.discovered_portal, scope='route_admission'),
        book.check(prefix + ('quarantine',), lambda v: not _is_true(v),
                   expected=route.quarantine, scope='route_admission'),
    ])
    def reservation_clear(rows):
        return not any(route.corridor_id and row['corridor_id'] == route.corridor_id
                       and route.direction and row['direction']
                       and route.direction != row['direction'] for row in rows)
    checks.append(book.check(('snapshot', 'reservations'), reservation_clear,
                              expected=snapshot.reservations, scope='reservations_complete'))
    if binding.request_arm == RequestArm.TRAVERSE_STAIR:
        portal = binding.stair_portal
        if portal is None:
            checks.append(Check('stair_portal', None, reason='missing_stair_evidence'))
        else:
            checks.append(book.check(('binding', binding.binding_id, 'stair_portal'),
                                      lambda v: True, expected=portal, scope='stair_geometry'))
            checks.append(book.check(('robot', robot.robot_id, 'stair_adaptation'),
                                      lambda v: (v['embodiment'] != 'wheeled'
                                          and v['embodiment'] in portal.traversal_verified_by_embodiment
                                          and len(v['continuous_capability']) > 0
                                          and v['continuous_capability'][0] >= portal.riser_height_m),
                                      expected=dict(embodiment=robot.embodiment,
                                                    continuous_capability=robot.continuous_capability),
                                      sources=MANIFEST, scope='robot_capabilities_complete'))
    return conjunction(checks, scope)


def _semantic_preconditions(binding):
    q, track = binding.semantic_query, binding.semantic_track
    if q is not None:
        if q.status != QueryStatus.ACTIVE and binding.kind != BindingKind.SEMANTIC_TRACK:
            return False
        if q.requires_open_vocab and (not q.object_semantics_enabled or q.route_status != RouteStatus.READY):
            return False
    if binding.kind == BindingKind.SEMANTIC_TRACK:
        return track is not None and track.status == TrackStatus.CONFIRMED
    return True


def _interactable(binding, robot, book, support):
    scope = 'target_preconditions_excluding_navigation:dispatch'
    if binding.request_arm.value not in INTERACTION_SKILLS:
        return Condition('not_applicable', scope, reason='navigation_not_interaction')
    bp, rp = ('binding', binding.binding_id), ('robot', robot.robot_id)
    checks = list(support.checks)
    requirements = dict(required_role=binding.required_role,
                        requires_open_vocab=binding.requires_open_vocab,
                        requires_dual_arm_grasp=binding.requires_dual_arm_grasp,
                        min_manip_reach=binding.min_manip_reach)
    requirement_check = book.check(bp + ('capability_requirements',), lambda v: True,
                                   expected=requirements, sources=COMPILER, scope='interaction_requirements')
    checks.append(requirement_check)
    capability_check = book.check(rp + ('capability_values',),
                              lambda v: (binding.required_role in v['roles']
                                  and (not binding.requires_open_vocab or v['supports_open_vocab_instance'])
                                  and (not binding.requires_dual_arm_grasp or v['supports_dual_arm_grasp'])
                                  and v['manip_reach'] >= binding.min_manip_reach
                                  and (binding.semantic_query is None
                                       or binding.semantic_query.operation not in ('pick', 'grasp', 'place')
                                       or v['supports_dual_arm_grasp'])),
                              expected=dict(roles=sorted(robot.roles),
                                            supports_open_vocab_instance=robot.supports_open_vocab_instance,
                                            supports_dual_arm_grasp=robot.supports_dual_arm_grasp,
                                            manip_reach=robot.manip_reach),
                              sources=MANIFEST, scope='robot_capabilities_complete')
    checks.append(capability_check if requirement_check.value is True else
                  Check('capability_comparison', None, reason='unproven_binding_requirements'))
    checks.append(book.check(bp + ('semantic_state',), lambda v: _semantic_preconditions(binding),
                              expected=dict(query=binding.semantic_query, track=binding.semantic_track),
                              scope='semantic_state_complete'))
    required, hashes, reason = book.resolve(bp + ('interaction_requirements',),
                                            sources=COMPILER, scope='interaction_requirements')
    if required is _MISSING:
        checks.append(Check('interaction_requirements', None, hashes, reason))
    else:
        if (not isinstance(required, dict) or set(required) != {'stage', 'skill', 'checks'}
                or required['stage'] != 'dispatch' or required['skill'] != binding.request_arm.value
                or not isinstance(required['checks'], list) or not required['checks']
                or any(not isinstance(x, str) or not x for x in required['checks'])
                or len(set(required['checks'])) != len(required['checks'])):
            raise ValueError('explicit nonempty per-skill dispatch requirements required')
        checks.append(Check('interaction_requirements_complete', True, hashes))
        for name in required['checks']:
            checks.append(book.check(('interaction', robot.robot_id, binding.binding_id, name),
                                      _is_true, scope='interaction_dispatch'))
    return conjunction(checks, scope)


def adapt_snapshot(snapshot, evidence, robot_ids):
    """Extract current conditions before legal-atom/menu filtering.

    Evidence is supplied by a delivered producer, not fabricated by this
    adapter. Missing producers yield unknowns and explicit coverage loss.
    """
    if not isinstance(evidence, EvidenceBook):
        raise ValueError('EvidenceBook required')
    boundary = evidence.boundary
    if (snapshot.snapshot_id, snapshot.revision) != (boundary.snapshot_id, boundary.revision):
        raise ValueError('snapshot/evidence revision mismatch')
    roster = tuple(robot_ids)
    robots = {r.robot_id: r for r in snapshot.robots}
    if (not roster or len(set(roster)) != len(roster)
            or len(robots) != len(snapshot.robots) or set(roster) != set(robots)):
        raise ValueError('exact stable snapshot roster required, including inactive robots')
    if len({b.binding_id for b in snapshot.bindings}) != len(snapshot.bindings):
        raise ValueError('duplicate binding identity')
    route_pairs = [(r.robot_id, r.binding_id) for r in snapshot.robot_binding_routes]
    if len(set(route_pairs)) != len(route_pairs):
        raise ValueError('ambiguous robot-specific routes')
    contexts = sorted((_context(boundary, b, evidence) for b in snapshot.bindings), key=lambda x: x.key)
    if len({c.key for c in contexts}) != len(contexts):
        raise ValueError('duplicate entity-task context requires upstream disambiguation')
    bindings = {b.binding_id: b for b in snapshot.bindings}
    support = {(r, s): _skill_support(robots[r], RequestArm(s), snapshot, evidence)
               for r in roster for s in SKILLS}
    conditions = {}
    for context in contexts:
        binding = bindings[context.binding_id]
        ready = conjunction([
            evidence.check(('binding', binding.binding_id, 'precedence_ready'), _is_true,
                           expected=binding.precedence_ready, sources=COMPILER, scope='task_readiness'),
            evidence.check(('binding', binding.binding_id, 'hard_ready'), _is_true,
                           expected=binding.hard_ready, sources=COMPILER, scope='task_readiness'),
        ], 'compiler_precedence_and_hard_readiness')
        for robot_id in roster:
            for skill in SKILLS:
                if skill in TARGETLESS_SKILLS:
                    rows = [Condition('not_applicable', 'targetless_control', reason='no_target')]*3
                elif skill != context.skill:
                    rows = [Condition('unknown_applicability', 'unobserved_skill_variant',
                                      reason='binding_does_not_certify_other_skills')]*3
                else:
                    rows = [_reachable(snapshot, binding, robots[robot_id], evidence),
                            _interactable(binding, robots[robot_id], evidence, support[robot_id, skill]),
                            ready]
                for channel, condition in zip(CHANNELS, rows):
                    conditions[context.key, robot_id, skill, channel] = condition
    return ConditionFrame(boundary, roster, tuple(contexts), conditions, support,
                          evidence.used_facts())
