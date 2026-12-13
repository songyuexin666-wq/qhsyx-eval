"""M2 scoped condition contract; facts, deductions and forecasts stay separate.

This module does not certify physical execution or change planner admission.
References and evidence belong to audit storage, never to neural features.
"""
from dataclasses import dataclass
from enum import Enum
import json
from typing import Optional, Tuple

from .canonical import canonical_bytes, sha256_hex
from .contracts import RequestArm


SCHEMA_VERSION = 'entity_skill_feasibility_v3'
CONTEXT_VERSION = 'delivered_entity_task_context_v3'
EVIDENCE_VERSION = 'scoped_delivered_gate_evidence_v3'
CHANNELS = ('reachable', 'interactable', 'task_ready')
SKILLS = tuple(arm.value for arm in RequestArm)
INTERACTION_SKILLS = ('PRESS', 'PICK', 'PLACE', 'OPEN', 'CLOSE')
TARGETLESS_SKILLS = ('KEEP', 'HOLD')
PADDING, UNKNOWN, FALSE, TRUE = -2, -1, 0, 1
STATES = {
    'padding': (-2, False, False, False, False),
    'not_applicable': (-1, True, False, True, False),
    'unknown_applicability': (-1, True, True, False, False),
    'unknown_value': (-1, True, True, True, False),
    'known_false': (0, True, True, True, True),
    'known_true': (1, True, True, True, True),
}


class FactSource(str, Enum):
    OBSERVATION = 'delivered_observation'
    MANIFEST = 'complete_declared_robot_manifest'
    COMPILER = 'compiler_task_fact'
    RULE = 'scoped_rule_check_over_delivered_facts'
    EMPIRICAL_KB = 'empirical_kb'


@dataclass(frozen=True)
class Boundary:
    episode_id: str
    step: int
    snapshot_id: str
    revision: int

    def __post_init__(self):
        if not self.episode_id or not self.snapshot_id:
            raise ValueError('nonempty episode and snapshot identity required')
        if type(self.step) is not int or type(self.revision) is not int:
            raise ValueError('boundary counters must be integers')
        if self.step < 0 or self.revision < 0:
            raise ValueError('negative decision boundary')


def require_sha256(value):
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError('SHA256 must contain 64 lowercase hex characters')
    if any(char not in '0123456789abcdef' for char in value):
        raise ValueError('invalid SHA256')


@dataclass(frozen=True)
class Fact:
    """An explicitly delivered assertion, bound to one pre-action boundary.

    JSON bytes prevent later mutation of a caller-owned dict/list. A digest
    binds content for integrity, not authenticity: the producer must supply
    a real delivered evidence/manifest/compiler receipt as evidence_sha256.
    """
    boundary: Boundary
    path: Tuple[str, ...]
    payload: bytes
    source: FactSource
    scope: str
    evidence_sha256: str

    @classmethod
    def create(cls, boundary, path, value, source, scope, evidence_sha256):
        return cls(boundary, tuple(path), canonical_bytes(value), source,
                   scope, evidence_sha256)

    def __post_init__(self):
        if not isinstance(self.boundary, Boundary):
            raise ValueError('fact requires a decision boundary')
        if not self.path or any(not isinstance(x, str) or not x for x in self.path):
            raise ValueError('fact path requires nonempty string components')
        if not isinstance(self.source, FactSource) or not self.scope:
            raise ValueError('fact source/scope must be explicitly declared')
        require_sha256(self.evidence_sha256)
        if canonical_bytes(json.loads(self.payload)) != self.payload:
            raise ValueError('fact payload must be canonical JSON')

    @property
    def value(self):
        return json.loads(self.payload)


@dataclass(frozen=True)
class Check:
    name: str
    value: Optional[bool]
    evidence: Tuple[str, ...] = ()
    reason: str = ''

    def __post_init__(self):
        if not self.name or (self.value is not None and type(self.value) is not bool):
            raise ValueError('checks require a name and bool/unknown value')
        if self.value is not None and not self.evidence:
            raise ValueError('known checks require explicit evidence')
        for digest in self.evidence:
            require_sha256(digest)


@dataclass(frozen=True)
class Condition:
    """A deduction over explicit checks, with scoped reasons for audit."""
    state: str
    scope: str
    checks: Tuple[Check, ...] = ()
    reason: str = ''

    def __post_init__(self):
        if self.state not in STATES or not self.scope:
            raise ValueError('unknown condition state or missing scope')
        values = [check.value for check in self.checks]
        if self.state == 'known_true' and (not values or any(v is not True for v in values)):
            raise ValueError('a positive deduction needs all required checks')
        if self.state == 'known_false' and False not in values:
            raise ValueError('a negative deduction needs an evidenced blocker')

    @property
    def label(self):
        return STATES[self.state][0]

    @property
    def supervised(self):
        return STATES[self.state][-1]


def conjunction(checks, scope):
    checks = tuple(checks)
    # Contradictory evidence for this condition must not become certainty.
    if any(c.reason == 'conflicting_evidence' for c in checks):
        return Condition('unknown_value', scope, checks, 'conflicting_evidence')
    if any(c.value is False for c in checks):
        return Condition('known_false', scope, checks, 'explicit_blocker')
    if checks and all(c.value is True for c in checks):
        return Condition('known_true', scope, checks, 'all_required_checks_passed')
    return Condition('unknown_value', scope, checks, 'missing_required_evidence')


@dataclass(frozen=True)
class Forecast:
    """Model probabilities are not Facts and cannot become teacher labels."""
    origin: Boundary
    horizon: int
    probability: float

    def __post_init__(self):
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError('forecast horizon must be positive')
        if not 0. <= self.probability <= 1.:
            raise ValueError('forecast probability must be finite and in [0,1]')


@dataclass(frozen=True)
class EntityContext:
    key: str
    target_id: str
    binding_id: str
    task_id: str
    predicate_id: str
    skill: str
    matchable: bool


def schema_manifest():
    """Replay semantics identity; capacities/roster are checked separately."""
    result = dict(schema_version=SCHEMA_VERSION, context_version=CONTEXT_VERSION,
                  evidence_version=EVIDENCE_VERSION,
                  axes=['entity_task_context', 'robot_roster', 'request_arm', 'channel'],
                  channels=list(CHANNELS), skills=list(SKILLS),
                  interaction_skills=list(INTERACTION_SKILLS),
                  targetless_skills=list(TARGETLESS_SKILLS),
                  states={k: list(v) for k, v in STATES.items()},
                  label_dtype='int8', mask_dtype='bool',
                  skill_avail_scope='robot_local_support_not_target_dispatch',
                  reachable_scope='delivered_single_robot_path_reachability',
                  interactable_scope='target_preconditions_excluding_navigation',
                  task_ready_scope='compiler_precedence_and_hard_readiness',
                  source_vocab=[x.value for x in FactSource if x != FactSource.EMPIRICAL_KB],
                  normalizer='raw_condition_labels_v1',
                  target_offset_segments=1, joint_resource_complete=False,
                  joint_resource_authority='original_hard_execution_gate',
                  entity_families=['delivered_binding', 'compiler_task_goal'],
                  physical_execution_certified=False)
    return dict(result, schema_sha256=sha256_hex(result))
