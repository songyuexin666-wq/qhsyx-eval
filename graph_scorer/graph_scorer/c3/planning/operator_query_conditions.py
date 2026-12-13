"""Persistent atomic dispatch queries over delivered typed targets.

These queries are not executable bindings or task certificates. They keep
OPEN/CLOSE and inventory preconditions observable after a task binding retires.
Navigation and compiler task readiness remain unknown. PLACE is explicitly an
existential inventory query, not a claim about a particular carried object.
"""
from dataclasses import replace
import math

from .canonical import sha256_hex
from .feasibility_contract import (
    CHANNELS, SKILLS, TARGETLESS_SKILLS, CONTEXT_VERSION, EntityContext,
    Fact, FactSource, Check, Condition, conjunction,
)

SCHEMA = 'persistent_observed_operator_queries_v1'
QUERY_PREFIX = 'operator-query:'
KINDS = {'door': ('OPEN', 'CLOSE'), 'object': ('PICK',),
         'receptacle': ('PLACE',), 'button': ('PRESS',)}


def _admission_checks(receipts, robot, target, state):
    """Read individual pre-action checks, never infer from menu membership."""
    proof = receipts.get('operator_admission')
    if proof is None:
        return {}, None
    obs = receipts['observation']
    if (sha256_hex(proof) != receipts.get('operator_admission_sha256')
            or proof.get('observation_sha256') != obs['observation_sha256']
            or (proof.get('snapshot_id'), proof.get('revision')) !=
               (obs['snapshot_id'], obs['revision'])):
        raise ValueError('operator admission proof boundary/integrity mismatch')
    values = {}
    for row in proof['records']:
        if not any(c['robot_id'] == robot and c['target_id'] == target
                   and c['skill'] == 'PRESS' for c in row['controls']):
            continue
        for item in row['checks']:
            raw = item['facts']
            actor = item.get('robot_id', raw.get('robot_id'))
            if actor != robot:
                continue
            if 'target_id' in raw and raw['target_id'] != target:
                continue
            name = None
            answer = None
            if item['rule'] == 'facility_press':
                facility = raw.get('facility', {})
                # Floor count is a declared facility parameter in the checked
                # admission receipt. Dynamic fields must match delivered state.
                levels = facility.get('floor_levels_m')
                if (isinstance(levels, (list, tuple)) and levels
                        and all(type(x) in (int, float) and math.isfinite(x) for x in levels)
                        and facility.get('current_floor') == state['current_floor']
                        and facility.get('door_open') == state['door_open']
                        and raw.get('served_floor') == state['served_floor']
                        and raw.get('floor_step') == state['select_floor_step']):
                    name = 'destination_in_range'
                    answer = state['current_floor'] + state['select_floor_step'] in range(len(levels))
            elif item['rule'] == 'departure_coverage':
                name, answer = 'departure_coverage_ready', item['passed']
            elif item['rule'] == 'passenger_boarding_routes':
                passengers = raw.get('passenger_routes')
                if (isinstance(passengers, dict) and passengers
                        and all(type(v) is bool for v in passengers.values())
                        and item['passed'] == all(passengers.values())):
                    name, answer = 'passenger_boarding_ready', item['passed']
            if name is not None:
                if type(answer) is not bool:
                    raise ValueError('operator gate must be an observed boolean')
                values.setdefault(name, set()).add(answer)
    # Conflicts stay unknown instead of choosing one plan's evidence.
    return {k: next(iter(v)) for k, v in values.items() if len(v) == 1}, receipts['operator_admission_sha256']


def append_operator_queries(frame, receipts):
    observation = receipts['observation']
    compiler = receipts['compiler']
    obs_sha = receipts['observation_receipt_sha256']
    compiler_sha = compiler['receipt_sha256']
    if (sha256_hex(observation) != obs_sha
            or sha256_hex({k: v for k, v in compiler.items() if k != 'receipt_sha256'}) != compiler_sha):
        raise ValueError('operator query source integrity mismatch')
    b = frame.boundary
    if ((observation['episode_id'], observation['step'], observation['snapshot_id'], observation['revision'])
            != (b.episode_id, b.step, b.snapshot_id, b.revision)
            or (compiler['snapshot_id'], compiler['revision'], compiler['information_cutoff'])
            != (b.snapshot_id, b.revision, observation['information_cutoff'])):
        raise ValueError('operator queries require the current delivered boundary')
    typed = observation.get('typed_semantics')
    if typed is not None and typed.get('schema') != 'delivered_noisy_semantic_type_v1':
        raise ValueError('unsupported delivered target type evidence')
    types = {r['target_id']: r['kind'] for r in (typed or {}).get('rows', ())}
    track_rows = [r if isinstance(r, dict) else vars(r) for r in observation['semantic_tracks']]
    tracks = {r['global_track_id']: r for r in track_rows}
    state = observation['skill_state']
    definition = dict(schema=SCHEMA, episode_id=b.episode_id, step=b.step,
                      observation_receipt_sha256=obs_sha, compiler_sha256=compiler_sha,
                      executor_dispatch_source_sha256=compiler['executor_dispatch_source_sha256'],
                      place_object_quantifier='any_current_inventory',
                      reachable='unknown_without_query_route', task_ready='unknown_not_a_compiler_task')
    definition_sha = sha256_hex(definition)
    contexts = list(frame.contexts)
    conditions = dict(frame.conditions)
    facts = list(frame.facts)
    for target, current in sorted(state['targets'].items()):
        kind = types.get(target)
        if current.get('observed') is not True or kind not in KINDS or target not in tracks:
            continue
        first = tracks[target]['first_capture_time']
        if not (type(first) in (int, float) and math.isfinite(first)
                and 0 <= first <= observation['information_cutoff']):
            raise ValueError('invalid observed operator target generation')
        for skill in KINDS[kind]:
            key = sha256_hex(dict(version=CONTEXT_VERSION, family=SCHEMA,
                                  episode=b.episode_id, target=target,
                                  generation=int(round(first * 1e6)), skill=skill,
                                  object_quantifier=('any_current_inventory' if skill == 'PLACE' else None)))
            if key in {c.key for c in contexts}:
                raise ValueError('duplicate persistent operator query')
            contexts.append(EntityContext(key, target, QUERY_PREFIX + target + ':' + skill,
                                          'operator-query', SCHEMA + ':' + skill, skill, True))
            for robot in frame.robot_ids:
                prefix = ('operator_query', target, skill, robot)
                checks = list(frame.skills[robot, skill].checks)

                def check(name, answer, source, digest):
                    path = prefix + (name,)
                    if answer is None:
                        checks.append(Check('/'.join(path), None, reason='missing_delivered_operator_evidence'))
                    else:
                        if type(answer) is not bool:
                            raise ValueError('operator query requires boolean evidence')
                        facts.append(Fact.create(b, path, answer, source,
                                                 'interaction_dispatch', digest))
                        checks.append(Check('/'.join(path), answer, (digest,)))

                check('query_definition', True, FactSource.RULE, definition_sha)
                check('target_observed_and_typed', True, FactSource.OBSERVATION, obs_sha)
                cap = compiler['perception_capabilities'].get(robot, {})
                check('executor_role', 'executor' in cap['roles'] if 'roles' in cap else None,
                      FactSource.MANIFEST, compiler_sha)
                if skill in ('PICK', 'PLACE'):
                    check('dual_arm_grasp', cap.get('supports_dual_arm_grasp'),
                          FactSource.MANIFEST, compiler_sha)
                if skill in ('OPEN', 'CLOSE'):
                    opened = current.get('opened')
                    check('door_state', (not opened if skill == 'OPEN' else opened)
                          if type(opened) is bool else None, FactSource.OBSERVATION, obs_sha)
                elif skill == 'PICK':
                    check('target_unheld', current['held_by'] is None if 'held_by' in current else None,
                          FactSource.OBSERVATION, obs_sha)
                    check('inventory_empty', robot not in state['held_by'], FactSource.OBSERVATION, obs_sha)
                elif skill == 'PLACE':
                    check('inventory_nonempty', robot in state['held_by'], FactSource.OBSERVATION, obs_sha)
                elif skill == 'PRESS':
                    floor = state['robot_floors'].get(robot)
                    if current['facility_type'] == 'NONE':
                        check('ordinary_button', True, FactSource.OBSERVATION, obs_sha)
                    elif current['facility_action'] == 'CALL':
                        check('call_served_floor', floor == current['served_floor'] if floor is not None else None,
                              FactSource.OBSERVATION, obs_sha)
                    elif current['facility_action'] == 'SELECT':
                        check('landing_door_open', current.get('door_open'), FactSource.OBSERVATION, obs_sha)
                        check('same_served_floor', current['current_floor'] == current['served_floor'] == floor
                              if floor is not None else None, FactSource.OBSERVATION, obs_sha)
                        gates, gate_sha = _admission_checks(receipts, robot, target, current)
                        for name in ('destination_in_range', 'departure_coverage_ready', 'passenger_boarding_ready'):
                            check(name, gates.get(name), FactSource.RULE, gate_sha)
                    else:
                        check('facility_action', None, FactSource.OBSERVATION, obs_sha)
                active = conjunction(checks, 'target_preconditions_excluding_navigation:dispatch')
                for s in SKILLS:
                    if s in TARGETLESS_SKILLS:
                        rows = [Condition('not_applicable', 'targetless_control', reason='no_target')] * 3
                    elif s != skill:
                        rows = [Condition('unknown_applicability', 'unobserved_skill_variant',
                                          reason='unobserved_skill_variant')] * 3
                    else:
                        rows = [Condition('unknown_value', 'delivered_single_robot_path_reachability',
                                          reason='operator_query_has_no_measured_route'), active,
                                Condition('unknown_value', 'compiler_precedence_and_hard_readiness',
                                          reason='operator_query_is_not_a_compiler_task')]
                    for channel, condition in zip(CHANNELS, rows):
                        conditions[key, robot, s, channel] = condition
    return replace(frame, contexts=tuple(sorted(contexts, key=lambda c: c.key)),
                   conditions=conditions, facts=tuple(facts)), definition
