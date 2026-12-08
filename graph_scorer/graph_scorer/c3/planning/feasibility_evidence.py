"""Audit-only evidence. A gate pass is not full physical feasibility.

All rows are bound to the pre-action observation and stable plan identity.
Post-execution labels must never be inserted into policy observations.
"""
from copy import deepcopy
from .candidate_semantics import Feasibility


EVIDENCE_SCHEMA = 'candidate_feasibility_evidence_v1'


def check(rule, passed, **facts):
    return dict(rule=rule, passed=bool(passed), facts=deepcopy(facts))


def admission_record(plan, checks):
    checks = list(checks)
    passed = all(item['passed'] for item in checks) if checks else None
    return dict(
        plan_id=plan.plan_id,
        controls=[dict(robot_id=c.robot_id, skill=c.arm.value,
                       target_id=c.target_id, binding_id=c.binding_id)
                  for c in plan.controls],
        stage='admission', label_scope='checked_admission_gates',
        precondition_label=(Feasibility.UNKNOWN if passed is None else
                            Feasibility.VERIFIED_FEASIBLE if passed else
                            Feasibility.VERIFIED_INFEASIBLE),
        # A rejection proves this dispatch is disallowed. Passing gates does
        # not certify navigation, reach or the entire joint macro.
        feasibility_label=(Feasibility.VERIFIED_INFEASIBLE if passed is False
                           else Feasibility.UNKNOWN),
        label_source='rule' if checks else 'unknown',
        admitted=passed, checks=checks,
        unchecked=['navigation_execution', 'endpoint_reach', 'joint_execution'])


def execution_record(plan, robot_ids, receipts, collisions):
    """Empirical segment outcome, not a future/counterfactual feasibility label."""
    rows = []
    for robot in robot_ids:
        receipt = receipts.get(robot, {})
        status = receipt.get('status')
        if status == 'failed' or collisions.get(robot, 0) > 0:
            outcome = Feasibility.VERIFIED_INFEASIBLE
        elif status == 'completed' and collisions.get(robot) == 0:
            outcome = Feasibility.VERIFIED_FEASIBLE
        else:
            outcome = Feasibility.UNKNOWN
        rows.append(dict(robot_id=robot, outcome_label=int(outcome),
                         collision_count=collisions.get(robot), receipt=receipt))
    values = [row['outcome_label'] for row in rows]
    joint = (Feasibility.VERIFIED_INFEASIBLE if 0 in values else
             Feasibility.VERIFIED_FEASIBLE if values and all(v == 1 for v in values)
             else Feasibility.UNKNOWN)
    return dict(plan_id=plan.plan_id, stage='execution',
                label_scope='observed_controller_segment_outcome',
                label_source='execution_receipt', outcome_label=int(joint),
                # A failed attempt is not proof the action was impossible;
                # a segment completion is not full task/macro completion.
                feasibility_label=int(Feasibility.UNKNOWN), robots=rows)
