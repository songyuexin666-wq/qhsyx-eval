"""Dev short-run profile. Only post-reset decisions may expand the original menu."""
from collections import Counter, deque
import json

from graph_scorer.c3.planning.action_space import legal_atomic_assignments, build_plan_from_members
from graph_scorer.c3.planning.contracts import INTERACTION_REQUEST_ARMS, RequestArm

WORKER_OPTIONS = dict(stop_stalled_forward=True, record_route_progress=True,
                      open_contact_memory=True, d1_repair=True)
AGENT_OPTIONS = dict(d1_repair=True, d1_calibrated=True, d1_direct_score=True, actor_risk_mode='bounded',
                     actor_risk_weight=.10, final_risk_mode='bounded')


class WaypointProgress:
    """Count *forward* attempts at one waypoint, even across intervening turns."""
    def __init__(self):
        self.index = None
        self.window = deque(maxlen=6)

    def blocked(self, index, before, after, hit):
        if index != self.index:
            self.index = index
            self.window.clear()
        self.window.append((before, bool(hit)))
        if after < .15 or len(self.window) < self.window.maxlen:
            return False
        gain = self.window[0][0] - after
        contacts = sum(h for _,h in self.window)
        # Sliding contact with meaningful progress is allowed. A repeated
        # overshoot can also oscillate without a reported collision.
        return (contacts >= 3 and gain < .05) or gain < .005


def frontier_lineages(decision, control):
    if control.arm != RequestArm.ASSIGN_FRONTIER:
        return []
    return [p.lineage_id for p in decision.cycle_result['frontier_patches']
            if p.patch_id == control.target_id and p.lineage_id]


def restore_task_atoms(snapshot, proposed, menu, limit, admit):
    """Recover only legal, already bound tasks lost to truncation.

    Preserve HOLD, interaction choices and hard coalitions. Run the full
    environment admission gate again, including beneficiary and boarding checks.
    """
    wanted = {b.binding_id for b in snapshot.bindings
              if b.source_task_id and b.precedence_ready and not b.coalition_required
              and (b.request_arm == RequestArm.ASSIGN_STATIC or b.request_arm in INTERACTION_REQUEST_ARMS)}
    if not wanted:
        return menu, []
    proposed_singles = {p.members[0] for p in proposed if len(p.members) == 1}
    missing = [a for a in legal_atomic_assignments(snapshot)
               if a.binding_id in wanted and a not in proposed_singles
               and snapshot.route_for(a.robot_id, a.binding_id).world_waypoints_xy]
    recovered = []
    for atom in sorted(missing, key=lambda a:(a.binding_id, a.robot_id)):
        plan = build_plan_from_members(snapshot, (atom,))
        if not admit(plan):
            continue
        if len(menu) >= limit:
            # Only replace a redundant joint frontier plan. Never remove the
            # sole way to dispatch an otherwise available frontier control.
            singles = {p.members[0] for p in menu if len(p.members)==1}
            index = next((i for i in reversed(range(len(menu)))
                          if len(menu[i].members)>1 and all(
                              m.request_arm == RequestArm.ASSIGN_FRONTIER and m in singles
                              for m in menu[i].members)), None)
            if index is None:
                continue
            menu.pop(index)
        menu.append(plan)
        recovered.append(plan.plan_id)
    return menu, recovered


def task_audit(snapshot, menu, evidence, recovered, pending, plan):
    """Host diagnostics only. Never feed task labels or native evidence to the actor."""
    tasks = {b.binding_id:b.source_task_id for b in snapshot.bindings
             if b.source_task_id in pending and b.request_arm != RequestArm.ASSIGN_FRONTIER}
    result = {task:dict(bindings=0, routes=[], candidates=[], rejected=[], selected=[])
              for task in sorted(pending)}
    for task in tasks.values():
        result[task]['bindings'] += 1
    for row in snapshot.robot_binding_routes:
        if row.binding_id in tasks and row.route.delivered and row.route.world_waypoints_xy:
            result[tasks[row.binding_id]]['routes'].append(row.robot_id)
    for item in evidence:
        if not item['admitted']:
            for c in item['controls']:
                if c['binding_id'] in tasks:
                    for check in item['checks']:
                        facts = check.get('facts', {})
                        owner = check.get('robot_id', facts.get('robot_id', facts.get('requester')))
                        if not check['passed'] and owner in (None, c['robot_id']):
                            result[tasks[c['binding_id']]]['rejected'].append(check['rule'])
    for slot, option in enumerate(menu):
        for ctrl in option.controls:
            if ctrl.binding_id in tasks:
                rec = result[tasks[ctrl.binding_id]]
                rec['candidates'].append([slot,ctrl.robot_id,ctrl.arm.value])
                if option.plan_id == plan.plan_id:
                    rec['selected'].append(ctrl.robot_id)
    for record in result.values():
        for key in ('routes','rejected'):
            record[key] = sorted(set(record[key]))
    return dict(pending=result, restored_count=len(recovered), menu_size=len(menu),
                only_hold=all(not p.members for p in menu))


def summarize_execution(directory, reward_rows, offsets=None):
    """Cross-check decision and contact counts against the actual episode ledger."""
    episode = reward_rows[0]['episode_id']
    expected = {r['segment'] for r in reward_rows}
    def records(name):
        with (directory/name).open('rb') as stream:
            if offsets is not None:
                stream.seek(offsets.get(name,0))
            for line in stream:
                record = json.loads(line)
                if record['episode_id'] == episode:
                    yield record
            if offsets is not None:
                offsets[name] = stream.tell()
    seen = set()
    stats = Counter()
    tasks = {}
    for row in records('d1_tasks.jsonl'):
        if row['step'] in seen:
            raise ValueError('duplicate task audit')
        seen.add(row['step'])
        stats['only_hold_steps'] += int(row['only_hold'])
        stats['restored_plans'] += row['restored_count']
        for name, info in row['pending'].items():
            counts = tasks.setdefault(name,Counter())
            counts['pending'] += 1
            counts['bound'] += bool(info['bindings'])
            counts['routed'] += bool(info['routes'])
            counts['offered'] += bool(info['candidates'])
            counts['selected'] += bool(info['selected'])
            for reason in info['rejected']:
                counts['rejected_'+reason] += 1
    if seen != expected:
        raise ValueError('task trace does not match the episode')
    controls = set()
    boarding = []
    robot_contacts = Counter()
    robot_wh = Counter()
    for row in records('nsr_native_receipts.jsonl'):
        key = (row['before_step']+1,row['robot_id'])
        if key in controls or key[0] not in expected:
            raise ValueError('misaligned or duplicate robot receipt')
        controls.add(key)
        route = row['native_receipt'].get('route_execution') or {}
        robot_contacts[row['robot_id']] += row['collision_count']
        if 'segment_energy_wh' in route:
            robot_wh[row['robot_id']] += route['segment_energy_wh']
        if route.get('progress_stop'):
            stats['progress_stops'] += 1
        if route.get('boarding_passenger'):
            stats['boarding_contacts'] += row['collision_count']
            if 'segment_energy_wh' in route:
                stats['boarding_wh'] += route['segment_energy_wh']
        if route.get('boarding_region_accepted'):
            stats['boarding_region_accepts'] += 1
        if route.get('boarding_attempt'):
            boarding.append(dict(step=key[0], operator=row['robot_id'],
                transition=bool(route.get('boarding_transition')),
                blockers=route.get('boarding_blockers',[]),
                failure=route.get('boarding_reason') or row['failure_reason']))
        stats['contacts'] += row['collision_count']
        stats['blocked'] += row['failure_reason']=='physical_route_endpoint_blocked'
        stats['stalled_idle_ticks'] += route.get('stalled_idle_ticks',0)
        stats['replanned'] += bool(route.get('navigation_replanned'))
        stats['replanned_completed'] += bool(route.get('navigation_replanned') and route.get('endpoint_completed'))
    if (len(controls)!=3*len(expected)
            or stats['contacts']!=sum(r['raw']['collision_count'] for r in reward_rows)):
        raise ValueError('incomplete or inconsistent D1 receipts')
    if boarding:
        stats['boarding_contact_fraction'] = stats['boarding_contacts']/max(1,stats['contacts'])
        if sum(robot_wh.values()) > 0:
            stats['boarding_energy_fraction'] = stats['boarding_wh']/sum(robot_wh.values())
    return dict(execution=dict(stats),tasks={k:dict(v) for k,v in tasks.items()},
                robot_contacts=dict(robot_contacts),robot_wh=dict(robot_wh),boarding=boarding)
