"""QA-only public-history tie-break; never a native planner or legality gate."""
from copy import deepcopy
import hashlib
import json
import math

from graph_scorer.c3.planning.contracts import INTERACTION_REQUEST_ARMS, RequestArm
from graph_scorer.c3.planning.hetero_graph import HISTORY_FEATURE_LAYOUT

SEARCH_RULE = 'frontier_failure_visit_tiebreak_v1'
FRONTIER_CELL_M = 0.2


def _nodes(graph, kind):
    groups=[row for row in graph.get('node_sets', []) if row['node_type']==kind]
    if not groups:
        return {}
    if len(groups)!=1:
        raise ValueError('duplicate public node type')
    group=groups[0]
    if len(group['ids'])!=len(group['x']) or len(set(group['ids']))!=len(group['ids']):
        raise ValueError('malformed public node rows')
    return dict(zip(group['ids'],group['x']))


def _frontier_keys(metadata):
    graph=metadata['hetero_graph']
    frontiers=_nodes(graph,'frontier');robots=_nodes(graph,'robot')
    bindings={row['binding_id']:row for row in graph['binding_contexts']}
    result=[]
    for plan in metadata['plan_menu']:
        if len(plan['controls'])>3:
            raise ValueError('reference supports at most three robot controls')
        keys=[];owners=set()
        for control in plan['controls']:
            if control['arm']!='ASSIGN_FRONTIER':
                continue
            binding=bindings.get(control.get('binding_id'),{})
            target=control.get('target_id');robot=control.get('robot_id')
            if (robot not in robots or robot in owners or not target or
                    binding.get('target_type')!='frontier' or
                    binding.get('target_id')!=target or target not in frontiers or
                    not binding.get('source_task_id')):
                raise ValueError('malformed or foreign frontier control')
            row=frontiers[target]
            if (len(row)<6 or any(not math.isfinite(float(row[i])) for i in (0,1,5))
                    or float(row[5])!=int(row[5])):
                raise ValueError('malformed public frontier coordinates/floor')
            keys.append((robot,binding['source_task_id'],int(row[5]),
                math.floor(row[0]/FRONTIER_CELL_M),math.floor(row[1]/FRONTIER_CELL_M)))
            owners.add(robot)
        result.append(keys)
    return result


def _history(graph, previous, step, counts):
    robots=list(_nodes(graph,'robot'));histories=_nodes(graph,'history')
    rows=list(histories.values());linked={robot:[] for robot in robots}
    for edge in graph.get('edge_sets',[]):
        if (edge['src_type'],edge['relation'],edge['dst_type'])!=('robot','has_history','history'):
            continue
        indices=edge['edge_index']
        if len(indices)!=2 or len(indices[0])!=len(indices[1]):
            raise ValueError('malformed public history edge')
        for owner,index in zip(*indices):
            if (type(owner) is not int or type(index) is not int or
                    not 0<=owner<len(robots) or not 0<=index<len(rows)):
                raise ValueError('foreign public history edge')
            linked[robots[owner]].append(rows[index])
    tick_col=HISTORY_FEATURE_LAYOUT.index('decision_tick_id')
    failed_col=HISTORY_FEATURE_LAYOUT.index('failed')
    completed_col=HISTORY_FEATURE_LAYOUT.index('completed')
    audit=[]
    for key in previous:
        available=linked.get(key[0],[])
        observed=[row[tick_col] for row in available if len(row)>tick_col]
        matches=[row for row in available if len(row)>tick_col and row[tick_col]==step]
        status='unknown';failure=None
        if len(matches)==1:
            row=matches[0]
            flags=(row[completed_col],row[failed_col])
            if flags in ((0,1),(1,0)):
                failure=int(row[failed_col]);status='failed' if failure else 'completed'
                counts[key][1]+=failure
        audit.append(dict(robot_id=key[0],key=list(key),expected_tick=step,
            observed_ticks=observed,status=status,failure_flag=failure,
            matching_rows=len(matches)))
    return audit


def _state_digest(state):
    value=dict(next_step=state['next_step'],previous=state['previous'],
        counts=[dict(key=list(key),attempts=value[0],failed_attempts=value[1])
                for key,value in sorted(state['counts'].items())])
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
        allow_nan=False).encode()).hexdigest()


def select_plan(metadata, view, *, seed, step, memory=None):
    """Preserve v2 eligibility/base utility; rank only its ties with own memory.

    Explicit memory must be advanced once, in order, starting at step zero.
    Omitting it provides the legacy stateless call behavior at any valid step.
    Updates are committed only after a valid choice, so errors cannot half-count.
    """
    if type(step) is not int or not 0<=step<64:
        raise ValueError('reference step must be within original 64 segments')
    if memory is not None and not isinstance(memory,dict):
        raise ValueError('reference memory must be an explicit episode dictionary')
    state=deepcopy(memory) if memory else dict(next_step=0 if memory is not None else step,
        counts={},previous=[])
    if state['next_step']!=step:
        raise ValueError('reference memory advancement is repeated or out of order')
    keys=_frontier_keys(metadata)
    history=_history(metadata['hetero_graph'],state['previous'],step,state['counts']) if state['previous'] else []
    bindings={row.binding_id:row for row in view.decision.planning_snapshot.bindings}
    position={task.task_id:i for i,task in enumerate(view.runtime.parse_result.mission.subtasks)}
    plan_tasks=[]
    for plan in view.decision.plan_menu:
        plan_tasks.append({bindings[c.binding_id].source_task_id for c in plan.controls
            if c.binding_id in bindings and bindings[c.binding_id].source_task_id
            and bindings[c.binding_id].source_task_id not in view.task_order.completed_task_ids
            and view.task_order.ready(bindings[c.binding_id].source_task_id)})
    available=set().union(*plan_tasks)
    target=min(available,key=position.__getitem__) if available else None
    choices=[i for i,tasks in enumerate(plan_tasks) if target in tasks] if target else list(range(len(plan_tasks)))

    def utility(index):
        controls=view.decision.plan_menu[index].controls
        task=lambda c:getattr(bindings.get(c.binding_id),'source_task_id','')
        desired=sum(task(c)==target for c in controls) if target else 0
        frontier=sum(c.arm is RequestArm.ASSIGN_FRONTIER for c in controls)
        moving=sum(c.arm not in (RequestArm.HOLD,RequestArm.KEEP) for c in controls)
        other=sum(c.arm in INTERACTION_REQUEST_ARMS and task(c)!=target for c in controls)
        return desired,frontier,moving,-other

    best=max(map(utility,choices));choices=[i for i in choices if utility(i)==best]
    def penalty(index):
        counts=[state['counts'].get(key,[0,0]) for key in keys[index]]
        return sum(row[1] for row in counts),sum(row[0] for row in counts)
    slot=min(choices,key=lambda i:(penalty(i),hashlib.sha256(
        f'{int(seed)}|{int(step)}|{view.decision.plan_menu[i].plan_id}'.encode()).digest()))
    audit=dict(search_rule=SEARCH_RULE,frontier_cell_m=FRONTIER_CELL_M,
        tie_seed=int(seed),history=history,base_utility=list(best),memory_penalty=list(penalty(slot)),
        state_digest_before=_state_digest(state),selected_frontiers=[dict(key=list(key),
            attempts_before=state['counts'].get(key,[0,0])[0],
            failed_attempts_before=state['counts'].get(key,[0,0])[1]) for key in keys[slot]])
    for key in keys[slot]:
        state['counts'].setdefault(key,[0,0])[0]+=1
    state['previous']=keys[slot];state['next_step']=step+1
    if len(state['counts'])>64*3:
        raise ValueError('reference memory exceeds episode bound')
    audit['state_digest_after']=_state_digest(state)
    if memory is not None:
        memory.clear();memory.update(state)
    return slot,audit
