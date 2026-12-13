"""Persistent compiler-goal contexts; no invented physical target or route.

Task goals exist before their objects are observed. Only compiler readiness
is supervised here; reachability and target interaction remain unknown.
"""
from dataclasses import replace
from .canonical import sha256_hex
from .feasibility_contract import (
    CHANNELS,SKILLS,TARGETLESS_SKILLS,CONTEXT_VERSION,EntityContext,Fact,
    FactSource,Check,Condition,conjunction,
)


OPERATIONS={'open':'OPEN','close':'CLOSE','press':'PRESS','pick':'PICK','place':'PLACE',
            'locate':'ASSIGN_STATIC','identify':'ASSIGN_STATIC','verify':'ASSIGN_STATIC',
            'inspect':'ASSIGN_STATIC','enter':'ASSIGN_STATIC'}


def append_task_goals(frame,compiler):
    body={k:v for k,v in compiler.items() if k!='receipt_sha256'}
    digest=compiler['receipt_sha256']
    if sha256_hex(body)!=digest:
        raise ValueError('compiler source integrity mismatch')
    b=frame.boundary
    if (body['snapshot_id'],body['revision'])!=(b.snapshot_id,b.revision):
        raise ValueError('compiler goal boundary mismatch')
    completed=body['completed_task_ids']; mission=body['mission']
    contexts=list(frame.contexts); conditions=dict(frame.conditions); facts=list(frame.facts)
    for task in mission['subtasks']:
        goal=task.get('semantic_goal')
        if not goal or goal.get('operation') not in OPERATIONS: continue
        task_id=task['task_id'];skill=OPERATIONS[goal['operation']]
        key=sha256_hex(dict(version=CONTEXT_VERSION,family='compiler_task_goal_v1',
                            episode=b.episode_id,task=task_id,goal=goal))
        if key in {c.key for c in contexts}: raise ValueError('duplicate compiler task goal')
        context=EntityContext(key,'task-goal:'+task_id,'task-goal:'+task_id,task_id,
                               'task-goal-predicate:'+sha256_hex(goal),skill,True)
        contexts.append(context)
        if completed is None:
            ready=Condition('unknown_value','compiler_precedence_and_hard_readiness',
                            reason='missing_compiler_completion_set')
        else:
            predecessors=[a for a,t in mission['precedence'] if t==task_id]
            values=dict(precedence_ready=all(p in completed for p in predecessors),
                        hard_ready=True,goal_pending=task_id not in completed)
            checks=[]
            for name,value in values.items():
                path=('task_goal',task_id,name)
                facts.append(Fact.create(b,path,value,FactSource.COMPILER,'task_readiness',digest))
                checks.append(Check('/'.join(path),value,(digest,)))
            ready=conjunction(checks,'compiler_precedence_and_hard_readiness')
        for robot in frame.robot_ids:
            for s in SKILLS:
                if s in TARGETLESS_SKILLS:
                    rows=[Condition('not_applicable','targetless_control',reason='no_target')]*3
                elif s!=skill:
                    rows=[Condition('unknown_applicability','unobserved_skill_variant',reason='unobserved_skill_variant')]*3
                else:
                    rows=[Condition('unknown_value','delivered_single_robot_path_reachability',reason='task_goal_has_no_measured_route'),
                          Condition('unknown_value','target_preconditions_excluding_navigation:dispatch',reason='task_goal_has_no_observed_target'),ready]
                    if s not in ('OPEN','CLOSE','PRESS','PICK','PLACE'):
                        rows[1]=Condition('not_applicable','target_preconditions_excluding_navigation:dispatch',reason='navigation_not_interaction')
                for channel,condition in zip(CHANNELS,rows):
                    conditions[key,robot,s,channel]=condition
    return replace(frame,contexts=tuple(sorted(contexts,key=lambda c:c.key)),
                   conditions=conditions,facts=tuple(facts))
