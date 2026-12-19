"""Dev-only evidence for the 10k decision. No access to sealed datasets or Git tags."""
from collections import Counter
import math
import subprocess

from c2_ready import interaction_receipts


def verify_baseline(root, baseline):
    # The runner can change. The simulator, model and condition ABI stay at the merge.
    protected = ['graph_scorer/graph_scorer', 'graph_scorer/scripts', 'third_party/dreamerv3',
                 'baselines/c2_dev_bc2_guarded.json',
                 ':(exclude)graph_scorer/scripts/evaluate_c3_policy.py',
                 ':(exclude)graph_scorer/scripts/train_c3_dreamerv3_official.py']
    if subprocess.run(['git','-C',str(root),'diff','--quiet',baseline,'--',*protected]).returncode:
        raise ValueError('D1-Final 模型、执行器或接口与合流版本不同，请先复核')


def verify_episodes(report, seed):
    from evaluate_c3_policy import D1_COUNTER_BASE
    rng = dict(seed=seed, base=D1_COUNTER_BASE, stride=64)
    if report['evaluation_config'].get('policy_rng') != rng or len(report['episodes']) != 10:
        raise ValueError('未使用固定的 10 回合策略随机序列')
    for i,row in enumerate(report['episodes']):
        start = D1_COUNTER_BASE + 64*i
        steps = row['steps']
        if (row['index'] != i or not 1 <= steps <= 64
                or row['policy_counter_start'] != start or row['policy_counter_end'] != start+steps):
            raise ValueError('回合顺序或策略计数不一致')
        if len(row['stage_latency']) != steps:
            raise ValueError('逐决策延迟记录不足')
        for j,t in enumerate(row['stage_latency']):
            if (t['step'] != j or t['includes_lazy_compile'] != (i == j == 0)
                    or not math.isfinite(t['policy_ms']) or t['policy_ms'] <= 0):
                raise ValueError('延迟无效或排除了额外决策')
        if any(not math.isfinite(row[k]) for k in ('return_', 'discounted_return',
                'coverage_fraction','minimum_floor_coverage_fraction','collision_count','energy_wh')):
            raise ValueError('Dev 评估指标非有限值')


def skill_evidence(directory, rows):
    """Count completed controls, not proposed skills or successful episodes."""
    from graph_scorer.c3.planning.contracts import INTERACTION_REQUEST_ARMS
    names = {x.value for x in INTERACTION_REQUEST_ARMS}
    by_id = {r['execution_episode_id']:r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError('重复的执行回合身份')
    evidence = interaction_receipts(directory, [dict(episode_id=k) for k in by_id])
    seen = set()
    events = {key:[] for key in by_id}
    for group in evidence:
        uid, step = group['episode_id'], group['step'] + 1
        if not 1 <= step <= by_id[uid]['steps']:
            raise ValueError('交互回执步号越界')
        for ctrl in group['controls']:
            if ctrl['skill'] not in names:
                continue
            key = (uid,step,ctrl['robot_id'])
            if key in seen:
                raise ValueError('重复的机器人交互回执')
            seen.add(key)
            events[uid].append(dict(step=step, **ctrl))
    result = []
    for uid,row in by_id.items():
        controls = sorted(events[uid],key=lambda x:x['step'])
        selected = {k:v for k,v in row['decisions_with_skill_selected'].items() if k in names and v}
        if Counter(k for _,k in {(e['step'],e['skill']) for e in controls}) != selected:
            raise ValueError('交互选择与原生执行回执不符')
        result.append(controls)
    return result


def arm_summary(arm):
    episodes = []
    completed = Counter()
    for p,d,events in zip(arm['pairs'],arm['diagnostics'],arm['skills'],strict=True):
        done = [e for e in events if e['status']=='completed' and not e['failure_reason']]
        completed.update(e['skill'] for e in done)
        episodes.append(dict(episode=d['episode'],scene=d['scene'],variant=p['variant_id'],
            success=d['success'],contacts=d['execution']['contacts'],energy_wh=d['energy_wh'],
            decisions=d['decisions'],transitions=sum(b['transition'] for b in d['boarding']),
            opened=any(e['skill']=='OPEN' for e in done),
            pick_then_place=any(a['step'] < b['step'] for a in done if a['skill']=='PICK'
                                for b in done if b['skill']=='PLACE')))
    elevator = [e for e in episodes if 'elevator' in e['scene']]
    cups = [e for e in episodes if e['variant']==arm['cups_id']]
    return dict(overall=arm['overall'], policy_p95_ms=arm['policy_p95_ms'],
        latency_under_20ms=arm['latency_under_20ms'], timed_decisions=arm['timed_decisions'],
        verified_skill_completions=dict(completed), episodes=episodes,
        elevator_complete_with_transition=len(elevator)==2 and all(e['success'] and e['transitions'] for e in elevator),
        successful_episode_with_open=any(e['opened'] and e['success'] for e in episodes),
        cups_complete_in_order=len(cups)==1 and cups[0]['pick_then_place'] and cups[0]['success'],
        elevator_contacts=sum(e['contacts'] for e in elevator),
        other_contacts=sum(e['contacts'] for e in episodes if e not in elevator))


def paired_effect(a,b):
    wins = losses = 0
    for x,y in zip(a['episodes'],b['episodes'],strict=True):
        wins += int(x['success'] and not y['success'])
        losses += int(y['success'] and not x['success'])
    n = wins+losses
    # Descriptive only: several episodes share a scene and this is a development set.
    p = min(1.,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n)
    return dict(wins=wins,losses=losses,ties=len(a['episodes'])-n,
        exploratory_mcnemar_exact_two_sided=p,
        delta={k:a['overall'][k]-b['overall'][k] for k in
               ('task_complete','collision_count','collisions_per_decision','energy_wh','return_','steps')})


def review(baseline, paired, graph):
    full = paired['h3']
    arms = {'h3':full,'h0':paired['h0'],'graph':graph}
    if any(r['train_sha']!=full['train_sha'] or r['eval_sha']!=full['train_sha']
           or r['steps']!=10000 for r in arms.values()):
        raise ValueError('D1-Final 版本或预算不一致')
    table = {k:arm_summary(v) for k,v in arms.items()}
    h3 = table['h3']
    fallback = full['monitor']['fallback_full_run']
    checks = {k:h3[k] for k in ('elevator_complete_with_transition',
              'successful_episode_with_open','cups_complete_in_order')}
    checks.update(h3_more_completions=h3['overall']['task_complete']>table['graph']['overall']['task_complete'],
        h0_latency=table['h0']['latency_under_20ms'], h3_latency=h3['latency_under_20ms'],
        updates_on_schedule=all(r['update_drift']==0 for r in arms.values()),
        fallback_observed_zero=fallback['mean']==0,
        complete_training_audit=all(r['training_audit']['measured_updates']==r['updates']
            and r['training_audit']['final_parameters_finite']
            and r['training_audit']['max_imag_invalid_action_rate']==0 for r in arms.values()))
    return dict(baseline=baseline,runner_commit=full['train_sha'],compute_dtype='float32',
        checks=checks,review_items=[k for k,v in checks.items() if v is not True],
        training_audits={k:arms[k]['training_audit'] for k in ('h3','graph')},
        fallback=fallback,arms=table,h3_minus_graph=paired_effect(h3,table['graph']),
        h3_minus_h0=paired_effect(h3,table['h0']),
        human_review=['碰撞、能耗与任务完成率结合复核','10 回合来自 5 场景，配对检验仅作探索性参考',
                      'HOLD 非零时审核全程均值和峰值','冻结由负责人签发'])
