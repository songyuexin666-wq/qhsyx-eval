"""One Dev training run followed by one checkpoint-bound closed-loop evaluation."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

from policy_adapter import ExperimentRequest, build_plan, DEFAULT_WORKER_PYTHON
from run_yuexin_experiment import repo_root, run, verify_run_preconditions, check_teacher_arrays
from formal_protocol import file_sha256
from study import read, write_once


def check_dev(directory, spec, cups):
    manifest = read(directory/'manifest.json')
    if (manifest.get('independence') or manifest.get('nsr_derivation')
            or manifest.get('schema') != 'c3_frozen_observed_openloop'
            or manifest.get('training_replay_excluded') is not True
            or manifest.get('worker_spec_sha256') != file_sha256(spec)):
        raise ValueError('需要独立准备的非正式 Dev 数据和匹配的 worker 配置')
    fields = manifest['observation_spaces']
    if not {'candidate_valid', 'nsr_candidate_skill', 'kb_reliability', 'kb_reliability_valid'} <= set(fields):
        raise ValueError('请使用 semantic_v2 + NSR + KB 的 Dev 数据')
    rows = manifest['episodes'][:10]
    if len(rows) != 10 or not any(r.get('variant_id') == cups for r in rows):
        raise ValueError('默认前十回合需要包含指定 cups 任务')
    from evaluate_c3_world_model import verify_dataset
    _, verified = verify_dataset(directory)
    if verified != manifest:
        raise ValueError('Dev 数据在检查期间发生改变')
    return manifest['frozen_sha256']


def final_agent(directory, steps):
    result = read(directory/'result.json')
    audit = result['teacher_bc']['semantic_audit']
    if (not result['trained'] or result['new_steps'] != steps or result['new_updates'] < 20
            or audit['active_teacher_rows'] <= 0 or audit['last_effective_scale'] != 0):
        raise ValueError('教师未有效参与、退火未结束或训练预算不完整')
    latest = (directory/'ckpt/latest').read_text().strip()
    if not latest or Path(latest).name != latest or latest in ('.', '..'):
        raise ValueError('无效的检查点')
    path = directory/'ckpt'/latest/'agent.pkl'
    if not path.is_file() or not (path.parent/'done').is_file():
        raise ValueError('检查点未完成')
    return path


def learning_health(directory):
    """Report observed evidence separately from task completion and score."""
    path = directory/'training_metrics.jsonl'
    if not path.is_file():
        return dict(status='unavailable')
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    # Async learner can return an empty first update. Missing is never zero.
    rows = [r for r in rows if 'loss/policy' in r]
    if not rows:
        return dict(status='unavailable')
    keys = ('nsr_strict_empty', 'nsr_recovered', 'nsr_fallback_hold',
            'nsr_structural_count', 'nsr_supported_count', 'nsr_max_rule','nsr_max_gate',
            'nsr_choice_rate', 'nsr_policy_entropy', 'nsr_abs_policy',
            'invalid_action_rate', 'empty_sampling_mask_rate',
            'mask_disagreement_rate', 'recomputed_rejection_rate')
    means = {k:sum(r['imag/'+k] for r in rows)/len(rows)
             for k in keys if all('imag/'+k in r for r in rows)}
    active = [r for r in rows if r.get('bc/effective_scale',0)>0]
    audit = {k:sum(r['bc/'+k] for r in active)
             for k in ('semantic_rows','semantic_mass_sum','unknown_interactions_kept','failed_navigation_kept',
                       'partial_rows','receipt_rescued','receipt_rejected','confirmed_interactions',
                       'open_count','open_kept','press_count','press_kept',
                       'pick_count','pick_kept','place_count','place_kept','close_count','close_kept')
             if active and all('bc/'+k in r for r in active)}
    for key in ('interaction_accuracy','interaction_weight_share'):
        observed = [r['bc/'+key] for r in active if r.get('bc/interaction_kept',0)>0 and 'bc/'+key in r]
        if observed:
            audit['mean_'+key] = sum(observed)/len(observed)
    if audit.get('semantic_rows',0)>0:
        audit['mean_semantic_mass'] = audit['semantic_mass_sum']/audit['semantic_rows']
    warnings = []
    if means.get('nsr_fallback_hold') == 1:
        warnings.append('all_hold')
    if means.get('nsr_choice_rate') == 0:
        warnings.append('no_policy_choice')
    if means.get('nsr_abs_policy',max(abs(r['loss/policy']) for r in rows)) == 0:
        warnings.append('zero_policy_signal')
    if means.get('nsr_strict_empty') == 1:
        warnings.append('no_nonhold_passed_absolute_threshold')
    if means.get('invalid_action_rate',0) > 0:
        warnings.append('invalid_imagined_action')
    if audit.get('confirmed_interactions') == 0:
        warnings.append('no_confirmed_teacher_interactions')
    if active and all(r.get('bc/accuracy') == 0 for r in active):
        warnings.append('no_exact_teacher_match')
    if len(means) < len(keys):
        warnings.append('incomplete_diagnostics')
    return dict(status='review' if warnings else 'observed', warnings=warnings,
                measured_updates=len(rows), imagination=means, active_teacher=audit)


def decision_budget(rows):
    if not rows or not all('steps' in r and 'task_complete' in r for r in rows):
        return {}
    total = sum(r['steps'] for r in rows)
    result = {}
    for name,success in (('success',True),('failure',False)):
        subset = [r for r in rows if bool(r['task_complete'])==success]
        steps = sum(r['steps'] for r in subset)
        result[name] = dict(episodes=len(subset),decisions=steps,
            mean_steps=steps/len(subset) if subset else None,
            decision_share=steps/total if total else None)
    result['timeout_episodes'] = sum(r.get('failure_reason')=='episode_horizon' for r in rows)
    return result


def summarize(report, cups):
    rows = report['episodes']
    def metrics(part):
        if not part:
            raise ValueError('缺少指定任务结果')
        fields = ('task_complete','collision_count','return_','coverage_fraction',
                  'minimum_floor_coverage_fraction','discounted_return','steps','energy_wh')
        result = {k:sum(r[k] for r in part)/len(part)
                  for k in fields if all(k in r for r in part)}
        if result.get('steps',0)>0:
            result['collisions_per_decision'] = result['collision_count']/result['steps']
        return dict(episodes=len(part), **result)
    if len(rows) != 10 or report['episode_count'] != 10:
        raise ValueError('Dev 闭环回合不完整')
    import numpy as np
    latencies = [stage['policy_ms'] for r in rows for stage in r.get('stage_latency', [])
                 if not stage['includes_lazy_compile']]
    return dict(policy_p95_ms=float(np.percentile(latencies, 95)) if latencies else None,
                decision_budget=decision_budget(rows),
                timed_decisions=len(latencies), overall=metrics(rows), cups=metrics([r for r in rows if r.get('variant_id') == cups]),
                scenes=len({r['scene_id'] for r in rows}))


def interaction_receipts(directory, episodes):
    """Show native evidence by joint step. Never use this report to relabel BC."""
    from graph_scorer.c3.planning.canonical import sha256_hex
    from graph_scorer.c3.planning.feasibility_contract import INTERACTION_SKILLS
    identities = {row['episode_id'] for row in episodes}
    groups = {}
    for path in sorted((directory/'habitat').rglob('nsr_native_receipts.jsonl')):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['episode_id'] not in identities or row['skill'] in ('KEEP','HOLD'):
                    continue
                if row.pop('receipt_sha256') != sha256_hex(row):
                    raise ValueError('原始回执摘要不匹配')
                key = (row['episode_id'], row['before_step'], row['plan_id'])
                groups.setdefault(key, []).append({k:row[k] for k in
                    ('robot_id','skill','status','failure_reason','collision_count')})
    return [dict(episode_id=episode, step=step, controls=rows)
            for (episode, step, _), rows in groups.items()
            if any(r['skill'] in INTERACTION_SKILLS for r in rows)]


def teacher_data(args, env):
    from c3_semantic_teacher import validate_train_pool, validate_semantic_dataset
    from train_c3_dreamerv3_official import _scene_pool
    from collect_c3_semantic_teacher import collect
    spec_path, pool_path = Path(env['DEV_TRAIN_SPEC']), Path(env['TRAIN_POOL'])
    spec = read(spec_path)
    pool = validate_train_pool(read(pool_path), spec)
    declared = {(r['scene_id'], v) for r in pool['scenes'] for v in r['variant_ids']}
    allowed_cups = {(r['scene_id'], v['variant_id']) for r in _scene_pool(spec)
                    for v in r.get('task_variants') or () if v['variant_id'].endswith(':pick_place_cup')}
    cups = declared & allowed_cups
    held = {r['scene_id'] for r in read(Path(env['DEV_DATA'])/'manifest.json')['episodes']}
    if held.intersection(scene for scene, _ in declared):
        raise ValueError('教师训练池和 Dev 场景重叠')
    print('训练配置允许的抓放变体', sorted(allowed_cups), '教师池已声明', sorted(cups), flush=True)
    if args.action == 'teacher-prepare':
        if not args.output or args.output.exists():
            raise ValueError('需要新训练池路径，原始声明保持不变')
        for row in pool['scenes']:
            for scene, variant in sorted(allowed_cups):
                if scene == row['scene_id'] and variant not in row['variant_ids']:
                    row['variant_ids'].append(variant)
        if not any(v and v.endswith(':pick_place_cup') for r in pool['scenes'] for v in r['variant_ids']):
            raise ValueError('原训练场景没有允许的抓放任务，请检查训练配置和排除项')
        pool['source_id'] += '-dev-focused'
        write_once(args.output, validate_train_pool(pool, spec))
        return
    if args.action == 'teacher-collect':
        if not cups:
            raise ValueError('无已声明的训练抓放变体，停止采集。请先检查训练池、可达性筛选和排除项。')
        if not args.output or args.output.exists():
            raise ValueError('用 --output 指定全新的教师目录')
        directory = args.output.resolve()
        collect(argparse.Namespace(worker_spec=spec_path, train_pool=pool_path, output=directory,
            worker_python=Path(env.get('WORKER_PYTHON', DEFAULT_WORKER_PYTHON)),
            worker_gpu_offset=1, worker_timeout=900, seed=int(env.get('SEED', '20261208')),
            cover_declared_variants=True, interaction_focused=True, interaction_rounds=getattr(args,'rounds',2), episodes=1, max_segments=64))
    else:
        directory = args.output or Path(env['DEV_KB_TEACHER'])
    manifest = read(directory/'manifest.json')
    validate_semantic_dataset(manifest, directory, spec, pool)
    visited = {(r['scene_id'], r['variant_id']) for r in manifest['episodes']}
    print('已采集抓放变体', sorted(cups & visited), '未覆盖的训练变体', sorted(declared - visited, key=str))
    counts = check_teacher_arrays(directory, manifest, True)
    details = interaction_receipts(directory, manifest['episodes'])
    if not details:
        print('没有可匹配的原始交互回执，不能归因到单个机器人')
    for row in details:
        print('交互同一步回执', json.dumps(row, ensure_ascii=False))
    print('教师目录', directory, flush=True)
    if args.action in ('teacher-collect','teacher-verify'):
        schedule = read(directory/'collector_selected_worker.json')['kwargs']['scene_schedule']
        expected = [(r['scene_id'],r.get('variant_id')) for r in schedule]
        actual = [(r['scene_id'],r['variant_id']) for r in manifest['episodes']]
        if not cups or declared - visited or actual != expected or not details:
            raise SystemExit('训练任务或原生回执不完整，保留数据，停止切换。')
        missing = {k:counts[k] for k in ('PICK','PLACE','OPEN','PRESS') if not counts[k]['joint_success']}
        if missing:
            raise SystemExit('缺少成功联合回执，原始数据已保留，停止训练。'+json.dumps(missing))
        print('关键交互最低覆盖检查通过',flush=True)


def paired_report(arms):
    """Paired descriptive statistics on identical starts, with no best-arm selection."""
    from collections import Counter
    summaries = [arms[h][0] for h in (3,0)]
    for key in ('frozen_sha256','checkpoint_agent_sha256','train_sha','eval_sha','seed','train'):
        if summaries[0][key] != summaries[1][key]:
            raise ValueError('配对身份不一致 '+key)
    ids = ('scene_id','variant_id','episode_seed','initial_observation_sha256')
    paired = []
    protocols = []
    for h in (3,0):
        report = arms[h][1]
        cfg = dict(report['evaluation_config'])
        dev = dict(cfg.pop('dev_settings'))
        if dev.pop('plan_horizon')!=h or dev.pop('rerank_enabled')!=(h>0):
            raise ValueError('评估的前瞻配置不匹配')
        protocols.append((cfg,dev,report['policy_platform'],report['discount_gamma'],
                          report['code_commit'],report['action_selection']))
    if protocols[0]!=protocols[1]:
        raise ValueError('两组评估除了前瞻之外还有配置变化')
    counts = {}
    for h in (3,0):
        stages = {}
        for row in arms[h][1]['episodes']:
            for name, values in row.get('interaction_stages',{}).items():
                stages.setdefault(name, Counter()).update(values)
        counts[str(h)] = {k:dict(v) for k,v in stages.items()}
    for a,b in zip(arms[3][1]['episodes'],arms[0][1]['episodes'],strict=True):
        if any(a.get(k)!=b.get(k) for k in ids):
            raise ValueError('配对回合的任务、种子或初态不同')
        paired.append({**{k:a.get(k) for k in ids}, 'h3':bool(a['task_complete']),
                       'h0':bool(b['task_complete']),'return_delta':a['return_']-b['return_']})
    return dict(scope='dev_smoke', h3=summaries[0], h0=summaries[1], interaction_stages=counts,
        h3_only=sum(r['h3'] and not r['h0'] for r in paired),
        h0_only=sum(r['h0'] and not r['h3'] for r in paired), pairs=paired,
        h3_minus_h0={k:v-summaries[1]['overall'][k] for k,v in summaries[0]['overall'].items()
                     if k!='episodes' and k in summaries[1]['overall']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check','run','teacher-audit','teacher-collect','teacher-prepare','teacher-verify'])
    parser.add_argument('--output', type=Path, help='教师审计目录或新采集目录')
    parser.add_argument('--rounds',type=int,default=2,choices=range(11))
    parser.add_argument('--pair-output',type=Path,help='固定检查点配对评估 H=3 和 H=0')
    parser.add_argument('--eval-horizon', type=int, choices=(0,1,3,5), default=3)
    parser.add_argument('--guard-interactions',action='store_true')
    parser.add_argument('--bc2-reference',type=Path,help='实验二指定 637f31b 配对实验目录')
    parser.add_argument('--trained-run', type=Path, help='resume at evaluation only')
    args = parser.parse_args()
    if args.pair_output and (args.action!='run' or args.eval_horizon!=3 or args.pair_output.exists()):
        parser.error('配对模式使用 run、默认前瞻及未占用的 --pair-output 文件')
    if args.guard_interactions and not args.bc2_reference:
        parser.error('交互保护仅用于实验二对照')
    if args.bc2_reference and (args.action not in ('check','run') or
                               (args.action=='run' and not args.pair_output)):
        parser.error('实验二仅支持 check 或 run --pair-output')
    env = os.environ
    if args.action.startswith('teacher-'):
        return teacher_data(args, env)
    if args.output:
        parser.error('--output 只用于教师数据')
    required = ('CUPS_ID', 'DEV_EVAL_SPEC', 'DEV_DATA', 'DEV_TRAIN_SPEC', 'DEV_KB_TEACHER', 'TRAIN_POOL')
    missing = [key for key in required if not env.get(key, '').strip()]
    if missing:
        parser.error('请设置 ' + ', '.join(missing))
    cups = env['CUPS_ID'].strip()
    spec = Path(env['DEV_EVAL_SPEC']).resolve()
    data = Path(env['DEV_DATA']).resolve()
    frozen = check_dev(data, spec, cups)
    root = repo_root()
    config = 'c2_dev_bc2.json' if args.bc2_reference else 'c2_dev.json'
    if args.guard_interactions:
        config = 'c2_dev_bc2_guarded.json'
    req = ExperimentRequest(method='lift_nsr', learner_python=Path(sys.executable),
        worker_python=Path(env.get('WORKER_PYTHON', DEFAULT_WORKER_PYTHON)),
        worker_spec=Path(env['DEV_TRAIN_SPEC']), seed=int(env.get('SEED','20261208')),
        teacher=Path(env['DEV_KB_TEACHER']), teacher_pool=Path(env['TRAIN_POOL']),
        full_config=root/'baselines'/config, dev_decoder_units=128, dev_bc_arm='annealed')
    train = build_plan(req, root)
    if args.bc2_reference:
        from bc2_dev import verify_reference, compare
        reference = verify_reference(args.bc2_reference,train,frozen,spec,cups)
    directory = train.run_dir
    if args.trained_run:
        directory = args.trained_run.resolve()
        old = read(directory/'run_manifest.json')
        if old['git_sha'] != train.git_sha or old['request'] != train.manifest()['request']:
            raise ValueError('训练提交或参数不一致')
    else:
        if args.action == 'check':
            verify_run_preconditions(train)
            print('Dev 预检通过，未训练，未评估')
            return
        print('Training', directory, flush=True)
        if run(train):
            raise SystemExit('训练失败，停止评估')
    agent = final_agent(directory, req.steps)
    health = learning_health(directory)
    print('Dev learning health',json.dumps(health),flush=True)
    def evaluate_one(horizon):
        evaluation = build_plan(replace(req, stage='eval', eval_spec=spec, holdout=data,
            teacher=None, teacher_pool=None, full_config=None, dev_decoder_units=None, dev_bc_arm=None,
            checkpoint=agent, checkpoint_sha256=file_sha256(agent), dev_horizon=horizon), root)
        if evaluation.git_sha != train.git_sha:
            raise ValueError('训练与评估之间代码发生变化')
        print('Evaluation',horizon,evaluation.run_dir,flush=True)
        if args.action == 'check':
            verify_run_preconditions(evaluation)
            print('Dev 评估预检通过')
            return
        if run(evaluation):
            raise SystemExit('评估失败，可使用 --trained-run 指定之前的训练目录')
        report = read(evaluation.run_dir/'evaluation/report.json')
        if report['frozen_sha256'] != frozen or report['checkpoint_agent_sha256'] != evaluation.request.checkpoint_sha256:
            raise ValueError('评估数据或检查点发生变化')
        summary = dict(scope='dev_smoke', train=str(directory), evaluation=str(evaluation.run_dir),
                       learning_health=health, eval_horizon=horizon,
                       train_sha=train.git_sha,eval_sha=evaluation.git_sha,
                       frozen_sha256=frozen,checkpoint_agent_sha256=evaluation.request.checkpoint_sha256,
                       failures=[{k:r.get(k) for k in ('scene_id','variant_id','failure_reason',
                                   'pending_queries','pending_coverage','task_order_valid',
                                   'decisions_with_skill_available','decisions_with_skill_selected')}
                                 for r in report['episodes'] if not r['task_complete']],
                       seed=req.seed, cups_id=cups, capacity=read(directory/'capacity.json'),
                       teacher=read(directory/'result.json')['teacher_bc']['semantic_audit'],
                       **summarize(report,cups))
        write_once(evaluation.run_dir/'dev_summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary, report

    first = evaluate_one(args.eval_horizon)
    if args.pair_output:
        pair = paired_report({3:first, 0:evaluate_one(0)})
        if args.bc2_reference:
            pair['bc2_comparison'] = compare(reference,pair)
            if args.guard_interactions:
                original = args.bc2_reference.parents[1]/'bc2_640e50cf/first/paired.json'
                if original.is_file():
                    control = read(original)
                    if all(control[arm]['train_sha']==control[arm]['eval_sha']=='640e50cfca3e89c16cceca4d6c6170cefa883054'
                           for arm in ('h0','h3')):
                        pair['guard_vs_bc2'] = compare(control,pair)
                        print('交互保护相对原实验二 H3 差值',pair['guard_vs_bc2']['h3']['delta'])
            for arm in ('h0','h3'):
                print('实验二相对 637f31b 差值',arm,pair['bc2_comparison'][arm]['delta'])
        write_once(args.pair_output,pair)
        print('配对结果',args.pair_output,json.dumps({k:pair[k] for k in
            ('h3_only','h0_only','h3_minus_h0','interaction_stages')},ensure_ascii=False))


if __name__ == '__main__':
    main()
