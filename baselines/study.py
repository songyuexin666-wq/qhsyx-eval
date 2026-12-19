"""Experiment-side Step E/F contracts. Training never needs a test trajectory."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys

from formal_protocol import file_sha256, verified_file, EVALUATION_GAMMA

ROOT = Path(__file__).resolve().parents[1]
for location in (ROOT / 'graph_scorer', ROOT / 'graph_scorer/scripts', ROOT / 'third_party/dreamerv3'):
    if str(location) not in sys.path:
        sys.path.append(str(location))

ARMS = {'no_feas': 'no_feas', 'm2_blackbox': 'blackbox', 'nsr': 'nsr'}
WORLD = set(ARMS) | {'lift_nsr'}
BC = {'mappo_bc', 'ppo_bc_same_teacher'}
BASELINES = BC | {'ppo', 'no_feas'}
TRAINABLE = WORLD | BASELINES
MAIN = (TRAINABLE - {'nsr'}) | {'priority'}
SUITES = ('suite_a', 'suite_b')
SCHEMA = 'yuexin_study_v2'
TAG = 'v2.1-nsr-frozen'


# Optional amendment to the signed v2 protocol. Do not reinterpret old studies.
D1_PROFILES = {'lift_nsr':'search_packed', 'dreamerv3_graph':'graph_sample'}


def study_methods(p):
    if 'inference_profiles' not in p:
        return TRAINABLE
    if p['inference_profiles'] != D1_PROFILES:
        raise ValueError('正式协议需同时绑定 H3 搜索和独立 Graph 原生采样')
    return TRAINABLE | {'dreamerv3_graph'}


def check_executor(p, spec):
    if 'inference_profiles' in p:
        from c3_d1_repair import WORKER_OPTIONS
        if any(spec['kwargs'].get(k) != v for k,v in WORKER_OPTIONS.items()):
            raise ValueError('签收的环境未包含相同 D1 执行器配置，禁止临时覆盖')


def scope_for(suite):
    return 'task_disjoint' if suite == 'suite_b' else 'scene_disjoint'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_once(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


BC_ARMS = ("none", "sample", "hard", "soft", "filtered", "annealed")


def full_options(path, arm=None):
    config = read(path)
    flags = {'kb': '--nsr-kb-enabled', 'critic': '--nsr-critic-summary',
             'filter_bc': '--teacher-bc-filter-enabled'}
    controls={'tau':'--plan-tau','risk_weight':'--plan-risk-weight','failure_gain':'--failure-gain',
              'lambda_res':'--nsr-lambda-res','graph_rank':'--graph-decoder-rank',
              'filter_margin':'--teacher-bc-filter-margin'}
    controls.update(imag_fallback_topk='--imag-fallback-topk',opt_warmup='--opt-warmup',
                    filter_warmup='--teacher-bc-filter-warmup-updates',
                    interaction_weight='--teacher-bc-interaction-weight')
    switches = {'recover_uncertain', 'receipt_bc', 'partial_bc','guard_interactions','policy_transition'}
    if any(type(config.get(k, False)) is not bool for k in switches):
        raise ValueError('NSR recovery and BC receipt options must be boolean')
    if config.get('plan_score_mode','conjunction') not in ('geo','conjunction') or (
            config.get('compute_dtype','float32') not in ('float32','bfloat16')):
        raise ValueError('invalid NSR gate or precision')
    if set(config) - set(controls) - switches - {'soft_targets','compute_dtype','plan_score_mode'} != set(flags) | {'horizon', 'anneal_updates'} or any(
            type(config[key]) is not bool for key in flags):
        raise ValueError('完整模型配置字段或开关类型不匹配')
    h, n = config['horizon'], config['anneal_updates']
    if type(h) is not int or h not in (0, 1, 3, 5) or type(n) is not int or n < 0:
        raise ValueError('invalid planning horizon or BC anneal budget')
    if arm is not None:
        if arm not in BC_ARMS or (arm == "annealed" and n == 0):
            raise ValueError("unknown BC arm or missing annealing budget")
        config.update(filter_bc=arm in ("filtered", "annealed"),
                      soft_targets=arm in ("soft", "filtered", "annealed"))
        if arm != "annealed":
            n = 0
    args = [v for k, v in flags.items() if config[k]]
    for k in ('plan_score_mode','compute_dtype'):
        if k in config:
            args.extend(['--'+k.replace('_','-'),config[k]])
    if config.get('policy_transition'):
        args.append('--nsr-policy-transition')
    if config.get('guard_interactions'):
        if not config['kb'] or not config['filter_bc'] or config.get('receipt_bc'):
            raise ValueError('guarded interaction BC requires KB and value filtering only')
        args.append('--teacher-bc-guarded')
    if config.get('partial_bc') and config.get('guard_interactions'):
        args.append('--teacher-bc-partial')
    elif config.get('partial_bc') and not config.get('receipt_bc'):
        raise ValueError('partial supervision requires receipt-aware BC')
    if config.get('recover_uncertain'):
        args.append('--nsr-recover-uncertain')
    if config.get('receipt_bc') and config['filter_bc']:
        if not config['kb']:
            raise ValueError('receipt-aware BC requires KB')
        args.append('--teacher-bc-receipts')
        if config.get('partial_bc'):
            args.append('--teacher-bc-partial')
    if type(config.get('soft_targets',False)) is not bool:
        raise ValueError('soft_targets must be boolean')
    if config.get('soft_targets'):
        args.append('--teacher-bc-soft-targets')
    for name,flag in controls.items():
        if name not in config:
            continue
        v=config[name]
        if (type(v) not in (int,float) or not math.isfinite(v) or v<0
                or (name in ('graph_rank','filter_warmup','imag_fallback_topk','opt_warmup') and type(v) is not int)
                or (name=='interaction_weight' and v<1)
                or (name=='filter_warmup' and n and v>=n)
                or (name=='tau' and not 0<v<=1)
                or (name in ('failure_gain','lambda_res') and not config['kb'])):
            raise ValueError('invalid C2 option: '+name)
        if name in ('filter_warmup','interaction_weight') and not config['filter_bc']:
            continue
        args.extend([flag,str(v)])
    if h:
        args.extend(['--nsr-rerank-enabled', '--nsr-plan-horizon', str(h)])
    return [*args, '--teacher-bc-anneal-updates', str(n), '--teacher-bc-final-scale', '0']


def check_hash(value):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('缺少有效的封存摘要')


def study_config(path, sha):
    verified_file(path, sha)
    p = read(path)
    if p.get('schema') != SCHEMA or p.get('candidate_abi') != 'semantic_v2' or (
            p.get('evaluation_gamma') != EVALUATION_GAMMA):
        raise ValueError('新版协议要求 semantic_v2 和统一评估折扣')
    study_methods(p)
    seeds, budgets = p['training_seeds'], p['budgets']
    if (len(seeds) != 3 or any(type(x) is not int or x < 0 for x in seeds)
            or len(set(seeds)) != 3 or len(budgets) < 2 or budgets != sorted(set(budgets))
            or any(type(b) is not int or b < 2000 or b % 2 for b in budgets)):
        raise ValueError('需三个不同 seed 和至少两个递增的双 worker 步数预算')
    if (type(p['decoder_units']) is not int or p['decoder_units'] < 0
            or type(p['bc_scale']) not in (float, int) or not math.isfinite(p['bc_scale'])
            or p['bc_scale'] <= 0):
        raise ValueError('invalid decoder/teacher configuration')
    for key in ('train_worker_spec_sha256', 'teacher_manifest_sha256', 'teacher_pool_sha256',
                'handoff_sha256'):
        check_hash(p[key])
    if set(p['suites']) != set(SUITES):
        raise ValueError('必须同时签收 Suite-A/B')
    for name, s in p['suites'].items():
        if s['episodes'] != {'suite_a': 60, 'suite_b': 120}[name]:
            raise ValueError('Step B 20261214 要求完整的 A 60、B 120 回合')
        check_hash(s['parent_frozen_sha256'])
        if any(type(s[k]) is not int or s[k] < 1 for k in ('episodes', 'max_segments')):
            raise ValueError('invalid suite quota')
    if len({s['parent_frozen_sha256'] for s in p['suites'].values()}) != 2:
        raise ValueError('测试集身份重复')
    handoff = path.parent / 'handoff.json'
    verified_file(handoff, p['handoff_sha256'])
    record = read(handoff)
    if record.get('accepted') is not True or record.get('suites') != p['suites']:
        raise ValueError('Step B 交接未签收或套件身份不匹配')
    return p


def require_long_study(protocol):
    """Keep historical plans readable but disallow executing the old two-budget matrix."""
    budgets=protocol['budgets']
    if len(budgets)!=3 or budgets[0]*5!=budgets[2] or budgets[1]*2!=budgets[2]:
        raise ValueError('消融 A 需要 20%、50%、100% 三档训练步数')


def matrix(p, methods):
    for method in sorted(methods):
        for seed in p['training_seeds']:
            for steps in (p['budgets'] if method in WORLD else p['budgets'][-1:]):
                yield method, seed, steps


def key(method, seed, steps):
    return f'{method}/{seed}/{steps}'


def freeze_commit(root, head):
    target = subprocess.run(['git', '-C', str(root), 'rev-parse', '--verify',
                             f'refs/tags/{TAG}^{{commit}}'], capture_output=True, text=True)
    commit = target.stdout.strip()
    actual = subprocess.run(['git', '-C', str(root), 'rev-parse', '--verify', head + '^{commit}'],
                            capture_output=True, text=True)
    if target.returncode or actual.returncode or actual.stdout.strip() != commit:
        raise ValueError('正式运行需检出冻结标签对应的精确提交')
    return commit


def verify_receipts(lock, p, sha, methods):
    records = lock['runs']
    if set(records) != {key(*row) for row in matrix(p, methods)}:
        raise ValueError('训练矩阵不完整或存在额外方法')
    for method, seed, steps in matrix(p, methods):
        item = records[key(method, seed, steps)]
        run = Path(item['run']).resolve()
        receipt_path = run / 'training_receipt.json'
        verified_file(receipt_path, item['receipt_sha256'])
        receipt = read(receipt_path)
        expected = dict(method=method, seed=seed, steps=steps, protocol_sha256=sha)
        if any(receipt.get(k) != v for k, v in expected.items()):
            raise ValueError('训练凭据与实验协议不一致')
        if method not in BASELINES and receipt['frozen_commit'] != lock['frozen_commit']:
            raise ValueError('训练冻结版本不匹配')
        if method == 'lift_nsr' and receipt['full_config_sha256'] != lock['full_config_sha256']:
            raise ValueError('主模型训练配置与冻结配置不一致')
        for name, field in (('console.log', 'log_sha256'), ('run_manifest.json', 'manifest_sha256'),
                            ('result.json', 'result_sha256')):
            verified_file(run / name, receipt[field])
        checkpoint = (run / receipt['checkpoint']).resolve()
        if run not in checkpoint.parents:
            raise ValueError('checkpoint 路径越界')
        verified_file(checkpoint, receipt['checkpoint_sha256'])
        if method in p.get('inference_profiles', {}):
            manifest = read(run / 'run_manifest.json')
            if (manifest['formal_binding'].get('inference_profile') != p['inference_profiles'][method]
                    or manifest['git_sha'] != lock['frozen_commit']
                    or manifest['method'] != method or manifest['request']['stage'] != 'train'):
                raise ValueError('训练提交或推理配置偏离签收协议')
        if method == 'dreamerv3_graph':
            verified_file(run / 'config.yaml', receipt['config_sha256'])
            if not (checkpoint.parent/'done').is_file():
                raise ValueError('Graph 快照未完成')
        if method in WORLD:
            verified_file(run / 'config.yaml', receipt['config_sha256'])
            for name, digest in receipt['model_files'].items():
                verified_file(run / name, digest)
            from c3_nsr_evaluation import runtime_binding
            integration = read(run/'integration.json')
            saved = integration['nsr_evaluation_binding']
            if saved != runtime_binding(saved['agent'], integration):
                raise ValueError('冻结主干与训练时源文件不一致，请在开封前复核 ' + str(run))
            if not (checkpoint.parent / 'done').is_file():
                raise ValueError('未完成的 checkpoint')


def validate_suite(req, p, binding):
    from evaluate_c3_world_model import verify_dataset
    from c3_holdout_audit import validate_independence
    from train_c3_dreamerv3_official import _scene_pool
    suite = p['suites'][req.suite]
    directory, data = verify_dataset(req.holdout)
    proof = data.get('nsr_derivation') or {}
    if (proof.get('parent_frozen_sha256') != suite['parent_frozen_sha256']
            or data.get('training_replay_excluded') is not True
            or data.get('schema') != 'c3_frozen_observed_openloop'
            or len(data['episodes']) != suite['episodes']):
        raise ValueError('套件派生证明、隔离或回合数不匹配')
    verified_file(req.eval_spec, data['worker_spec_sha256'])
    evaluation = read(req.eval_spec)
    check_executor(p, evaluation)
    if (evaluation.get('qualification') != 'habitat_observed_exploration'
            or evaluation['kwargs'].get('candidate_abi') != 'semantic_v2'):
        raise ValueError('评估环境或 ABI 不匹配')
    audit = validate_independence(data, required_scope=scope_for(req.suite))
    if (audit['training_seed'] != req.seed or audit['dataset'] != str(directory)
            or _scene_pool(read(audit['training_spec'])) != _scene_pool(read(req.worker_spec))):
        raise ValueError('C5 训练种子、任务池或数据目录不匹配')
    if req.method in BC and p['teacher_manifest_sha256'] not in audit['evidence'].values():
        raise ValueError('C5 未覆盖同教师数据')
    if req.method in WORLD | {'dreamerv3_graph'} and str(req.checkpoint.resolve().parents[2]) not in audit['source_runs']:
        raise ValueError('C5 缺少该世界模型的训练来源')
    parent = read(Path(proof['parent_directory']) / 'manifest.json')
    def ids(manifest):
        fields = ('scene_id', 'variant_id', 'episode_seed', 'initial_observation_sha256')
        return [[row.get(k) for k in fields] for row in manifest['episodes']]
    pairs = ids(parent)
    if any(not row[-1] for row in pairs) or len({tuple(row) for row in pairs}) != len(pairs):
        raise ValueError('缺少可唯一配对的初始观测')
    binding.update(suite, frozen_sha256=data['frozen_sha256'], episode_keys=ids(data), paired_keys=pairs,
                   suite_manifest_sha256=file_sha256(directory / 'manifest.json'),
                   independence_scope=scope_for(req.suite))


def opening_approval(path, protocol_sha, release_sha):
    """Custodian decision is separate from receiving the sealed files."""
    approval = read(path)
    if (approval.get('status') != 'approved' or not str(approval.get('approved_by') or '').strip()
            or approval.get('protocol_sha256') != protocol_sha
            or approval.get('experiment_manifest_sha256') != release_sha):
        raise ValueError('正式评测未获得对应冻结清单的开封授权')
    return file_sha256(path)


def load_study(req, root, head):
    p = study_config(req.protocol, req.protocol_sha256)
    verified_file(req.worker_spec, p['train_worker_spec_sha256'])
    spec = read(req.worker_spec)
    check_executor(p, spec)
    if (spec.get('qualification') != 'habitat_observed_exploration'
            or spec.get('kwargs', {}).get('candidate_abi') != 'semantic_v2'
            or spec['kwargs'].get('kb_enabled') or spec['kwargs'].get('nsr_stress_protocol')):
        raise ValueError('请使用统一的 semantic_v2 Habitat 训练配置')
    training = req.stage == 'train'
    if training and req.suite != 'suite_ab':
        raise ValueError('正式训练需要绑定两套测试协议')
    if (req.method, req.seed, req.steps) not in set(matrix(p, study_methods(p) | {'priority'})):
        raise ValueError('方法、seed 或步数超出预注册矩阵')
    binding = dict(schema=SCHEMA, protocol_sha256=req.protocol_sha256, training_environment_seed=req.seed,
                   evaluation_gamma=p['evaluation_gamma'], decoder_units=p['decoder_units'],
                   bc_scale=p['bc_scale'], frozen_commit=None)
    if req.method in p.get('inference_profiles', {}):
        binding['inference_profile'] = p['inference_profiles'][req.method]
        if req.method == 'dreamerv3_graph' and spec['kwargs'].get('nsr_enabled'):
            raise ValueError('Graph 训练需要无 NSR 的基础训练池')
    if training and req.method not in ('ppo', 'dreamerv3_graph'):
        if not req.teacher or not req.teacher_pool:
            raise ValueError('该训练需要绑定同一教师及其训练池')
        teacher_hash = p['teacher_manifest_sha256']
        if req.method == 'lift_nsr' and read(req.full_config)['kb']:
            from teacher_view import verify_view
            base = (req.protocol.parent / p['teacher_base']).resolve()
            verified_file(base/'manifest.json', teacher_hash)
            teacher_hash = p['teacher_kb_manifest_sha256']
            verify_view(base, req.teacher, teacher_hash)
        verified_file(req.teacher / 'manifest.json', teacher_hash)
        verified_file(req.teacher_pool, p['teacher_pool_sha256'])
        binding.update(teacher_manifest_sha256=teacher_hash,
                       teacher_pool_sha256=p['teacher_pool_sha256'])
    if req.phase == 'baseline':
        if not training or req.method not in BASELINES:
            raise ValueError('Step E 只允许基线训练')
        return binding
    if training and req.method in BASELINES:
        raise ValueError('基线请使用 --phase baseline')
    if req.frozen_tag != TAG or not req.release:
        raise ValueError('Step F 需要冻结标签和阶段签收清单')
    verified_file(req.release, req.release_sha256)
    lock = read(req.release)
    if (lock['protocol_sha256'] != req.protocol_sha256 or lock['frozen_commit'] != freeze_commit(root, head)
            or lock['stage'] != ('E' if training else 'F')):
        raise ValueError('冻结版本或阶段签收不匹配')
    check_hash(lock['full_config_sha256'])
    verify_receipts(lock, p, req.protocol_sha256, BASELINES if training else study_methods(p))
    binding.update(frozen_commit=lock['frozen_commit'], release_sha256=req.release_sha256)
    if training:
        if req.method == 'lift_nsr':
            binding['full_config_sha256'] = verified_file(req.full_config, lock['full_config_sha256'])
        return binding
    binding['opening_sha256'] = opening_approval(req.protocol.parent / 'opening.json',
                                                 req.protocol_sha256, req.release_sha256)
    if req.method != 'priority':
        run = Path(lock['runs'][key(req.method, req.seed, req.steps)]['run']).resolve()
        receipt = read(run / 'training_receipt.json')
        if req.checkpoint.resolve() != (run / receipt['checkpoint']).resolve():
            raise ValueError('未锁定的 checkpoint')
        binding['checkpoint_sha256'] = verified_file(req.checkpoint, receipt['checkpoint_sha256'])
        if req.checkpoint_sha256 and req.checkpoint_sha256 != binding['checkpoint_sha256']:
            raise ValueError('checkpoint 摘要不匹配')
        if req.method in WORLD | {'dreamerv3_graph'}:
            binding['config_sha256'] = receipt['config_sha256']
    binding.update(p["suites"][req.suite], independence_scope=scope_for(req.suite))
    return binding
