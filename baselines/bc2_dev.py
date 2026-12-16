"""Experiment 2: value-filtered semantic BC on the exact fusion teacher replay."""
from pathlib import Path

from formal_protocol import file_sha256
from study import read

REFERENCE = '637f31be29b03944c2ffff46335b99db4cde2900'
FROZEN = 'deb03f82662f42fb35c195f9e44d83358abcae6d63f24dd891145e236cdf02d9'
REMOVED = ('--teacher-bc-receipts', '--teacher-bc-partial')


def training_args(command):
    # The checkout and destination may change. Everything after the entrypoint
    # except the output directory is part of the comparison.
    args = list(command[3:])
    idx = args.index('--logdir')
    del args[idx:idx + 2]
    return args


def verify_reference(directory, train, frozen, eval_spec, cups):
    reference = read(directory/'paired.json')
    old = reference['h3']
    if (reference['scope'] != 'dev_smoke' or old['train_sha'] != REFERENCE
            or old['eval_sha'] != REFERENCE or old['frozen_sha256'] != FROZEN
            or frozen != FROZEN or old['cups_id'] != cups or old['seed'] != train.request.seed
            or old['eval_horizon'] != 3 or reference['h0']['eval_horizon'] != 0
            or old['checkpoint_agent_sha256'] != reference['h0']['checkpoint_agent_sha256']):
        raise ValueError('实验二需要 637f31b 原始 Dev 配对结果和相同评估协议')
    pinned = {}
    for line in (directory/'validated.sha256').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        pinned[Path(name).resolve()] = digest
    for path in (train.request.teacher_pool, train.request.teacher/'manifest.json',
                 train.request.worker_spec, eval_spec):
        if pinned.get(path.resolve()) != file_sha256(path):
            raise ValueError(f'实验二输入与原实验不一致 {path}')
    manifest = read(Path(old['train'])/'run_manifest.json')
    args = training_args(manifest['command'])
    if manifest['git_sha'] != REFERENCE or any(args.count(flag) != 1 for flag in REMOVED):
        raise ValueError('原实验版本或回执监督开关不符')
    expected = [arg for arg in args if arg not in REMOVED]
    if train.request.full_config.name == 'c2_dev_bc2_guarded.json':
        expected.insert(expected.index('--nsr-recover-uncertain'),'--teacher-bc-guarded')
    if expected != training_args(train.command):
        raise ValueError('实验二除指定 BC 开关外还改变了训练命令，请核对原始 run_manifest.json')
    print('实验二核对通过，复用原教师和 Dev，训练配置',train.request.full_config.name,flush=True)
    return reference


def compare(reference, current):
    def identities(pair):
        return [(r['scene_id'], r['variant_id'], r['episode_seed'], r['initial_observation_sha256'])
                for r in pair['pairs']]
    if len(current['pairs']) != 10 or identities(reference) != identities(current):
        raise ValueError('与对照组的逐回合场景、任务、种子或初态不匹配')
    result = dict(reference=reference['h3']['train'], experiment=current['h3']['train'])
    for arm in ('h0', 'h3'):
        old, new = reference[arm], current[arm]
        if any(old[k] != new[k] for k in ('eval_horizon','seed','cups_id','frozen_sha256')):
            raise ValueError('评估条件变化')
        def stats(pair):
            s = pair[arm]
            stages = pair['interaction_stages'][arm[-1]]
            return dict(overall=s['overall'], policy_p95_ms=s['policy_p95_ms'],
                        teacher=s['teacher'], bc=s['learning_health']['active_teacher'],
                        interactions=stages)
        result[arm] = dict(before=stats(reference), after=stats(current),
            delta={k:v-old['overall'][k] for k,v in new['overall'].items()
                   if k in old['overall'] and k!='episodes'},
            gained=[i+1 for i,(a,b) in enumerate(zip(reference['pairs'],current['pairs']))
                    if not a[arm] and b[arm]],
            lost=[i+1 for i,(a,b) in enumerate(zip(reference['pairs'],current['pairs']))
                  if a[arm] and not b[arm]])
    return result
