"""Inference options shared by D1 checkpoints and pre-registered evaluations."""
from dataclasses import dataclass
import subprocess
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    method: str
    horizon: int | None
    selection: str = 'greedy'
    packed: bool = False
    search: bool = False


PROFILES = {
    'search_packed': Profile('lift_nsr', 3, packed=True, search=True),
    'search': Profile('lift_nsr', 3, search=True),
    'packed': Profile('lift_nsr', 0, packed=True),
    'graph_sample': Profile('dreamerv3_graph', None, 'sampled'),
    'h0_sample': Profile('lift_nsr', 0, 'sampled'),
}


def validate_profile(name, args, train, current_commit):
    profile = PROFILES[name]
    if (getattr(args, 'dev_fixed_policy', None) or args.nsr_explanations or args.nsr_stress_arm
            or args.method != 'actor' or args.action_selection != profile.selection
            or args.policy_platform != 'cuda' or not args.checkpoint_sha256
            or not args.config_sha256 or not args.checkpoint_id or train['method'] != profile.method
            or train['request']['stage'] != 'train'):
        raise ValueError('推理配置与方法、选择方式或权重不符')
    if args.require_independent:
        # This is not a Dev migration. Require the same frozen training commit
        # and a pre-registered method, without any Dev-only overrides.
        if (args.dev_d1_final or args.dev_d1_repair or args.dev_plan_horizon is not None
                or name not in ('search_packed', 'graph_sample')
                or train['git_sha'] != current_commit or train['phase'] not in ('formal','baseline')
                or train['suite'] != 'suite_ab'
                or (train.get('formal_binding') or {}).get('inference_profile') != name):
            raise ValueError('正式推理未由冻结训练协议绑定')
    elif (not args.dev_d1_final or args.dev_plan_horizon != profile.horizon
          or args.dev_d1_repair != (profile.method == 'lift_nsr')):
        raise ValueError('Dev 推理只允许匹配的 D1-Final 配置')
    return profile


def verify_training_source(root, source, head):
    """Accept a new D1 training commit only on this branch with compatible sources."""
    from d1_final import verify_baseline
    from d1_dev import MAIN
    import re
    if not re.fullmatch('[a-f0-9]{40}', source):
        raise ValueError('训练来源必须是完整提交号')
    for base, tip in ((MAIN, source), (source, head)):
        if subprocess.run(['git', '-C', str(root), 'merge-base', '--is-ancestor', base, tip]).returncode:
            raise ValueError('D1 训练来源不属于当前主线历史')
    verify_baseline(Path(root), MAIN)
    verify_baseline(Path(root), source)
