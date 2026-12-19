#!/usr/bin/env python3
"""玥鑫实验侧统一方法契约与命令生成器。

这里的 ``PolicyAdapter`` 是实验编排层契约：它统一方法名、代码入口、
训练预算、seed、输出命名和可复现 manifest。它不会把尚未实现的方法
伪装成可运行方法；未达到正式比较条件的适配器会 fail-closed。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
from typing import Mapping
from zoneinfo import ZoneInfo

from formal_protocol import EVALUATION_GAMMA, load_protocol
from study import ARMS, BC, BASELINES, WORLD, MAIN, TRAINABLE, scope_for

BEIJING = ZoneInfo("Asia/Shanghai")
DEFAULT_LEARNER_PYTHON = Path("/home/aslam/anaconda3/envs/c3-dreamer/bin/python")
DEFAULT_WORKER_PYTHON = Path("/home/aslam/c3/bin/c3-habitat-python")
DEFAULT_DATA_ROOT = Path("/home/aslam/c3/data/c3-explore-data-v1")
DEFAULT_OUTPUT_ROOT = Path("/home/aslam/c3/outputs_ijcai2027/yuexin")
DEFAULT_WORKER_SPEC = DEFAULT_DATA_ROOT / "runtime/train_spec.json"
DEFAULT_DEV_HOLDOUT = DEFAULT_DATA_ROOT / "runtime/frozen_evaluation"
FORMAL_TAG = "v2.1-nsr-frozen"


class AdapterUnavailable(RuntimeError):
    """方法或阶段尚不具备诚实运行条件。"""


@dataclass(frozen=True)
class MethodDefinition:
    name: str
    label: str
    readiness: str
    entrypoint: str | None
    reason: str


METHODS: Mapping[str, MethodDefinition] = {
    "priority": MethodDefinition(
        "priority", "Priority（规则）", "evaluation",
        "graph_scorer/scripts/evaluate_c3_policy.py",
        "无训练阶段，使用观测候选规则进行闭环评估。"),
    "ppo": MethodDefinition(
        "ppo", "PPO（纯 RL）", "smoke", "baselines/legacy/train_c3_ppo_baseline.py",
        "支持旧观测与 semantic_v2；正式训练和评估需要冻结协议。"),
    **{key: MethodDefinition(key, label, "smoke", "baselines/legacy/train_c3_ppo_baseline.py",
                             "需提供语义教师数据和训练池。")
       for key, label in (("ppo_bc_same_teacher", "PPO + Same-Teacher BC"),
                          ("mappo_bc", "MAPPO + BC（联合菜单约束）"))},
    "mappo_legacy": MethodDefinition(
        "mappo_legacy", "MAPPO（历史无 BC）", "smoke",
        "baselines/legacy/train_c3_mappo_baseline.py",
        "仅用于验证历史 MAPPO 训练链路，不等同于文档要求的 MAPPO+BC。"),
    "modelfree_legacy": MethodDefinition(
        "modelfree_legacy", "Model-free（历史）", "smoke",
        "baselines/legacy/train_c3_modelfree_baseline.py",
        "仅用于开发期链路对照，不属于当前 IJCAI 主比较矩阵。"),
    "dreamerv3_graph": MethodDefinition(
        "dreamerv3_graph", "DreamerV3-Graph", "smoke",
        "graph_scorer/scripts/train_c3_dreamerv3_official.py",
        "原生 Graph 与 no_feas 分列，正式使用需协议登记。"),
    **{key: MethodDefinition(key, label, "smoke", "graph_scorer/scripts/train_c3_dreamerv3_official.py",
                             "完整模型按指定配置运行。" if key == "lift_nsr" else "统一主干消融。")
       for key, label in (("no_feas", "DreamerV3-Graph (no_feas)"),
                          ("m2_blackbox", "M2-BlackBox"), ("nsr", "NSR (消融 A)"),
                          ("lift_nsr", "LIFT-NSR"))},
}
FORMAL_STAGES = {k: ("train", "eval") for k in TRAINABLE}
FORMAL_STAGES.update(dreamerv3_graph=('train','eval'), priority=("eval",), nsr=("train", "eval", "openloop"),
                     lift_nsr=("train", "eval", "openloop"))


@dataclass(frozen=True)
class ExperimentRequest:
    method: str
    phase: str = "smoke"
    suite: str = "dev"
    seed: int = 20261208
    steps: int = 2000
    learner_python: Path = DEFAULT_LEARNER_PYTHON
    worker_python: Path = DEFAULT_WORKER_PYTHON
    worker_spec: Path = DEFAULT_WORKER_SPEC
    holdout: Path = DEFAULT_DEV_HOLDOUT
    output_root: Path = DEFAULT_OUTPUT_ROOT
    teacher: Path | None = None
    frozen_tag: str | None = None
    stage: str = "train"
    eval_spec: Path | None = None
    protocol: Path | None = None
    protocol_sha256: str | None = None
    checkpoint: Path | None = None
    checkpoint_sha256: str | None = None
    m1_variant: str = "semantic"
    dev_decoder_units: int | None = None
    dev_profile: bool = False
    dev_bc_arm: str | None = None
    dev_horizon: int | None = None
    dev_tau: float = .5
    teacher_pool: Path | None = None
    release: Path | None = None
    release_sha256: str | None = None
    full_config: Path | None = None


@dataclass(frozen=True)
class ExperimentPlan:
    request: ExperimentRequest
    definition: MethodDefinition
    repo_root: Path
    git_sha: str
    run_id: str
    run_dir: Path
    command: tuple[str, ...]
    environment: Mapping[str, str]
    formal_binding: dict | None

    def shell_command(self) -> str:
        exports = " ".join(
            f"{key}={shlex.quote(value)}" for key, value in self.environment.items())
        return f"{exports} {shlex.join(self.command)}".strip()

    def manifest(self) -> dict:
        request = asdict(self.request)
        request.update({
            key: str(value) if isinstance(value, Path) else value
            for key, value in request.items()
        })
        return {
            "schema": "yuexin_experiment_plan_v1",
            "run_id": self.run_id,
            "method": self.definition.name,
            "method_label": self.definition.label,
            "phase": self.request.phase,
            "suite": self.request.suite,
            "formal_comparison": self.request.phase == "formal",
            "readiness": self.definition.readiness,
            "repo_root": str(self.repo_root),
            "git_sha": self.git_sha,
            "request": request,
            "run_dir": str(self.run_dir),
            "entrypoint": str(Path(self.command[2]).relative_to(self.repo_root)),
            "command": list(self.command),
            "environment": dict(self.environment),
            "formal_binding": self.formal_binding,
        }

    def manifest_sha256(self) -> str:
        payload = json.dumps(
            self.manifest(), sort_keys=True, ensure_ascii=False,
            separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class PolicyAdapter:
    """一个方法对应一个显式就绪度与命令构建合同。"""

    def __init__(self, definition: MethodDefinition):
        self.definition = definition

    @classmethod
    def for_method(cls, method: str) -> "PolicyAdapter":
        try:
            return cls(METHODS[method])
        except KeyError as error:
            raise ValueError(f"未知方法: {method}") from error

    def plan(
            self, request: ExperimentRequest, repo_root: Path,
            *, now: datetime | None = None,
            git_sha: str | None = None) -> ExperimentPlan:
        if request.method != self.definition.name:
            raise ValueError("request.method 与 PolicyAdapter 不一致")
        request = replace(request, **{
            item.name: path.absolute()
            for item in fields(request)
            if isinstance(path := getattr(request, item.name), Path)
        })
        _validate_request(request, self.definition)
        repo_root = repo_root.resolve()
        git_sha = git_sha or _git(repo_root, "rev-parse", "HEAD")
        formal_binding = (load_protocol(request, repo_root, git_sha)
                          if request.phase != "smoke" else None)
        now = now or datetime.now(BEIJING)
        timestamp = now.astimezone(BEIJING).strftime("%Y%m%d_%H%M%S")
        run_id = (
            f"yuexin_{request.phase}_{request.method}_{request.suite}_"
            f"s{request.seed}_b{request.steps}_{git_sha[:7]}_{timestamp}")
        if request.dev_bc_arm:
            run_id += "_bc_" + request.dev_bc_arm
        if request.m1_variant == "slot_ablation":
            run_id += "_slot_ablation"
        if request.dev_horizon is not None:
            run_id += f'_h{request.dev_horizon}'
        if request.stage != "train":
            run_id += "_" + request.stage
        run_dir = request.output_root.resolve() / request.phase / run_id
        environment = {
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": (
                f"{repo_root / 'graph_scorer'}:"
                f"{repo_root / 'graph_scorer/scripts'}:{repo_root / 'third_party/dreamerv3'}"),
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        return ExperimentPlan(
            request=request,
            definition=self.definition,
            repo_root=repo_root,
            git_sha=git_sha,
            run_id=run_id,
            run_dir=run_dir,
            command=_command(request, self.definition, repo_root, run_dir, formal_binding),
            environment=environment,
            formal_binding=formal_binding,
        )


def _git(repo_root: Path, *args: str) -> str:
    return subprocess.check_output(
        ("git", "-C", str(repo_root), *args), text=True).strip()


def _validate_request(request: ExperimentRequest, definition: MethodDefinition) -> None:
    if request.dev_bc_arm is not None:
        from study import BC_ARMS
        if (request.dev_bc_arm not in BC_ARMS or request.phase != "smoke"
                or request.method != "lift_nsr" or request.stage != "train"
                or bool(request.teacher) != (request.dev_bc_arm != "none")):
            raise ValueError("BC 分组仅限 Dev LIFT-NSR 训练，除 none 外需同一教师池")
    if request.dev_decoder_units is not None or request.dev_profile:
        if (request.phase!='smoke' or request.stage!='train' or request.method not in WORLD
                or (request.dev_decoder_units is not None and request.dev_decoder_units<0)):
            raise ValueError('仅 Dev 世界模型训练允许解码器宽度与计时选项')
    if request.dev_horizon is not None or request.dev_tau!=.5:
        if (request.phase!='smoke' or request.stage!='eval' or request.method not in {'nsr','lift_nsr'}
                or request.dev_horizon not in (0,1,3,5) or not 0<request.dev_tau<=1):
            raise ValueError('仅 Dev NSR 闭环允许调整 H 与 tau')
    if request.phase not in {"smoke", "baseline", "formal"}:
        raise ValueError("phase 必须是 smoke、baseline 或 formal")
    if request.steps < 1 or request.seed < 0:
        raise ValueError("steps 必须为正数，seed 必须为非负整数")
    if request.stage not in {"train", "eval", "openloop"}:
        raise ValueError("stage 必须是 train、eval 或 openloop。")
    if request.m1_variant not in {"semantic", "slot_ablation"}:
        raise ValueError("未知 M1 变体。")
    if request.m1_variant == "slot_ablation" and (
            request.method != "dreamerv3_graph" or request.phase != "smoke"
            or request.stage != "train"):
        raise AdapterUnavailable("槽位消融限于 DreamerV3-Graph Dev 训练。")
    if request.method == "priority" and request.stage != "eval":
        raise AdapterUnavailable("Priority 需要 --stage eval。")
    if request.stage != "train" and request.method in WORLD:
        path = request.checkpoint
        if path is None or path.name != "agent.pkl" or path.parent.parent.name != "ckpt":
            raise ValueError("需指定 RUN/ckpt/ID/agent.pkl。")
    if request.stage == "openloop" and request.method not in {"nsr", "lift_nsr"}:
        raise AdapterUnavailable("条件开环指标仅适用于带条件头的 NSR。")
    if request.stage != "train":
        if request.method not in MAIN | {"nsr", "dreamerv3_graph"}:
            raise AdapterUnavailable("该方法尚未接入统一评估。")
        if request.eval_spec is None:
            raise AdapterUnavailable("评估需要 --eval-spec。")
        if request.method != "priority" and request.checkpoint is None:
            raise AdapterUnavailable("模型评估需要 --checkpoint。")
    if request.steps % 2 and request.stage == "train":
        raise ValueError("双 worker 训练要求偶数步。")
    if request.stage == "train" and request.method in BC and not request.teacher:
        if request.method == "mappo_bc":
            raise AdapterUnavailable("MAPPO+BC 需要语义教师。")
        raise ValueError("PPO+BC 需要语义教师。")
    if bool(request.teacher_pool) != bool(request.teacher):
        raise ValueError("同时指定 --teacher 与 --teacher-pool。")
    if request.teacher and (request.method not in WORLD | BC or request.stage != "train"):
        raise ValueError("该阶段不使用教师。")
    if request.method == "lift_nsr" and request.stage == "train" and not request.full_config:
        raise ValueError("请通过 --full-config 指定完整模型开关。")
    if request.full_config and (request.method != "lift_nsr" or request.stage != "train"):
        raise ValueError("仅完整模型训练支持 --full-config。")
    if request.method in WORLD and request.stage == "train" and request.steps < 2000:
        raise ValueError("世界模型训练至少需要 2000 步以完成预热和更新。")
    if request.phase == "smoke":
        if request.suite != "dev":
            raise AdapterUnavailable("烟测只能使用 Dev；禁止提前开封 Suite-A/B。")
        if definition.readiness not in {"smoke", "pilot", "evaluation"}:
            raise AdapterUnavailable(definition.reason)
        if request.method == "dreamerv3_graph" and request.steps < 2000:
            raise ValueError("DreamerV3-Graph 烟测至少 2000 步，以通过预热与更新门禁。")
    elif request.phase == "baseline":
        if (request.stage != "train" or request.method not in BASELINES
                or request.suite != "suite_ab" or request.frozen_tag):
            raise AdapterUnavailable("Step E 只接受封存后的基线训练。")
    else:
        if request.frozen_tag != FORMAL_TAG:
            raise AdapterUnavailable(
                f"正式实验必须显式绑定冻结标签 {FORMAL_TAG}。")
        if request.suite not in {"suite_a", "suite_b", "suite_ab"}:
            raise AdapterUnavailable("正式实验必须绑定 suite_a、suite_b 或 suite_ab。")
        if request.stage != "train" and request.suite == "suite_ab":
            raise AdapterUnavailable("一次评估只能读取一个已封存的套件。")


def _legacy_command(
        request: ExperimentRequest, repo_root: Path, entrypoint: str,
        run_dir: Path) -> tuple[str, ...]:
    return (
        str(request.learner_python), "-u", str(repo_root / entrypoint),
        "--logdir", str(run_dir),
        "--steps", str(request.steps),
        "--envs", "2",
        "--seed", str(request.seed),
        "--batch-steps", "128",
        "--save-every", "500",
        "--worker-python", str(request.worker_python),
        "--worker-spec", str(request.worker_spec),
        "--worker-timeout", "900",
        "--worker-threads", "1",
        "--worker-gpus", "1",
        "--worker-gpu-offset", "1",
    )


def _command(
        request: ExperimentRequest, definition: MethodDefinition,
        repo_root: Path, run_dir: Path, formal_binding: dict | None) -> tuple[str, ...]:
    assert definition.entrypoint is not None
    entrypoint = str(repo_root / definition.entrypoint)
    scope = scope_for(request.suite)
    scripts = repo_root / "graph_scorer/scripts"
    if request.stage == "openloop":
        return (str(request.learner_python), "-u", str(scripts / "evaluate_c3_world_model.py"),
                "score", "--run", str(request.checkpoint.parents[2]),
                "--checkpoint-id", request.checkpoint.parent.name,
                "--nsr-experiment", str(run_dir / "nsr_experiment.json"),
                "--dataset", str(request.holdout), "--output", str(run_dir / "evaluation"),
                "--independence-scope", scope, *(("--require-independent",) if formal_binding else ()))
    if request.method == "priority" or (request.method in WORLD | {"dreamerv3_graph"} and request.stage == "eval"):
        budget = (() if formal_binding is None else (
            "--require-independent", "--independence-scope", scope, "--episodes", str(formal_binding["episodes"]),
            "--max-segments", str(formal_binding["max_segments"]),
            "--gamma", str(formal_binding["evaluation_gamma"])))
        if request.method == "priority":
            policy = ("--method", "priority", "--policy-platform", "cpu")
        else:
            checkpoint = request.checkpoint
            if checkpoint.name != "agent.pkl" or checkpoint.parent.parent.name != "ckpt":
                raise ValueError("Dreamer checkpoint 路径应为 RUN/ckpt/ID/agent.pkl。")
            profile = (formal_binding or {}).get('inference_profile')
            selection = 'sampled' if profile == 'graph_sample' else 'greedy'
            policy = ("--method", "actor", "--run", str(checkpoint.parents[2]),
                      "--policy-platform", "cuda", "--action-selection", selection,
                      "--checkpoint-id", checkpoint.parent.name)
            if profile:
                policy += ('--policy-profile', profile)
            if request.method in WORLD:
                policy += ("--nsr-experiment", str(run_dir / "nsr_experiment.json"))
                if request.dev_horizon is not None:
                    policy += ("--dev-plan-horizon",str(request.dev_horizon),"--dev-plan-tau",str(request.dev_tau))
            if formal_binding is not None:
                policy += ("--checkpoint-sha256", formal_binding["checkpoint_sha256"],
                           "--config-sha256", formal_binding["config_sha256"])
            entrypoint = str(repo_root / "graph_scorer/scripts/evaluate_c3_policy.py")
        return (
            str(request.learner_python), "-u", entrypoint, *policy,
            "--dataset", str(request.holdout),
            "--worker-spec", str(request.eval_spec),
            "--worker-python", str(request.worker_python),
            "--output", str(run_dir / "evaluation"),
            "--worker-gpu-offset", "1", *budget,
        )
    if request.method in BC | {"ppo"} and request.stage == "eval":
        budget = (("--eval-gamma", str(EVALUATION_GAMMA)) if formal_binding is None else (
            "--eval-episodes", str(formal_binding["episodes"]),
            "--max-segments", str(formal_binding["max_segments"]),
            "--eval-gamma", str(formal_binding["evaluation_gamma"]),
            "--checkpoint-sha256", formal_binding["checkpoint_sha256"]))
        return (
            str(request.learner_python), "-u", entrypoint,
            "--baseline", request.method, "--eval-only", "--ckpt", str(request.checkpoint),
            "--eval-dataset", str(request.holdout), "--eval-spec", str(request.eval_spec),
            "--worker-python", str(request.worker_python), "--worker-gpu-offset", "1",
            "--eval-out", str(run_dir / "evaluation"), *budget,
        )
    if request.method in BC | {"ppo", "mappo_legacy", "modelfree_legacy"}:
        command = _legacy_command(request, repo_root, definition.entrypoint, run_dir)
        if request.method in BC | {"ppo"}:
            command += ("--baseline", request.method, "--environment-seed", str(request.seed))
        if request.method in BC:
            command += ("--teacher", str(request.teacher), "--teacher-pool", str(request.teacher_pool),
                        "--bc-scale", str((formal_binding or {}).get("bc_scale", .03)))
        return command
    if request.method in WORLD:
        return world_command(request, repo_root, run_dir, formal_binding)
    if request.method == "dreamerv3_graph":
        registered = (formal_binding or {}).get('inference_profile') == 'graph_sample'
        # A registered Graph baseline is teacher-free. The C5 proof is checked
        # on release; the training process must never consume an evaluation set.
        graph_inputs = (("--compute-dtype", "float32", "--teacher-bc-scale", "0",
                         "--no-teacher-sampling-enabled", "--opt-warmup", str(round(
                             ((request.steps-1024+1)*8//256)*.08)))
                        if registered else ("--frozen-holdout", str(request.holdout)))
        env_seed = (() if formal_binding is None else (
            "--environment-seed", str(formal_binding["training_environment_seed"])))
        smoke_options = (() if request.phase != "smoke" else (
            "--holdout-audit-only", "--environment-seed", str(request.seed)))
        ablation = ("--slot-id-ablation",) if request.m1_variant == "slot_ablation" else ()
        return (
            str(request.learner_python), "-u", entrypoint,
            "--upstream", str(repo_root / "third_party/dreamerv3"),
            "--worker-python", str(request.worker_python),
            "--worker-spec", str(request.worker_spec),
            *graph_inputs,
            "--actor-type", "semantic_set",
            "--action-input", "semantic_action_v2",
            "--candidate-td-scale", "0.1",
            "--logdir", str(run_dir),
            "--platform", "cuda",
            "--nondeterministic-gpu",
            "--size", "size12m",
            "--steps", str(request.steps),
            "--batch-size", "8",
            "--batch-length", "32",
            "--imag-length", "15",
            "--imag-last", "4",
            "--replay-size", "100000",
            "--prefill-steps", "1024",
            "--train-ratio", "8",
            "--min-new-updates", "20",
            "--save-every", "500",
            "--worker-timeout", "900",
            "--seed", str(request.seed),
            "--envs", "2",
            "--worker-threads", "1",
            "--worker-gpus", "1",
            "--worker-gpu-offset", "1",
            *env_seed,
            *smoke_options,
            *ablation,
        )
    raise AssertionError(f"未实现的命令适配器: {request.method}")


def build_plan(
        request: ExperimentRequest, repo_root: Path,
        *, now: datetime | None = None, git_sha: str | None = None) -> ExperimentPlan:
    return PolicyAdapter.for_method(request.method).plan(
        request, repo_root, now=now, git_sha=git_sha)


def method_rows() -> list[dict]:
    return [dict(asdict(method), formal_stages=FORMAL_STAGES.get(name, ()))
            for name, method in METHODS.items()]

def world_command(req, root, run_dir, binding):
    """Use the team command factory, with one explicit output directory per run."""
    from study import full_options
    scripts = root / "graph_scorer/scripts"
    common = ["--worker-python", str(req.worker_python), "--worker-spec", str(req.worker_spec),
              "--platform", "cuda", "--nondeterministic-gpu", "--size", "size12m",
              "--steps", str(req.steps), "--batch-size", "8", "--batch-length", "32",
              "--imag-length", "15", "--imag-last", "4", "--candidate-td-scale", "0.1",
              "--replay-size", "100000", "--prefill-steps", "1024", "--train-ratio", "8",
              "--min-new-updates", "20", "--save-every", "500", "--worker-timeout", "900",
              "--seed", str(req.seed), "--environment-seed", str(req.seed),
              "--envs", "2", "--worker-gpus", "1", "--worker-gpu-offset", "1",
              "--lightweight-decoder-units", str((binding or {}).get("decoder_units",
                  req.dev_decoder_units if req.dev_decoder_units is not None else 128))]
    if req.dev_profile:
        common.append("--profile-updates")
    if req.teacher:
        scale = 0 if req.dev_bc_arm == "sample" else (binding or {}).get("bc_scale", .03)
        if scale > 0:
            common.extend(["--min-teacher-rows-per-update", "1"])
        common.extend(["--teacher-dataset", str(req.teacher), "--semantic-teacher-train-pool",
                       str(req.teacher_pool), "--teacher-sampling-enabled", "--teacher-bc-scale",
                       str(scale)])
    else:
        common.extend(["--no-teacher-sampling-enabled", "--teacher-bc-scale", "0"])
    if req.method == "lift_nsr":
        options=full_options(req.full_config, req.dev_bc_arm)
        if binding:
            if binding.get('inference_profile') == 'search_packed':
                from study import read
                cfg = read(req.full_config)
                if (cfg['horizon'] != 3 or cfg.get('imag_fallback_topk') != 8
                        or not all(cfg.get(k) for k in ('partial_bc','guard_interactions','policy_transition',
                                                        'kb','critic','filter_bc'))):
                    raise ValueError('冻结配置缺少 D1 H3、Top-8 或教师/条件开关')
                options.append('--registered-h3')
            if '--compute-dtype' not in options:
                options.extend(['--compute-dtype','float32'])
            elif options[options.index('--compute-dtype')+1]!='float32':
                raise ValueError('正式 TITAN RTX 训练要求 float32')
        if not req.teacher and ('--teacher-bc-soft-targets' in options or '--teacher-bc-filter-enabled' in options
                or int(options[options.index('--teacher-bc-anneal-updates')+1])):
            raise ValueError('BC 调参需要明确的教师轨迹')
        return (str(req.learner_python), "-u", str(scripts / "train_c3_dreamerv3_official.py"),
                *common, "--actor-type", "semantic_set", "--action-input", "semantic_action_v2",
                "--nsr-enabled", "--feasibility-mode", "nsr", "--logdir", str(run_dir),
                *options)
    if binding:
        common.extend(['--compute-dtype','float32'])
    from c3_nsr_experiments import fair_commands
    config = dict(schema="c3_nsr_fair_experiment_v1", learner_python=str(req.learner_python),
                  scope="formal_independent" if binding else "dev_engineering_smoke", common_args=common)
    cmd = fair_commands(config, run_dir)["commands"][ARMS[req.method]]
    cmd[cmd.index("--logdir")+1] = str(run_dir)
    return (cmd[0], "-u", *cmd[1:])
