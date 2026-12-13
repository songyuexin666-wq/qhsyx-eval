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
    "ppo_bc_same_teacher": MethodDefinition(
        "ppo_bc_same_teacher", "PPO + Same-Teacher BC", "pilot",
        "baselines/ppo_bc_graph_gru/trainer_source.py",
        "当前是固定 64×64 Graph+GRU pilot，只能做梯度/流程烟测，不能作为正式主表结果。"),
    "mappo_bc": MethodDefinition(
        "mappo_bc", "MAPPO + BC", "blocked", None,
        "当前仅有不含 BC 的历史 MAPPO；必须完成同教师 BC 接口后才能使用此正式方法名。"),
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
        "支持语义版 Dev 烟测和冻结协议下的训练与评估。"),
    "m2_blackbox": MethodDefinition(
        "m2_blackbox", "M2-BlackBox", "blocked", None,
        "主线已有 blackbox 模式，尚未接入本入口的训练和评估。"),
    "lift_nsr": MethodDefinition(
        "lift_nsr", "LIFT-NSR", "blocked", None,
        "主线已有 NSR 模块，本入口尚未接入，正式主实验依赖 v2.1-nsr-frozen。"),
}
FORMAL_STAGES = {
    "priority": ("eval",),
    "ppo": ("train", "eval"),
    "dreamerv3_graph": ("train", "eval"),
}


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
            "entrypoint": self.definition.entrypoint,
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
                          if request.phase == "formal" else None)
        now = now or datetime.now(BEIJING)
        timestamp = now.astimezone(BEIJING).strftime("%Y%m%d_%H%M%S")
        run_id = (
            f"yuexin_{request.phase}_{request.method}_{request.suite}_"
            f"s{request.seed}_b{request.steps}_{git_sha[:7]}_{timestamp}")
        if request.m1_variant == "slot_ablation":
            run_id += "_slot_ablation"
        if request.stage == "eval":
            run_id = run_id.replace("_" + request.method + "_", "_eval_" + request.method + "_", 1)
        run_dir = request.output_root.resolve() / request.phase / run_id
        environment = {
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": (
                f"{repo_root / 'graph_scorer'}:"
                f"{repo_root / 'graph_scorer/scripts'}"),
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
    if request.phase not in {"smoke", "formal"}:
        raise ValueError("phase 必须是 smoke 或 formal")
    if request.steps < 1 or request.seed < 0:
        raise ValueError("steps 必须为正数，seed 必须为非负整数")
    if request.stage not in {"train", "eval"}:
        raise ValueError("stage 必须是 train 或 eval。")
    if request.m1_variant not in {"semantic", "slot_ablation"}:
        raise ValueError("未知 M1 变体。")
    if request.m1_variant == "slot_ablation" and (
            request.method != "dreamerv3_graph" or request.phase != "smoke"
            or request.stage != "train"):
        raise AdapterUnavailable("槽位消融限于 DreamerV3-Graph Dev 训练。")
    if request.method == "priority" and request.stage != "eval":
        raise AdapterUnavailable("Priority 需要 --stage eval。")
    if request.stage == "eval" and request.method not in {"priority", "ppo", "dreamerv3_graph"}:
        raise AdapterUnavailable("该方法的统一闭环评估尚未接入。")
    if request.stage == "eval" and request.eval_spec is None:
        raise AdapterUnavailable("评估需要 --eval-spec。")
    if request.stage == "eval" and request.method != "priority" and request.checkpoint is None:
        raise AdapterUnavailable("模型评估需要 --checkpoint。")
    if request.phase == "smoke":
        if request.suite != "dev":
            raise AdapterUnavailable("烟测只能使用 Dev；禁止提前开封 Suite-A/B。")
        if definition.readiness not in {"smoke", "pilot", "evaluation"}:
            raise AdapterUnavailable(definition.reason)
        if request.method == "dreamerv3_graph" and request.steps < 2000:
            raise ValueError("DreamerV3-Graph 烟测至少 2000 步，以通过预热与更新门禁。")
    else:
        if request.frozen_tag != FORMAL_TAG:
            raise AdapterUnavailable(
                f"正式实验必须显式绑定冻结标签 {FORMAL_TAG}。")
        if request.suite not in {"suite_a", "suite_b", "suite_ab"}:
            raise AdapterUnavailable("正式实验必须绑定 suite_a、suite_b 或 suite_ab。")
        if request.stage not in FORMAL_STAGES.get(request.method, ()):
            raise AdapterUnavailable(definition.reason)
        if request.stage == "eval" and request.suite == "suite_ab":
            raise AdapterUnavailable("一次评估只能读取一个已封存的套件。")
    if request.method == "ppo_bc_same_teacher" and request.teacher is None:
        raise ValueError("PPO+Same-Teacher BC pilot 必须提供 --teacher 数据目录。")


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
    if request.method == "priority" or (request.method == "dreamerv3_graph" and request.stage == "eval"):
        budget = (() if formal_binding is None else (
            "--require-independent", "--episodes", str(formal_binding["episodes"]),
            "--max-segments", str(formal_binding["max_segments"]),
            "--gamma", str(formal_binding["evaluation_gamma"])))
        if request.method == "priority":
            policy = ("--method", "priority", "--policy-platform", "cpu")
        else:
            checkpoint = request.checkpoint
            if checkpoint.name != "agent.pkl" or checkpoint.parent.parent.name != "ckpt":
                raise ValueError("Dreamer checkpoint 路径应为 RUN/ckpt/ID/agent.pkl。")
            policy = ("--method", "actor", "--run", str(checkpoint.parents[2]),
                      "--policy-platform", "cuda", "--action-selection", "greedy",
                      "--checkpoint-id", checkpoint.parent.name)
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
    if request.method == "ppo" and request.stage == "eval":
        budget = (("--eval-gamma", str(EVALUATION_GAMMA)) if formal_binding is None else (
            "--eval-episodes", str(formal_binding["episodes"]),
            "--max-segments", str(formal_binding["max_segments"]),
            "--eval-gamma", str(formal_binding["evaluation_gamma"]),
            "--checkpoint-sha256", formal_binding["checkpoint_sha256"]))
        return (
            str(request.learner_python), "-u", entrypoint,
            "--eval-only", "--ckpt", str(request.checkpoint),
            "--eval-dataset", str(request.holdout), "--eval-spec", str(request.eval_spec),
            "--worker-python", str(request.worker_python), "--worker-gpu-offset", "1",
            "--eval-out", str(run_dir / "evaluation"), *budget,
        )
    if request.method in {"ppo", "mappo_legacy", "modelfree_legacy"}:
        command = _legacy_command(request, repo_root, definition.entrypoint, run_dir)
        if formal_binding is not None:
            command += ("--environment-seed", str(formal_binding["training_environment_seed"]))
        return command
    if request.method == "ppo_bc_same_teacher":
        assert request.teacher is not None
        return (
            str(request.learner_python), "-u", entrypoint,
            "--spec", str(request.worker_spec),
            "--worker-python", str(request.worker_python), "--worker-gpu-offset", "1",
            "--teacher", str(request.teacher),
            "--output", str(run_dir / "pilot"),
            "--steps", str(request.steps),
            "--seed", str(request.seed),
        )
    if request.method == "dreamerv3_graph":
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
            "--frozen-holdout", str(request.holdout),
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
