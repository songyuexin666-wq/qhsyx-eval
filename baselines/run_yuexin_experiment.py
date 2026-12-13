#!/usr/bin/env python3
"""生成或执行玥鑫统一基线实验命令。"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Iterable

from formal_protocol import load_protocol, record_training_completion
from policy_adapter import (
    DEFAULT_DEV_HOLDOUT,
    DEFAULT_LEARNER_PYTHON,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_WORKER_PYTHON,
    DEFAULT_WORKER_SPEC,
    AdapterUnavailable,
    BEIJING,
    ExperimentRequest,
    METHODS,
    build_plan,
    method_rows,
)


MIN_FREE_BYTES = 150 * 1024 ** 3


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def tracked_tree_is_clean(root: Path) -> bool:
    paths = ("--", ".", ":(exclude,glob)Coding/**/session.md")
    git = ("git", "-C", str(root), "diff", "--quiet")
    return all(subprocess.run((*git, *option, *paths), check=False).returncode == 0
               for option in ((), ("--cached",)))


def request_from_args(args: argparse.Namespace) -> ExperimentRequest:
    return ExperimentRequest(
        method=args.method,
        phase=args.phase,
        suite=args.suite,
        seed=args.seed,
        steps=args.steps,
        learner_python=args.learner_python,
        worker_python=args.worker_python,
        worker_spec=args.worker_spec,
        holdout=args.holdout,
        output_root=args.output_root,
        teacher=args.teacher,
        frozen_tag=args.frozen_tag,
        stage=args.stage,
        eval_spec=args.eval_spec,
        protocol=args.protocol,
        protocol_sha256=args.protocol_sha256,
        checkpoint=args.checkpoint,
        checkpoint_sha256=args.checkpoint_sha256,
        m1_variant=args.m1_variant,
    )


def add_plan_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--method", choices=tuple(METHODS), required=True)
    parser.add_argument("--phase", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--suite", default="dev")
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--learner-python", type=Path, default=DEFAULT_LEARNER_PYTHON)
    parser.add_argument("--worker-python", type=Path, default=DEFAULT_WORKER_PYTHON)
    parser.add_argument("--worker-spec", type=Path, default=DEFAULT_WORKER_SPEC)
    parser.add_argument("--holdout", type=Path, default=DEFAULT_DEV_HOLDOUT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--frozen-tag")
    parser.add_argument("--stage", choices=("train", "eval"), default="train")
    parser.add_argument("--eval-spec", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--m1-variant", choices=("semantic", "slot_ablation"), default="semantic")


def verify_run_preconditions(plan) -> None:
    if not tracked_tree_is_clean(plan.repo_root):
        raise RuntimeError("存在未提交的 tracked 代码改动，拒绝训练；请先审查并提交。")
    head = subprocess.check_output(
        ("git", "-C", str(plan.repo_root), "rev-parse", "HEAD"), text=True).strip()
    if head != plan.git_sha:
        raise RuntimeError("当前 HEAD 与运行计划不一致。")
    required: Iterable[Path] = (
        plan.request.learner_python,
        plan.request.worker_python,
        plan.request.worker_spec,
    )
    if plan.request.method == "dreamerv3_graph" or plan.request.stage == "eval":
        required = (*required, plan.request.holdout / "manifest.json")
    if plan.request.eval_spec is not None:
        required = (*required, plan.request.eval_spec)
    if plan.formal_binding is not None:
        if load_protocol(plan.request, plan.repo_root, plan.git_sha) != plan.formal_binding:
            raise ValueError("正式输入从计划生成后发生变化。")
    if plan.request.teacher is not None:
        required = (*required, plan.request.teacher / "manifest.json")
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("缺少必需文件：" + "、".join(missing))
    for executable in (plan.request.learner_python, plan.request.worker_python):
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise ValueError(f"Python 解释器不可执行：{executable}")
    allowed_output_root = Path("/home/aslam/c3/outputs_ijcai2027").resolve()
    absolute_run_dir = plan.run_dir.resolve()
    if allowed_output_root not in (absolute_run_dir, *absolute_run_dir.parents):
        raise RuntimeError("实验输出必须位于 /home/aslam/c3/outputs_ijcai2027/。")
    if plan.run_dir.exists():
        raise FileExistsError(f"拒绝复用已有实验目录：{plan.run_dir}")
    if plan.request.method == "dreamerv3_graph" and plan.request.stage == "train":
        paths = [str(plan.repo_root / name) for name in ("graph_scorer/scripts", "graph_scorer")]
        sys.path[:0] = paths
        try:
            from train_c3_dreamerv3_official import argument_parser, verify_frozen_holdout, verify_upstream
            from c3_training_provenance import freeze_worker_spec

            # C5 checks the resolved worker pool and environment seed used by the trainer.
            args = argument_parser().parse_args(plan.command[3:])
            spec = json.loads(Path(args.worker_spec).read_text(encoding="utf-8"))
            if args.environment_seed is not None:
                spec.setdefault("kwargs", {})["seed"] = args.environment_seed
            if args.actor_type == "semantic_set":
                spec.setdefault("kwargs", {})["candidate_abi"] = "semantic_v2"
            verify_upstream(args.upstream)
            with TemporaryDirectory() as scratch:
                resolved = freeze_worker_spec(args.worker_spec, scratch, resolved=spec)
                verify_frozen_holdout(args.frozen_holdout, args.seed, plan.run_dir, resolved,
                                      required_scope=args.independence_scope)
        finally:
            del sys.path[:len(paths)]
    output_mount = next(parent for parent in absolute_run_dir.parents if parent.exists())
    if shutil.disk_usage(output_mount).free < MIN_FREE_BYTES:
        raise RuntimeError(f"磁盘安全门禁失败：{output_mount} 可用空间不足 150 GiB。")
    gpu_lines = subprocess.check_output(
        ("nvidia-smi", "--query-gpu=index", "--format=csv,noheader"),
        text=True).splitlines()
    if len(gpu_lines) < 2:
        raise RuntimeError("需要两张 GPU：GPU0 learner + GPU1 Habitat workers。")


def append_registry(output_root: Path, row: dict) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "run_registry.csv"
    fields = (
        "updated_at", "run_id", "status", "method", "phase", "suite",
        "seed", "steps", "git_sha", "run_dir", "manifest_sha256", "returncode")
    with path.open("a+", newline="", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0, os.SEEK_END)
        writer = csv.DictWriter(handle, fieldnames=fields)
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fields})
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def stream_process(command: tuple[str, ...], environment: dict, log_path: Path) -> int:
    env = os.environ.copy()
    env.update(environment)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=repo_root(), env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        return process.wait()


def run(plan) -> int:
    verify_run_preconditions(plan)
    session_dir = subprocess.check_output(
        ("bash", str(plan.repo_root / "Coding/start_session.sh"),
         f"玥鑫：{plan.definition.label} {plan.request.phase} 实验"),
        text=True).strip()
    plan.run_dir.mkdir(parents=True, exist_ok=False)
    manifest = plan.manifest()
    manifest["manifest_sha256"] = plan.manifest_sha256()
    manifest["created_at"] = datetime.now(BEIJING).isoformat()
    manifest["session_dir"] = session_dir
    manifest_path = plan.run_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (plan.run_dir / "command.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n" + plan.shell_command() + "\n",
        encoding="utf-8")
    base_row = {
        "updated_at": datetime.now(BEIJING).isoformat(),
        "run_id": plan.run_id,
        "method": plan.definition.name,
        "phase": plan.request.phase,
        "suite": plan.request.suite,
        "seed": plan.request.seed,
        "steps": plan.request.steps,
        "git_sha": plan.git_sha,
        "run_dir": str(plan.run_dir),
        "manifest_sha256": manifest["manifest_sha256"],
    }
    append_registry(plan.request.output_root, dict(base_row, status="running"))
    try:
        returncode = stream_process(
            plan.command, dict(plan.environment), plan.run_dir / "console.log")
    except BaseException:
        append_registry(
            plan.request.output_root,
            dict(base_row, updated_at=datetime.now(BEIJING).isoformat(),
                 status="interrupted", returncode=""))
        raise
    if returncode == 0 and plan.formal_binding is not None and plan.request.stage == "train":
        try:
            record_training_completion(plan)
        except (OSError, ValueError) as error:
            returncode = 1
            (plan.run_dir / "verification_error.txt").write_text(f"{error}\n", encoding="utf-8")
            print(str(error), file=sys.stderr)
    status = "completed" if returncode == 0 else "failed"
    append_registry(
        plan.request.output_root,
        dict(base_row, updated_at=datetime.now(BEIJING).isoformat(),
             status=status, returncode=returncode))
    session_path = Path(session_dir) / "session.md"
    with session_path.open("a", encoding="utf-8") as handle:
        handle.write(
            "\n## 实验运行\n\n"
            f"- run_id：{plan.run_id}\n"
            f"- 结果：{status}（returncode={returncode}）\n"
            f"- 产物：{plan.run_dir}\n"
            "- 大型日志：见产物目录 console.log，未复制进仓库。\n")
    return returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="列出文档方法及本地实现就绪度")
    plan_parser = subparsers.add_parser("plan", help="只生成命令和 manifest，不启动训练")
    add_plan_args(plan_parser)
    run_parser = subparsers.add_parser("run", help="执行服务器门禁后启动训练")
    add_plan_args(run_parser)
    check_parser = subparsers.add_parser("check", help="检查训练前置条件，不启动 worker 或训练")
    add_plan_args(check_parser)
    args = parser.parse_args()
    if args.command == "list":
        print(json.dumps(method_rows(), indent=2, ensure_ascii=False))
        return 0
    try:
        plan = build_plan(request_from_args(args), repo_root())
        if args.command == "plan":
            output = plan.manifest()
            output["manifest_sha256"] = plan.manifest_sha256()
            output["shell_command"] = plan.shell_command()
            print(json.dumps(output, indent=2, ensure_ascii=False))
            return 0
        if args.command == "check":
            verify_run_preconditions(plan)
            print(f"preflight=passed run_id={plan.run_id}")
            return 0
        return run(plan)
    except (AdapterUnavailable, FileNotFoundError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
