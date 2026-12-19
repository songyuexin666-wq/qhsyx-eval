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

from formal_protocol import load_protocol, record_training_completion, file_sha256
from study import ARMS, BC, WORLD, SCHEMA, scope_for, read, write_once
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
        teacher=args.teacher, teacher_pool=args.teacher_pool,
        release=args.release, release_sha256=args.release_sha256, full_config=args.full_config,
        frozen_tag=args.frozen_tag,
        stage=args.stage,
        eval_spec=args.eval_spec,
        protocol=args.protocol,
        protocol_sha256=args.protocol_sha256,
        checkpoint=args.checkpoint,
        checkpoint_sha256=args.checkpoint_sha256,
        m1_variant=args.m1_variant,
        dev_bc_arm=args.dev_bc_arm, dev_decoder_units=args.dev_decoder_units, dev_profile=args.dev_profile,
        dev_horizon=args.dev_horizon, dev_tau=args.dev_tau,
    )


def add_plan_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--method", choices=tuple(METHODS), required=True)
    parser.add_argument("--phase", choices=("smoke", "baseline", "formal"), default="smoke")
    parser.add_argument("--suite", default="dev")
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--learner-python", type=Path, default=DEFAULT_LEARNER_PYTHON)
    parser.add_argument("--worker-python", type=Path, default=DEFAULT_WORKER_PYTHON)
    parser.add_argument("--worker-spec", type=Path, default=DEFAULT_WORKER_SPEC)
    parser.add_argument("--holdout", type=Path, default=DEFAULT_DEV_HOLDOUT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--teacher-pool", type=Path)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--release-sha256")
    parser.add_argument("--full-config", type=Path)
    parser.add_argument("--frozen-tag")
    parser.add_argument("--stage", choices=("train", "eval", "openloop"), default="train")
    parser.add_argument("--eval-spec", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    from study import BC_ARMS
    parser.add_argument("--dev-bc-arm", choices=BC_ARMS)
    parser.add_argument("--dev-decoder-units",type=int)
    parser.add_argument("--dev-profile",action="store_true")
    parser.add_argument("--dev-horizon",type=int,choices=(0,1,3,5))
    parser.add_argument("--dev-tau",type=float,default=.5)
    parser.add_argument("--m1-variant", choices=("semantic", "slot_ablation"), default="semantic")


def check_teacher_arrays(dataset, manifest, kb):
    from teacher_view import KB_FIELDS, inside
    import numpy as np
    episodes = manifest.get("episodes", [])
    if not episodes:
        raise ValueError("教师轨迹为空")
    seen = set()
    skill_counts = {}
    for episode in episodes:
        path = inside(dataset.resolve(), episode["file"])
        if path in seen:
            raise ValueError("重复教师轨迹文件")
        seen.add(path)
        if file_sha256(path) != episode["sha256"]:
            raise ValueError(f"教师文件校验失败 {path.name}")
        with np.load(path, allow_pickle=False) as data:
            if KB_FIELDS.intersection(data.files) != (KB_FIELDS if kb else set()):
                raise ValueError(f"教师 KB 字段与训练配置不一致 {path.name}")
            if not {"plan", "obs__candidate_valid", "obs__is_last"} <= set(data.files):
                raise ValueError(f"缺少语义教师动作或掩码 {path.name}")
            plan, valid, last = data["plan"], data["obs__candidate_valid"], data["obs__is_last"]
            if (plan.ndim != 1 or plan.dtype != np.int32 or len(plan)<2 or valid.ndim != 2
                    or len(valid) != len(plan) or valid.dtype != np.bool_
                    or last.shape != plan.shape or last.dtype != np.bool_ or not last[-1]
                    or last[:-1].any() or plan[-1] != 0 or (plan[:-1]<0).any()
                    or (plan[:-1]>=valid.shape[1]).any()
                    or not valid[np.arange(len(plan)-1),plan[:-1]].all()):
                raise ValueError(f"教师选择了无效槽位或回合边界不一致 {path.name}")
            if kb:
                labels, mask = data['extra__nsr_execution_label'], data['extra__nsr_execution_mask']
                if (mask.dtype != np.bool_ or labels.dtype != np.float32 or
                        mask.shape != plan.shape or labels.shape != plan.shape or
                        mask[-1] or not np.isin(labels,[0.,1.]).all()):
                    raise ValueError(f'教师回执无效 {path.name}')
                menu = data['obs__nsr_candidate_skill']
                if menu.shape != (*valid.shape, 3):
                    raise ValueError(f'教师技能张量维度错误 {path.name}')
                skills = menu[np.arange(len(plan)),plan]
                for i,name in enumerate(('PRESS','PICK','PLACE','OPEN','CLOSE'),4):
                    offered = ((menu == i).any(-1) & valid).any(-1) & ~last
                    selected = (skills==i).any(-1) & ~last
                    item = skill_counts.setdefault(name,dict(available=0,selected=0,joint_success=0,
                                                             joint_failure=0,joint_unknown=0))
                    item['available'] += int(offered.sum())
                    item['selected'] += int(selected.sum())
                    item['joint_unknown'] += int((selected & ~mask).sum())
                    item['joint_success'] += int((selected & mask & (labels==1)).sum())
                    item['joint_failure'] += int((selected & mask & (labels==0)).sum())
    if skill_counts:
        print('Teacher skill coverage', json.dumps(skill_counts), flush=True)
        missing = [k for k,v in skill_counts.items() if not v['joint_success']]
        if missing:
            print('未观察到成功联合回执的教师技能', ', '.join(missing), flush=True)
    return skill_counts


def verify_run_preconditions(plan) -> None:
    if plan.request.phase!='smoke':
        from study import freeze_commit, require_long_study
        freeze_commit(plan.repo_root,plan.git_sha)
        require_long_study(read(plan.request.protocol))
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
    if (plan.request.stage != "train" or (plan.request.method == "dreamerv3_graph"
            and (plan.formal_binding or {}).get('inference_profile') != 'graph_sample')):
        required = (*required, plan.request.holdout / "manifest.json")
    if plan.request.eval_spec is not None:
        required = (*required, plan.request.eval_spec)
    if plan.formal_binding is not None:
        if plan.formal_binding.get("schema") != SCHEMA:
            raise ValueError("旧 v1 协议只支持历史计划回看，执行需 Step E/F v2 协议。")
        if load_protocol(plan.request, plan.repo_root, plan.git_sha) != plan.formal_binding:
            raise ValueError("正式输入从计划生成后发生变化。")
    if plan.request.teacher is not None:
        required = (*required, plan.request.teacher / "manifest.json", plan.request.teacher_pool)
    if plan.request.checkpoint:
        required = (*required, plan.request.checkpoint)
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
    req = plan.request
    if req.teacher:
        from c3_semantic_teacher import validate_semantic_dataset
        from formal_protocol import verified_file
        teacher_manifest = read(req.teacher / "manifest.json")
        validate_semantic_dataset(teacher_manifest, req.teacher, read(req.worker_spec), read(req.teacher_pool))
        verified_file(req.teacher_pool, teacher_manifest["train_pool_sha256"])
        verified_file(req.teacher/"worker_spec.json", teacher_manifest["worker_spec_sha256"])
        verified_file(req.teacher/"collector_selected_worker.json", teacher_manifest["selected_worker_sha256"])
        if req.method in BC:
            check_teacher_arrays(req.teacher, teacher_manifest, False)
    if req.method in WORLD and req.stage != "train":
        check_world_method(req)
    if req.method in WORLD | {"dreamerv3_graph"} and req.stage == "train":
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
            if args.nsr_enabled:
                spec["kwargs"].update(nsr_enabled=True, nsr_entity_capacity=128)
                if args.nsr_kb_enabled:
                    spec["kwargs"]["kb_enabled"] = True
            if args.dev_d1_final or args.dev_d1_repair:
                from train_c3_dreamerv3_official import apply_d1_worker_profile
                if req.phase != 'smoke' or req.suite != 'dev':
                    raise ValueError('D1 仅限 Dev')
                apply_d1_worker_profile(args, spec)
            if args.dev_d1_repair:
                from c3_semantic_teacher import native_index
                if req.phase!='smoke' or req.suite!='dev' or not req.teacher or not native_index(req.teacher):
                    raise ValueError('D1 需要 Dev 和可验证的原始教师回执')
            from train_c3_dreamerv3_official import resolve_teacher_controls
            from c3_semantic_teacher import SEMANTIC_TEACHER_SCHEMA
            resolve_teacher_controls(args.teacher_sampling_enabled, args.teacher_bc_scale,
                args.min_teacher_rows_per_update, args.teacher_sample_fraction,
                actor_type=args.actor_type,
                semantic_teacher_schema=SEMANTIC_TEACHER_SCHEMA if args.semantic_teacher_train_pool else "")
            if req.teacher:
                coverage=check_teacher_arrays(req.teacher, read(req.teacher / "manifest.json"), args.nsr_kb_enabled)
                if args.teacher_bc_guarded and args.nsr_policy_transition:
                    missing=[k for k in ('PRESS','PICK','PLACE','OPEN')
                             if not coverage.get(k,{}).get('joint_success')]
                    if missing:
                        raise ValueError('D1 教师缺少成功联合回执 '+','.join(missing))
            verify_upstream(args.upstream)
            with TemporaryDirectory() as scratch:
                resolved = freeze_worker_spec(args.worker_spec, scratch, resolved=spec)
                if args.frozen_holdout:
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


def check_world_method(req):
    run_dir = req.checkpoint.parents[2]
    integration = read(run_dir / "integration.json")
    if integration["nsr"]["feasibility_mode"] != ARMS.get(req.method, "nsr"):
        raise ValueError("checkpoint 与所选消融方法不符")
    original = read(run_dir / "run_manifest.json")
    if original["method"] != req.method or original["request"]["seed"] != req.seed:
        raise ValueError("模型训练方法或 seed 不一致")
    if req.checkpoint_sha256 and file_sha256(req.checkpoint) != req.checkpoint_sha256:
        raise ValueError("checkpoint 已更改")


def prepare_evaluation(plan):
    req = plan.request
    if req.stage == "train":
        return
    if plan.formal_binding:
        from study import validate_suite
        # Exclusive claim shared across timestamps/output dirs. Failed attempts remain visible.
        claims = req.protocol.parent / "evaluation_claims" / plan.formal_binding["protocol_sha256"]
        claims.mkdir(parents=True, exist_ok=True)
        name = f"{req.stage}_{req.suite}_{req.method}_{req.seed}_{req.steps}.json"
        write_once(claims / name, dict(run_id=plan.run_id, path=str(plan.run_dir),
                                     release_sha256=req.release_sha256))
        bound = dict(plan.formal_binding)
        validate_suite(req, read(req.protocol), bound)
        write_once(plan.run_dir / "suite_binding.json", bound)
    if req.method in WORLD:
        from c3_nsr_benchmark import bind_experiment
        check_world_method(req)
        bind_experiment(req.checkpoint.parents[2], req.holdout, plan.run_dir / "nsr_experiment.json",
                        "formal_independent" if plan.formal_binding else "dev_engineering_smoke",
                        req.checkpoint.parent.name, scope_for(req.suite))


def run(plan, *, on_created=None) -> int:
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
    if on_created is not None:
        on_created(plan.run_dir)
    append_registry(plan.request.output_root, dict(base_row, status="running"))
    try:
        prepare_evaluation(plan)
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
            if load_protocol(plan.request, plan.repo_root, plan.git_sha) != plan.formal_binding:
                raise ValueError("训练期间输入绑定已改变")
            record_training_completion(plan)
        except (OSError, ValueError, KeyError) as error:
            returncode = 1
            (plan.run_dir / "verification_error.txt").write_text(f"{error}\n", encoding="utf-8")
            print(str(error), file=sys.stderr)
    if returncode == 0 and plan.request.stage != "train":
        report = plan.run_dir / "evaluation/report.json"
        try:
            extra = {}
            actions = plan.run_dir / "evaluation/actions.jsonl"
            if actions.is_file():
                extra["actions_sha256"] = file_sha256(actions)
            if plan.formal_binding:
                bound = read(plan.run_dir / "suite_binding.json")
                if read(report)["frozen_sha256"] != bound["frozen_sha256"]:
                    raise ValueError("评估报告使用了其他数据")
                extra["suite_binding_sha256"] = file_sha256(plan.run_dir / "suite_binding.json")
            write_once(plan.run_dir / "evaluation_receipt.json", {**extra,
                "report_sha256": file_sha256(report), "log_sha256": file_sha256(plan.run_dir / "console.log"),
                "manifest_sha256": file_sha256(manifest_path)})
        except (OSError, ValueError, KeyError) as error:
            print(str(error), file=sys.stderr)
            returncode = 1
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
        if args.phase != "smoke" and args.protocol and read(args.protocol).get("schema") != SCHEMA:
            raise ValueError("新实验只允许使用 yuexin_study_v2 协议")
        plan = build_plan(request_from_args(args), repo_root())
        if args.command == "plan":
            output = plan.manifest()
            output["manifest_sha256"] = plan.manifest_sha256()
            if args.phase == "smoke" and (args.stage == "train" or args.method not in WORLD):
                output["shell_command"] = plan.shell_command()
            print(json.dumps(output, indent=2, ensure_ascii=False))
            return 0
        if args.command == "check":
            verify_run_preconditions(plan)
            print(f"preflight=passed run_id={plan.run_id}")
            return 0
        return run(plan)
    except (AdapterUnavailable, OSError, RuntimeError, ValueError, KeyError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
