"""Validate the frozen comparison protocol without starting a worker."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess


SCHEMA = "yuexin_formal_protocol_v1"
EVALUATION_GAMMA = 0.997  # episode_metrics_v2, independent of training gamma
HOLDOUT_SCHEMA = "c3_frozen_observed_openloop"


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_file(path: Path, expected: str) -> str:
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError(f"缺少有效 SHA-256：{path.name}")
    if file_sha256(path) != expected:
        raise ValueError(f"SHA-256 与冻结协议不一致：{path.name}")
    return expected


def load_protocol(request, root: Path, git_sha: str) -> dict:
    if request.protocol is None or request.protocol_sha256 is None:
        raise ValueError("正式实验要求 --protocol 和独立交付的 --protocol-sha256。")
    digest = verified_file(request.protocol, request.protocol_sha256)
    protocol = json.loads(request.protocol.read_text(encoding="utf-8"))
    from study import load_study, SCHEMA as V2
    if protocol.get("schema") == V2:
        return load_study(request, root, git_sha)
    if request.phase == "baseline" or request.method not in {"dreamerv3_graph", "priority", "ppo"}:
        raise ValueError("Step E/F 需要新版协议")
    if protocol.get("schema") != SCHEMA or protocol.get("frozen_tag") != request.frozen_tag:
        raise ValueError("正式协议版本或冻结标签不匹配。")
    git = ("git", "-C", str(root))
    result = subprocess.run(
        (*git, "rev-parse", "--verify", f"refs/tags/{request.frozen_tag}^{{commit}}"),
        capture_output=True, text=True, check=False)
    if result.returncode or result.stdout.strip() != protocol.get("frozen_commit"):
        raise ValueError("本地冻结标签不存在，或没有指向协议指定提交。")
    frozen_commit = result.stdout.strip()
    if subprocess.run(
            (*git, "merge-base", "--is-ancestor", frozen_commit, git_sha),
            check=False).returncode:
        raise ValueError("当前代码不包含冻结提交。")
    seeds = protocol.get("training_seeds", [])
    if (not isinstance(seeds, list) or len(seeds) != 3
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != 3 or request.seed not in seeds):
        raise ValueError("正式协议须绑定三个不同的训练 seed，且本次 seed 必须在其中。")
    if (type(protocol.get("training_steps")) is not int or protocol["training_steps"] != request.steps
            or request.steps % 2):
        raise ValueError("本次训练预算与正式协议不一致。")
    if protocol.get("candidate_abi") != "semantic_v2":
        raise ValueError("本比较协议要求所有方法使用同一 semantic_v2 worker 观测。")
    gamma = protocol.get("evaluation_gamma")
    if gamma != EVALUATION_GAMMA:
        raise ValueError(f"episode_metrics_v2 要求 evaluation_gamma={EVALUATION_GAMMA}。")
    suites = protocol.get("suites", {})
    if set(suites) != {"suite_a", "suite_b"}:
        raise ValueError("正式协议必须同时封存 Suite-A 和 Suite-B。")
    for name, suite in suites.items():
        if (type(suite.get("episodes")) is not int or suite["episodes"] < 1
                or type(suite.get("max_segments")) is not int or suite["max_segments"] < 1
                or any(not isinstance(suite.get(key), str)
                       or re.fullmatch(r"[0-9a-f]{64}", suite[key]) is None
                       for key in ("manifest_sha256", "worker_spec_sha256"))):
            raise ValueError(f"{name} 缺少冻结哈希或评估预算。")
    if suites["suite_a"]["manifest_sha256"] == suites["suite_b"]["manifest_sha256"]:
        raise ValueError("Suite-A 和 Suite-B 必须使用各自的冻结清单。")
    train_spec_hash = verified_file(request.worker_spec, protocol.get("train_worker_spec_sha256"))
    train_spec = json.loads(request.worker_spec.read_text(encoding="utf-8"))
    if (train_spec.get("qualification") != "habitat_observed_exploration"
            or train_spec.get("kwargs", {}).get("candidate_abi") != "semantic_v2"):
        raise ValueError("正式 worker spec 须标记真实 Habitat 与 semantic_v2。")
    if request.method == "dreamerv3_graph" and request.stage == "train":
        # The training entry consumes Dev metadata, leaving the sealed test suites unopened.
        dev_hash = verified_file(request.holdout / "manifest.json", protocol.get("dev_manifest_sha256"))
        if any(dev_hash == suite["manifest_sha256"] for suite in suites.values()):
            raise ValueError("训练使用的 Dev 不能与封存测试集相同。")
    binding = {"protocol_sha256": digest, "frozen_commit": frozen_commit,
               "train_worker_spec_sha256": train_spec_hash,
               "training_seeds": seeds, "training_steps": request.steps,
               "training_environment_seed": request.seed,
               "evaluation_gamma": gamma}
    if request.stage == "eval":
        binding.update(verify_suite(request, suites[request.suite], train_spec_hash, train_spec))
        if request.method in {"ppo", "dreamerv3_graph"}:
            if request.checkpoint is None or not request.checkpoint.is_file():
                raise ValueError("正式模型评估要求指定具体 checkpoint 文件。")
            binding["checkpoint_sha256"] = verified_file(
                request.checkpoint, request.checkpoint_sha256)
        if request.method == "dreamerv3_graph":
            checkpoint = request.checkpoint
            if checkpoint.name != "agent.pkl" or checkpoint.parent.parent.name != "ckpt":
                raise ValueError("Dreamer checkpoint 路径应为 RUN/ckpt/ID/agent.pkl。")
            binding["config_sha256"] = file_sha256(checkpoint.parents[2] / "config.yaml")
        if request.method != "priority":
            run_dir = request.checkpoint.parents[2 if request.method == "dreamerv3_graph" else 1]
            receipt = json.loads((run_dir / "training_receipt.json").read_text(encoding="utf-8"))
            expected = dict(method=request.method, seed=request.seed, steps=request.steps,
                            protocol_sha256=digest, checkpoint_sha256=binding["checkpoint_sha256"],
                            checkpoint=str(request.checkpoint.resolve().relative_to(run_dir.resolve())))
            if any(receipt.get(key) != value for key, value in expected.items()):
                raise ValueError("checkpoint 与同协议、同 seed 的正式训练凭据不一致。")
            if request.method == "dreamerv3_graph" and receipt.get("config_sha256") != binding["config_sha256"]:
                raise ValueError("Dreamer 配置与正式训练凭据不一致。")
    return binding


def record_training_completion(plan) -> None:
    """Bind a successful training result to the exact final checkpoint."""
    directory = plan.run_dir
    result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    if (result.get("steps") != plan.request.steps or result.get("new_steps") != plan.request.steps
            or result.get("qualification") != "habitat_observed_exploration"
            or result.get("trained") is not True):
        raise ValueError("正式训练实际步数、数据来源或训练结果与预算不符。")
    ckpt = directory / "ckpt"
    latest = (ckpt / "latest").read_text(encoding="utf-8").strip()
    if not latest or Path(latest).name != latest or latest in {".", ".."}:
        raise ValueError("训练保存的 checkpoint ID 无效。")
    receipt = dict(method=plan.request.method, seed=plan.request.seed,
                   steps=plan.request.steps, protocol_sha256=plan.formal_binding["protocol_sha256"])
    from study import WORLD, SCHEMA as V2
    if plan.formal_binding.get("schema") == V2:
        from study import BC, ARMS, read
        if plan.formal_binding.get('inference_profile') == 'graph_sample':
            if (result['teacher_bc']['enabled'] or result['teacher_bc']['sampling_enabled']
                    or not (ckpt/latest/'done').is_file()):
                raise ValueError('Graph 对照不得使用教师，且需完成快照')
        if plan.request.method in WORLD:
            mode = read(directory / 'integration.json')['nsr']['feasibility_mode']
            receipt['model_files'] = {name:file_sha256(directory / name) for name in (
                'integration.json', 'lineage.json', 'worker_spec.json', 'action_input_schema.json',
                'nsr_parameter_counts.json', 'nsr_schema.json')}
            datasets = read(directory / 'lineage.json')['source_datasets']
            if [row['manifest_sha256'] for row in datasets] != [plan.formal_binding['teacher_manifest_sha256']]:
                raise ValueError('世界模型的教师来源与协议不一致')
            if (mode != ARMS.get(plan.request.method, 'nsr') or not (ckpt / latest / 'done').is_file()
                    or result['teacher_bc']['total_teacher_rows'] <= 0):
                raise ValueError("训练方法、教师使用或最终快照没有通过验收")
        if plan.request.method in BC and (result['teacher_rows'] <= 0 or
                result['teacher_sha256'] != plan.formal_binding['teacher_manifest_sha256']
                or result['algorithm'] != plan.request.method):
            raise ValueError("BC 教师或方法不匹配")
        receipt.update(frozen_commit=plan.formal_binding["frozen_commit"],
                       full_config_sha256=plan.formal_binding.get("full_config_sha256"),
                       log_sha256=file_sha256(directory / "console.log"),
                       manifest_sha256=file_sha256(directory / "run_manifest.json"),
                       result_sha256=file_sha256(directory / "result.json"))
    if plan.request.method in WORLD | {"dreamerv3_graph"}:
        checkpoint = ckpt / latest / "agent.pkl"
        receipt["config_sha256"] = file_sha256(directory / "config.yaml")
    else:
        checkpoint = ckpt / f"{latest}.pkl"
    receipt.update(checkpoint=str(checkpoint.relative_to(directory)),
                   checkpoint_sha256=file_sha256(checkpoint))
    with (directory / "training_receipt.json").open("x", encoding="utf-8") as output:
        json.dump(receipt, output, indent=2, ensure_ascii=False)


def verify_suite(request, suite: dict, train_spec_hash: str, train_spec: dict) -> dict:
    if request.eval_spec is None:
        raise ValueError("正式评估要求指定 --eval-spec。")
    spec_hash = verified_file(request.eval_spec, suite["worker_spec_sha256"])
    spec = json.loads(request.eval_spec.read_text(encoding="utf-8"))
    if (spec.get("qualification") != "habitat_observed_exploration"
            or spec.get("kwargs", {}).get("candidate_abi") != "semantic_v2"):
        raise ValueError("评估 worker spec 须标记真实 Habitat 与 semantic_v2。")
    path = request.holdout / "manifest.json"
    manifest_hash = verified_file(path, suite["manifest_sha256"])
    manifest = json.loads(path.read_text(encoding="utf-8"))
    frozen = manifest.pop("frozen_sha256", None)
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if frozen != hashlib.sha256(payload.encode()).hexdigest():
        raise ValueError("保留集 manifest 内部哈希失效。")
    audit = manifest.get("independence") or {}
    if (manifest.get("schema") != HOLDOUT_SCHEMA or manifest.get("worker_spec_sha256") != spec_hash
            or manifest.get("training_replay_excluded") is not True
            or audit.get("status") != "verified"
            or audit.get("training_spec_sha256") != train_spec_hash
            or audit.get("episode_hash_overlap_count") != 0
            or not {"candidate_valid", "candidate_semantics"} <= set(manifest.get("observation_spaces", {}))):
        raise ValueError("保留集缺少与训练配置绑定的独立性及语义观察契约。")
    episodes = manifest.get("episodes", [])
    if len(episodes) != suite["episodes"]:
        raise ValueError("保留集回合数量与冻结协议不一致。")
    excluded_scenes = set(map(str, train_spec.get("exclude_scene_ids", ())))
    excluded_variants = set(map(str, train_spec.get("exclude_task_variant_ids", ())))
    seen = set()
    for row in episodes:
        scene, variant = row.get("scene_id"), row.get("variant_id")
        if not scene or (scene not in excluded_scenes
                         and (request.suite == "suite_a" or variant not in excluded_variants)):
            raise ValueError("保留集回合未被训练场景或任务排除规则覆盖。")
        seed = row.get("episode_seed")
        episode = (request.holdout / row["file"]).resolve()
        if (type(seed) is not int or seed < 0 or seed in seen
                or request.holdout.resolve() not in episode.parents):
            raise ValueError("保留集回合 seed 或文件路径无效。")
        seen.add(seed)
        verified_file(episode, row.get("sha256"))
    return {"suite_manifest_sha256": manifest_hash, "worker_spec_sha256": spec_hash,
            "episodes": suite["episodes"], "max_segments": suite["max_segments"]}
