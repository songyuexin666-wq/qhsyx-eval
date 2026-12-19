# 玥鑫的分阶段实验入口

仓库根目录先执行 `bash Coding/start_session.sh "实验检查"`。在项目 Python 环境运行，脚本不会自动登录服务器。只在 Dev 验证调参。正式数据需由负责人在受控环境提供，禁止复制协议目录来重复评测。

## Dev

```bash
python baselines/run_yuexin_experiment.py list
python baselines/run_yuexin_experiment.py plan --method no_feas --worker-spec "$TRAIN_SPEC"
```

将 plan 改为 check 可检查服务器路径、解释器、硬盘和 GPU，改为 run 才会执行并记录 run_registry.csv。旧 M1 用 dreamerv3_graph。ppo_bc_same_teacher 在 PPO 上加入交叉熵，不复用早期固定规格 Graph+GRU pilot。mappo_bc 使用三个局部策略、集中价值网络、分机器人裁剪，按机器人顺序条件化到合法联合菜单，执行依赖共享菜单。BC 只用可执行教师行。Priority 只评估。

## Step B 之后准备协议

同目录放签收的 handoff.json（accepted 为 true，suites 内容须与协议一致）。study.json 结构示例如下。所有数字都需事先约定，摘要使用真实小写 SHA-256，签收后独立记录协议摘要。

```json
{
  "schema":"yuexin_study_v2","training_seeds":[11,22,33],"budgets":[2000,5000,10000],
  "candidate_abi":"semantic_v2","evaluation_gamma":0.997,"decoder_units":128,"bc_scale":0.03,
  "train_worker_spec_sha256":"...","teacher_manifest_sha256":"...","teacher_pool_sha256":"...",
  "teacher_base":"teacher_base","teacher_kb_manifest_sha256":"...","handoff_sha256":"...",
  "suites":{
    "suite_a":{"parent_frozen_sha256":"...","episodes":60,"max_segments":64},
    "suite_b":{"parent_frozen_sha256":"...","episodes":120,"max_segments":64}
  }
}
```

如完整模型使用 KB，先用 `python baselines/teacher_view.py "$TEACHER_KB" "$TEACHER_BASE"` 生成去掉四个 KB 扩展字段的同轨迹视图。teacher_base 是相对协议目录的位置。教师池须是由 collect_c3_semantic_teacher.py 采集的训练数据，禁止 QA 和测试轨迹。完整模型配置示例为 `{"kb":true,"critic":true,"filter_bc":false,"horizon":3,"anneal_updates":0}`，以冻结决议为准。

## 运行顺序

以下是 Bash 模板，变量来自交接清单、矩阵和登记表。所有方法使用相同 TRAIN_SPEC。矩阵是待办清单，检查步骤本身不执行训练。

```bash
common=(--protocol "$PROTOCOL" --protocol-sha256 "$PROTOCOL_SHA")
python baselines/study_reports.py matrix "${common[@]}"
train=(--suite suite_ab --worker-spec "$TRAIN_SPEC" --seed "$SEED" --steps "$STEPS")
teacher=(--teacher "$TEACHER_BASE" --teacher-pool "$POOL")
python baselines/run_yuexin_experiment.py check "${common[@]}" "${train[@]}" --phase baseline --method ppo
python baselines/run_yuexin_experiment.py check "${common[@]}" "${train[@]}" --phase baseline --method no_feas "${teacher[@]}"
```

按矩阵逐行运行，PPO 不带 teacher，两个 BC 与 no_feas 都带。D1 完成且主签发布 v2.1-nsr-frozen 后，在标签对应的精确提交执行 Step E/F。冻结前仅运行 Dev，正式套件保持封存。消融 A 使用 20%、50%、100% 三档预算。冻结后，用每行真实结果目录重复传 --run，示例的 E_RUN_ARGS 和 F_RUN_ARGS 是 Bash 数组，每对元素为 --run 和一个路径。若冻结改变了训练时的模型源码，先复核并在一致主干上重跑受影响的基线。

```bash
python baselines/study_reports.py seal "${common[@]}" --stage E --full-config "$FULL" "${E_RUN_ARGS[@]}" --output "$E_LOCK"
e=(--release "$E_LOCK" --release-sha256 "$E_SHA")
formal=(--phase formal --frozen-tag v2.1-nsr-frozen)
python baselines/run_yuexin_experiment.py check "${common[@]}" "${train[@]}" "${formal[@]}" "${e[@]}" --method m2_blackbox "${teacher[@]}"
python baselines/study_reports.py seal "${common[@]}" --stage F --full-config "$FULL" "${e[@]}" "${F_RUN_ARGS[@]}" --output "$MANIFEST"
```

F_RUN_ARGS 只含新训练目录。消融 A 的三臂 no_feas、m2_blackbox、nsr 各预算独立训练，后两者在 F 执行。lift_nsr 另传 --full-config，若开 KB 则教师用原始 KB 版。MANIFEST 对应 experiment_manifest.json。摘要由 seal 输出。

## 统一开封

等全部模型锁定，按主线 derive 与 prepare_c3_independent_holdout.py 的 C5 契约提供每个训练 seed 与 ABI 对应的派生评测包。不得改写封存父包。Suite-A 要求 scene_disjoint，Suite-B 要求 task_disjoint。世界模型核对回放和来源，PPO 系列核对同一任务池、训练凭据及适用的教师证据，PPO 不产生 Dreamer Replay。

```bash
f=(--release "$MANIFEST" --release-sha256 "$MANIFEST_SHA")
python baselines/run_yuexin_experiment.py check "${common[@]}" "${formal[@]}" "${f[@]}" --method nsr --stage eval --suite suite_a --worker-spec "$TRAIN_SPEC" --eval-spec "$EVAL_SPEC" --holdout "$DERIVED" --seed "$SEED" --steps "$STEPS" --checkpoint "$AGENT"
python baselines/study_reports.py tables "${common[@]}" "${f[@]}" --output "$TABLE_DIR"
```

按矩阵替换方法与阶段。Priority 不传 checkpoint。只有 nsr、lift_nsr 输出三通道开环指标。check 不做实际数据审计。run 在读取派生包前独占登记 evaluation_claims，失败后保留记录，需人工核查。所有执行者共用同一个协议目录。表格需集齐所有凭据，包含主表、场景表、样本效率、按训练种子和场景聚类配对的 5000 次 bootstrap 区间及开环 JSON。比例单位为 0 到 1，差值为 target 减 method，成本越低越好。table_provenance.json 保存来源和哈希。


## 2026-12-14 交接后的执行约束

Step B 私有包的摘要与套件父清单摘要不同。按 docs/yingqi/STEP_B_HANDOFF_20261214.md 私下核对包和 189 个文件，确认实际签收后再登记 handoff.json。只允许 A 60、B 120 条的完整配额，残缺规则 30 例独立报告。Step E 无需冻结标签即可先训练，Priority 无训练任务。Step E 的 seal 需等 Step D。在 v2.1-nsr-frozen 精确提交上封存和运行 Step F。完整 lift_nsr 与 no_feas、m2_blackbox、nsr 均覆盖各预算，三臂公平审计仍只比较后三者。旧矩阵不能直接复用，须在开跑前确定训练成本与协议。

正式开封前由保管人将团队的真实授权记录写入协议同级 opening.json。字段为 status（获准时为 approved）、approved_by（签收负责人）、protocol_sha256 与 experiment_manifest_sha256（最终 F 清单摘要）。此文件用于记录授权，无法验证签名人身份。pending 时不运行正式评测。授权摘要进入评估绑定，汇总时再次核对。切勿为通过检查自行填入批准状态。

## 冻结候选协议的新增选项

现有 v2 签收文件沿用原矩阵。若团队选择纳入原生 Graph 对照，在签署协议之前加入以下完整字段并重新核验摘要。不得修改已签收的清单。此处仅为配置片段。

```json
{
  "inference_profiles": {
    "lift_nsr": "search_packed",
    "dreamerv3_graph": "graph_sample"
  }
}
```

1. 两种配置同时登记。Graph 以完整预算、无教师、无 NSR、FP32 训练，使用原生采样。它进入需签收的 formal 训练组，不复用历史 Dev 权重。no_feas 和 m2_blackbox 继续作为统一主干消融。完整模型训练通过 --registered-h3 选择已有 D1 的模型配置，评估时从签收的检查点读取 H3 参数并应用打包推理及视点搜索。没有正式协议时不能使用这个开关绕过阶段检查。
2. 训练及评估环境须在签收时已经具有一致的执行器设置（stop_stalled_forward、record_route_progress、open_contact_memory、d1_repair 均为 true）。运行时不覆盖封存的配置。由负责人核对环境是否具备这些设置。如有差异由团队处理，不可在实验脚本中改写封存套件。Graph 使用关闭 kb_enabled 和 nsr_enabled 的基础训练环境。完整模型按已签收配置添加观测，独立性证据须覆盖两种模型。
3. candidate-check 生成的 study_draft.json 仅用于讨论，三个 seed 为占位，20% / 50% / 100% 以 10k 为例。团队需确认正式预算及 BC 退火计划、三种子、历史 LIFT v1、MAPPO 与 MAPPO+BC 的口径。历史 v1 不自动计入正式主表，MAPPO+BC 不作为纯 MAPPO。脚本中旧 E、F 签收字段仍表示训练批次和签收顺序。
4. 正式运行仍检查冻结标签、签收、C5 独立性和一次性开封记录。未签发前只使用 Dev。D1 的 candidate-report 不生成正式凭据，也不触发任何解封动作。
