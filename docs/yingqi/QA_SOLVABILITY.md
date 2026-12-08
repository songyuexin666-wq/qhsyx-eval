# 默认条件任务可解性 QA

本阶段固定验证 A60 与 B default30；它只生成构造性见证或未解决记录。协议 v4、物理 seal、原始 95% 楼层覆盖、64 段上限、TaskIR、技能和奖励契约保持原样。成功参考轨迹可证明该固定任务起点有一条满足原始完成条件的轨迹；参考失败不证明任务不可能完成。`formal_ready=false`，现有 pending-only release qualification 不变。

## 参考方法与信息边界

v2 仍调用原 `HabitatObservedProvider.observed_teacher_plan(seed, step)`，标签为 `task_completion_aware_QA`。仅在 QA facade 中派生稳定优先顺序：所有带 `semantic_goal` 的公开任务先于 coverage 等其余任务，两组内部均保留原 TaskIR 相对顺序。语义目标包含交互链上的巡检/导航，不只 OPEN/CLOSE 动作；实际 TaskIR/spec/protocol 不排序、不修改。helper 仍通过完成集合与公开 precedence 筛选 ready 任务，只在已交付合法菜单中选择；ready 目标没有合法 plan 时自然回退覆盖/探索，固定平局规则不变。实际调用接收最小 facade，字段只包括交付边界的 `plan_menu`、图的 `binding_contexts`，公开 TaskIR 顺序/precedence，以及用户在 2026-12-08 明确批准的 QA 专用 `task_order.completed_task_ids`。ready 从公开前驱和完成集合重建，并与每条交付绑定的 `precedence_ready` 核对。动作选择不读取模拟器位置、隐藏地图、未来结果、奖励或模型表现；奖励/覆盖及物理收据仅用于事后证据。

额外完成状态确有必要：`world_state/bindings.py` 中 coverage 的 explore-patch 绑定完成后仍存在，而 `planning/hetero_graph.py` 的 task 特征没有 completed 位。空完成集合会改变原 helper 的行为。本 QA 不声称与正式模型拥有相同观测预算，也不改变正式模型输入。每次选择之前记录完成集合、ready、原始 `public_task_order`、派生 `reference_priority_order`、`reference_version=ready_semantic_goals_v2`、`priority_rule=semantic_goal_first_stable_public_order`、所读字段、交付图、选槽和完整 PlanAction。固定 tie seed 在整个批次相同；不得根据结果调种子或挑选多次尝试中的最好轨迹。

## v2 身份与 v1 保留

新批次 schema 为 `c3_default_task_solvability_qa_v2`，reference 在原 method/boundary/tie_seed 外增加 `version=ready_semantic_goals_v2` 和 `priority_rule=semantic_goal_first_stable_public_order`。prepare 写入该固定合同，load/run/resume/summarize 精确核对完整 reference 和 schema；即使重新计算 batch hash，也不得让 v2 源码解释旧 v1 批次。全部 90 身份统一使用同一新 source/reference/batch，不得逐集选用更优策略或替换旧失败。

`W/results/task6_solvability_v1` 与冻结旧源码 `W/tmp/task6-source-aced0e2` 原样保留。旧 A 首例 6 段成功；旧 B `apt_0:t0:r0` 在 44 段以 `no_executable_plan` 未解决。B 的 step 1/2 各有 15 个合法 OPEN plan，但覆盖优先 reference 未选取；随后路线门控失败，后期语义绑定消失。该失败不是不可解证明，合法 OPEN 也不等于完整任务成功。v2 的物理预检与全90仍由根代理执行，新结果与旧尝试分别保留。

## 冻结与运行

实现入口为 `graph_scorer/scripts/c3_task_solvability_qa.py`。根代理负责从已评审提交执行 `git archive`，在 W 内创建不可变独立源码目录；显式 SHA 参数是 archive 创建者提供的来源声明，脚本校验格式并绑定实际全部 Python/JSON/YAML/TOML 源文件 SHA-256。无 `.git` 时绝不向父目录搜索仓库。有 `.git` 时可省略来源参数，但源码必须已提交。每次逐集执行、恢复和汇总均重新验证源码字节、协议、seal 和完整预期身份。

以下 `W` 是 `/home/aslam/workspaces/yingqi-ijcai2027-20261207`；`SRC`、`COMMIT`、`TREE` 由根代理归档步骤给定。环境应使用既有 Habitat Python，设置 `PYTHONDONTWRITEBYTECODE=1`、`TMPDIR=$W/tmp`、`XDG_CACHE_HOME=$W/tmp/cache`、三个数值库线程数为 1，`PYTHONPATH` 仅指向本次冻结源码的 graph_scorer、scripts、third_party/dreamerv3。所有输出必须位于 W。

```bash
PY=/home/aslam/c3/bin/c3-habitat-python
QA="$SRC/graph_scorer/scripts/c3_task_solvability_qa.py"
BATCH="$W/results/task7_solvability_v2_<unique>"
"$PY" "$QA" prepare --protocol "$W/manifests/b1_protocol_v4" \
  --seal "$W/manifests/b1_physical_seal.json" --output "$BATCH" \
  --tie-seed 20261208 --source-commit "$COMMIT" --source-tree "$TREE"
"$PY" "$QA" run-episode --batch "$BATCH" \
  --episode-id 'A:8194nk5LbLH:t0:r0:default'
"$PY" "$QA" run-episode --batch "$BATCH" \
  --episode-id 'B:apt_0:t0:r0:default'
"$PY" "$QA" summarize --batch "$BATCH"
# 完整批次完成后：
"$PY" "$QA" summarize --batch "$BATCH" --require-full
```

`prepare` 只读验证，不创建模拟器。它保存完整 90 条 `batch.json.expected`；根代理按这个顺序串行调用 `run-episode`。每次调用恰好一个专用进程/episode，以原 A60/B120 调度 offset 配置 native `worker_specs`，不重排、不构造缩减的场景池。显式 ID 可用于两条预检，分母始终为 90。外层根代理 runner 必须提供单进程时间/资源上限、日志重定向和进程组清理；内部步数有 64 上限，env 在 finally 关闭。实现者不执行真实预检或全90。

每次调用成功退出 0 可代表 witness 或 unresolved；运行异常保存诊断并退出 2，runner 应继续其他身份并保留日志。被外层杀死的半成品目录在汇总中计为 operational_error/incomplete_attempt，不能被恢复时覆盖。完整产物只有在逐文件、身份和原生证据链复核后才可跳过；包括完整失败记录。诊断重试须新 batch 目录，保留原批次；不能用重试结果替换原90样本。

## 证据格式与归因

- `batch.json`：完整 A60/Bdefault30 预期身份和 sealed reset、原始 full-suite offset、协议/seal 哈希、源码 commit/tree/文件哈希、参考方法、版本、优先规则和 tie seed。
- `episodes/000` 至 `089`：按固定批次顺序命名，`attempt.json` 先于初始化落盘，`worker_spec.json` 保存实际配置；`decisions.jsonl` 保存每次动作前的观测与获准任务状态。
- 原生 runtime 下保留全部观测 JSON/NPZ、`policy_actions.jsonl`、`transitions.jsonl`、`segment_rewards.jsonl`、`execution_receipts.jsonl` 和存在时的 `skill_receipts.jsonl` 等。摘要和批次 inventory 逐文件绑定，不删除失败技能。
- `summary.json`：实际/预期 reset 的所有种子、场景/变体/condition/profile、物理中心和各机器人位置、初始 observation hash；源码/协议/参考身份；段数、完整文件清单；`witness_success`、`unresolved` 或 `operational_error` 及原因。
- 每次 summarize 创建新的 `inventory_<uuid>.json`，包含所有尝试的摘要哈希和全部文件绑定、固定分母、未执行身份及三个结果计数，不覆盖以前汇总。`--require-full` 拒绝缺少身份；额外身份和重复结果始终拒绝。所有产物符号链接、路径越界、未绑定文件和哈希变化拒绝恢复。summarize 在检查 summary 是否存在之前拒绝 episode 目录本身的符号链接，未完成尝试也不能借别名吸收外部文件。

success 依据原生终止和原生 task_completion 事件，另核验全部 TaskIR semantic/coverage 完成顺序、precedence、无 rejected 状态、95% 楼层覆盖和不超过64段；不按 reward 大小判定。native completion 事件在 provider 内由全部语义查询的真实完成、物理技能效果 reducer、coverage 和 task-order 合取产生。验证器还核对每步选槽/PlanAction、持久化前后观测、连续 transition、奖励/动作数量及每段三机器人 execution receipts。horizon、battery、no-executable-plan 都作为 unresolved 保留；异常不转成任务不可解。

## 同阶段 N1 集成修复与边界

最终 scoped review 的 N1 已显式纳入本任务：`c3_holdout_audit.py` 一次构建 canonical owner-root 映射，并统一用于 inventory 所有权、teacher/reset 回调与最终 reset coverage。实际 finalize 和真实 Replay teacher 导入 fixture 验证普通/别名路径一致、缺 reset 都拒绝、合法空尾链仍通过、teacher 篡改仍拒绝；流式扫描和单根加载次数保持原约束。

O1 的既有 fork_origin 对 source latest 的依赖仍是已知范围外限制，本任务不修改。真实物理可解性结果、资源峰值和正式 release acceptance 均待根代理的物理批次及后续独立证据审查。
