# 默认条件任务可解性 QA

本阶段固定验证 A60 与 B default30；它只生成构造性见证或未解决记录。协议 v4、物理 seal、原始 95% 楼层覆盖、64 段上限、TaskIR、技能和奖励契约保持原样。成功参考轨迹可证明该固定任务起点有一条满足原始完成条件的轨迹；参考失败不证明任务不可能完成。`formal_ready=false`，现有 pending-only release qualification 不变。

## v3 参考方法与信息边界

v3 是用户批准的 QA 通用公开历史探索平局规则，入口为 `c3_task_solvability_reference.select_plan`，标签仍为 `task_completion_aware_QA`。QA facade 沿用 v2 的公开任务稳定分组：带 `semantic_goal` 的任务先于其余任务，每组内部保留 TaskIR 相对顺序。完成集合由获准的 QA-only `task_order.completed_task_ids` 提供；ready 从公开 precedence 重建，并核对交付 binding 的 `precedence_ready`。实际 TaskIR、native provider/helper、菜单、技能、奖励和正式模型输入均不改。

合法候选和基础效用保持 v2：先找优先 ready 且未完成、具有交付 plan 的任务，再最大化 `(desired, frontier, moving, -other_interaction)`。只在这些基础效用相同的候选之间，依次最小化 frontier 控制的累计已知失败次数之和、累计已选尝试次数之和，最后使用原 `SHA256(seed|step|plan_id)` 字节顺序。无 memory 的调用与 v2 helper 等价；memory 不新增合法性门控，不永久排除坐标，也不能压过基础效用。

每 episode 显式创建一个空 memory，并在原64段循环的 `env.step` 之前选择和登记一次动作。仅 `ASSIGN_FRONTIER` 控制进入 memory。key 为 `[robot_id, source_task_id, frontier_floor, floor(x / 0.2), floor(y / 0.2)]`；floor 是包含负数的数学下取整，坐标/floor 来自经 control.binding_id 和 control.target_id 双重匹配的交付 frontier 节点。该 key 是公开空间桶，不能声称是原生地图 cell、patch lineage 或真实目标身份。patch/binding ID 更新不清除同桶记忆；不同 robot、任务和楼层分别计数。最多64×3个选中控制/key；乱序或重复推进会报错且不修改 memory。新 episode 清空状态。

step s>0 仅检查上一步所选 frontier 控制的冻结 key，通过公开 `robot --has_history--> history` 边查该 robot 的唯一 `decision_tick_id == s` 行。唯一有效 failed=1/completed=0 行累计一次失败；completed=1/failed=0 不累计。缺失、旧 tick、迟到/未来 tick、重复/歧义行或没有明确状态均为 unknown，不能增加失败。不会取最新/max/JSON-last 行，不用零运动、进度/覆盖占位值、reward、receipt 或隐藏状态推断失败，也不声称失败原因。已选尝试无论结果是否 unknown 都只登记一次。OPEN/CLOSE/PICK/PLACE/PRESS、static、楼梯/elevator、KEEP/HOLD 都不受空间记忆惩罚；重复合法语义链仍由既有 ready/completed/precedence 判定。

选择输入限于交付 `plan_menu`、公开图的 binding_contexts/node_sets/edge_sets、公开 TaskIR、获准完成集合和自己的历史选择。`delivered_skill_state` 仍保存为证据，v3 selector 不补读 provider 位置、地图、原生 attempt memory、内部 lineage、未来或奖励。额外完成状态的原有必要性保持：coverage 的 explore-patch 绑定完成后仍可存在，task 图没有 completed 位。本 QA 不声称与正式模型具有相同观测预算。

## v3 身份与旧结果保留

新 schema 固定为 `c3_default_task_solvability_qa_v3`，完整 reference 恰为：

```json
{"method":"c3_task_solvability_reference.select_plan","boundary":"task_completion_aware_QA","tie_seed":20261208,"version":"ready_goal_history_v3","priority_rule":"semantic_goal_first_stable_public_order","search_rule":"frontier_failure_visit_tiebreak_v1","frontier_cell_m":0.2}
```

`tie_seed` 由 caller 显式提供且为非负整数，物理批次使用20261208。prepare 写入固定完整合同；load/run/resume/summarize 精确核对 schema、全部 reference 字段、source inventory、协议/seal 及90身份。即使重算 batch hash，旧 v1/v2、缺字段、多字段或规则漂移仍被拒绝，且不能创建 episode 输出。新的 reference 模块也被源码文件 inventory 绑定。

`W/results/task6_solvability_v1`、冻结 v1 source `W/tmp/task6-source-aced0e2`、冻结 v2 source `W/tmp/task7-source-6cfc9d0` 与 v2完整90运行/结果保持原样。v2 A8194t0r1 的 unresolved 触发了用户对 v3 的单独批准，并非任务不可解证明。v3 只提供通用历史平局规则，不能保证探索完整或全部90可解；所有正常 unresolved 和异常仍按原分母保留，禁止每集改策略或选择更优版本结果。

## 决策审计与独立重算

每条 `decisions.jsonl` 继续保存 step、selected_slot、完整 selected_plan、delivered_graph、delivered_skill_state、边界哈希和 `task_state` 中的完成集合、ready、public_task_order、reference_priority_order、版本和所读字段。native 完整菜单在 `episode/runtime/.../observe_%06d/observation.json` 的 `plan_menu` 中。

新增 `task_state.exploration` 保存 `search_rule`、`frontier_cell_m`、`tie_seed`、所选 `base_utility`、`memory_penalty=[failed_sum, attempt_sum]`、`selected_frontiers` 和 `history`。每个选中 frontier 项包含 key、attempts_before、failed_attempts_before。每个上一动作 history 项包含冻结 key、robot_id、expected_tick、observed_ticks、matching_rows、status=failed/completed/unknown 与 failure_flag=1/0/null。unknown 不提供失败原因。

独立验证器可从空状态依次处理每条公开图的精确历史匹配，重建完整菜单的 v2资格/效用、memory平局和最终哈希，再登记选中控制。`state_digest_before` 位于本步历史归因后、选中尝试登记前；`state_digest_after` 位于登记后。摘要为规范对象的 SHA256：`{"next_step":s,"previous":[key...],"counts":[{"key":key,"attempts":n,"failed_attempts":f},...]}`；counts 按 key 的 tuple字典序排序，previous 按选中控制顺序。序列化使用 Python `json.dumps(sort_keys=True,separators=(',',':'),allow_nan=False)` 默认 ASCII转义、UTF-8 编码。登记后 next_step=s+1，previous 替换为本步选中 frontier key；此前 key 的累计计数保留。该摘要没有隐含 simulator 输入，重放测试在真实临时 JSON 文件上校验每步选槽和完整审计一致。

## 冻结与运行

实现入口为 `graph_scorer/scripts/c3_task_solvability_qa.py`，选择器为相邻 `c3_task_solvability_reference.py`。根代理负责从已评审提交执行 `git archive`，在 W 内创建不可变独立源码目录；显式 SHA 参数是 archive 创建者提供的来源声明，脚本校验格式并绑定实际全部 Python/JSON/YAML/TOML 源文件 SHA-256。无 `.git` 时绝不向父目录搜索仓库。有 `.git` 时可省略来源参数，但源码必须已提交。每次逐集执行、恢复和汇总均重新验证源码字节、协议、seal 和完整预期身份。

以下 `W` 是 `/home/aslam/workspaces/yingqi-ijcai2027-20261207`；`SRC`、`COMMIT`、`TREE` 由根代理归档步骤给定。环境应使用既有 Habitat Python，设置 `PYTHONDONTWRITEBYTECODE=1`、`TMPDIR=$W/tmp`、`XDG_CACHE_HOME=$W/tmp/cache`、三个数值库线程数为 1，`PYTHONPATH` 仅指向本次冻结源码的 graph_scorer、scripts、third_party/dreamerv3。所有输出必须位于 W。

```bash
PY=/home/aslam/c3/bin/c3-habitat-python
QA="$SRC/graph_scorer/scripts/c3_task_solvability_qa.py"
BATCH="$W/results/task8_solvability_v3_<unique>"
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
