# 跨层数据、Actor 选层排序与任务顺序验收

核查日期：2026-09-14。正式 20k 训练仍处于费用闸门暂停状态；所有新样本、Replay 和回放输出均在隔离目录，不修改原检查点及留出集。背景诊断见 [20k 检查点效果排查](CHECKPOINT_EFFECT_DIAGNOSIS_20260914.md)。

## 结论与证据

| 项目 | 结果 | 能说明什么 |
|---|---|---|
| 20k Actor 的选层排序 | 三层正序留出回合 11 次出现合法 SELECT，反序留出回合 5 次；16 次 Actor 均选非 SELECT，遮罩后所选 logit 均高于最佳 SELECT。正序中位差 0.0722（0.0121–0.1067），反序中位差 0.0724（0.0283–0.0832）。 | 两个目标顺序都出现“有合法选层候选但 Actor 没选”。差值小，不能将其解释为校准概率或唯一学习根因。 |
| 训练池双层真实数据 | 20 个不同 reset seed、193 段真实环境转移、20 次全队电梯跨层；20/20 回合任务完成，最终顺序证据全有效，0 个被拒绝的任务。 | 相对原正式日志 19,573 段中的 11 次跨层，增加了可验证的训练场景成功经验；这批回合仍只覆盖一个双层资产的单程任务。 |
| 同资产返程任务 smoke | 新训练变体 `all_floors_1_0` 在 24 段内完成两次真实全队跨层，任务成功；同作业的单程对照回合也成功。 | 训练场景已有连续两次选层的可执行任务，返程数据可继续批量采集。 |
| 返程批量数据 | 16 个不同 reset seed，8 个单程与 8 个返程回合，213 段真实环境转移、24 次全队跨层；16/16 任务成功，最终顺序证据全有效，0 个被拒绝的任务。 | 与前一批合计 36 个回合、406 段真实转移、44 次真实跨层，其中 8 个回合含连续两次选层。 |
| 独立 Replay 接入 | 从原 20k 检查点复制出 combined targeted（410 个可采样序列）和 combined mixed×4（原 19,872 → 21,608 个可采样序列）两个 fork；磁盘重载数量与内存一致。 | 可以隔离测试定向更新与保留原数据的加权混合更新。×4 是重复采样权重，不是 4 倍独立经验。 |
| learner 接入 smoke | 从最终 combined targeted fork 加载 410 个序列，GPU 作业 `622227` 完成 3 次 `agent.train` 调用并另存检查点；后两次记录的 `opt/updates` 为 593、594，`opt/grad_norm` 为 13.31、13.38，`opt/update_rms` 为 `5.34×10^-6`、`7.04×10^-6`。新 Agent SHA256 为 `acbc2d35ce3a097fcd70a10c6147fbc96d8cd92dedfa058353b43bc8a6d99bc5`，与源权重不同。 | 单程和返程数据经过实际采样与训练路径，产生非零梯度更新；3 次调用不能说明策略已改善或收敛。 |
| TaskIR 顺序 | 新环境记录每个任务实际完成序号，规划菜单和技能执行都要求前驱完成，终局任务成功要求顺序有效。三层正序优先回放 51 段按 0→1→2 成功；反序回放 59 段按 0→2→1 成功，最终顺序证据均有效。 | 修复旧环境允许 0→2→1 却将声明的 0→1→2 判成功的漏洞，同时保留合法反序变体的可执行性。 |

## 跨层样本的来源和使用边界

数据集在 `/data/user/leviccdong/c3_dreamer/diagnostics/crossfloor_training_20260914/training_twofloor_20/` 和同级 `training_with_return_24/`，均由正式训练 spec 中的 `g1_simple_two_floor_elevator` 创建；采集器验证该场景属于训练池且不在排除名单。回合使用真实 Habitat 模拟、真实 `shared_elevator_floor_transition` 技能回执、交付给 Actor 的固定图观测和合法动作菜单。记录的是优先行为的实际 plan、奖励、首尾标志以及对应 20k Agent 的 RSSM 上下文，不是把文本标签当作跨层成功。两批 manifest SHA256 分别为 `e79c3f7c8bdb287b1d56c1c5c7f8b3edff5511abe8323e2fba06fec95ac25185` 和 `aef619df9c2a9f050e89cf00feed7235c15f32b3241cc3e1bc7a2f2e90fef268`；构建时 36 个回合的所选动作均通过候选合法性检查。两批不同随机种子，合并器还拒绝重复场景/变体/reset seed 三元组。

最终 Replay fork 分别在同级的 `replay_combined_targeted1/` 与 `replay_combined_mixed4/`。构建器检查训练场景及任务变体归属、源检查点和配置哈希、每个 NPZ 文件哈希、回合动作与观测对齐、字段类型/形状和所选候选合法性，并从磁盘重新加载确认序列数。两批共 442 个观测行（406 个真实转移加 36 个回合末观测）；targeted 可采样 410 个长度 33 的序列。mixed×4 在原 19,872 个序列上新增 1,736 个可采样序列，合计 21,608 个，其中整数重复是明确记录的抽样权重，不是独立新数据。原 20k Agent SHA256 为 `d5e4661046dc0f8043565fec33c678cf776c0ccbbeca7da6e9ecb3122b0240e4`。mixed×4 保留普通探索/其他任务经验并提高跨层抽样概率；它不是新性能检查点。

最终隔离更新结果在同级 `learner_smoke_combined_targeted1/`。首个 `agent.train` 调用包含约 45.8 秒编译/同步，后两次各约 0.36 秒；这是该 GPU、该配置、`--nondeterministic` 与该隔离进程的测量，不能直接外推到正式训练的环境采样和队列开销。该检查点仅用于证明新 Replay 可学习，未做闭环效果验收。前一阶段的单程 smoke `622186` 亦完成并记录非零参数更新。

正式训练池原先只有这个双层资产具备结构化跨层任务，因此单程样本不能教授连续两次选层。新增同资产的 0→1→0 返程任务变体：先二楼巡检，再从二楼呼梯、选一楼并完成一楼返程巡检；`inspect_floor1 → call_floor1_leg1 → select_floor0_leg1 → inspect_floor0` 写入显式前驱链。三层资产继续是训练外留出场景。返程真实 Habitat smoke 作业 `622210` 的第二回合在 24 段内完成任务，技能回执计数为 2 次 `shared_elevator_floor_transition`；实际任务完成序号中前述四个任务依次为 4、6、7、8，`task_order_valid=true`、拒收集合为空。

## 顺序修复的实现与验证

`TaskOrderTracker` 以真实完成事件记录任务顺序；前驱未完成的任务不能成为可执行绑定，技能执行时复查前驱，覆盖任务若提前达到阈值也不会事后追认为顺序有效。循环前驱和无完成谓词的前驱在回合初始化时报错。环境成功判定同时要求全部语义查询、覆盖要求和实际顺序成立，逐段奖励账本及评估报告保留完成序号、有效标志和拒绝项。相关环境/规划单元测试共 63 项通过；实测正序优先回放作业 `622165`（51 段）和反序优先回放作业 `622212`（59 段）均退出码 0、任务成功、`task_order_valid=true`。反序实际任务链含 `select_floor2_leg0 → inspect_floor2 → call_floor2_leg1 → select_floor1_leg1 → inspect_floor1`，与声明一致。

Actor 排序审计输出分别在 `/data/user/leviccdong/c3_dreamer/diagnostics/checkpoint_effect_20260914/20k_elevator_logits/` 和同级 `20k_elevator_logits_reverse_strict/`。logit 是产生贪心 argmax 的同一份遮罩后数值，不改训练策略或 Replay schema。反序回合 64 段中 19 次有合法 CALL，其中选了 1 次；呼梯后 5 次有合法 SELECT，但 0 次选中，最后只完成首层覆盖和呼梯，因回合上限失败。其 `task_order_rejected=[]`，所以失败是任务未推进，而非顺序验收错误。排序审计只证明这个检查点在两条轨迹的决策偏好；数据干预能否改善 Actor 排名和留出任务成功率，必须用新检查点、多 seed 的闭环复评，不能从离线数据数量推断。

上述 16 次合法机会来自两个回合内的连续决策，不是 16 个独立回合；正序审计运行在旧顺序环境、反序审计运行在修复后的环境，因此两组差值用于分别定位故障，不作为直接配对的性能比较。

## 后续验收条件

单程与返程数据已合并为可重载的 Replay fork，但仍不等于 Actor 已学会三层任务；正式恢复大规模训练前应以该 fork 做独立试验，再比较 SELECT 排名、真实回执、逐层覆盖与严格任务成功率。当前正式 20k 作业继续暂停，不能把隔离 smoke 检查点算作效果通过。

这一步增加的是训练分布中的真实跨层转移，不能直接保证 Actor 将 SELECT 排到首位。若同预算独立试验后，在固定观测/菜单上的 SELECT 排名仍无改善，优先检查想象阶段 SELECT 的合法性召回和候选里的目标楼层表征，再决定是否加入明确的指令条件动作监督；仅提高 `train_ratio` 会重复采样现有经验。

复核入口：[`collect_c3_crossfloor.py`](../graph_scorer/scripts/collect_c3_crossfloor.py) 负责实际回合与 RSSM 上下文采集，[`prepare_c3_crossfloor_replay.py`](../graph_scorer/scripts/prepare_c3_crossfloor_replay.py) 负责文件验证和隔离 Replay 构建，[`order.py`](../graph_scorer/graph_scorer/c3/task_ir/order.py) 记录任务先后，[`c3_dreamerv3_scene_pool.py`](../graph_scorer/scripts/c3_dreamerv3_scene_pool.py) 定义返程任务，[`evaluate_c3_policy.py`](../graph_scorer/scripts/evaluate_c3_policy.py) 保存 Actor 排序与严格评估回执。对应 Slurm 命令、作业号和哈希记录在 [`Coding/20260914_202043/session.md`](../Coding/20260914_202043/session.md)。

仓库内留存了可直接复算的精简证据：[`actor_forward_actions.jsonl`](../Coding/20260914_202043/evidence/actor_forward_actions.jsonl)、[`actor_reverse_actions.jsonl`](../Coding/20260914_202043/evidence/actor_reverse_actions.jsonl)、[`priority_forward_report.json`](../Coding/20260914_202043/evidence/priority_forward_report.json)、[`priority_reverse_report.json`](../Coding/20260914_202043/evidence/priority_reverse_report.json)、[`training_oneway20_manifest.json`](../Coding/20260914_202043/evidence/training_oneway20_manifest.json)、[`training_return24_manifest.json`](../Coding/20260914_202043/evidence/training_return24_manifest.json)、[`replay_combined_targeted_origin.json`](../Coding/20260914_202043/evidence/replay_combined_targeted_origin.json)、[`replay_combined_mixed4_origin.json`](../Coding/20260914_202043/evidence/replay_combined_mixed4_origin.json) 和[`learner_combined_timings.jsonl`](../Coding/20260914_202043/evidence/learner_combined_timings.jsonl)。原始 NPZ、技能回执和检查点因体积较大保留在上述 HPC 隔离目录。
