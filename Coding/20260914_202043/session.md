# Coding 会话 20260914_202043

- 开始时间：2026-09-14 20:20:43 CST
- 工作说明：补充训练场景跨层数据、审计 Actor 选层排序、修复 TaskIR 顺序验收
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：aa881e37c09098adfee093f42ac4c4bb1734e5b9

## 结果

阶段性结果：

- 20k 隔离重放作业 `622119` 在相同首帧与相同64个动作下取得11次合法 SELECT 候选的 Actor logit 差值；所选方案相对最佳 SELECT 的差值中位数约0.0722，范围0.0121–0.1067，11次全部为正。输出 `/data/user/leviccdong/c3_dreamer/diagnostics/checkpoint_effect_20260914/20k_elevator_logits/`。仅给 `mode='eval'` 输出遮罩后的 logits，训练动作及 Replay schema 未改。
- 新增 `TaskOrderTracker`，将 TaskIR 前驱任务完成事件按顺序记录；规划桥使用完成集合设置 `precedence_ready`，Habitat 技能执行再检查一次前驱，任务终止同时检查实际顺序。覆盖在前驱前达到阈值不会在之后追认；循环或无完成谓词的前驱在初始化时拒绝。每段奖励账本记录顺序证据，闭环评估报告透传。纯单元及原环境相关测试63项通过。
- 新增训练场景跨层采集器 `collect_c3_crossfloor.py`，限制场景必须来自正式训练池，保存原始图观测、实际plan与对应20k Agent后验上下文，供 Replay 导入。旧 release 的单回合校验作业 `622157` 31秒完成，6段真实转移、1次共同跨层、任务完成，数据文件 SHA256 `ae14e9ff6f1f5f44726f21afe374781e04c69b229179671a712864a3ed11a587`。第一次校验 `622155` 因 JAX 禁止隐式主机到设备传输失败，已改为显式 `device_put` 后通过；失败结果不计训练数据。

仍在进行：部署顺序修复的新不可变 release，批量采集训练场景跨层数据，验证 Replay 导入和新 release 的严格顺序 Habitat 回放。用户编辑的 `docs/PROJECT_HANDOFF.md` 保留原样，未 stage。

## 追加核验与数据接入

- 新不可变 release `/data/user/leviccdong/c3_dreamer/releases/iclr_b70ea88_task_order` 以新顺序逻辑重放三层训练外保留场景；作业 `622165` 完成，51段，任务成功，顺序证据为 `cover_floor0 → call_floor0_leg0 → select_floor1_leg0 → cover_floor1 → inspect_floor1 → call_floor1_leg1 → select_floor2_leg1 → cover_floor2 → inspect_floor2`，`task_order_valid=true`。两个任务变体的进一步回放作业 `622179` 已提交。
- debug 30分钟限制不足以稳妥完成64个跨层回合；首个批采作业 `622166` 2分钟产生3个成功回合后取消，保留为诊断。它的3回合/37观测被隔离导入验证作业 `622181`，得到5个可采样 Replay 序列；未触碰正式训练。现有20次采集 `622178` 运行，长队列64次采集 `622177` 排队。
- 新增 `prepare_c3_crossfloor_replay.py`，检查训练场景归属、20k checkpoint/config 哈希、每回合文件哈希、Replay 字段形状和类型、首尾动作对齐，建立仅含跨层数据或与原 Replay 混合的独立 fork；支持明确记录的整数次过采样。实际效果还待20回合成品与一次 learner 更新检验。
- Actor 两个变体的完整排序审计作业 `622180` 已提交。补充数据的计数已改为仅包含任务成功的真实跨层；后续长采集将使用独立随机种子避免与20回合样本重复。

- 20回合训练双层数据作业 `622178` 完成（9分07秒），20个不同 reset seed、193段真实转移、20次共同跨层、20/20任务成功，所有最终回执 `task_order_valid=true` 且无顺序拒收。manifest SHA256 `e79c3f7c8bdb287b1d56c1c5c7f8b3edff5511abe8323e2fba06fec95ac25185`。20回合 Replay fork 构建与 learner 更新作业 `622185`/`622186` 已按依赖提交。
- 训练池原本只有双层单程任务。新增同一训练场景 0→1→0 返程任务变体，要求二楼巡检后呼梯、选回一楼、完成返程巡检；保留三层留出场景隔离。代码单元测试63项通过，真实 Habitat 返程还待单独验证。

- 返程真实 smoke `622210` 已完成（2分09秒）：首回合单程1次跨层、次回合变体 `all_floors_1_0` 在24段内完成2次全队跨层且任务成功，真实回执可证并非只生成了任务文本。新增24次跨层批采 `622215` 排队；使用另一随机种子且两变体轮换。
- 隔离 Replay 构建 `622185` 已完成：targeted 20回合213观测、181可采样序列；mixed×4 从原19872增至20692可采样序列；两个 fork 磁盘重载计数一致。隔离 learner `622186` 从 targeted fork 加载181序列完成2次训练调用，`opt/update_rms=4.86755e-6`、`opt/grad_norm=12.3946`，另存 Agent SHA256 `57180136862de3812847bc9eac655d9801a62f4b8761f35148e4b4dc9ab9efc7`，与原权重不同。正式20k未修改。
- 冻结第6回合才是三层反向变体；原误设为 `episodes=2` 的优先评估 `622179` 在首回合后取消，未将公寓误报为反向。Actor 审计 `622180` 未启动即取消。现用 `--start-index 5 --episodes 1` 的顺序/Actor 审计 `622212`/`622213` 排队。

## 最终结果

- 反序三层真实优先回放 `622212` 完成（3分04秒、退出码0），第6条冻结留出任务 `all_floors_2_1` 59段成功，实际按 0→2→1，`task_order_valid=true`。正序 `622165` 为 51段按0→1→2成功。两者均在新顺序环境里，无拒收任务。
- Actor 反序审计 `622213` 完成：64段内19次合法 CALL、实际选中1次；5次合法 SELECT、选中0次，所选相对最佳 SELECT 的遮罩后 logit 差值中位0.07241，范围0.02834–0.08321。正序审计 `622119` 的11次合法 SELECT 亦均未选中，中位差0.07220。反序 Actor 回合只完成首层覆盖和呼梯，因回合上限失败，`task_order_rejected=[]`；未把未完成误报为顺序错误。
- 批量返程训练采集 `622215` 完成（12分10秒、退出码0）：16个不同 reset seed、8个单程和8个0→1→0返程回合、213段真实转移、24次全队跨层、16/16成功；全部最终顺序有效且无拒收。manifest SHA256 `aef619df9c2a9f050e89cf00feed7235c15f32b3241cc3e1bc7a2f2e90fef268`。与原20回合合计36回合、406段真实转移、44次真实跨层。
- 多数据集 builder `622222` 以20回合+返程2回合做过功能校验。最终合并构建 `622224` 完成（42秒、退出码0）：targeted 36回合442观测行、410可采样序列，mixed×4 从原19872增至21608可采样序列；两者磁盘重载计数一致，文件哈希和候选动作合法性均通过，输出 `.../crossfloor_training_20260914/replay_combined_targeted1/` 和 `replay_combined_mixed4/`。
- 最终隔离 learner `622227` 完成（68秒、退出码0）：从 combined targeted 加载410序列、调用3次更新，后两次 `opt/updates=593/594`，梯度范数13.31/13.38，更新 RMS 分别5.34e-6/7.04e-6；另存 Agent SHA256 `acbc2d35ce3a097fcd70a10c6147fbc96d8cd92dedfa058353b43bc8a6d99bc5`，源 Agent 仍 `d5e4661046dc0f8043565fec33c678cf776c0ccbbeca7da6e9ecb3122b0240e4`。该 smoke 不作效果通过判定，正式20k训练仍暂停。
- 本地完整测试集 `graph_scorer/tests` 80项通过。精简 evidence 已拷回仓库会话目录；完整 NPZ、Habitat 回执和 fork 留在 HPC。用户编辑的 `docs/PROJECT_HANDOFF.md` 未被编辑或暂存。本任务新提交为 `b70ea88`、`e04e681`、`f7aceb5`、`0a108c6`，本次文档/evidence 最终提交另记。
