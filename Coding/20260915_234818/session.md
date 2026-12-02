# Coding 会话 20260915_234818

- 开始时间：2026-09-15 23:48:18 CST
- 工作说明：构建并启动相对电梯上下行定向教师数据采集
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：365189298b3b300e4ee2f34559158a6d076a1483

## 结果

正在为 70 维相对电梯 ABI 建立独立的成功教师数据链路，不修改冻结集或现有 5k 检查点。

- `collect_c3_crossfloor.py` 新增指定训练任务变体、上行/下行分别计数和分别验收；每个真实换层回执必须是相邻楼层，数据清单升级为 `c3_training_crossfloor_replay_v2`，逐次保存出发层、到达层和方向。
- `prepare_c3_crossfloor_replay.py` 支持 v2 数据并核验方向计数，导入前可分别要求最低上行/下行成功数；仍只导入任务完成、文件哈希正确、训练场景内且动作合法的回合。
- 新增无 JAX/PyTorch 依赖的 `world_model/crossfloor_data.py` 作为方向证据校验层，并新增相邻上/下行、失败回合不计数的回归测试。
- `iclr_relative_crossfloor_collect.slurm` 计划在训练池的三层电梯上固定使用 `0→1→2→1→0` 返程变体。默认两个独立种子各至少采 25 次上行和 25 次下行；规则教师选择正确的观测合法动作，真实 Habitat 执行。方向目标和最大回合数可通过环境变量缩小，以先做 fail-closed smoke。
- `iclr_relative_crossfloor_prepare.slurm` 仅在两份采集均成功后，把至少 50 次上行和 50 次下行按 4 倍权重混入 5k Replay 的隔离 fork `.../relative_crossfloor_20260915/replay_mixed4`。原训练 Replay 和 checkpoint 不被原位修改。
- 验证：相关 Python 文件通过 `py_compile`；`test_dreamerv3_environment.py` 65 项通过；两个 Slurm 脚本通过 `bash -n`。真实采集与 Replay 导入尚未提交。
- 第一轮真实 smoke `625105` 使用两个新环境种子：两回合都完成两次上行并达到三层全覆盖，但在二层呼梯后始终没有合法的下行 SELECT 候选，均于96段失败；采集门禁正确地将成功上下行计数保持为0，未进入待导入数据。为消除教师随机并列动作造成的额外变化，采集器现将环境 seed 与观测合法动作教师的 `behavior_seed` 分离，批量环境仍使用不同 seed，而教师排序可固定复现。
- 复现 smoke `625140` 仍失败（1 次上行、0 次下行），进一步确认原 `choose_observed_plan()` 在同分计划间调用 NumPy RNG，无法让 Habitat 3.10 探针与 JAX 3.11 采集进程稳定复现同一动作序列。
- 新增 `observed_task_progress_teacher_v1`：Habitat worker 从已经交付给策略的任务依赖、完成状态和合法菜单中，优先选择当前已就绪未完成任务；任务动作尚未出现时才选择最大并行前沿探索。同分计划按显式 seed、step 和内容哈希 plan ID 排序，不读取未来结果或隐藏目标位置，也不改变模型动作/观测 ABI。
- 采集器通过只读 worker RPC 查询教师 slot，再照常执行该合法 slot 并保存 Dreamer 隐状态；新增教师任务优先级与跨运行稳定性的回归。验证：相关文件 `py_compile` 通过，`test_dreamerv3_environment.py` 66 项通过。
- 任务教师 release `iclr_4f3aaf7_relative_teacher` 的真实 smoke `625174` 在第 6、27 段完成两次上行并在第 43 段完成顶层 CALL，但之后仍无下行候选。保存的精确 before-state 证明 `select_down_leg2` 绑定存在，G1/Go2/wheeled 的 per-robot route、route gate、precedence 和 hard-ready 均为真；然而当时菜单里的 59 个计划、150 个非 HOLD 控制全部是 `ASSIGN_FRONTIER`。
- 根因定位到 `build_plan_menu()`：它生成单动作与大量联合动作后统一按内容哈希排序，再截成 64 个槽，能把合法 SELECT 单动作完全挤掉。现改为状态保持 → 交互单动作 → 其他单动作 → 含交互联合动作 → 其他联合动作，在 `max_atoms_per_robot=8` 的正式配置中先保留最多 24 个原子动作，再填联合计划。新增 24 原子/64 菜单的截断回归；`test_world_model_observations.py` 与 `test_dreamerv3_environment.py` 共 75 项通过。`625174` 在取得确定性证据后取消，未接收为示范数据。
- 修复 release `iclr_b3282cc_relative_teacher`（树聚合 SHA-256 `c72d321ff73b9f9acb4c5fadfb95d367f543091e668b13a51c843c6ff099e111`）真实 smoke `625199` 正常完成：51 个转移，按 `0→1→2→1→0` 完成 2 次上行、2 次下行，任务完成且三层最终覆盖 97.5%/100%/100%；NPZ SHA-256 `40daba927079063db8115cd279e1f2397ead63be42174b241edec663fd90b9b7`。
- 已提交正式定向采集 `625207`、`625208`，独立数据/行为种子为 20260917、20260918，每份要求至少 25 次成功上行和 25 次成功下行、最多 20 回合。依赖作业 `625210` 仅在两者都成功后校验至少总计 50 上行/50 下行，并建立隔离的 `replay_mixed4`；该依赖提交按 ACD 队列规则显式申请 1 GPU，但脚本本身仅做 Replay 文件处理。尚未启动微调。
- `625207`、`625208`、`625210` 均正常完成。两份数据分别导入 13 个成功回合，共 26 个成功回合、52 次上行、52 次下行；唯一失败回合未导入。`replay_mixed4` 从 4,872 项扩为 9,684 项并完成落盘重载，Replay 树 SHA-256 为 `45296419aa8092dd64ac2df44107eb68ee6ab1d115654d47c14c0712950f0ffe`。
- 新增短程教师 Replay 续训脚本：从隔离的 5k fork 训练到 7k、每 500 环境步保存，保持原 batch/想象/train-ratio 配置。该阶段只验证标准 Dreamer 是否能从平衡示范转移间接改善 Actor；没有新增奖励或行为克隆损失，7k 后必须先做闭环 SELECT 验收，再决定是否扩跑。
- 短程续训作业 `626161` 已在 `ACD1-14` 使用 3 GPU 正常完成。最终为 7,000 环境步、186 次累计更新；本段新增 2,000 步和 62 次更新，实际 train ratio 为 7.936，采集加训练用时 3,041.3 秒。图编码器参数变化 L2 为 0.07812，想象非法动作率为 0，双 worker 轨迹多样性门禁通过。最终 checkpoint 为 `replay_mixed4/ckpt/20260916T132925F856932`；上游 `keep=1` 只保留了最终快照，5.5k/6k/6.5k 中间权重已被清理。7k 尚未做冻结开环和贪心闭环评估，不能据训练完成宣称 Actor 已学会 SELECT。
- 续训后的 Replay 有 190 个 NPZ chunk、约 161.6 MB，文件名行数合计 11,844。新增在线回执中有 6 次真实跨层且全为上行；OPEN 12/13、PICK 3/3、PLACE 2/10 成功，其余 9 次交互失败均为 `physical_interaction_route_body_clearance`。这些是训练采样回执，不代替 7k 贪心评估。
- 新增 `docs/C3_CURRENT_DESIGN_DATA_STATUS_20260916.md`，汇总当前三机器人高层决策架构、70 维图 ABI、DreamerV3 模型和奖励、教师数据的实际作用、45/5 场景隔离、5k/教师/混合 Replay/7k 的数量与哈希、已修复问题和残余风险。远端复核确认原始 50 场景按 `3/5/5/37` 分组，排除冻结场景后训练数为 `2/4/4/35=45`；冻结内容哈希仍为 `78d53a1...202`。文档本地链接存在、`git diff --check` 通过；未修改或纳入用户已有的 `docs/PROJECT_HANDOFF.md` 变更。
- 7k 正式评估已完成：开环作业 `626622` 与闭环数组 `626623_[0-9]` 全部正常结束。10 个冻结闭环回合完成 6/10：纯覆盖 4/4、门任务 1/2、杯子任务 1/2、电梯 0/2。SELECT 在 79 个闭环决策时刻合法出现，Decoder 79/79 判为合法，但 Actor 0/79 选择；所选动作相对最佳 SELECT 的 logit 差中位数为 0.01518。CALL 2/2、OPEN 2/2、PICK 1/1、PLACE 1/1 均执行成功，没有楼层转移。开环 candidate-valid、graph-mask 和短中期设施状态指标总体优于 5k，但方向样本仍过少且奖励误差没有一致改善。结论是平衡教师 Replay 改善了世界模型合法性，却没有修复 Actor 排序，下一步应做带教师动作交叉熵的 1k–2k 消融，而不是直接扩训。详见 `docs/C3_7K_FORMAL_EVALUATION_20260916.md`。
