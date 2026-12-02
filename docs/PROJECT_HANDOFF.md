# C³-Explore / `iclr-2027` 完整交接与效果监督报告

> 状态快照：2026-09-13 17:00 CST。本文件把本轮讨论、当前仓库代码、HPC 运行和下一步验证放在一起。训练数据会继续变化；接手者必须先按第 10 节重新核查实时状态。设计与逐提交修改索引另见 [TRAINING_DESIGN.md](TRAINING_DESIGN.md)。

## 1. 接手时最重要的事实

- 当前本地仓库：`/home/jj/C--Explore`，工作分支：`iclr-2027`。本次报告开始前 HEAD 为 `fb6b1b3`。远端当前正式训练**不会自动加载之后的文档或代码提交**，其不可变 release 是 `8e0f2d7`，HPC 路径为 `/data/user/leviccdong/c3_dreamer/releases/iclr_8e0f2d7`。
- 正式训练 Slurm `618398` 自 2026-09-13 07:07 CST 开始运行，目标 100000 环境步。其资格验证 `618397` 已通过：2048 步、32 次更新、GNN 参数变化 L2 为 `0.06963`、想象非法动作率为 0、两个 worker 的前 10 段轨迹多样性检查通过。
- 17:00 前后的运行快照：正式作业约 `7871/100000` 环境步、`214` 次更新；两个 Habitat worker 持续产出；`updates/eligible_env_steps = 214/6848 ≈ 0.03125`，恰好对应 `train_ratio=8` 和 `batch_size×batch_length=8×32=256`。最新参数更新 RMS 约 `3.42e-6`；无非有限指标、OOM、Python traceback 或 `data_failure.json`。
- **作业稳定不等于效果合格。**当时动力学损失约 `1.00`、奖励损失约 `4.90`，均较早期下降；价值损失仍约 `6.63`。训练轨迹累计 579 次任务完成，完成时最低楼层覆盖率均至少 95%；另有 74 次 `episode_horizon` 和 2 次 `no_executable_plan`。这些是训练回合统计，不能替代冻结测试。
- 新发现的关键风险：执行回执中约 368 次交互技能尝试，251 次因 `navigation_endpoint_outside_skill_precondition` 失败，其中 `PLACE` 约 148/163 次失败。此项还没有在当前 release 修复；训练场景的总体任务完成数字不能用来证明抓放、开门和乘梯各类任务都可靠。
- 冻结留出集在 `/data/user/leviccdong/c3_dreamer/evaluations/iclr_65d9a6c_frozen`，10 个 episode，5 个场景，8 段观测前缀，评估 1/5/10/20 段开环预测。当前正式训练 checkpoint `20260913T154301F984778` 的独立评分作业 `619726` 已于 17:04 完成，结果在 `/data/user/leviccdong/c3_dreamer/evaluations/iclr_8e0f2d7_live_score/report.json`。其设施状态多步准确率仍很弱，详见第 9 节；不可用旧 release 的报告冒充当前模型。

## 2. 研究目标及与 `main` 的分工

用户的总任务是复杂建筑内三台异构机器人边探索边完成自然语言指定的多任务，兼顾任务成功率、每层 95% 以上覆盖、完成时间/决策步数和团队通信。任务例子包括探索整栋楼并找灭火器、进入所有可进入房间、寻找/抓取/放置杯子、开门让轮式车通过、G1 操作电梯让 Go2 与轮式车跨层。用户希望后续接入 Qwen，把指令解析成 TaskIR，并依据执行反馈更新任务；当前训练先使用结构化 TaskIR。

历史 `main`/ICRA 路线聚焦**单决策段的后果预测与联合分配**。原来八个预测量为 `travel_time`、`energy`、`comm_risk`、`overlap`、`switch_cost`、`robot_local_change_rate`、`global_coverage_rate` 和 `global_task_progress_rate`。局部结果原则上应从交互后的各机器人表示输出，全局量从团队/联合方案表示输出。曾修复 Torch 在线评分把局部变化方向看反、STCH 直接比较秒/Wh/比例尺度不一致等问题。历史报告中的测试集 R² 为时间 `0.949`、局部变化 `0.977`、切换成本 `0.992`、重叠 `0.681`、覆盖 `0.642`、能量 `0.569`、任务进度 `0.477`、通信风险 `0.784`；任务完成瞬间进度标签 `0→1` 的稀疏跳变和可达孤岛分母变动仍是旧监督模型的主要局限。这些数字**不是当前 Dreamer 模型的成绩**，不得拿来作直接性能宣称。

`iclr-2027` 的新问题是**长期跨机器人价值**：G1 当前开门或按电梯可能几乎不增加本段覆盖，却改变其他机器人未来的可达性、任务依赖和团队总回报。因此当前分支删除八头/STCH 的训练依赖，采用 Habitat 真实状态转移、DreamerV3 世界模型与 Actor–Critic，在潜空间想象中学习长期回报。DreamerV3 是学习和规划框架，**不是替代 Habitat 的训练环境**。

世界模型并不消除真实数据需求：必须先用 Habitat 连续观测、真实技能执行与奖励学会转移，之后才能在潜空间内想象反事实联合方案。八个即时量中的时间、能耗、通信、覆盖和任务结果现在主要进入奖励与状态，而长期价值由 Critic/Actor 的折扣回报承担。讨论过统一关系注意力、额外 Transformer、MoE/MoT 等网络；当前选择可审计的统一关系图注意力编码器，网络替换应作为消融而不是已实现创新。

前沿聚类与分配没有被扩散模型或连续 MPC 取代：现有规划层先按已观测前沿、能力、路线和任务前置条件生成合法**联合**方案，Actor 再选择其中一项。这保留了复杂技能、多人设施和不可跨层等硬约束；联合候选能避免同一普通前沿的冲突，但不保证当前评分已找到最优分配。当前收集主要执行被选中的一条真实分支，并未为同一前状态系统地执行多个反事实候选；潜空间想象只能在模型学到的转移范围内近似比较，因此门/电梯的因果价值仍需单独验证。

CLRS 中间状态监督、STRIPS 超边的前置/添加/删除效果、GOOSE 的关系图、双注意力、Sinkhorn 候选生成、COMA/QMIX/RUDDER 等在对话中被讨论为后续研究方向，**没有进入当前训练 release**。类似地，CfC 仅携带上一步状态而与 32 步真实历史重复，已经删除；DPO 已删除；当前 Qwen 也未在训练闭环内。不要把这些提案写成已实现贡献。ICLR 叙事应以“异构团队高层动作改变未来共同可行性及长期价值”为中心，不只是换一个网络或“LLM 解析模糊指令”。

## 3. 当前完整决策与学习闭环

```text
三机器人 Habitat RGB-D/位姿/电量/通信与执行回执
    → 按信息截止时间交付的地图、语义轨迹、TaskIR、设施状态
    → 前沿、已走过拓扑、最近 32 段历史、任务依赖与能力/路线事实
    → 硬约束生成最多 64 个完整三机器人联合方案
    → 关系感知三层图注意力编码器 + 方案动作语义
    → 上游 DreamerV3 RSSM 后验/先验及图 Decoder、Reward、Continue
    → Actor 选合法联合方案，Critic 估计长期团队价值
    → Habitat 执行一个任务级技能段并记录真实后状态、奖励和连续 Replay
    → JAX learner 用真实连续序列及潜空间 15 段想象更新网络
```

真实时刻的完整语义目标位置、未来地图和未来合法菜单不能喂给策略。仿真真值目前只作为训练代理，在距离/可见性、15% 漏检、位置噪声、置信度、至多 2 个决策段延迟等条件下变成“已交付语义轨迹”；这不是实时在线分割。三台机器人各有当前局部状态，GNN 通过边传递机器人、任务、前沿、设施、通信、历史和拓扑关系；保留机器人 token、各节点类型池化及联合方案 token 后交给 RSSM。图观测原始数据进 Replay，编码器与世界模型联合训练，避免缓存陈旧 embedding。

长期记忆遵循此前确定的原则：**实际走到的位置/区域为节点，真实通过的连接为边**，记录三维位置、楼层与路段长度。每台机器人以当前位置为根提取最多 4 跳、64 节点的 BFS 子图；三机器人总拓扑容量 192。它与最近 32 段执行历史同时打包进异构图，由现有关系注意力编码器融合。历史设想中曾说“再用独立 Transformer 编码拓扑”，但当前代码**没有独立拓扑 Transformer**；图编码器承担这一角色。无需另行采集“BFS 标签”，拓扑来自真实执行回执。

世界模型预测的是潜在后状态与可解码的任务级图特征、有效节点、候选合法性、设施状态、奖励和继续概率，**不生成未来 RGB 视频**。`graphmask`/`candidatevalid` 用 Bernoulli 损失，设施类别用分类损失，有效图节点的连续特征使用按 `graphmask` 加权的 symlog-MSE；无效 padding 不承担节点重建损失。动作槽位在不同菜单可改变含义，因此 RSSM 除槽位还接收从当前已观测节点、机器人、技能、目标、任务、路线等生成的固定物理语义向量。

## 4. 动作、技能、物理约束和 `HOLD`

动作 ABI 顺序固定为 `[HOLD, GOTO, OPEN, CLOSE, PRESS_BUTTON, PICK, PLACE, CLIMB_STAIRS]`，不能随意重排。G1 支持全部；Go2 支持 HOLD/GOTO/爬楼；轮式只支持 HOLD/GOTO，但能乘 G1 操作的电梯跨层。现有本体半径/相机高度分别为 G1 `0.36/1.294 m`、Go2 `0.38/0.353 m`、轮式 `0.30/0.155 m`。不支持的技能在静态能力与运行时门禁中剔除。

高层 `GOTO` 需有基于已交付占据图的净空安全 A* 路线。对前沿，机器人到有视线的安全接近点即可，容差为 `0.6 m`，不必站到未知边界中心；到达后付出真实模拟时间和能耗，进行四视角 RGB-D 观察。交互技能必须在执行时处于目标的任务级操作范围，才提交原子效果。G1 `OPEN` 修改共享门状态并使其他机器人路线可能可用；电梯呼叫/选层遵守门、乘员、容量与当前层覆盖门槛，选层可以让三台成员共同跨层。普通平面导航不得隐式被 NavMesh 吸附到另一层。抓取/放置关注任务级物体持有/容器关系，不学习机械臂控制；部署到真实机器人仍需要履行相同契约的底层执行器。

`HOLD` 表示本**决策段**该机器人没有新动作，不是“GOTO 没到前沿”。未到端点会另记导航失败。完整联合方案中的某机器人 HOLD 可能是资源冲突、等待团队或其未获分配；若已有可执行探索动作而整队 HOLD，通常是 Actor 采样了 status-quo。早期抽查 1073 段中 842 段三台都有动作、162 段两台、55 段一台、14 段整队 HOLD；那 14 段都有其他可执行方案，且不是无效槽位回退。连续 8 次**菜单只剩全员 HOLD**且任务未完成时，环境以 `no_executable_plan` 失败终止；这与 Actor 主动选整队 HOLD 是不同的两个指标。

当前抓放风险须单独盯：截至快照，交互回执 368 条中 251 条因执行端点不在技能前置范围而失败，约 68%；`PLACE` 约 148/163 失败，约 91%。失败主要集中在数个 MP3D 杯子配置和部分门/按钮配置。成功回执里有真实门关节变化、三机器人共同电梯跨层、持有关系与放置关系，但成功样本的存在**不能掩盖失败率**。失败回执把按钮技能写成 `PRESS`、成功回执写成 `PRESS_BUTTON`，统计时应合并这两个名称。建议优先核对路线接近点、静态目标容差、G1 平面操作距离、同层端点与失败是否有立即惩罚；修改需另建 release 和资格验证，不能热替换当前 100k 作业。

## 5. 任务、覆盖与奖励

用户设定的成功条件是所有必需任务完成，且任务声明的**每个楼层**可达面积覆盖率至少 95%；不能只看整栋平均值。当前代码的回合成功硬判定具体是：所有语义查询进入 DONE，且所有 coverage 子任务逐层达标；`comm_relay` 目前通过持续断连惩罚影响优化，不是“全程必须不断连”的硬终止条件。覆盖分子来自已交付自由栅格，分母来自同一可达 NavMesh 支撑，按楼层记账。选择电梯离开当前层时可设 95% 的出发层覆盖门槛，避免一发现电梯就放弃本层。任务包括自主探索、通信约束、开门后轮式巡检、跨层电梯、杯子搜索/抓取/放置等，来源于外部场景 spec 的结构化 TaskIR；当前训练不运行 Qwen。

团队奖励按每决策段原始量和回合预算归一化：首次全任务成功 `+20`，任务失败 `-20`，新任务单元完成比例系数 `+4`，有界覆盖势增量系数通常 `+6`；决策步数 `-2`、模拟时间 `-1`、通信断连 `-2`、碰撞 `-0.5`、能耗 `-0.25`。`coverage_first`、`comm_first`、`time_first`、`energy_first` 会改变对应次级项。覆盖势是 `sqrt(min(已覆盖面积/目标面积,1))`，跨回合总塑形有上界，避免局部重复覆盖压过任务成功。`episode_horizon`、电量耗尽或 `no_executable_plan` 造成未完成任务时给失败项。

## 6. 场景、训练和 checkpoint

本轮最初落地清单包括 3 个真实可加载电梯资产、ReplicaCAD 的可开门公寓、MP3D+YCB 的杯子配置以及家具重排普通场景；最终 HPC 训练清单解析为 **50 个场景、56 个场景任务配置**，按类别包含 3 电梯、5 开门、5 杯子、37 普通场景。正式验证使用 release `8e0f2d7` 将 56/56 配置跑到完整回合结束：无资产加载、观测、执行或 worker 崩溃；48 个完成任务，8 个因回合预算/执行行为未完成。困难配置为 `i5noydFURQK` 搜索/抓放、`habitat_three_floor_asset` 两种访问顺序、`apt_3`、`pRbA3pwrgk9` 抓放、`ULsKaCPVFJR` 搜索/抓放。报告在 `/data/user/leviccdong/c3_dreamer/runs/iclr_8e0f2d7_all_scene_validation/summary.json`。

正式 Slurm `618398` 使用 3 张 H100：1 张供 JAX learner、2 张供两个 Habitat worker。`size12m` 配置，批量 `8×32`，想象长度 `15`，每训练序列最后 `4` 个状态作为想象起点；预热 `1024` 环境步，`train_ratio=8`，期望每可训练环境步 `0.03125` 次更新；两 worker seed 不同、场景分片不同。训练配置、运行进度、Replay 和检查点都在 `/data/user/leviccdong/c3_dreamer/runs/iclr_8e0f2d7_frontier_100k/`，其中 `config.yaml`、`integration.json`、`runtime.json` 分别给出模型配置、输入/任务契约、设备与 worker 信息。

本地原始资产位于 `/home/jj/data/ReplicaCAD_dataset` 与 `/home/jj/data/training_scenes_50`；正式 HPC 版本的任务/场景 spec 是 `/data/user/leviccdong/c3_dreamer/specs/iclr_65d9a6c_train.json`，正式作业脚本是 `/data/user/leviccdong/c3_dreamer/specs/iclr_8e0f2d7_100k.slurm`。不要把本地路径直接传给 HPC worker，也不要因 spec 文件名含旧提交号就误认运行代码为旧 release：训练入口以 `iclr_8e0f2d7` release 加载源码，并对 spec 做运行时校验。

`ckpt/latest` 指向最近完整 checkpoint 目录，包含 Agent 参数及优化器/状态，可恢复**当前 Dreamer Agent**；Replay、场景资产、spec、TaskIR、Qwen/LoRA 都不在一个 `agent.pkl` 内。要完整续训还需对应 Replay、计数器、配置、固定上游源码及相同观测/动作 ABI。当前没有一个把 Qwen 与执行器也封入的“完整 agent checkpoint”。固定上游 DreamerV3 源码已 vendored，提交哈希在 `deploy/dreamer/upstream_source.lock.json` 中核验。

## 7. 仓库定位与实现状态

| 路径 | 职责 |
|---|---|
| `graph_scorer/graph_scorer/c3/task_ir/` | 结构化任务、偏好、依赖；保留语言客户端接口，但当前 learner 直接消费 TaskIR |
| `graph_scorer/graph_scorer/c3/world_state/` | 已交付地图、前沿、语义、团队短期历史、执行路线和真实拓扑 |
| `graph_scorer/graph_scorer/c3/planning/` | 本体/技能/路线/资源的硬合法性、异构图、联合动作菜单 |
| `graph_scorer/graph_scorer/c3/world_model/` | 高层技能状态机、语义代理、观测边界与无参数原始图打包 |
| `graph_scorer/scripts/c3_dreamerv3_habitat_env.py` | 三机器人 Habitat 真实技能段、物理效果、逐层覆盖、奖励与回执 |
| `graph_scorer/scripts/c3_dreamerv3_graph_agent.py` | 图注意力 Encoder、图 Decoder、动作语义 RSSM 与 Dreamer Agent |
| `graph_scorer/scripts/train_c3_dreamerv3_official.py` | JAX learner、双 worker、Replay、更新率、数据守卫、checkpoint |
| `graph_scorer/scripts/evaluate_c3_world_model.py` | 冻结轨迹采集、1/5/10/20 段开环评分 |
| `third_party/dreamerv3/`、`deploy/dreamer/` | 固定上游源码、依赖锁与 Slurm 模板 |
| `docs/TRAINING_DESIGN.md` | 设计、历史问题、全部 42 个代码/运行资产提交索引 |

旧 EMOS、历史 `simulation_habitat`、旧八头/STCH/CfC/DPO 训练链、版本编号目录和冗余测试文件已清理。不要恢复旧目录作为当前真相。过去分支的全部逐行修改以 Git 历史为准；当前代码路径、验证结果、遗留风险可从本文件、训练设计文档和最近的 `Coding/` 会话读取。

## 8. 如何监督**训练程序**是否健康

先区分作业健康与模型质量。作业健康要求 Slurm 仍 RUNNING、两个 worker 的 `segment_rewards.jsonl` 文件时间不断刷新、`training_metrics.jsonl` 行数/步数/更新数增长、指标有限、`opt/update_rms > 0`、`imag/invalid_action_rate = 0`、无 `data_failure.json`、checkpoint 周期性更新。固定比率是**预热后** `updates / eligible_env_steps ≈ 0.03125`；不能拿总步数去除更新数然后误判更新不足。梯度范数数值变化需要结合 loss/参数更新和非有限值一起判断。

在本地可只读查询：

```bash
ssh hpc 'sacct -j 618398 --format=JobID,State,ExitCode,Elapsed,Start,End,AllocTRES -P -n'
ssh hpc 'squeue -j 618398 -o "%.14i %.20j %.2t %.10M %R"'
```

在 HPC 登录节点查看最新核心指标（只读，无需 JAX）：

```bash
python3 - <<'PY'
from pathlib import Path
import json, math, time
run = Path('/data/user/leviccdong/c3_dreamer/runs/iclr_8e0f2d7_frontier_100k')
file = run / 'training_metrics.jsonl'
rows = [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
last = rows[-1]
keys = ('step', 'updates', 'eligible_env_steps', 'opt/update_rms',
        'opt/grad_norm', 'loss/dyn', 'loss/rew', 'loss/value',
        'loss/policy', 'imag/invalid_action_rate')
print('metric_age_seconds:', round(time.time() - file.stat().st_mtime))
print({key: last.get(key) for key in keys})
print('updates_per_eligible_step:', last['updates'] / last['eligible_env_steps'])
print('data_failure:', (run / 'data_failure.json').exists())
print('nonfinite_rows:', sum(any(isinstance(value, (int, float)) and
      not math.isfinite(value) for value in row.values()) for row in rows))
for worker in sorted((run / 'habitat_workers').glob('worker_*')):
    path = worker / 'segment_rewards.jsonl'
    print(worker.name, 'age_seconds:', round(time.time() - path.stat().st_mtime))
PY
```

该 Python 块在 HPC 上执行；若从本地运行，用 `ssh hpc` 传输脚本即可。判断“卡住”要结合近期真实吞吐，不能仅凭一次指标年龄推断。`result.json` 只在作业结束时产生；不存在并不意味着异常。GPU **已分配**不等于利用率已验证，可在分配节点另查，不要把登录节点 `nvidia-smi` 不存在当作训练 GPU 故障。当前速度大约 800 环境步/小时，后续完成时间应根据至少数小时的窗口重新估算，避免按短时间样本外推。

## 9. 如何监督**训练效果**而非只看 loss

**真实回合层面**：按场景类别和任务变体分别统计完整 TaskIR 成功、每层最小覆盖率、回合决策段数、模拟时间、通信断连、能耗、碰撞、`episode_horizon`、`no_executable_plan`。`segment_rewards.jsonl` 的 `raw.task_completion=1` 表示该回合首次完成全部条件，完成时必须验证 `minimum_floor_coverage_fraction >= 0.95`。全局平均覆盖不能替代逐层值。当前训练成功计数很高，但场景简单程度和 curriculum 会改变；必须按场景分组并与固定策略/旧 checkpoint 在**同一组未见场景与相同 seed**比较，报告均值与方差/置信区间，不能把训练完成率当成泛化率。

**跨机器人技能层面**：从两个 worker 的 `skill_receipts.jsonl` 统计尝试数、成功效果数和 `failure_reason`，按 `OPEN`、按钮（合并 `PRESS`/`PRESS_BUTTON`）、`PICK`、`PLACE`、场景和目标分组；从 `execution_receipts.jsonl` 看导航失败与物理轨迹。开门需要同时确认门关节实际改变以及轮式机器人后来穿过门后区域；电梯需要确认 `shared_elevator_floor_transition` 中三名 `moved_robots` 与后续楼层/巡检完成；抓放需要确认 `held_relation_added` 与 `support_relation_added` 的顺序。单独报告“G1 成功开门”和“轮式确实利用了门后的路”，不能只计前者。当前高失败率尤其是 PLACE，属于尚未解决的效果风险。

同样可在 HPC 登录节点只读汇总基础计数；重要的是继续按场景和目标细分，避免普通探索场景掩盖交互场景：

```bash
python3 - <<'PY'
from pathlib import Path
from collections import Counter
import json
root = Path('/data/user/leviccdong/c3_dreamer/runs/iclr_8e0f2d7_frontier_100k/habitat_workers')
for worker in sorted(root.glob('worker_*')):
    rewards = [json.loads(line) for line in
               (worker / 'segment_rewards.jsonl').read_text().splitlines() if line.strip()]
    completed = [row for row in rewards if row.get('raw', {}).get('task_completion', 0) > 0]
    failures = Counter(row['failure_reason'] for row in rewards if row.get('failure_reason'))
    effects, skill_failures = Counter(), Counter()
    for line in (worker / 'skill_receipts.jsonl').open():
        row = json.loads(line)
        for receipt in row.get('receipts', {}).values():
            if receipt.get('effect'):
                effects[receipt['effect']] += 1
            if receipt.get('status') == 'failed':
                skill_failures[(receipt.get('skill'), receipt.get('failure_reason'))] += 1
    print(worker.name, 'task_completed=', len(completed), 'episode_failures=', failures)
    print('completed_below_floor_95=', sum(
        row.get('minimum_floor_coverage_fraction', 0) < .95 for row in completed))
    print('skill_effects=', effects, 'skill_failures=', skill_failures)
PY
```

**前沿与 HOLD 层面**：区分 A) Actor 主动选择全员 HOLD，B) 菜单只剩全员 HOLD，C) 前沿 GOTO 被执行但物理端点失败。A 由 `policy_actions.jsonl` 的执行方案对应 `transitions.jsonl` 判断；B 会进入 `no_executable_plan` 守卫；C 由 `execution_receipts.jsonl.navigation_failure` 判断。按已完成/未完成覆盖以及楼层拆分，观察 95% 前的 HOLD 率和行动菜单规模，确认机器人没有长期停在原地或重复抢同一前沿。联合方案的硬冲突检查能避免同一普通前沿冲突，却**不能证明 Actor 选到了全局最优组合**。

**冻结多步预测层面**：冻结集 manifest 已锁定 SHA、episode seed 和场景/变体排除关系；评分先用真实前 8 段得到 RSSM 后验，再只给真实记录的联合动作和当时动作语义，让 RSSM 不读取未来观测地递推 1/5/10/20 段。报告 `valid_count`、有效节点 symlog-RMSE、`graphmask/candidatevalid` BCE/F1、动作语义 RMSE、reward MAE、continue accuracy，以及门/电梯状态、楼层、乘员和共享路线准确率。**必须把 `valid_count` 和设施节点数与每个百分比一起报告**：当前 10 回合冻结集有不少短回合，旧 release 的 h20 仅 4 个有效 episode，设施指标更稀疏。它足以发现重大退化，不足以单独支持 ICLR 论文的泛化结论；后续需扩充独立未见场景/多楼层/门后/抓放分层冻结集。

当前 checkpoint 的评分作业是 `619726`。核查它是否完成：

```bash
ssh hpc 'sacct -j 619726 --format=JobID,State,ExitCode,Elapsed -P -n'
ssh hpc 'test -f /data/user/leviccdong/c3_dreamer/evaluations/iclr_8e0f2d7_live_score/report.json && echo report_ready'
```

若需复评，使用独立 GPU 作业调用 release 内的 `graph_scorer/scripts/evaluate_c3_world_model.py score`，指定当前 run、上述冻结集、新的输出目录和 `--batch-size 2`（10 回合可整除 2，默认 4 不可整除）。`report.json` 中必须记录 `checkpoint_latest` 与 `frozen_sha256`，以便和后续 checkpoint 严格配对。旧路径 `/data/user/leviccdong/c3_dreamer/evaluations/iclr_65d9a6c_qual_score/report.json` 属于**旧 release 的资格验证**，不可当作正在训练的 `8e0f2d7` checkpoint 结果。

**当前 checkpoint 的实测开环基线**：Slurm `619726` 已 `COMPLETED 0:0`；报告 27,003 字节，SHA-256 `906e2f9706d66ea1b79e9981284857af51fe4751d360a91f6429cc1b645b76f9`，所用冻结集 SHA-256 为 `0f09e50bf47d4091bde4a3e93f53531a7fd687d6710743c1744a4909eccbabf7`。下表为评分脚本直接输出，尚未做论文级统计检验：

| 预测跨度 | 有效 episode | 有效节点 symlog-RMSE | 图节点有效性 F1 | 候选合法性 F1 | 奖励 MAE | 设施状态正确率 / 节点数 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 段 | 10 | 1.544 | 0.195 | 0.806 | 10.928 | 0.167 / 6 |
| 5 段 | 5 | 1.548 | 0.238 | 0.802 | 0.177 | 0 / 5 |
| 10 段 | 5 | 1.670 | 0.278 | 0.794 | 0.155 | 0 / 5 |
| 20 段 | 4 | 1.806 | 0.337 | 0.793 | 0.158 | 0 / 5 |

解释要谨慎：节点误差随跨度增长，设施状态在 5/10/20 段都未预测对，不能宣称开门/电梯长期效果已学会。1 段奖励 MAE 特别高，五个 batch 的对应均值差异很大，需逐回合检查目标奖励是否由终止事件或评估对齐造成；**目前尚未定位原因**，不能把它简单归因于某一标签。短回合导致 20 段只有 4 个有效 episode，且每跨度只有 5–6 个设施节点，因此零准确率是明确警讯但样本不足以量化最终泛化。后续 checkpoint 要在同一个冻结集上逐一比较，并扩充更长、分场景的留出集。

## 10. 当前未完成工作和推荐接手顺序

1. **先核对 `618398` 的新进度，并以 `619726` 已完成报告为基线**：每次说明训练步数/更新数、冻结预测指标和所评估的 checkpoint ID。未来复评分若失败，先从 Slurm 输出定位问题；不得把旧评分套在更新的 checkpoint 上。
2. **分析并修复技能端点失败**：针对 PLACE、PICK、OPEN 和按钮按场景/目标复现，检查已交付 A* 端点、目标接近容差、G1 平面操作半径、NavMesh 同层约束和前置状态；修复后进行回归测试、全场景子集验证，再以新 release 和资格验证开展下一轮训练。当前 `618398` 不会自动使用修复。
3. **完成 100k 或明确失败原因**：监控 Replay、梯度、合法动作、两 worker 轨迹与每类场景任务。若运行中断，先保全当前 checkpoint、Replay、配置、指标和失败回执，再决定续训或重训；不要因“有 checkpoint”就称模型已训练完成。
4. **扩充冻结评估**：确保门/电梯/杯子及多楼层每类有足够 h20 有效样本，按场景与任务变体无泄漏分割；在相同数据上比较不同 checkpoint 与消融。当前建议的三项消融：关系图编码器换 MLP；去掉 32 步历史与 BFS 拓扑；去掉潜空间想象而仅基于真实 Replay 学价值。
5. **做未见场景闭环评估**：比较任务全部完成率、每层 95% 达成率、跨机器人门/电梯因果效果、决策步数、模拟时间、通信、能耗及失败原因，并与 ICRA 短期方法及简单启发式在统一任务/动作 ABI 下比较。仅训练 loss 下降不足以证明“学会开门的长期价值”。
6. **研究真正的跨机器人长期信用**：当前只有共享团队奖励及 Dreamer 潜空间想象，没有显式 COMA 反事实信用、QMIX 值分解、RUDDER 延迟信用或同前态多分支真实采样。对“G1 开门使轮式后来完成任务”要做固定前态可比较的开门/不开门轨迹或可审计反事实评估；未知任务依赖目前也没有可靠的运行时概率发现与撤销机制。
7. **最后再接入 Qwen**：语言层解析首次 TaskIR，依据执行回执修订依赖信念、目标与偏好；9B 基模的时延、LoRA 和量化需按实际系统测量。不要把当前 Dreamer checkpoint 称为已包含 Qwen 的完整闭环 Agent，也不要把单一打包文件本身当作算法创新。

## 11. 仓库协作纪律

始终用简体中文。开发、测试、采集、训练、运维命令前先运行 `Coding/start_session.sh` 创建北京时间目录；工作期间只更新对应 `session.md`，简述主要修改、文件、验证、外部产物、失败项与未完成项，随代码一起提交。日志不写密码/令牌/私钥，大型数据和二进制产物留在外部目录，仅记录路径、大小与校验值。用户明确要求仓库整洁，不要增加多份无用测试、`v1/v2` 平行代码或按 `task1/task34` 命名的目录。当前文档索引及历史修复见 [TRAINING_DESIGN.md](TRAINING_DESIGN.md) 第 12–13 节。

## 12. 本轮讨论中的研究候选与实现边界

这一节专门防止新接手者把“讨论过的方案”误认成“当前已经训练的系统”。它们可以指导下一步论文实验，但每项都要通过固定场景、相同动作 ABI 和冻结测试证明必要性。

| 讨论方向 | 原始动机 | 当前状态与接入条件 |
|---|---|---|
| CLRS 风格的输入/提示/输出以及逐步中间监督 | 将一个机器人或团队执行段的前状态、效果、后状态当作 hints，使网络学会状态变化的过程结构 | 当前 Replay 有真实连续前后状态和执行回执，但没有独立的 CLRS hints 训练目标，也没有把 CfC 作为处理器；应先证明额外中间监督能改善门/电梯多步预测 |
| 动作超边和添加/删除效果 | 联合执行可能同时消费资源、打开门、关闭旧路线、添加新路线或改变乘员集合；只预测正效果无法表达阻断与资源释放 | 当前有完整联合方案与设施状态机、硬前置条件，但没有通用 STRIPS 式 add/delete 超边世界模型；可以先对共享门/电梯构建可审计的 Effect Delta 标签，再比较图状态预测 |
| 技能 schema 的 lifted 表示与场景实体的 grounded 表示 | 让同一种开门、抓放、乘梯技能跨不同门、物体和楼层复用，同时保留实例的几何和状态 | 当前技能字典是共享 ABI、目标来自具体场景实例；尚无独立可学习的 lifted-schema / grounded-instance 双层图。若加入，不能绕开真实可达和能力门禁 |
| 关系/类型双注意力与 Sinkhorn 软匹配 | 探索复杂任务类别、机器人能力和多个目标之间的融合及候选生成 | 当前实现是三层关系感知图注意力和硬合法联合菜单。软匹配最多可用于候选提案，不能取代硬合法性、资源、前置条件和同层约束 |
| COMA/QMIX/RUDDER 式信用分配 | 共享团队奖励下，G1 开门造成的未来轮式成功可能难以归因给 G1 | 当前 Actor–Critic 没有显式反事实信用或值分解；先用同前态可比较的开门/不开门、乘梯/不乘梯样本证明信用问题，再决定算法复杂度 |
| 独立拓扑 Transformer、MoE/MoT 或扩散/MPC | 可能增强异构关系表示或联合搜索 | 当前 BFS 子图直接进入图注意力编码器，Actor 在前沿/技能联合菜单中选案；替代架构应作为受控消融，不应在现有训练未验收前堆加模块 |

LLM 与“agentic”命名的讨论也需具体化：合理的未来双层闭环是 Qwen 首次把人类指令解析为 TaskIR，Dreamer Agent 逐段决策，Habitat/真实执行器回传观测与失败原因，Qwen 再按明确触发条件修订任务、依赖信念或偏好。这个机制须定义何时反馈、能改哪些 TaskIR 字段、如何避免语言层推翻物理硬约束，并测量端到端时延。仅把 Qwen 做 LoRA、量化，或者把多模块打包成一个文件，都不能自动证明它是已实现的长期自主 Agent，也不是单独的算法创新。当前 9B 基模尚未运行在这个闭环里；DPO 和 CfC 已从当前训练链删除。

## 13. 新 AI 的首轮接手操作卡

1. **确认工作对象。**在 `/home/jj/C--Explore` 核对分支为 `iclr-2027`，阅读 `AGENTS.md`、本文件及 `TRAINING_DESIGN.md`。开始任何开发、测试、采集、训练或运维前运行 `bash Coding/start_session.sh '本次工作说明'`，只更新该会话的 `session.md`。
2. **刷新时间敏感状态。**通过 `ssh hpc` 核对 Slurm `618398`，读取 run 下最新 `training_metrics.jsonl`、两个 worker 的 `segment_rewards.jsonl`、`skill_receipts.jsonl`、`data_failure.json` 和 `ckpt/latest`；引用任何数字时同时写北京时间、作业 ID、代码 release 与 checkpoint ID。`619726` 的冻结报告是 15:43 checkpoint 的基线，不会随着训练自动更新。
3. **先审失败，不先改模型。**按场景和目标统计 `navigation_endpoint_outside_skill_precondition`，优先复现 `PLACE`，再看 PICK、OPEN、按钮；同步核对 8 个全场景预检失败配置和当前 `no_executable_plan` 回合。判断根因属于接近点、执行端点、目标观测、设施前置状态、奖励还是场景任务数据，避免仅靠加大操作半径掩盖物理不可达。
4. **固定评估协议。**用当前冻结集复评新 checkpoint 时保留旧报告，输出到新目录，记录 SHA、有效 episode 数、设施节点数和完整失败案例；随后构建更大且场景/任务无泄漏的门、电梯、杯子与多楼层留出集。分离“动作执行正确性”“世界模型多步准确性”“Actor 闭环策略成功率”三种验收。
5. **变更必须对应新 release。**当前正式训练固定读取 `8e0f2d7`；修复代码后先运行有针对性的现有测试与真实 Habitat 重放，再跑三卡资格验证和全场景子集，最后考虑继续或重新开展大规模训练。不要把纯文档 push、旧 release 评分或训练集成功率误报成模型已经完成验收。

以当前证据，最诚实的对外表述是：**已构建可持续训练的异构机器人 DreamerV3 高层闭环，三卡资格验证与 50 场景运行稳定；长期协作效果仍在训练和评估中，交互技能端点失败、设施多步预测以及未见场景泛化是主要未解决问题。**
