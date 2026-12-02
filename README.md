# C³-Explore：异构多机器人长期协作 Agent

`iclr-2027` 分支研究复杂建筑中的长期团队价值：当前动作即使没有即时覆盖增益，也可能改变后续团队可行性。例如，G1 开门后轮式机器人才能进入新区域；G1 操作电梯后，Go2 和轮式机器人才能跨层。系统以 Habitat 的连续真实交互为训练数据，用关系图编码器和 DreamerV3 学习状态转移、长期回报与联合高层决策。

当前分支已经移除旧的八维单步后果头、STCH 评分、CfC、DPO、未接入的 LLM 闭环以及历史实验实现。仓库只保留当前 DreamerV3 路线、固定上游源码、部署脚本、核心测试、训练设计文档和当前交接报告。

## ICLR 论文摘要与核心创新

**推荐标题：C³-Explore: Learning Long-Horizon Team Feasibility over Executable Joint Plans**

论文的主线是：多机器人长期探索的困难不只是奖励稀疏，而是一个机器人此刻的交互会改变整个团队以后能否行动。G1 开门会为轮式机器人建立通路，操作电梯会改变所有机器人的可达楼层；纯前沿分配只能看到眼前覆盖收益，扁平强化学习又必须在巨大且大量非法的动作空间中试错。C³-Explore 让确定性规划器提出当前观测下可执行的少量联合计划，让图世界模型学习这些计划如何改变未来团队可行性，再让 Actor–Critic 选择长期价值最高的计划。核心问题是：**能否在不向策略泄露未来地图和仿真真值的情况下，把可靠的短程执行与学习得到的长期团队决策连接起来？**

### Abstract

Long-horizon multi-robot exploration is difficult not only because rewards are sparse, but because an interaction by one robot can change what the entire team can do later. Opening a door may create a route for a wheeled robot, while operating an elevator changes cross-floor reachability for every agent. We present **C³-Explore**, a model-based agent that reasons over executable joint plans instead of raw motor commands. At each decision boundary, a capability- and route-aware planner constructs at most 64 legal plans for three heterogeneous robots from delivered RGB-D observations, occupancy, semantic tracks, task constraints, and traversal history. A relational graph encoder and DreamerV3 recurrent state-space model learn the action-conditioned evolution of team state, facility effects, plan legality, reward, and continuation; an actor–critic then optimizes long-horizon team return through latent imagination. The policy never observes exact simulator object poses, future maps, or future action menus. We pair the method with a leakage-controlled Habitat protocol covering doors, object relocation, elevators, and multi-floor coverage, using a fixed 45-scene training split and five unseen validation scenes. A gradient-calibrated teacher warm start raises SELECT top-1 accuracy on fixed replay states from 0/55 to 55/55 and turns two frozen cross-floor episodes from 64-decision failures into 6- and 7-decision successes. The behavior remains after 32 further near-zero-BC reinforcement-learning updates, and the resulting checkpoint completes 9 of 10 frozen development episodes. These controlled single-seed results establish the training mechanism and motivate multi-seed evaluation on a separately locked test split.

这是基于 2026-09-17 实测结果的证据约束版摘要。9/10 来自固定开发验证集和单个训练种子，用于证明机制已经打通；它还不是论文最终的多种子独立测试结果。

### 三项创新点

1. **在可执行联合计划上学习世界模型。** 能力、已观测路线、交互前置条件和资源约束先产生最多 64 个合法联合计划，Actor 无需搜索三台机器人的连续控制组合。计划携带稳定物理语义，使 RSSM 学习动作含义及其后果，而不是随菜单变化的槽位编号。
2. **用关系图潜在动力学预测未来团队可行性。** GraphEncoder 融合机器人、区域、前沿、任务、语义目标、门户、设施和执行历史；RSSM 学习联合计划条件下的潜在转移，并想象后续 15 个高层决策段。Decoder 同时预测设施状态和未来计划合法性，使当前没有覆盖增益、但能为队友打开未来路线的动作获得长期价值。
3. **建立面向长期协作的无泄漏数据与开环—闭环评估协议。** 策略只接收带可见性、漏检、位置噪声、置信度和延迟的已交付观测；精确目标位置、未来地图和未来菜单不进入策略。50 个场景固定划分为 45 个训练场景和 5 个冻结验证场景，并同时评估 1/5/10/20 段开环预测和贪心闭环任务成功，从而区分“模型认得动作”“Actor 愿意选择”和“技能真正执行成功”。

更完整的论文结构、投稿版结果段模板和必须补齐的消融见 [`docs/ICLR_ABSTRACT_AND_CONTRIBUTIONS.md`](docs/ICLR_ABSTRACT_AND_CONTRIBUTIONS.md)。

## 系统闭环

```mermaid
flowchart LR
    A[三机器人已交付观测] --> B[地图、语义、历史和通行拓扑]
    T[TaskIR 任务图与偏好] --> C[异构规划图]
    B --> C
    C --> D[合法联合方案菜单]
    D --> E[关系注意力图编码器]
    E --> F[DreamerV3 RSSM]
    F --> G[Actor 选择联合方案]
    F --> H[Critic 估计长期团队价值]
    G --> I[Habitat 执行高层技能段]
    I --> A
    I --> J[奖励、终止与连续 Replay]
    J --> F
```

输入只包含决策时刻已经交付的信息：三台机器人的 RGB-D、位姿、电量与通信观测，当前占据图和前沿，任务与语义轨迹，最近 32 个执行段，以及实际走过的拓扑。精确物体位置和未来状态留在仿真内部，只用于生成带可见性与噪声约束的语义观测和判断技能效果。

Actor 不直接输出底层控制。它从最多 64 个已通过能力、前置条件、路线和资源检查的三机器人联合方案中选一个。高层技能字典固定为：

```text
[HOLD, GOTO, OPEN, CLOSE, PRESS_BUTTON, PICK, PLACE, CLIMB_STAIRS]
```

| 机器人 | 合法技能 |
|---|---|
| G1 | 全部技能 |
| Go2 | `HOLD`、`GOTO`、`CLIMB_STAIRS` |
| 轮式机器人 | `HOLD`、`GOTO` |

不支持的技能会同时被能力掩码和运行时合法性检查拒绝。轮式机器人不能爬楼梯，但能在 G1 操作电梯后进入轿厢并跨层。交互技能只有在机器人沿已观测可行路线到达操作范围后才提交效果。

## 训练目标

一个任务回合只有在以下条件同时满足时才成功：

1. TaskIR 中要求的搜索、操作与依赖任务全部完成；
2. 任务要求的每个楼层，其可达区域覆盖率分别达到 95%。

团队奖励把任务完成和任务失败放在最高优先级，同时加入任务进度、覆盖增量、决策步数、模拟时间、碰撞、能耗和通信断连。覆盖塑形采用有界势函数，成本按回合预算归一化。电梯离层动作会检查当前楼层覆盖门槛，避免团队发现电梯后立即离开尚未探索完的楼层。

DreamerV3 从真实连续转移 `(观测, 联合技能, 奖励, 下一观测)` 学习：

- 关系注意力图编码器融合机器人、团队、前沿、任务、区域、门户、语义、32 步历史和 BFS 通行拓扑；
- RSSM 学习动作条件状态转移，并从后验状态开始做潜空间多步想象；
- Decoder 重建有效图节点、离散设施状态、合法候选及动作语义；
- Reward/Continue 模型预测团队奖励和回合延续；
- Actor–Critic 在想象轨迹上优化折扣累计团队回报。

布尔目标使用 Bernoulli 损失，设施类别使用交叉熵，连续节点只在 `graphmask` 标出的有效节点上计算 symlog-MSE，padding 不参与节点重建。

## 目录

| 路径 | 内容 |
|---|---|
| `graph_scorer/graph_scorer/c3/task_ir/` | 自然语言或结构化输入到 TaskIR v3 的约束解析 |
| `graph_scorer/graph_scorer/c3/world_state/` | 已交付地图信念、前沿、语义绑定、团队记忆和实际通行拓扑 |
| `graph_scorer/graph_scorer/c3/planning/` | 能力约束、路线事实、异构图和合法联合方案 |
| `graph_scorer/graph_scorer/c3/world_model/` | 连续观测边界、技能状态机和 DreamerV3 张量输入 |
| `graph_scorer/scripts/` | Habitat 环境、多 worker、JAX Agent、训练、评估与审计入口 |
| `third_party/dreamerv3/` | 固定提交的完整官方 DreamerV3 源码与许可证 |
| `deploy/dreamer/` | JAX 环境锁文件、上游哈希锁和 Slurm 启动模板 |
| `graph_scorer/tests/` | 当前闭环的核心契约与行为测试 |
| `docs/TRAINING_DESIGN.md` | 训练设计、数据协议、评估标准、问题修复和完整代码修改索引 |
| `docs/PROJECT_HANDOFF.md` | 当前分支、HPC 作业、历史决策、风险与效果监督的交接报告 |
| `Coding/` | 当前开发会话的简要变更记录 |

## 环境与入口

迁移到新机器时，使用锁定的Conda配置一键建立JAX learner与Habitat worker环境：

```bash
bash deploy/dreamer/create_conda_environments.sh
```

详细版本、系统要求和训练参数连接方式见
[`docs/ENVIRONMENT_SETUP.md`](docs/ENVIRONMENT_SETUP.md)。根目录
[`environment_dreamerv3.yaml`](environment_dreamerv3.yaml)固定正式训练使用的JAX/CUDA环境；
[`environment_habitat.yaml`](environment_habitat.yaml)固定独立Habitat worker环境。

### GPU 分工

推荐的两卡配置是一张卡训练、一张卡采集：GPU 0 只运行 DreamerV3 learner，负责从 Replay Buffer 取长度为 32 的序列、更新世界模型和 Actor–Critic；GPU 1 运行 Habitat worker，负责渲染场景、执行技能并产生真实的 `(观测, 动作, 奖励, 下一观测)` 转移。learner 与 worker 同时运行，采集结果由主进程按完整转移写入同一个 Replay Buffer，两个环境不会分别训练模型。

```text
GPU 0: DreamerV3 learner
GPU 1: Habitat worker 0、worker 1、... -> shared Replay Buffer -> learner
```

两张 GPU、两个并行采集 worker 时使用：

```bash
--platform cuda --envs 2 --worker-gpus 1 --worker-gpu-offset 1
```

这里 `--envs 2` 表示启动两个独立采集进程；`--worker-gpus 1` 表示这些 worker 共用一张采集卡；`--worker-gpu-offset 1` 表示采集从 GPU 1 开始，因而 GPU 0 留给 learner。若有三张 GPU，可保持 GPU 0 训练，并用 `--worker-gpus 2 --worker-gpu-offset 1` 让 Habitat worker 轮流分配到 GPU 1 和 GPU 2。增加 worker 只会提高真实数据采集并行度，所有合法转移仍进入同一个 Replay Buffer。

### 数据集划分

完整场景清单包含 50 个 Habitat 场景：3 个多楼层/电梯场景、5 个可开门场景、5 个 MP3D+YCB 杯子交互场景和 37 个 ReplicaCAD 普通物理场景。划分是固定的：45 个场景用于在线训练，另外 5 个场景严格排除在训练和 Replay 之外，用于冻结评估。

| 划分 | 场景数 | 用途 |
|---|---:|---|
| 在线训练集 | 45 | Habitat worker 采集真实转移并写入 Replay |
| 冻结评估集 | 5 | 10 个固定回合，用于 1/5/10/20 段开环预测和闭环任务评估 |

冻结的 5 个场景是 `g1_simple_two_floor_elevator`、`apt_5`、`WYY7iVyf5p8`、`v3_sc2_staging_18` 和 `v3_sc3_staging_18`。训练规范由 [`deploy/dreamer/iclr_8ec28ed_relative_train.json`](deploy/dreamer/iclr_8ec28ed_relative_train.json) 固定，其中的 `exclude_scene_ids` 执行场景隔离；冻结条件和任务由 [`deploy/dreamer/iclr_8ec28ed_relative_frozen.json`](deploy/dreamer/iclr_8ec28ed_relative_frozen.json) 固定。定向上行/下行教师轨迹只从训练池中的 `habitat_three_floor_asset` 采集，再混入训练 Replay，不使用冻结场景。

仓库保存划分规范、加载代码和哈希校验，不提交体积较大的 Habitat 场景资产、NavMesh、冻结回合 NPZ、Replay 或 checkpoint。迁移机器时还要复制 `training_scenes_50`、`ReplicaCAD_dataset` 和冻结评估目录，并把两个 JSON 中的绝对路径改成新机器的数据根目录。当前只有训练集和冻结评估集两路；冻结集已经参与检查点比较，因此它适合作为固定验证/回归集，论文最终测试还应另建一份从未用于调参的独立场景集。

已整理的数据包发布在 [Hugging Face：C3-Explore-Data](https://huggingface.co/datasets/sunjiajun1/C3-Explore-Data)。登录 Hugging Face 并接受原始数据许可后，可直接下载训练集、评估集和路径配置脚本：

**[直接下载完整数据包 `c3-explore-data-v1.tar.zst`（1.1 GB）](https://huggingface.co/datasets/sunjiajun1/C3-Explore-Data/resolve/main/c3-explore-data-v1.tar.zst?download=true)**

```bash
hf auth login
hf download sunjiajun1/C3-Explore-Data \
  c3-explore-data-v1.tar.zst \
  c3-explore-data-v1.tar.zst.sha256 \
  --repo-type dataset --local-dir .
sha256sum -c c3-explore-data-v1.tar.zst.sha256
tar --zstd -xf c3-explore-data-v1.tar.zst
cd c3-explore-data-v1
python3 configure_paths.py
```

安装图观测与 Habitat worker 依赖：

```bash
python -m pip install -e graph_scorer
```

使用仓库内固定源码准备 JAX DreamerV3 环境：

```bash
bash deploy/dreamer/prepare_official.sh /外部目录/jax311_cuda12 cuda
```

所有入口从仓库根目录运行：

```bash
export PYTHONPATH="$PWD/graph_scorer:$PWD/graph_scorer/scripts"
python graph_scorer/scripts/train_c3_dreamerv3_official.py --help
python graph_scorer/scripts/evaluate_c3_world_model.py collect --help
python graph_scorer/scripts/evaluate_c3_world_model.py score --help
```

HPC 运行使用 `deploy/dreamer/train_official_hpc.slurm`。场景、NavMesh、任务变体和 worker 数由外部 JSON spec 提供；数据集、Replay、checkpoint 和完整运行日志保存在外部输出目录，不提交到 Git。

正式结论必须来自固定留出集的 1/5/10/20 段无未来观测开环预测，以及未见场景上的闭环任务成功、逐层覆盖、协作设施使用、步数、时间、通信、能耗和非法动作指标。训练 loss 正常只说明参数更新稳定，不代表长期价值已经学准。

## 下载当前权重并恢复训练

当前可迁移版本是累计 **6,000 个环境步、155 次 learner 更新**的完整原子 checkpoint `20260917T065425F998214`。它包含约 511 MB 的 `agent.pkl`、对应的 `step.pkl`、`updates.pkl`、`replay.pkl`、174 个 Replay 分块、训练配置和来源审计；仅下载 `agent.pkl` 可以评估，但不能无损续训。模型文件 SHA-256 为 `2e3fa46b8bd239b71ecf72227b1a66c8f48f08ec4f6590b77d3f92b8116ca2ea`。

**[直接下载可续训包 `c3-explore-resume-6000-20260917.tar.zst`](https://huggingface.co/sunjiajun1/C3-Explore-Checkpoint/resolve/main/c3-explore-resume-6000-20260917.tar.zst?download=true)**

```bash
hf download sunjiajun1/C3-Explore-Checkpoint \
  c3-explore-resume-6000-20260917.tar.zst \
  c3-explore-resume-6000-20260917.tar.zst.sha256 \
  --local-dir .
sha256sum -c c3-explore-resume-6000-20260917.tar.zst.sha256
mkdir -p /path/to/outputs
tar --zstd -xf c3-explore-resume-6000-20260917.tar.zst \
  -C /path/to/outputs
```

先按 [`docs/ENVIRONMENT_SETUP.md`](docs/ENVIRONMENT_SETUP.md) 创建 `c3-dreamer` 和 `c3-habitat` 两个环境，并按上面的数据下载步骤运行 `configure_paths.py`。续训代码至少要包含提交 `e382e80f5246`。checkpoint 保存了原机器的绝对数据路径；下面的迁移工具只重写路径和 GPU 放置，同时保留模型、Replay、训练超参数、场景划分与哈希合同：

```bash
git clone -b iclr-2027 https://github.com/jiajuns/C--Explore.git
cd C--Explore
conda activate c3-dreamer

export C3_ROOT="$PWD"
export C3_DATA=/path/to/c3-explore-data-v1
export C3_RUN=/path/to/outputs/c3-explore-resume-6000
export C3_WORKER_GPUS=1
export C3_WORKER_GPU_OFFSET=1   # 两张卡：GPU 0 learner，GPU 1 Habitat

# 若只有一张卡，改成 1/0；若有三张及以上卡，可改成 2/1。
python graph_scorer/scripts/relocate_c3_resume.py \
  --run "$C3_RUN" --data "$C3_DATA" \
  --worker-gpus "$C3_WORKER_GPUS" \
  --worker-gpu-offset "$C3_WORKER_GPU_OFFSET"
```

然后从 6k 继续到累计 8k。目标写 8k 是因为当前恢复合同要求本次至少完成 60 次更新；`C3_TARGET_STEPS` 是累计步数，不是额外步数。近零 BC 只保留教师指标与数据合同，实际 BC 梯度可忽略：

```bash
export C3_LEARNER_PYTHON="$(command -v python)"
export C3_WORKER_PYTHON="$C3_ROOT/deploy/dreamer/habitat_python_conda.sh"
export C3_UPSTREAM="$C3_ROOT/third_party/dreamerv3"
export C3_WORKER_SPEC="$C3_DATA/runtime/train_spec.json"
export C3_FROZEN_HOLDOUT="$C3_DATA/runtime/frozen_evaluation"
export C3_BC_RUN="$C3_RUN"
export C3_TARGET_STEPS=8000
export C3_TEACHER_BC_SCALE=1e-9
export C3_MIN_TEACHER_ROWS_PER_UPDATE=1
export C3_MIN_NEW_UPDATES=60
export C3_SAVE_EVERY=500
export C3_WORKER_THREADS=1
export C3_NONDETERMINISTIC_GPU=1

bash deploy/dreamer/run_teacher_bc_short.sh
```

启动日志必须出现 `Found existing checkpoint`、上述 checkpoint ID 和 `Loaded checkpoint`。不要删除 `replay/`，也不要把包解压到已经有另一轮实验的目录。迁移脚本首次运行会保留 `integration.source.json`，可用于核对原始合同。

## 从零开始训练

数据包运行 `configure_paths.py` 后会在其 `runtime/` 目录生成当前机器可用的训练规范、冻结评估规范和冻结轨迹路径。先激活 learner 环境，并把路径换成自己的数据根目录：

```bash
conda activate c3-dreamer
export C3_ROOT="$PWD"
export C3_DATA=/path/to/c3-explore-data-v1
export C3_RUN=/path/to/outputs/c3_smoke_2k
export PYTHONPATH="$C3_ROOT/graph_scorer:$C3_ROOT/graph_scorer/scripts"
```

推荐先做 2,000 环境步冒烟训练。下面是已经验收过的核心配置：GPU 0 运行 JAX learner，GPU 1 同时承载两个相互独立的 Habitat worker；每个 update 使用 `8×32=256` 个 Replay 时间步，从序列最后 4 个后验状态开始想象 15 步，目标 train ratio 为 8。

```bash
python -u graph_scorer/scripts/train_c3_dreamerv3_official.py \
  --upstream third_party/dreamerv3 \
  --worker-python deploy/dreamer/habitat_python_conda.sh \
  --worker-spec "$C3_DATA/runtime/train_spec.json" \
  --frozen-holdout "$C3_DATA/runtime/frozen_evaluation" \
  --logdir "$C3_RUN" \
  --platform cuda --nondeterministic-gpu --size size12m \
  --steps 2000 --batch-size 8 --batch-length 32 \
  --imag-length 15 --imag-last 4 --replay-size 100000 \
  --prefill-steps 1024 --train-ratio 8 --min-new-updates 20 \
  --save-every 500 --worker-timeout 900 --seed 20260915 \
  --envs 2 --worker-threads 1 --worker-gpus 1 --worker-gpu-offset 1
```

前 1,024 步用于填充 Replay。此时尚无可靠历史数据，行为策略以 75% 概率优先选择观测中合法的交互计划，以 25% 概率在全部合法计划中随机探索；达到预填充门槛后，Actor 以训练模式采样动作，环境转移继续写入同一个 Replay，learner 按 train ratio 在线更新世界模型和 Actor–Critic。两个 worker 只生成不同场景和随机种子的轨迹，不各自持有模型，因此数据可以按完整时间序列安全混合。

2k 通过运行稳定性检查后，在**同一个输出目录、相同配置**下把 `--steps` 改为 `5000` 即可从 checkpoint 和 Replay 继续训练。`--steps` 是累计环境步，不是再增加的步数。当前 checkpoint 保存器只保留最新版本；若要严格比较 2k、5k、7k，应在续训前把 `ckpt/`、`config.yaml`、`integration.json` 和 `result.json` 复制到独立快照目录。不要因为作业稳定就直接扩到 100k；先完成下面的冻结开环和贪心闭环验收。

历史 7k 实验不是从零训练：它从 5k checkpoint 分叉，混入 27 条定向跨层教师回合中的 26 条成功轨迹（上行 52 次、下行 52 次，共 1,211 个唯一 Replay 行，采样权重 4），再在线增加 2,000 环境步。保存的教师 RSSM 上下文与产生它的 checkpoint 绑定，不能原样塞进任意随机初始化模型；迁移机器从零复现时，应先训练基础 checkpoint，再用该 checkpoint 重新构造教师 Replay。

### 教师动作 BC 短跑

教师动作行为克隆已经接入训练链路。它不修改 70 维环境观测：`teacher_mask` 只是 Replay 中逐行的布尔来源标记，普通历史行和后续在线采集行均为 `false`，经验证的教师行才为 `true`。启用后，Actor 在当前真实后验状态上增加 `L_bc=-log π(a_teacher|s)`；目标动作使用同一 Replay 行的 `plan`，同时受该行观测到的 `candidatevalid` 约束。BC 项不建立新网络，它对后验特征停止梯度，只额外训练现有 policy head，因此旧 checkpoint 可以直接加载；世界模型仍由原有损失正常训练，关闭 `--teacher-bc-scale` 时维持原训练合同。

不能从旧的 `replay_mixed4` 反推教师来源。每个 BC 权重都要从原始 5k 运行目录和原始教师 NPZ 新建独立 fork；准备脚本会给源 Replay 补全 `teacher_mask=false`，给导入教师行写入 `teacher_mask=true`，并在 `fork_origin.json` 中记录数量、哈希和对齐审计。梯度校准表明 `λ_bc=0.1` 在起点约为 RL 梯度的 3.34 倍，推荐使用等范数量级的 `λ_bc=0.03`。下面给出从累计 5k 续训到 6k、约 32 次 learner 更新的热身配置：

```bash
export C3_SOURCE_RUN=/path/to/base_5k_run
export C3_TEACHER_DATA=/path/to/crossfloor_teacher_npz
export C3_BC_RUN=/path/to/outputs/bc_0p03

python graph_scorer/scripts/prepare_c3_crossfloor_replay.py \
  --source-run "$C3_SOURCE_RUN" \
  --dataset "$C3_TEACHER_DATA" \
  --worker-spec "$C3_DATA/runtime/train_spec.json" \
  --upstream third_party/dreamerv3 \
  --output "$C3_BC_RUN" \
  --mode mixed --repeat 4 --teacher-bc-scale 0.03 \
  --min-crossings 1 --min-up-crossings 1 --min-down-crossings 1

C3_WORKER_SPEC="$C3_DATA/runtime/train_spec.json" \
C3_FROZEN_HOLDOUT="$C3_DATA/runtime/frozen_evaluation" \
C3_BC_RUN="$C3_BC_RUN" \
C3_TARGET_STEPS=6000 \
C3_TEACHER_BC_SCALE=0.03 \
bash deploy/dreamer/run_teacher_bc_short.sh
```

准备和训练使用的 `teacher-bc-scale` 必须相同，`C3_TARGET_STEPS` 是包含已有 checkpoint 步数的累计目标。短跑脚本会从 fork 的 `config.yaml` 读取 batch、想象长度、Replay 大小、train ratio、seed 和 worker 数，避免续训时被脚本默认值意外改掉；一张可见 GPU 时 learner 与这些 worker 共享设备，若机器有两张 GPU，可令 `C3_WORKER_GPU_OFFSET=1`，让 learner 使用第 0 张、worker 使用第 1 张。模型与采样配置保持 checkpoint 合同，显卡放置按当前机器设置。热身通过后应把 checkpoint 复制到新的近零 BC fork 再继续 RL，不能在原运行目录直接修改权重，因为严格恢复合同会拒绝配置变化。

训练时除常规指标外，还要检查 `bc/loss`、`bc/teacher_count`、`bc/accuracy` 和 `bc/valid_teacher_fraction`。只要采到教师行，最后一项必须为 1；运行结束后，`result.json` 还会汇总教师行累计数量、零教师行 update 数、加权损失与准确率。`--min-teacher-rows-per-update` 可设置累计每次 update 的最低教师行数，未采到足够教师监督时作业直接失败，避免得到表面正常但实际没有执行 BC 的 checkpoint。

实测 32 次 `λ_bc=0.03` 更新把固定回放的 SELECT top-1 从 0/55 提升到 55/55，SELECT margin 从 -0.0111 变为 +0.0328；两个冻结电梯任务分别由 64 段失败变成 6 段和 7 段成功。随后把 BC 降至 `1e-9` 再做 32 次 RL 更新，SELECT 仍为 55/55、margin 为 +0.0398，两个闭环结果也保持不变。因此当前正式协议是“0.03 热身约 32 次更新，再退火到近零”，而不是长期保持 0.1。完整梯度、checkpoint 哈希和逐回合证据见 [`docs/C3_TEACHER_BC_CALIBRATION_20260917.md`](docs/C3_TEACHER_BC_CALIBRATION_20260917.md)。

## 训练时怎么看参数变化

运行目录中的文件各自回答不同问题：

| 文件 | 作用 |
|---|---|
| `runtime.json` | learner 实际设备、worker PID/GPU、并行环境数和目标 train ratio |
| `training_metrics.jsonl` | 每次 update 的 step、update 计数、各项 loss、梯度和参数更新幅度 |
| `ckpt/latest` | 当前保存的 checkpoint 标识 |
| `result.json` | 作业结束后的新增步数、更新数、实际 train ratio、编码器参数变化和运行审计 |
| `data_failure.json` | 若出现连续无有效动作等数据合同错误，训练会失败并在这里写原因 |

训练期间可以实时查看最后一次更新：

```bash
watch -n 5 'tail -n 1 "$C3_RUN/training_metrics.jsonl" | jq {
  step, updates,
  policy_loss: .["loss/policy"],
  world_model_loss: .["opt/loss"],
  grad_norm: .["opt/grad_norm"],
  update_rms: .["opt/update_rms"],
  invalid_imagined_action: .["imag/invalid_action_rate"],
  bc_loss: .["bc/loss"],
  bc_teacher_rows: .["bc/teacher_count"],
  bc_accuracy: .["bc/accuracy"],
  bc_valid_fraction: .["bc/valid_teacher_fraction"]
}'
```

“参数正在正常更新”至少要同时满足：`step` 和 `updates` 持续增长；`opt/grad_norm` 与 `opt/update_rms` 有限且非零；`imag/invalid_action_rate=0`；作业结束后 `new_updates` 达到预算、`gnn_parameter_update_l2>0`、`trajectory_diversity.passed=true`，且 `actual_train_ratio` 接近配置值。当前模型的优化器实际报告约 **42.33M** 个可训练参数，其中 GraphEncoder 有 21,283,328 个；启动参数 `size12m` 只描述上游 Dreamer 主干档位，不是加入图编码器和 Decoder 后的总参数量。

查看作业最终审计：

```bash
jq '{steps, updates, new_steps, new_updates, actual_train_ratio,
     gnn_parameter_update_l2, max_imag_invalid_action_rate,
     trajectory_diversity}' "$C3_RUN/result.json"
```

loss 不需要单调下降：在线 Replay 分布持续变化，各头的量纲也不同。有限 loss、非零梯度和参数变化只能证明优化器在工作，不能证明 Actor 已学会长期任务。

## 怎么判断是否训好

每个候选 checkpoint 都要依次过三道门：

1. **运行门**：没有 OOM、超时、非有限 loss 或 `data_failure.json`；Replay 和 update 计数增长；不同 worker 轨迹不重复；想象动作没有逃出合法性掩码。
2. **固定开环门**：在从未写入 Replay 的冻结轨迹上比较 1/5/10/20 段 candidate-valid F1、graph-mask F1、设施状态与方向预测、奖励误差。必须按任务类别和预测长度看，不能只挑一个总体 F1。
3. **贪心闭环门**：在冻结场景用观测合法候选内的确定性 `argmax` 执行，主要指标是分任务成功率、逐层 95% 覆盖、任务顺序、真实开门/抓放/楼层转移、SELECT 合法机会与选择率以及非法动作。闭环结果是最终标准。

开环评分入口如下；`runtime/frozen_evaluation` 必须是在训练开始前冻结并从 Replay 排除的数据：

```bash
python graph_scorer/scripts/evaluate_c3_world_model.py score \
  --upstream third_party/dreamerv3 \
  --run "$C3_RUN" \
  --dataset "$C3_DATA/runtime/frozen_evaluation" \
  --output /path/to/eval/openloop \
  --batch-size 2 --platform cuda --audit-full-episode
```

闭环评估使用 `graph_scorer/scripts/evaluate_c3_policy.py`。正式实验建议像 [`deploy/dreamer/iclr_relative_7k_closedloop.slurm`](deploy/dreamer/iclr_relative_7k_closedloop.slurm) 一样把 10 个冻结回合拆成数组任务，固定 `--action-selection greedy`，最后汇总各回合 `report.json`。这 10 回合适合开发期回归，论文结论还需要多个训练种子和从未用于调参的独立测试场景。

## 最新训练与评估状态（2026-09-17）

当前没有 C³-Explore 训练或评估作业在集群运行。本轮从原始 5k checkpoint `20260915T090625F326239` 建立带逐行教师来源的独立 Replay fork，完成梯度校准、32 次 BC 热身、32 次近零 BC 留存更新和全部 10 回合冻结闭环；随后把该留存权重整理成完整 5k 恢复点，并在线训练到原子保存的 6k。迁移前的进程曾运行到 6,280 步，但这 280 步没有形成完整 checkpoint，因此发布包严格以 6,000 步为准。

| 项目 | 实测结果 | 判断 |
|---|---:|---|
| 教师数据 | 26 个成功回合；上行 52 次、下行 52 次 | 方向平衡且来源可审计 |
| 混合 Replay | 原始 5000 行 + 教师 4844 行，共 9684 行 | `teacher_mask` 对齐通过 |
| 梯度校准 | `λ=0.1` 时 BC/RL=3.34；等范数 `λ=0.0304` | 正式热身取 0.03 |
| 热身 checkpoint | `20260917T044331F937548`，32 次更新 | Actor 参数已改变 |
| SELECT 固定排名 | 0/55 → 55/55；margin -0.0111 → +0.0328 | 排序瓶颈已打通 |
| 冻结电梯闭环 | 上行 6 段成功；上行再下行 7 段成功 | 真实 SELECT、转层和顺序验收通过 |
| 近零 BC 留存 | 再做 32 次 RL；SELECT 55/55，margin +0.0398 | 短期撤除 BC 没有回退 |
| 最终冻结回归 | 9/10，平均覆盖率 97.30%，想象非法动作率 0 | 门、抓放、电梯和覆盖均有成功回合 |
| 唯一失败 | `explore_and_find_cup`，覆盖 95.75% 后触及 64 段上限 | 语义搜索仍需单独处理 |
| 当前迁移 checkpoint | 6,000 步、155 次更新，agent SHA 如上 | 参数更新稳定；尚未对这个 6k 权重做正式闭环评估 |

严格前后对照只覆盖两个固定电梯回合：旧 5k Actor 在二者上均运行 64 段失败且最低楼层覆盖率为 0，BC 热身后分别在 6 段和 7 段完成。其余八项 9/10 结果属于 **BC 留存 checkpoint**，不能写成当前 6k 权重的评估结果；6k 需要在新机器上续训或重新跑冻结评估后再下结论。下一步应按“`0.03` 热身约 32 次更新，再退火到近零”运行多个训练种子，并在未参与调参的独立测试场景上报告统计结果。完整报告见 [`docs/C3_TEACHER_BC_CALIBRATION_20260917.md`](docs/C3_TEACHER_BC_CALIBRATION_20260917.md)，历史 7k 诊断见 [`docs/C3_7K_FORMAL_EVALUATION_20260916.md`](docs/C3_7K_FORMAL_EVALUATION_20260916.md)。

## 四人一周实验冲刺（2026-09-17—2026-09-23）

9 月 17 日的单种子机制验证已经把 Actor 的 SELECT 排序问题修通，并确定 `λ_bc=0.03` 热身后退火的方案。余下工作转为多种子复现、跨布局教师数据、独立最终测试和论文统计。四个人不要同时改奖励、环境、模型和数据；所有实验继续固定 70 维观测 ABI、64 个候选和贪心评估协议。

### 分工与交付

| 人员 | 唯一负责人范围 | 本周必须交付 |
|---|---|---|
| A：策略学习 | Actor 教师监督与单元测试 | 在真实后验状态上计算 `L_bc=-log π(a_teacher|s)`；只作用于训练侧 `teacher_mask`，使用观测合法性 mask，不改变 70 维观测/checkpoint ABI；证明一步更新能提高教师动作 logit |
| B：环境与数据 | 电梯教师轨迹、Replay 标记、技能回执和最终测试集 | 从同一个 5k checkpoint 与原始教师 NPZ 重建 Replay：普通行标 0、教师行标 1；审计并扩充上行、下行、连续两次换层及负样本；冻结一套未参与训练和调参的最终测试条件 |
| C：训练与集群 | release、作业矩阵、checkpoint 和资源监控 | 合并唯一训练 release；按校准后的两阶段协议运行多种子训练；记录代码/数据/checkpoint 哈希、环境步、update、墙钟、GPU、非有限值和失败原因 |
| D：评估与论文 | 开环、闭环、基线、统计和图表 | 对每个候选 checkpoint 运行固定开环及贪心闭环；输出按覆盖/门/杯子/电梯分组的结果、SELECT 排序诊断、均值与区间，以及论文表格和曲线 |

建议分别使用 `exp/actor-bc`、`data/crossfloor-v2`、`ops/week-sweep`、`eval/week-protocol` 四个分支或 worktree。A 不改环境，B 不改优化器，C 是唯一 release 合并人，D 不用验证集结果反向修改测试条件。每天固定两次合并窗口，其余时间每个人只维护自己的目录，避免四个人在同一训练脚本上制造不可复现实验。

资源安排不绑定特定显卡型号或数量。只有一张 GPU 时，learner 与一个 Habitat worker 共享设备；有两张 GPU 时，建议 learner 和 worker 各用一张；更多设备优先用于彼此隔离的实验种子或评估任务。C 统一排队并记录实际硬件与墙钟，A 在 CPU/单卡上跑梯度单测，B 在训练空档采集，D 的策略评估优先使用 CPU、Habitat 回合按本机资源并行。历史 5k→7k 的 50.7 分钟只能作为原机器参考，迁移后先实测一个 1k 短跑，再制定扫描预算。

### 七天安排

| 日期 | A：策略 | B：数据/环境 | C：训练 | D：评估 | 当天放行条件 |
|---|---|---|---|---|---|
| 9/17 | 已完成 masked CE、梯度校准和留存测试 | 已审计 26 条成功轨迹并重建带来源 Replay | 已完成 0.03 热身 32 次和近零 BC 更新 32 次 | 已完成 SELECT 审计、两个电梯对照和 10 回合回归 | SELECT 55/55；电梯 2/2；冻结回归 9/10 |
| 9/18 | 冻结当前 BC 实现，只修阻断性问题 | 补采不同电梯布局、多楼层和连续换层轨迹 | 按 0.03 热身→近零 BC 协议启动独立种子 | 为每个种子先评两个电梯回合，再跑普通任务回归 | 多数种子重复真实上下行，非法动作率保持 0 |
| 9/19 | 检查跨种子 SELECT margin，不改奖励 | 审计训练/验证/最终测试场景隔离 | 继续通过门槛的种子并保留里程碑 checkpoint | 跑完整 10 回合验证和 1/5/10/20 开环 | 跨层能力保留，普通覆盖与抓放不出现类别退化 |
| 9/20 | 只处理暴露出的单一机制问题 | 若已选 SELECT 但未转层，修路线/技能；若没选，只补策略样本 | 对修复版本重复同预算对照 | 比较 5k、7k、BC 两个候选，不看单一总体 F1 | 选定唯一最终配置，之后冻结代码和超参 |
| 9/21 | 代码冻结，只修阻断性 bug | 为每个新种子重建与其 checkpoint 匹配的教师上下文 | 最终配置运行 3 个训练种子；建议先到 7k–10k，不预设 100k | 评估任务并监控类别退化 | 三个种子均稳定更新，至少多数种子完成电梯任务 |
| 9/22 | 做最小必要消融 | 锁定从未调参的最终测试数据与哈希 | 跑基线、teacher Replay、Replay+BC 三路核心消融 | 在锁定测试集盲测，汇总均值、区间和失败类型 | 不根据最终测试结果改模型或阈值 |
| 9/23 | 复核实现与方法描述一致 | 归档数据清单和轨迹回执 | 只重跑基础设施失败的作业，归档所有 manifest | 生成主表、消融表、学习曲线和案例图，更新摘要 | 结果可由 commit、spec、seed 和 checkpoint 哈希完整复现 |

### 最小实验矩阵

| 实验 | 作用 | 预算 |
|---|---|---:|
| E0：5k 基础模型 | 原始基线 | 已有 |
| E1：5k + teacher Replay → 7k | 判断只加成功轨迹是否足够 | 已有，结果为 SELECT 0/79 |
| E2：5k + 标记教师 Replay + Actor BC | 校准并验证最小监督强度 | 已完成：0.03 × 32 次更新 + 近零 BC 留存 |
| E3：校准后的两阶段 BC | 与 E1 在相同预算比较并排除普通任务退化 | 0.03 热身→近零 BC，至少 3 seeds |
| E4：冻结的最佳配置 | 形成可报告主结果 | 3 seeds × 7k–10k |
| E5：规则优先策略与必要消融 | 说明收益来自哪里 | 固定验证及最终测试各一次完整评估 |

前三天只看开发验证集，9/20 后冻结配置，9/22 才打开独立最终测试。若没有新增的从未参与训练与调参的场景，结果只能称为验证结果，不能包装成论文测试结果。

当前 `replay_mixed4` 只记录了混合后的转移，没有逐行教师来源字段，因此不能根据它可靠反推 BC mask。E2/E3 必须由保存的 5k Replay 和原始教师轨迹重新构造训练 fork，并把 `teacher_mask` 作为仅供训练器消费的批次元数据；它不能进入环境观测、GraphEncoder 或冻结评估 ABI。来源迁移、同一行 `obs_t/plan_t/candidatevalid_t` 对齐和终止行过滤已经通过自动测试；每个正式多种子训练 fork 仍须先检查自己的 `fork_origin.json`。

### “效果很好”的预先验收标准

本周目标不是让训练 loss 更低，而是让因果链真正闭合：`SELECT 合法 → Decoder 判合法 → Actor 选择 → Habitat 真实转层 → TaskIR 按顺序完成`。在当前 10 回合冻结验证上，进入最终多种子训练前至少要求：

- 两个电梯回合都出现真实楼层转移，目标完成 2/2；
- SELECT 不再是 0 次选择，并且选择发生在正确覆盖门槛和任务前驱之后；
- 四个普通覆盖回合继续保持 4/4，门和杯子任务不低于当前结果；
- 想象非法动作率保持 0，任务顺序没有绕过前驱，技能失败不能被环境误判为完成；
- 最终结论来自 3 个种子和独立测试集，同时报告均值、离散程度及失败案例。

如果后续某个种子仍然 SELECT 0 次，立即停止该长跑，检查教师行采样、同一行 `plan/candidatevalid` 对齐和 Actor 梯度；不要重新盲扫 0.1 以上的大权重。如果 Actor 已选择 SELECT 但没有转层，停止调奖励，交给 B 检查导航端点、轿厢状态和技能效果。如果已经转层但任务仍失败，再检查覆盖闸门、任务顺序和长期价值。这个分流规则能避免四个人用一周重复扩大错误实验。

## 当前边界

- Habitat 提供真实环境转移；DreamerV3 是学习世界模型和 Actor–Critic 的框架，不替代环境采集。
- 仿真语义使用带距离、可见性、漏检、位置误差、置信度和延迟的真值代理，当前不运行在线视觉分割。
- `OPEN`、`PRESS_BUTTON`、`PICK`、`PLACE` 是可执行的任务级原子技能，当前不学习机械臂轨迹、接触控制或电梯电机控制。
- TaskIR 接口已保留，但当前训练不加载 Qwen；后续语言闭环应作为任务解析和反馈修订层接入同一 TaskIR 契约。
- 世界模型预测任务级图状态、设施效果、奖励、延续与候选合法性，不生成未来 RGB 视频。

开发、测试、训练或运维前先运行 `Coding/start_session.sh`，只在新会话的 `session.md` 中记录主要改动、验证结果、外部产物和未完成项。
