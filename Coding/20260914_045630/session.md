# Coding 会话 20260914_045630

- 开始时间：2026-09-14 04:56:30 CST
- 工作说明：调查 Habitat 执行瓶颈，以中途 checkpoint 的冻结预测和未见场景闭环结果控制训练成本
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：3f476e0340d5d8db4c93c16a3e7ac16ec78cf5c7

## 结果

已完成 Habitat worker 与训练流水线的独立计时诊断，正式训练从 14k 检查点恢复。后续新对照表明，慢速现象与正式训练同时运行有关，不能归咎于固定的节点硬件故障。

- 新增 `graph_scorer/scripts/benchmark_c3_worker_scaling.py` 和对应 Slurm 脚本，测同一 H100 上的多进程扩容。诊断作业 620746：单 worker 约 1,395 高层步/小时；双 worker 同卡仅约 82 步/小时。该比较的轨迹长度不同，仅可作为本配置下同卡扩容退化的证据。
- 新增 `graph_scorer/scripts/benchmark_c3_habitat_timers.py`、Slurm 脚本和 Python 包装脚本，记录环境执行、RGB-D、物理推进、观察和观察编码的嵌套耗时，未改变正式环境。节点 ACD1-12 上的作业 620752：10 个动作约 121 步/小时，每步平均 29.62 秒，其中 `get_sensor_observations` 平均 27.13 秒；节点 ACD1-63 上的作业 620750：156 个动作平均 2.13 秒/步，传感器调用平均 0.024 秒/步。后者在另一正式 worker 当前场景上的作业 620758：105 步平均 1.82 秒/步。该传感器调用同时包含渲染和向 CPU 回读，计时不能再拆分两者。
- 两节点都是 H100，驱动分别为 570.86.10 和 610.43.02。随后在 ACD1-19（同为 610.43.02）重复了 7 步计时，单步约 22 秒，其中传感器调用约 20 秒，因此驱动版本本身不能解释差异。ACD1-24 单 worker 两次约 1323–1325 步/小时；双卡独立并发采样稳定段约 1300–1324 步/小时/卡，两张物理 GPU 为 2A:00.0 和 3A:00.0，RGB-D 总计约 0.06 秒/步。停止 ACD1-19 的正式训练后，同一场景、同 GPU 的双卡独立采样也恢复为约 1308–1324 步/小时/卡。这反证了“某些节点固定慢”的判断，提示训练进程共置、资源争用或状态相关问题；机制尚未定位。原始数据见 `/data/user/leviccdong/c3_dreamer/diagnostics/` 下对应日期目录。
- ACD1-63 上隔离的单 worker 影子训练作业 620763 从正式 14k checkpoint 和 replay 副本恢复，成功完成 320 个新环境步和 10 次参数更新，训练采集耗时 729.66 秒，吞吐 1,578.82 步/小时；图编码器参数变化 L2 为 0.03736。结果见 `/data/user/leviccdong/c3_dreamer/diagnostics/habitat_shadow_node63_20260914/result.json`，SHA256 `56422e66e4731a7efee38ba583e343860cc55b2ee6f3bf0fa3d896eece5210be`。其 checkpoint 目录 508,160,440 字节、相对文件名及内容的树 SHA256 `5087799d6106394fa046d53860495516fb96b4afa3cbc352ba6fb86de38bce64`；replay 目录 180,288,664 字节、同算法树 SHA256 `d1cda47f369b4abcea50f4b5c257d071aa76c21a83a9adeca1af3bcf3836970d`。
- 正式作业 620715 在 ACD1-12 运行 57 分钟后，Habitat worker 0 于场景 `ULsKaCPVFJR` 突然退出，主进程收到 EOF，作业在约 14,300 步失败。底层崩溃原因尚无栈信息；14k checkpoint 仍可读取。若保持此前约 300–330 个合计环境步/小时，剩余约 85,700 步需要约 11 天；一天内完成需要约 3,571 步/小时。按影子训练的单 worker 速度线性外推，两个独立 GPU worker 约需 27.1 小时，三个约需 18.1 小时；同步等待、场景变化和 GPU 配额使后者不能视作已验证 ETA。当前配额拒绝了双 GPU 快节点影子试验；ACD1-63 只在 30 分钟 debug 分区。ACD1-19 上的单 worker 随动作来源而变快慢，不能归类为节点天然慢。
- 正式恢复作业 620810 又发现 manifest 校验错误：`worker_specs` 中的元组被 JSON 序列化成列表，旧代码用 Python 对象直接与读回 JSON 比较，将同一实验配置误判为变化。已在 `graph_scorer/scripts/train_c3_dreamerv3_official.py` 改为比较 JSON 规范化后的结构，并保留真正配置变化的拒绝机制；在 `graph_scorer/tests/test_dreamerv3_environment.py` 加回归测试。HPC immutable release `iclr_cd81ffd_resume_json` 部署后，正式作业 620821 在 ACD1-19 成功恢复 14k checkpoint，参数更新继续进行。随后为对照双卡采样，取消该慢速作业并提交带依赖的新作业 620839；它于 06:33 CST 在 ACD1-24 的两张已测 GPU 上开始，继续同一 14k checkpoint 和实验配置。刚重启的正式吞吐仍待稳态验证。
- 用户要求按中间效果判断是否需要训满 100k。已发现上游 `elements.Checkpoint` 默认 `keep=1`；正式代码虽每 1000 环境步保存，却会删除更旧 checkpoint。已复制完整 14k checkpoint 到 `/data/user/leviccdong/c3_dreamer/evaluations/iclr_cd81ffd_14k_frozen_20260914/snapshot`（508177186 字节），`agent.pkl` 与正式源文件的 SHA256 同为 `49dae4abfebd4ff0ab02def390c3fa93e04bfc8cb9f732c7c6d43a7fe141b917`。冻结留出集作业 620855 在 10 episode 上完成评分：h20 图掩码 F1 0.526、候选有效性 F1 0.898，较同留出集旧检查点的 0.337/0.793 有改善；但 h20 设施状态准确率仍为 0，有效设施节点只有 5 个，不能据此判定收敛。报告 `/data/user/leviccdong/c3_dreamer/evaluations/iclr_cd81ffd_14k_frozen_20260914/report.json`。
- 新增 `graph_scorer/scripts/evaluate_c3_policy.py`，按冻结 holdout spec 的场景、变体及 episode seed 运行真实闭环，记录任务完成、覆盖、步数、回报和失败原因，并支持同规则合法动作优先基线。作业 620857/620858 分别在 14k 模型和基线上跑前 5 个留出 episode；最初两个任务中，模型电梯 64 步未完成、基线 56 步完成；公寓任务均完成，模型 14 步、基线 19 步。其余 episode 尚在运行；仅此样本不能宣称整体优劣。
- 新增 `graph_scorer/scripts/archive_c3_checkpoints.py`，在正式作业的已有 Slurm allocation 内以 CPU-only `srun --overlap --gres=none` 轮询完整 checkpoint，从 15k 起每 5k 步用硬链接保存独立快照并提交相同冻结集评分。监视器输出 `/data/user/leviccdong/c3_dreamer/evaluations/iclr_cd81ffd_milestones_20260914/watch.out`；曾尝试单独提交无 GPU 的 ACD 作业，队列因要求 `--gres=gpu:N` 拒绝，改为复用正式作业 allocation，未额外占用 GPU。

验证：两个 Python 诊断脚本通过 `py_compile`，三个 Shell/Slurm 脚本通过 `bash -n`，`git diff --check` 通过；HPC 计时任务和影子训练实跑验证完成。曾尝试在同卡诊断中增加至四 worker，见双 worker 严重退化后提前取消，以避免浪费资源；同节点双 GPU 影子训练因 `QOSMaxGRESPerUser` 被调度器拒绝，随后改用单 GPU 完成端到端诊断。

恢复 manifest 的回归测试和关联环境测试共 55 项通过；新 HPC release 已完成实际恢复，并在 620821 与 620839 中产生新的参数更新。ACD1-24/ACD1-19 的同场景双卡诊断作业分别为 620836/620840，均已完成。两个新 Python 脚本通过 `py_compile`，归档器用独立临时 checkpoint 验证了复制、元数据与源文件删除后快照仍可读取；闭环评估在真实 holdout 的前两个 episode 已通过场景/seed/观测 ABI 校验并产生结果。归档器自动提交 15k 评分的流程还需在 15k 保存时验证。

## 07:10 CST 追加：中途效果与费用闸门

- 上文“前两个 episode”和“15k 尚待验证”是早期进度；14k 模型前 5 个留出回合已完成 4/5，平均最低楼层覆盖率 0.792。相同回合的优先基线完成 5/5、平均最低楼层覆盖率 0.993。模型失败的是电梯任务，64 段后仍只覆盖首层；基线 56 段完成。基线后 5 个回合也全部完成；14k 模型后 5 个回合作业 620871 仍在运行。评估器 `evaluate_c3_policy.py` 已支持 `--start-index` 分片，并校验冻结数据哈希。
- 自动归档监视器已在 15k 实际归档完整 checkpoint：`/data/user/leviccdong/c3_dreamer/evaluations/iclr_cd81ffd_milestones_20260914/step_015000`，Agent SHA256 `febc068f437ef3b8e7a501f7b168b1544767b76fae3d597719bd516ef918cc32`。自动开环作业 620880 已完成；闭环作业 620881 排队。15k 对比同冻结集 14k：h20 图掩码 F1 0.526→0.567，候选有效性 F1 0.898→0.913，但设施状态准确率仍为 0（仅 5 个设施节点），h20 奖励 MAE 1.096→1.314。
- `archive_c3_checkpoints.py` 新增 `--pause-step 20000`，并已在 HPC 重启监视器应用该参数：20k 完整归档并提交两项评估后请求取消正式作业 620839，以便核查效果后再决定续训。临时 checkpoint 模拟验证了「归档→两项评估提交→请求取消」顺序，真实 20k 暂停尚未到达。
- `benchmark_c3_learner_update.py` 新增 `--save-agent`。作业 620882 从独立复制的 15k checkpoint 与 replay 做 256 次纯离线更新，更新数约 435→691，稳态单次同步更新约 0.38 秒，未新增 Habitat 数据。正式作业的 `config.yaml` 已核实 `jax.deterministic: false`，与离线作业一致；旧诊断中的约 100–110 秒/次属于切换该选项前的配置，不能代表当前 learner。输入快照 `/data/user/leviccdong/c3_dreamer/diagnostics/offline_15k_256_20260914/source` 的 Replay 有 240 文件、189274454 字节、树 SHA256 `c1f17a405ffe56df4942720315f22121fd3c62e702ac93cdf269c01432660503`。新权重 `/data/user/leviccdong/c3_dreamer/diagnostics/offline_15k_256_20260914/tuned` 在同冻结集 h20 图掩码 F1 0.780、候选有效性 F1 0.942，但奖励 MAE 1.657、设施状态准确率仍为 0；因此不能据此判断闭环任务质量。其闭环对照作业 620889 已提交。
- ACD1-19 上 `priority_with_actor_call` 加显式 JAX 同步的诊断作业 620879 前 6 段仍只有约 166 高层步/小时；选择的计划本身和异步返回都不能单独解释传感器耗时。Actor/JAX 与 Habitat 同卡的资源干扰仍需隔离验证，不能归咎于节点硬件。
- 正式恢复作业截至约 15.4k 步的两个 worker 技能回执中，`PLACE` 共 18 次尝试仅 1 次产生效果，17 次因 `navigation_endpoint_outside_skill_precondition` 失败；`PICK` 共 21 次尝试仅 3 次产生效果，18 次同因失败。这是继续训练前必须核查的执行层风险，模型预测分数上升不能自动修复端点前置条件。
- 闭环评估器在每个回合结束后写 `episodes.jsonl`，即使 Slurm 时间限额先到，已完成的回合也可按场景和种子复核。冻结数据 10 个文件的内容哈希已在 HPC 重新核验，SHA256 `0f09e50bf47d4091bde4a3e93f53531a7fd687d6710743c1744a4909eccbabf7`。
- 本次修改的三个 Python 脚本通过 `py_compile`，`git diff --check` 通过；20k 自动暂停和后续闭环评分尚待真实运行验证。

## 18:50 CST 追加：20k 暂停与复评

- 20k 费用闸门已在真实运行中按顺序执行：09:20:57 完整 checkpoint `20260914T092057F034335` 归档至 `/data/user/leviccdong/c3_dreamer/evaluations/iclr_cd81ffd_milestones_20260914/step_020000`，Agent SHA256 `d5e4661046dc0f8043565fec33c678cf776c0ccbbeca7da6e9ecb3122b0240e4`；评分作业 621012 与闭环作业 621013 已提交，09:21:23 正式作业 620839 被监视器取消。原运行目录 `ckpt/latest` 仍指向这份完整 20k checkpoint，包含 `step.pkl=20000`、`updates.pkl=592`、`replay.pkl` 与 Agent 权重；Replay 目录仍在。暂停是费用控制，不是训练自然完成。
- 停机后另把原运行目录的 Replay 和配置、集成/运行清单、训练指标复制到 20k 快照，形成可回退的数据状态。快照 Replay 320 文件、252379291 字节，树 SHA256 `a6458343b5e78469edbb03c734e850c759fdeb0adeef1d12a5555873bce20492`，与已暂停原 Replay 的逐文件树校验一致；元数据在 `step_020000/resume_artifacts.json`。真正续训还须固定 release、资产、任务 spec 和上游环境，不把 Agent 文件误称为独立完整系统。
- 20k 冻结评分：h20 图掩码 F1 0.744、候选有效性 F1 0.942、奖励 MAE 1.675、设施状态准确率 0。相较 14k/15k 的结构预测有提升，但奖励和设施指标并未同步改善。
- 同一组前 5 个未见任务、当前随机采样动作口径下：14k、15k、15k+额外 256 次离线更新的完成数都是 4/5，失败均为多楼层电梯任务；20k 第一次评估作业 621013 在电梯任务 49 段后 Habitat 子进程退出，无完整报告。崩溃前两次共享电梯跨层已使三台机器人抵达第 3 层，三层覆盖率均达 100%，但巡检任务仍未宣布完成。异节点作业 621953 对同一 20k checkpoint 和同一环境 seed 完整复评为 3/5（电梯与公寓未完成），说明单次结果波动很大；不能把原进程崩溃算作模型失败，也不能凭开环 F1 或单次完成率宣布收敛。
- 调查发现 `GraphAgent.policy(mode='eval')` 原先仍调用 `sample(policy)`，因此之前的闭环评估其实是采样动作。现对本地 `GraphAgent` 增加仅在 `mode='eval'` 用已观测合法动作 logits 的 argmax，`mode='train'` 仍采样；独立复制到 `/data/user/leviccdong/c3_dreamer/evaluations/iclr_cd81ffd_greedy_eval_20260914/`，没有改动已暂停正式训练的不可变 release。评估器新增 `--action-selection` 显式区分采样/贪心、模型源码 SHA256、逐步动作日志、回合初始观测哈希、子进程异常退出码及 `--worker-gpu-offset`。贪心对照作业 621968–621971 分别评估 14k、15k、15k+256 更新、20k 的相同前 5 个任务，尚待完成。
- 上述贪心作业前三份已完成：14k、15k、15k+256 更新的前 5 个任务均为 3/5，失败都在电梯与公寓，优先基线是 5/5。15k 与离线更新版首个电梯回合的完整初始观测 SHA256 均为 `ddea957acd8095a6ef88a1dd2c57b59c484b8002065882aba23fd16bde4cc319`，也与冻结轨迹记录一致；离线更新版在第 52 段首次成功从楼层 0 跨到 1，但 64 段内未到达楼层 2 或完成任务。15k+256 更新的公寓任务覆盖率达到 1，仍因未完成其他子任务于第 56 段结束。采样/贪心各自只有单次 5 回合结果，不能做显著性或收敛声明。20k 贪心作业 621971 正在运行。

## 19:46 CST 追加：同平台最终对照

20k 的 GPU 贪心作业 621971 在前 13 段仍约 20 秒/段，先被取消以尝试让 Habitat 与 JAX 分卡；双卡作业 622016 因当前节点 GPU 资源与用户配额无法启动而取消。随后单卡 ACD1-63 贪心作业 622019 前 10 段耗时 4 分 26 秒，也被替换为 CPU JAX 策略推理 + GPU Habitat 的作业 622022。该作业在 6 分 21 秒完成 5 回合；前 6 个动作与 622019 一致，之后轨迹分歧，不能把全部时间差归因于 CPU 平台。评估器新增 `--policy-platform cpu`，正式训练权重与已暂停 release 均未改变。

同一冻结集前 5 回合（电梯、公寓、杯子、2 个普通场景）的完整闭环结果如下；第一个回合初始观测 SHA256 在 15k、15k+256、20k 的 CPU 贪心评估中相同，评估模型源码 SHA256 均为 `118854240a67a5946a70a23e206cbcc58add28d18d7cd49e31b7165548cb6642`：

| 权重 | 采样策略（GPU） | 贪心策略（GPU） | 贪心策略（CPU） | h20 图掩码 F1 | h20 设施状态准确率 |
|---|---:|---:|---:|---:|---:|
| 14k | 4/5 | 3/5 | 未测 | 0.526 | 0/5 |
| 15k | 4/5 | 3/5 | 3/5 | 0.567 | 0/5 |
| 15k+256 次离线更新 | 4/5 | 3/5 | 2/5 | 0.780 | 0/5 |
| 20k | 3/5（ACD1-24；ACD1-63 另一次在第 49 段后环境崩溃） | 未完成 | 4/5 | 0.744 | 0/5 |
| 合法动作优先基线 | 5/5 | 不适用 | 不适用 | 不适用 | 不适用 |

CPU 贪心的 20k 比 15k 多完成公寓任务（42 段），但三份权重的电梯任务都未完成；15k+256 的杯子任务在 CPU 口径也未完成。部分公寓失败时逐层覆盖已达 100%，额外更新版因 `no_executable_plan` 在第 56 段结束，说明地图覆盖不能代替全部 TaskIR 完成。旧 14k 后 5 回合评估与 20k 的第一次评估发生 Habitat 子进程退出，未将崩溃计为模型失败。样本只有 5 回合、策略含随机潜变量，跨 checkpoint 的 Agent 动作计数又不同，不能做收敛或显著性声明；下一步应扩充分层困难任务并用统一平台/多次重复比较，同时先排查导航端点与 `PLACE`/`PICK` 前置范围失败。维持 20k 暂停，不以 h20 F1 增长为依据自动续训到 100k，也不在当前证据下直接把 train_ratio 提到 64。

查阅的官方资料：Habitat-Sim 的[性能口径与 GPU 张量传输](https://raw.githubusercontent.com/facebookresearch/habitat-sim/main/DETAILS.md)、[SimulatorConfiguration](https://aihabitat.org/docs/habitat-sim/habitat_sim.sim.SimulatorConfiguration.html)、Habitat-Lab 的[批量渲染器](https://aihabitat.org/docs/habitat-lab/habitat.core.batch_rendering.env_batch_renderer.EnvBatchRenderer.html)和[并行环境接口](https://aihabitat.org/docs/habitat-lab/habitat.core.vector_env.VectorEnv.html)。官方 FPS 是单次渲染基准，不能替代本项目含 60–96 次物理 tick、36 次传感器采集和路线规划的高层步计时。

未改动用户已有的 `docs/PROJECT_HANDOFF.md`。诊断程序只读取正式训练的 checkpoint、配置和轨迹，独立写入诊断目录。
