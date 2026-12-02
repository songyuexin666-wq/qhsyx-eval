# Coding 会话 20260920_174831

- 修改时间：2026-09-20 17:48:31 Asia/Shanghai
- 工作说明：同步 0920 Teacher 监督改动并从 6000 checkpoint 续训验证

## 变更

- 从 `~/RSI-Dreamer-main(1).zip`（2026-09-20 17:38 下载，422 文件）同步 7 个文件到 `/home/aslam/RSI-Dreamer`：
  - `graph_scorer/scripts/c3_dreamerv3_graph_agent.py`（软目标分布、bc/class_accuracy 与目标熵指标）
  - `graph_scorer/scripts/train_c3_dreamerv3_official.py`（事件分层 Teacher 采样 + fail-closed 参数校验）
  - 新增 `graph_scorer/scripts/collect_c3_teacher.py`、`prepare_c3_teacher_replay.py`
  - `deploy/dreamer/run_teacher_bc_short.sh`（新增 `--teacher-sample-fraction`，默认 0.5；保留本机 755 权限）
  - 两个 Teacher 测试文件
- 同步 `Coding/20260920_171258/` 会话目录。
- 未触碰本机适配的其他 deploy 脚本与 Qwen 服务（PID 386028）。

## 续训验证过程

1. `relocate_c3_resume.py` 已对本机 6000 包运行成功（checkpoint `20260917T065425F998214`）。
2. 直接原地续训失败（两次，均为新代码 fail-closed 设计）：
   - `C3_TEACHER_BC_SCALE=1e-9` 被拒绝：正 scale 下限为 1e-4（`MIN_EFFECTIVE_TEACHER_BC_SCALE`）。
   - `scale=0.1` 被拒绝：`integration.json` 严格合同比对失败（旧清单无 `target_sample_fraction`/`teacher_event_sampling` 字段且 scale 不同）。
3. 按 README「复制 checkpoint 到新 BC fork」模式建立 fork 运行目录：
   - 新目录 `/home/aslam/c3/outputs/c3-explore-6000-bc003-20260920`：复制 `ckpt/`（488MB）、`replay/`（143MB）、`config.yaml` 及来源审计文件；**不复制** `integration.json`/`runtime.json`/`training_metrics.jsonl`（由训练器按新合同重新生成）。
   - `config.yaml` 两处编辑：`logdir` 改为 fork 目录；`agent.teacher_bc_scale` 1e-09 → 0.03（README 梯度校准推荐值，0.1 约为起点 RL 梯度 3.34 倍）。
4. 启动续训：learner=GPU0，2 个采集 worker=GPU1（`C3_WORKER_GPU_OFFSET=1`），`C3_TARGET_STEPS=20000`（累计），`C3_SAVE_EVERY=500`，`C3_MIN_NEW_UPDATES=60`，teacher 采样比例默认 0.5。
   - 启动命令环境：`C3_LEARNER_PYTHON=/home/aslam/anaconda3/envs/c3-dreamer/bin/python`、`C3_WORKER_PYTHON=/home/aslam/c3/bin/c3-habitat-python`（避开冒牌 mamba / conda run 管道坑）。
   - 日志：`/home/aslam/c3/outputs/c3-explore-6000-bc003-20260920/console_20260920.log`

## 验证（最终结果，2026-09-20 18:15）

- `py_compile` 四个同步脚本：通过。
- 冒烟 2k（0917 旧代码）`result.json`：`trained=true`、轨迹多样性通过，流水线健康。
- fork 续训**已成功从 6000 步恢复**：
  - 日志出现 `Found existing checkpoint.` + `Loaded checkpoint.`（console_20260920.log 第 130/132 行）。
  - 步数从 6000 连续增长（已观察至 6192，updates 160+），`integration.json`/`runtime.json`/`training_metrics.jsonl` 按新合同重新生成。
  - Teacher 审计通过：174 chunks / 10844 行 / 4844 teacher 行，与包审计一致。
  - 事件分层采样器生效：teacher_items 4812、other_items 5808；事件桶 SELECT 4484、FLOOR_TRANSITION 4460、OTHER 328、OPEN/PICK/PLACE 0（该 fork 教师数据以电梯跨层为主，符合预期）。
  - 新 BC 指标已产生：`bc/loss`≈4.04、`bc/class_accuracy`≈0.103、`bc/target_entropy`≈3.83、`bc/teacher_count`=126、`bc/valid_teacher_fraction`=1.0。
  - GPU 分工确认：learner=GPU0，2 worker=GPU1（offset=1），Qwen 服务未受影响。

## 运行参数（当前在跑）

- `C3_TARGET_STEPS=20000`（累计），λ_bc=0.03，teacher 采样比例 0.5，save_every=500，min_new_updates=60，seed=20260915，envs=2。
- 日志：`/home/aslam/c3/outputs/c3-explore-6000-bc003-20260920/console_20260920.log`

## 扩容实验与最终运行形态（2026-09-20 19:10）

- 8 worker 单跑实测 0.27 步/秒，**比 2 worker 还慢**：采集是 `batched_send_then_receive` 同步屏障，每轮耗时=最慢 worker，回合重置（场景重载 30-60s）与长电梯段形成重尾，worker 越多屏障越吃亏。纯加 worker 无效。
- 改为**两个独立 run 并行**（独立屏障，吞吐近似相加；也正好凑成多种子实验臂）：
  - A `c3-6000-bc003-a-20260920`：λ_bc=0.03，seed 20260915，3 worker；learner→GPU0，worker→GPU1。
  - B `c3-6000-bc003-b-20260920`：λ_bc=0.03，**seed 20260916**，3 worker；`CUDA_VISIBLE_DEVICES=1` 把 learner 钉到物理 GPU1，worker `--worker-gpu-offset 0`（可见设备命名空间内为 0=物理 GPU1；offset 1 会报 `worker GPU range [1, 2) exceeds 1 visible devices`）。
  - 两 run 均从原始 6000 包重新复制 ckpt/replay（原包 chunks 未动，SHA256SUMS 校验仅 integration.json 因 relocate 改写路径而不同）。
  - 均恢复成功（Found/Loaded checkpoint，从 6000 步继续），GPU0≈16.7GB、GPU1≈21.8GB（Qwen 未动）。
- 稳态合计 ≈0.3-0.45 环境步/秒（每 run 0.1-0.25），约为单跑的 2 倍；每 run 14k 步预计 15-26h，每 500 步存档可供后续实验分叉。
- 单 worker 段延迟 ~10-25s 且机器 64 核负载仅 ~5，瓶颈在屏障等待而非 CPU；加线程无意义（规划为单线程）。
- 已废弃：`c3-explore-6000-bc003-20260920`（2worker 初验，进度 6400）、`c3-explore-6000-bc003-e8-20260920`（8worker 验证后弃用），目录留档未再写。

## 关停 Qwen 后扩容至四跑（2026-09-20 20:39）

- 用户指示关停 Qwen 服务（PID 386028，`transformers serve Qwen3.5-9B --port 8011`，已 SIGTERM）。显存释放后两卡各空出 ~10/13.5GB。
- 新增 C、D 两条 run（均从原始 6000 包复制，原包 chunks 未动）：
  - C `c3-6000-bc003-c-20260920`：λ_bc=0.03，seed 20260917，3 worker；learner→GPU0，worker→GPU1。
  - D `c3-6000-bc01-d-20260920`：**λ_bc=0.1**（新代码默认值，与 0.03 形成梯度量级对照），seed 20260918，3 worker；`CUDA_VISIBLE_DEVICES=1` learner→GPU1，worker offset 0→物理 GPU1。
- 20:39 状态：A 7110、B 6990、C 6150、D 6030 步，全部正常训练；GPU 13.0/13.5GB，CPU 负载 ~9/64。
- 实验矩阵：λ_bc=0.03 × seeds{15,16,17}（A/B/C）+ λ_bc=0.1 × seed{18}（D），各目标累计 20000 步、每 500 步存档。
- Qwen 重启命令：`cd /home/aslam/llm_serve && hf_venv/bin/transformers serve Qwen3.5-9B --device auto --dtype float16 --attn-implementation sdpa --reasoning off --host 0.0.0.0 --port 8011`。

## 监控基础设施（2026-09-21 10:30 加）

- TensorBoard：`/home/aslam/c3/outputs/tb/`（独立 venv `/home/aslam/c3/tb-venv`），服务 `tensorboard --logdir .../tb --host 0.0.0.0 --port 6006`；`/home/aslam/c3/outputs/sync_tb_events.py` 把各 run 的 training_metrics.jsonl 全量重写为 event 文件（巡检时刷新）。
- 诊断图：`plot_training_curves.py`（主曲线）+ `plot_rl_diagnostics.py`（八联：梯度/twohot头/策略/归一化/值跟踪/想象利用/世界模型/想象有效性）。
- 诊断结论（截至 ~12000 步）：无 NaN/爆炸；双重归一化未稀释奖励（adv_mag/std≈2.3-3，ret_rate 0.6-0.7，val/slowval 持续跟踪回报）；想象 15 步被充分利用（weight 0.69、con 0.96、invalid_action_rate=0）。

## 标准 fork SOP（自主续训/新臂时用）

1. `FORK=/home/aslam/c3/outputs/<新名>`；`mkdir -p $FORK`；从**源 run**复制 `ckpt/`、`replay/`、`config.yaml`（源 run 的 ckpt 只留最新存档）。
2. 编辑 `$FORK/config.yaml`：`logdir` 改为新目录；按需改 `agent.teacher_bc_scale`（新代码合法域：0 或 ≥1e-4）、`run.envs`、`seed`、`agent.imag_length` 等。
3. **不要**复制 `integration.json`/`runtime.json`/`training_metrics.jsonl`（新合同由训练器重新生成，避免严格合同冲突）。
4. 启动环境（以 A 布局为例，B/D/E 布局见上文）：`PATH` 去波浪号、`C3_CONDA_COMMAND=conda`、`LD_LIBRARY_PATH` 前置 c3-habitat/lib、`C3_DATA=/home/aslam/c3/data/c3-explore-data-v1`、`C3_ROOT=/home/aslam/RSI-Dreamer`、`C3_LEARNER_PYTHON=/home/aslam/anaconda3/envs/c3-dreamer/bin/python`、`C3_WORKER_PYTHON=/home/aslam/c3/bin/c3-habitat-python`、`C3_WORKER_SPEC=$C3_DATA/runtime/train_spec.json`、`C3_FROZEN_HOLDOUT=$C3_DATA/runtime/frozen_evaluation`、`C3_BC_RUN=$FORK`、`C3_TARGET_STEPS`（累计）、`C3_MIN_TEACHER_ROWS_PER_UPDATE`（scale>0 时 ≥1，scale=0 时 0）、`C3_MIN_NEW_UPDATES=60`、`C3_SAVE_EVERY=500`、`C3_NONDETERMINISTIC_GPU=1`、`C3_ENVS`、`C3_WORKER_GPU_OFFSET`；learner 钉 GPU1 时 `CUDA_VISIBLE_DEVICES=1` 且 offset 0。
   `nohup bash /home/aslam/RSI-Dreamer/deploy/dreamer/run_teacher_bc_short.sh > $FORK/console_<日期>.log 2>&1 &`
5. 验证：日志出现 `Found existing checkpoint`+`Loaded checkpoint`、步数从源存档继续、runtime.json 的 teacher_bc/sampler 与预期一致。
6. 红线：不动原始包 `c3-explore-resume-6000-20260917`；不拉 Qwen；新臂名带日期与配置缩写。

## 待完成

- 各 run 达 20000 后按 SOP 开 λ_bc=0 退火续训臂（README 规定的"热身后退火到近零"阶段），目标累计 30000。

## E 臂与巡检升级（2026-09-21 11:15）

- 用户授权自主监控/调整/续训。巡检加密为每小时一次（cron 23 * * * *），含自动重启、跑完自动开 λ_bc=0 退火臂、TB/曲线刷新。
- 新增 E `c3-6000-bc003-imag20-e-20260921`：**imag_length=20**（其余与 A 相同：λ=0.03、seed 20260915、envs=3），与 A 构成想象深度对照。已验证从 6000 恢复，integration.json 记录 imag_length=20。
- 三张监控产物已覆盖 E：training_curves_latest.png、rl_diagnostics_latest.png、TensorBoard（E_imag20_seed15）。
- 资源：GPU0 15.3GB（A/C/E 三 learner），GPU1 18.1GB（B/D learner + 15 worker）。

## 目标改为 100k（2026-09-21 11:45）

- 用户指示：主力训练至少 100,000 步跑满，明天要结果，25 号前留给对比/消融实验。
- 已确认 `required_replay_items=batch_size*replay_length=264` 与步数无关 → 原地续训改 `--steps` 不触发合同冲突。
- 五条臂全部原地重启为 `C3_TARGET_STEPS=100000`（复用各自 fork 目录与 console 日志，loaded=2 验证恢复）：A 12480 / B 12390 / C 11310 / D 11640 / E 6090 起步。
- 新增运维工具 `/home/aslam/c3/outputs/relaunch_run.sh <fork> <目标步数> <cvd|-> <offset>`（teacher scale 自动从 fork config 读取；巡检自动重启也走它）。
- 巡检 cron 更新：100k 目标、汇报侧重 loss/value 系指标、到达 100000 自动开 λ_bc=0 退火臂（目标 130000）并做冻结开环评估（显存 >20GB 时跳过等下轮）。
- 冻结开环评估已手动启动：基线 6000 包 + A 臂当前存档（GPU1），输出 `eval_baseline6000_20260921` / `eval_runA_20260921`。

## 吞吐瓶颈定位与重平衡（2026-09-21 12:40）

- 现象：五臂齐开后单臂速度跌到 ~0.08-0.1 步/秒，且反复出现 35-60s 全员停摆。
- 定位：worker 生涯 CPU 仅 ~11%、learner ~0%、GPU util ~0%、64 核负载 ~9 → 非资源瓶颈；wchan 采样发现停摆时 ~10 个 worker 卡 `sock_alloc_send_pskb`（管道背压）、5 个卡 `down`/`rwsem_down_w`（NVIDIA 内核驱动信号量等待），learner 全部 `do_sys_poll`。
- **根因：布局失误——A/C/E worker（offset 1）+ B/D worker（CVD=1 内 offset 0）共 15 个 EGL/CUDA 上下文全挤在 GPU1，GPU0 零 worker；GPU 内核态通道序列化造成跨进程连锁停摆。**
- 处置：A/C/E 的 integration.json 直接改 `worker_gpu_offset: 0`、`workers[*].kwargs.gpu_device_id: 0`（手工对齐新合同；不用 relocate——它会把 training_set/ReplicaCAD_dataset 路径改坏导致合同失配），重启后 GPU0=3 learner+9 worker、GPU1=2 learner+6 worker。
- 效果：停摆消失，worker 常态进入运行态，A 臂 0.2 步/秒（2×），全集群合计 ~0.7 步/秒。GPU0 21.8GB 接近预警线，巡检已加卡顿哨兵。
- **重启参数永久变更**：A/C/E 为 `relaunch_run.sh <fork> 100000 - 0`，B/D 为 `relaunch_run.sh <fork> 100000 1 0`（巡检 cron 已同步）。

## 时间账与交付策略（2026-09-21 12:40）

- 单臂 0.1-0.2 步/秒（同步屏障协议上限），100k/臂 ≈ 6-10 天，25 号前不可达；用户确认最多 2 天出结果。
- 策略：主力五臂持续跑（预计 23 号晚 A≈50k、B/D≈30k、C/E≈26-30k）；对比/消融结论靠滚动冻结开环评估（基线 6000 vs A 臂 12k 存档已证：candidatevalid +21%、graphmask F1 +80%）。

## 对比/消融实验部署（2026-09-21 13:40）

依据桌面 `RSI-Experiment-main` 资料包（comparison_matrix.md + 团队截图）：核心消融固定四项（记忆/异构图/教师训练/自适应训练），RSSM 不拆；外部算法对比（Greedy/Frontier、HeteroMRTA-REINFORCE、ALIS-WC-PPO、Joint-MAPPO/HAPPO）另列表；SAM3.1 仅作感知替换消融（要用时从 ModelScope 下载）。

### 消融覆盖矩阵

| 消融项 | 状态 | 对应 run/产物 |
|---|---|---|
| 教师训练-Teacher Replay+BC | ✅ 在跑 | A/B/C（λ=0.03 三种子）、D（λ=0.1） |
| 教师训练-Teacher Replay Only | ✅ 在跑 | F `c3-6000-noteacher-replayonly-f-20260921`（λ=0、均匀采样、teacher 行仍在 replay、seed 20260919、envs=2，learner+worker→GPU1） |
| 教师训练-No Teacher（严格） | ⏳ 需 replay 手术剔除 4844 teacher 行（fork 为混合 replay，脚本禁止二次 fork，需手工 chunk 级剔除，风险高，排到 22 号） |
| 教师训练-BC 热身后退火 | ✅ 计划内 | 任一臂到 100k 自动开 λ=0 退火臂（cron 已配） |
| 自适应训练-完整版（curriculum+稀有事件+教师序列采样） | ✅ 在跑 | A/B/C/D 本身 |
| 自适应训练-对照版（固定场景+均匀 Replay+固定比例） | ⏳ 与 F 高度重叠（均匀采样已在 F），固定场景需改 worker spec（scene_schedule_ids 单场景化）→ 新臂 G，22 号开 |
| 记忆消融（去 32 步历史+已走拓扑） | ⏳ 需代码改动：观测构建处将历史/拓扑通道置零（保维度→可复用 6000 权重），预计半天开发+验证 |
| 异构图消融（MLP/同质池化替换关系图） | ⏳ 需代码改动：替换图编码器，权重不可复用→从零训，约 1 天开发 |
| imag_length 20（附加稳健性，非官方四项） | ✅ 在跑 | E |

### 外部算法对比（contrast）

| 基线 | 状态 | 说明 |
|---|---|---|
| Greedy/Frontier（规则） | ✅ 在跑 | `evaluate_c3_policy.py --method priority`（agent=None 纯规则选计划），10 冻结回合闭环，输出 `eval_rule_greedy_frozen_20260921` |
| 本方各臂 actor 闭环 | 🔜 排队 | 规则评估完成后按 A→B→C→D→E→F 逐个 `--method actor --action-selection greedy` |
| HeteroMRTA / ALIS-WC / HAPPO | ⏳ 需适配实现（各 1 天+），25 号前不现实，已在交付说明列为后续 |

### 指标口径（按资料包公平比较要求）

任务成功率、逐层覆盖率、门/电梯/抓放事件、决策段数、时间、碰撞、能耗、通信断连、非法动作率；训练侧辅以 candidatevalid accuracy、graphmask F1、reward MAE（开环）与 return（训练）。所有对比统一冻结 5 场景/10 回合、episode seed、64 候选计划与合法性 mask。

## PICK/PLACE 动作成功率审计（2026-09-21 14:10）

- 各臂执行回执统计（成功/失败）：PICK A 8/1、B 6/35、C 6/0、D 6/0；**PLACE A 6/118、B 4/92、C 4/54、D 4/70（成功率仅 4-7%）**；OPEN ~90%；PRESS_BUTTON 100%；E/F 尚早未轮到交互场景。
- 失败原因全部同为 `physical_interaction_route_body_clearance`（`c3_dreamerv3_habitat_env.py:1272`）：G1（唯一能操作，radius 0.36m、manip_reach 1.3m，见 agentic_skills.py ROBOT_PROFILES）接近放置目标时，路径点要求 `distance_to_closest_obstacle ≥ radius-0.01`，台面/柜体内的放置点几何上无法同时满足净空与可达半径 → 执行层失败，与策略选择无关。
- 叠加因素：6000 包教师 Replay 中 PICK/PLACE 事件为零（SELECT 4484/FLOOR_TRANSITION 4460/OPEN·PICK·PLACE 0），BC 对抓放无监督信号。
- 团队文档 `docs/C3_7K_FORMAL_EVALUATION_20260916.md` 已注意到"训练采样中 PLACE 低成功率"，但保留单回合成功路径（pick_cup→place_cup→cover 覆盖率 0.9531）证明链路可完成。
- 处置选项（改动执行器语义，影响公平比较口径，需用户决策）：①交互接近段放宽净空/按台面边缘量 reach；②接近路点吸附到可站立点；③场景侧放置点外移。实现后应开新对照臂而非改在跑的臂。

## G 臂（记忆消融）上线（2026-09-21 14:30）

- 开关实现：子任务完成（`Coding/20260921_135934/session.md` + `files/verify_memory_ablation.py`）——`memory_ablation`（默认 False，零差异逐字节验证通过；开启时 history 节点（槽位 164:260）与 traversed-topology 段（260:452）特征/mask 置零、相关边剔除，形状/dtype/容量不变 → 6000 权重可加载）。改动：`raw_graph.py` + `c3_dreamerv3_habitat_env.py`（make_env 透传），共 +20/-6 行；现有测试 18 passed。
- G `c3-6000-nomem-g-20260921`：λ=0.03、seed 20260915、envs=3，与 A **同种子同 λ 仅差记忆输入**，构成干净对照；spec 用 `train_spec_memory_ablation.json`（kwargs.memory_ablation=true，已写入 integration.json 合同）。从 6000 恢复验证通过。
- E（imag20）暂停留档让位（存档在 `c3-6000-bc003-imag20-e-20260921`，随时可按 SOP 恢复）。
- 现阵容：A/B/C/D/F/G 六臂；监控三件套与巡检 cron（id 01M319WPXC8T4VG40ZXFGN90AQ）已同步覆盖，巡检会重点对比 A vs G。
- relaunch_run.sh 增加可选第 5 参数（自定义 worker spec）；修复了无 teacher_bc_scale 键时被 set -e 杀死的问题。

## 教师 Replay 事件桶审计与补充采集（2026-09-21 15:05）

- 直接扫描 6000 包 replay 174 个 chunk（4740 条可用 teacher 行），按采样器同款事件分类：**GOTO 4320、SELECT 416、NONE 4；OPEN/PICK/PLACE 三桶均为 0**。
- 采样器语义是"非空桶均匀"（uniform_nonempty_event_then_uniform_item）——桶为空就无法被采样，不是采样器不均。根因：6000 包教师数据只来自电梯跨层采集（fork_origin.json: relative_crossfloor data_a/b）。
- 已启动补充采集（规则教师，`collect_c3_teacher.py`，以 6000 包 checkpoint 提取世界模型隐状态，CPU 侧）：T1 `teacher_apt0_open_20260921`（apt_0/开门，12 回合）+ T2 `teacher_cups_pickplace_20260921`（i5noydFURQK/抓放，12 回合），各约 3 小时。
- 已知风险：T2 的任务完成判据要求至少一回合 task_complete，而 PLACE 执行层成功率仅 ~5%，可能触发结尾的 RuntimeError——逐回合 manifest 已写盘，数据不丢。
- **汇合阻塞点（需用户决策）**：`prepare_c3_teacher_replay.py` 的来源校验拒绝把"已是混合 fork"的 6000 包当底座再建新 fork（设计如此：旧混合行无来源）。合法路径：①从原始机器取回原 5k 运行目录（iclr_8ec28ed_relative_stage5k）作底座；②用户批准后在文档记录的前提下绕过该校验（旧行有 teacher_mask 标记，技术上可追溯）。

## PLACE 修复：交互接近净空参数化（2026-09-21 15:55）

- 根因回顾：PLACE 失败 94-96% 全部命为 `physical_interaction_route_body_clearance`；navmesh 已按机身半径烘焙侵蚀，交互接近路径（来自 delivered 占据栅格）再被要求满足 radius-0.01（≈0.35m）净空，台面/柜体目标双重挤压下不可达。
- 改动（用户已指示"错了立刻改"）：`c3_dreamerv3_habitat_env.py` 的 `HabitatObservedProvider.__init__` 新增 `interaction_clearance_m`（默认 None = 原行为 radius-0.01，零差异），交互接近段两处净空检查改用该阈值（`try_step` 的 navmesh 守卫不变，物理安全仍由烘焙 navmesh 保证）。py_compile 通过；make_env 的 **kwargs 自动透传，worker spec 里加 `interaction_clearance_m` 即生效。
- 验证采集中：`teacher_cups_clearance005_20260921`（i5noydFURQK，clearance=0.05，12 回合，~3h），完成后对比 PLACE 成功/失败（基线 4-7%）。若显著改善，再评估 0.10/0.15 梯度与对 OPEN/覆盖的副作用，然后决定是否并入新 fork 的训练臂。
- 注意：改动只影响新启动的进程；在跑六臂仍是旧二进制语义（内存中旧代码），数据可比性不受污染。
## 晚间评估链与修复验证（2026-09-21 19:40）

- **F 修复确认**：训练批次键过滤修复后 updates 155→161 正常训练（`train_c3_dreamerv3_official.py` update() 中过滤到 agent.spaces∪{seed}，对 BC 开启臂零影响）。
- **G 两次 OOM**（CUDA graph 实例化 RESOURCE_EXHAUSTED，GPU0 三 learner 尖峰）：均已重启自愈；其 6500 存档的 latest 指针因崩溃未更新，将在下次保存自动修正。
- **A 臂闭环冻结评估（actor greedy, 10 回合）：总计 90%、覆盖 0.975**——电梯 100%/0.993、apt 100%/0.992、v3 100%/0.981，cups 50%（1/2，pick_place_cup 变体失败=净空 bug）。对比规则 baseline 100%/0.982，差距仅 cups。
- **净空修复验证**：`teacher_cups_clearance005_20260921`（12 回合）PICK 6/6 + PLACE 6/6 全成功零失败，旧环境 PICK 4/42 → 修复确凿。
- **修复版评估已启动**：冻结合同把 worker_spec_sha256 绑死在数据集 manifest 上，直接换 spec 会被 fail-closed。按 schema 的 provenance 机制建派生数据集 `runtime/frozen_evaluation_clearance005`（episode npz 软链不变、source_frozen_sha256 链回原哈希、frozen_sha256 重算），`eval_actorA_clearance005_20260921` 跑 A 臂闭环，预期 cups 不再卡壳。
- 开环评估批次注意：B/C 曾因输出目录命名撞车（`${R%%-*}`），B 已补考；开环全表：A/B/C/D 全部大幅超基线（B 最强 0.947/0.973/0.476），λ=0.1(D) 不优于 0.03。F/G 当时还没新存档，待 6500 后补测。
- 分场景汇总工具：`/home/aslam/c3/outputs/summarize_closedloop.py`。
