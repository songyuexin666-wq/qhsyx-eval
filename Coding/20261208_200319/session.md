# Coding 会话 20261208_200319

- 开始时间：2026-12-08 20:03:19 CST
- 工作说明：定向采集 A/B——多步交互 binding 与三通道跨越帧监督验证
- 仓库：`/home/aslam/sunrh/lift-v2`
- 分支：`feat/ruihong-lift-nsr`
- 基线提交：`2d2cf26`；工作区保留 165429 的 v3 证据交付改动
- 范围：只新增 spec、诊断脚本和采集输出；未改功能代码、未训练、未提交、未推送

## A：现有 spec + 远出生点

| spec | 出生点 / 门观测半径 | 边界 | 采集器指标 | 跨帧监督（烟测） |
| --- | --- | --- | --- | --- |
| `door_far_spec.json` | z=0.6（约 2.6m）/ 3.0m | 5 | reachable 6 负；interactable 3 known；readiness=go | reachable 15 正/0 负；interactable 0；task_ready 54；125 单元中 9 跃迁 |
| `door_far2_spec.json` | z=1.8（约 3.8m）/ 5.0m | 7 | reachable 39 负；interactable 3 known；readiness=go | 门 binding 仍只在第 2 步出现（interactable 已 true） |

结论：远出生点能产生 per-frame 的 reachable 负例，但实体 context key 仍不跨帧，门 binding 仍只在交互步出现。

## B：任务变体与更远出生点

| spec | 变化 | 边界 | 结果 |
| --- | --- | --- | --- |
| `door_openonly_spec.json` | 去掉覆盖率任务，只留开门→门后巡检 | 9 | 门 binding 仍只在第 1 步出现；后续全是 task-goal；不产生多步 interactable |
| `door_far3_spec.json` | 出生点 z=3.0（约 5m），门观测半径 12m | 6–7 | 门 binding 在 step1–2 保持同一 key；门后 `behind_door` 在 step5–6 保持同一 key；部分 frontier key 跨帧重复 |
| `door_far4_spec.json` | far3 + `segment_ticks=20`（原 60），13 段 | 13 | interactable 33 known（11 正/22 负），reachable 101 负；未执行 OPEN（HOLD 25）；待翻转统计 |

### far3 三个种子的跨帧监督（`smoke_condition_effect_head.py`）

| seed | pairs | reachable 正/负 | interactable 正/负 | task_ready 正/负 | 监督单元 | 跃迁单元 | 梯度/掩码检查 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 20261212 | 6 | 16 / 22 | 1 / 2 | 66 / 18 | 125 | 8 | 全过 |
| 20261213 | 6 | 41 / 15 | 5 / 10 | 102 / 18 | 191 | 4 | 全过 |
| 20261214 | 5 | 18 / 3 | 0 / 0 | 51 / 18 | 90 | 14 | 全过 |

- 三个种子都出现了 reachable 负例进入相邻帧监督；两个种子出现 interactable 跨帧监督。
- 所有掩码/梯度检查通过：非监督标签扰动不改变 loss/梯度，未引用嵌入行梯度为 0，数值下降有限。

### 真实翻转统计（`changes_by_channel`，仅统计前后帧都 known 的配对单元）

| seed | reachable known / 0→1 / 1→0 | interactable known / 0→1 / 1→0 | task_ready known / 0→1 / 1→0 |
| --- | --- | --- | --- |
| 20261212 | 36 / 0 / 2 | 3 / 0 / 0 | 84 / 3 / 3 |
| 20261213 | 50 / 0 / 4 | 15 / 0 / 0 | 120 / 0 / 0 |
| 20261214 | 17 / 3 / 2 | 0 / 0 / 0 | 69 / 3 / 6 |

结论：

- **reachable**：有真实翻转，包括 20261214 的 3 次 0→1；但更多是 1→0（任务完成/路线失效）。
- **interactable**：三个种子全部 0 次翻转，只有稳定值。门 binding 第一次出现时机器人已在交互距离内，仍然采不到 unknown/false→true。
- **task_ready**：20261212、20261214 有真实翻转，是当前最可靠的解锁信号。

### far4（segment_ticks=20）最终结果

- 门 binding 的 key `1308c2e22a` 从 step2 一直稳定到 step12（11 个相邻帧），但 `interactable` 始终是 `+1/-2`，**0 次翻转**。
- 采集执行技能只有 `ASSIGN_FRONTIER` 和 `HOLD`，**没有执行 OPEN**；门一直没有被打开。
- 翻转统计：reachable known 105 / 0→1 0 / 1→0 3；interactable known 30 / 0 / 0；task_ready known 243 / 0 / 0。
- 结论：缩短段时长能让 binding 跨更多帧，但当前教师策略不会在门 binding 可用时执行 OPEN，因此既没有成功回执，也没有 interactable 或 task_ready 翻转。

## 最终判断

- **A（多跑种子）**：只能补 per-frame reachable 负例，补不出跨帧交互。
- **B-lite（改 spec：远出生点、大观测半径）**：far3 成功让三通道进入相邻帧监督，并产生 reachable 真实翻转；这是目前最有用的配置。
- **B-full（只改任务列表/段时长）**：binding 能稳定，但教师不执行交互，仍然没有 interactable 翻转。
- **interactable unknown/false→true 的根因是编译/策略时序**：binding 在门 track 确认时才创建，而确认时机器人已在交互距离内；要补这个跃迁，需要改采集策略（强制在远处确认后先接近再 OPEN）或改编译器创建 binding 的时机，属于功能性改动，不能靠继续加种子解决。

## 关键结论

- A 的“多跑种子”不足以让交互 binding 跨帧；B 的“只改任务列表”也不够，因为 binding 由“已确认语义 track + 活跃查询”生成，感知确认时机器人往往已经走近。
- far3 的“远出生点 + 大观测半径”是目前唯一稳定产出三通道跨帧监督的配置；门 binding 和门后 binding 都能跨相邻帧。
- 该配置仍是原 Dev 场景、原任务、原技能，只改初始位姿和感知半径，属于合法的 Dev 变体；需在报告中明确记录。

## C1a 实现：语义门闸路线准入

- 新模块：`graph_scorer/graph_scorer/c3/planning/closed_door_gate.py`
  - 三态门闸：`True=已知关闭且路线穿门`、`False=无关闭门阻挡`、`None=穿门但门状态未知`。
  - 路线 waypoint 是地图平面 `(x,z)`；门闸 `gate_axis` 的 `x/z` 映射到 0/1，`y` 轴门无法从平面评估，返回 unknown。
  - **目标就是门本身的 binding 跳过门闸**（开门/关门/按门铃必须先能到达门），只拦“穿门到另一侧”的路线。
- 最小接线（三处）：
  - `c3_dreamerv3_habitat_env.py`：用 `GateAwareRouteFactsBuilder`，传入 `door_targets=lambda: self.skills.targets.values()`。
  - `feasibility_delivery.py`：仅对非空路线添加 `route/<robot>/<binding>/closed_door_clear` Fact，来源 `RULE`，scope `route_admission`，证据 `obs_sha`。
  - `feasibility_adapter.py`：`_reachable` 消费该 Fact；已知关闭 → `known_false`，未知 → 不写 Fact、保持 `unknown_value`。
- 新增测试：`Coding/20261208_200319/test_closed_door_gate.py`，19 项本地通过（含门关/门开/未知/不穿门/多门/开门 approach 不拦/来源与 EvidenceBook 检查）。
- 改动前已保存：服务器 `Coding/20261208_200319/v3_checkpoint_pre_c1a.patch`，三个待改文件备份在 `Coding/20261208_200319/backup_pre_c1a/`。
- 当前状态：服务器接线已完成；未提交、未推送。

### C1a 真实数据验证（far3 seed 20261216，干净复采）

- M2 回归：服务器 56 项全部通过（当前测试集比原 46 项多出的检查也在内）。
- 采集：7 个边界，reachable 35 负、interactable 3 known、task_ready 273 known，`training_readiness=go`。
- 门闸事实：
  - step0：blocked 0 / clear 30；
  - **step1：blocked 6 / clear 18**，6 个 blocked 都对应 `reachable=known_false`、`reason=explicit_blocker`，是 2 个门后 frontier 目标 × 3 个机器人；
  - step2 起 blocked 0（门已开或路线变化）。
- 门闸归因（匹配到的相邻帧单元）：`gate_before_blocked=0`、`zero_to_one_gate_unlock=0`。也就是说，烟测里的 5 次 reachable 0→1 不是门闸造成的，而是其他路线变化；门后 frontier 的 context key 是临时的，没有进入 `TransitionSupervision`。
- 结论：**C1a 的路由准入逻辑在真实数据中生效**（门关时穿门路线确实变成 `reachable=false`），但要把这个 false→true 变成跨帧监督，需要门后目标在门关时就拥有稳定 binding；这是任务变体/编译器时序问题，不是门闸逻辑问题。

## A 实现：任务声明静态目标（门后稳定 binding）

- 新模块：`graph_scorer/graph_scorer/c3/world_state/mission_static_goal.py`
  - 从 `skill_targets`（任务输入）读取目标位姿，为 mission subtask 的 `target` 创建 `StaticGoalRefV3(source_kind=mission_prior, provider_kind=static_hint)`。
  - binding 的 `conflict_key=static_hint:<target>`，`kind=static_goal`，位姿固定，因此 context key 跨帧稳定。
- 最小接线：
  - `bindings.py` / `snapshot.py` / `decision.py`：透传 `static_hints`；
  - `c3_dreamerv3_habitat_env.py`：把 `self.skill_target_specs` 作为 `static_hints` 传入；
  - `feasibility_delivery.py`：为 static hint 写 `declared_target_identity` 与空参数 Fact；
  - `feasibility_adapter.py`：static hint 的 identity 从 `COMPILER/declared_target_identity` 读取。
- 测试：`test_mission_static_goal.py` 5 项、门闸 19 项、M2 回归 56 项，服务器全部通过。

### 首轮采集（far3 + `inspect_behind_door.target = track:apt_5:behind_door`，seed 20261217）

- 9 个边界，reachable 153 负、task_ready 387 known，`training_readiness=go`。
- `track:apt_5:behind_door` 的 context key `a339890d02` 从 step0 稳定到 step8。
- reachable 变化：step0/1 `+3/-0` → **step2 `+0/-3`（门关，门闸生效）** → step3/4 `+1/-2`（门开，部分解锁）→ step5-8 `+0/-2`。
- task_ready：step0/1 `+0/-3` → step3 起 `+3/-0`（下游任务解锁）。
- 烟测：`gate_before_blocked=5`、`blocked_cell_label_false=5`、**`zero_to_one=1`、`zero_to_one_gate_unlock=1`**、task_ready `6 zero→one / 3 one→zero`。

**结论：A 首次产生了门闸导致的跨帧 `reachable false→true` 配对**，且稳定 binding 存在 9 帧。

### per-robot 诊断（seed 20261217，原静态目标 z=-4.1）

- step2：g1 / go2 / wheeled 全部 `known_false`，失败检查都是 `closed_door_clear=false`（门闸）。
- step3（门开后）：g1 `known_true`，`closed_door_clear=true`；go2 / wheeled 仍是 `known_false`，但失败检查变成 **`observed_blockage_clear=false`**——这是另一个几何路线阻断证书，不是门闸。
- 结论：A 的门闸因果链成立（g1 的 `reachable false→true`）；“轮式车穿门解锁”还受第二个几何瓶颈限制，白盒归因能准确指出它。

### 近目标变体（z=-3.0，seed 20261218/19/20）

- 4–5 个边界，OPEN 执行得很早，`gate_before_blocked=0`，没有“门关时路线被门闸拦住”的帧，因此没有 gate unlock。
- 原因：近目标让教师更早执行 OPEN，门在静态目标路线评估前就开了；不是门闸失效。
- 要拿轮式 0→1，需要选一个“门开后轮式可通行”的下游目标/路线，并保证门在至少一帧内是关的；这是任务/场景设计，不是门闸代码问题。

### 延迟开门 / 强制开门尝试（seed 20261221/20261222）

- 新增采集器 `--delay-open-steps` 与 `--force-open-at-step`（仅用于定向采集，不改变环境/模型）。
- seed 20261221（delay=3）：没有执行 OPEN；门状态只是感知噪声在跳；wheeled 出现 gate 0→1/1→0，但不是“G1 开门”因果链。
- seed 20261222（delay=3 + force OPEN at 3）：门从第 0 步起就是开的，没有 blocked 帧；wheeled 在 step5+ 仍被 `observed_blockage_clear` 挡住，仍无 wheeled 解锁。
- 结论：apt_5 的该门/路线组合上，轮式专属解锁不稳定；继续调时序收益低。A 的核心结果（g1 门闸 0→1 + 白盒第二瓶颈）保留，转入 C。

## C 实现：持久条件辅助 effect head（独立模块）

- 新模块：`graph_scorer/graph_scorer/c3/world_model/persistent_effect_head.py`
  - `PersistentEffectBatch` + `build_targets(records)`：从相邻 `persistent_*.json` 构造同一 key 的 t→t+1 目标；缺失 key 不监督，未知/非 bool 拒绝。
  - `class_balance`：按 condition 类型做正负类平衡。
  - `init_params` / `forward` / `masked_focal_bce`：输入 `z_t`、动作语义嵌入、当前条件，输出下一条件 logit；掩码 Focal BCE。
- 测试：`test_persistent_effect_head.py` 11 项，服务器 c3-dreamer 全部通过（目标构造、缺失 key、条件/类型不匹配、非 bool、类平衡、梯度、掩码忽略、未用实体零梯度、30 步下降）。
- 真实数据复算：`outputs/nsr_evidence_165429/final` 五个场景共 **180 对 / 24 次变化**，与已有烟测完全一致；分场景 cups 64/4、door 36/7、elevator 72/11、sc2 4/1、sc3 4/1。

### 训练 replay 编码（C 的数据接口）

- 新模块：`graph_scorer/graph_scorer/c3/world_model/persistent_effect_replay.py`
  - 固定容量 `CAPACITY=64`，把每个决策边界的持久条件打包成 replay 观测 key：
    `persistent_condition / kind / entity / current / target / mask`；
  - 有效行在前、padding 全零且 mask=False；shape/dtype/索引范围 fail-closed 校验；
  - `encode_by_step(records)` 按 `step` 分组，供 replay 训练 batch 对齐；
  - `replay_observation_spec()` 输出观测 shape/dtype。
- 测试：`test_persistent_effect_replay.py` 10 项，服务器通过。
- 真实数据容量检查：每步最大行数 cups 16、door 16、elevator 24、sc2 4、sc3 4，均 ≤ 64；所有 block 通过校验。
- 当前 C 合计：head 11 项 + replay 10 项，共 21 项服务器单测全绿；未启动训练。

### 接世界模型的接口（待实现）

- `z_t`：`c3_dreamerv3_graph_agent.py` 的 `SemanticActionRSSM` 输出的 `feat['deter']` + `feat['stoch']`。
- `φ(a_t)`：replay 的 `prevact` / 执行计划语义嵌入；模块的 `d_action` 对齐技能/实体嵌入维度。
- 目标：同一 persistent key 在 t+1 的真实观测值；只在 key 同时存在时监督。
- 数据入口：需要在训练 replay 的 observation 中增加持久条件目标（或按 episode/step 的 sidecar 对齐）；采集器已经写 `persistent_*.json`，但 Dreamer replay 目前没有这些字段。
- 损失：在 `GraphAgent.loss` 中加入 `λ_persist * L_persist`，与 `L_total` 的其它项并列；建议先做接口/单测，再打开训练。

## M2 条件-效应 head（独立模块）

- 新模块：`graph_scorer/graph_scorer/c3/world_model/condition_effect_head.py`
  - 目标构造直接复用 `TransitionSupervision` 的 `known & applicable & applicability_known` 掩码；
  - 主 head 预测下一帧条件，Δp head 预测条件变化；Class-Balanced Focal BCE（γ=2），跃迁单元 4× 加权；
  - 未知/未监督单元严格不参与；单类通道的 alpha 用 0.5，避免把 loss 清零。
- 测试：`test_condition_effect_head.py` 10 项，服务器通过（目标构造、未知排除、非法 target、类平衡、主/Δp 梯度、掩码忽略、未用实体零梯度、30 步下降、实体置换等变）。
- 真实 Dev 证据复算：`outputs/nsr_evidence_165429/final` 共 **156 个监督单元 / 27 个跃迁**；分通道 reachable 33、interactable **0**、task_ready 123（door 36、elevator 42、cups 78）。
- 数据缺口：interactable 在相邻帧监督里仍为 0；M2 head 目前只能有效学习 reachable/task_ready，interactable 需要更多多步交互数据或稳定 binding。
- 当前状态：独立模块与测试，未接入 `c3_dreamerv3_graph_agent.py`，未训练；下一步是 Ninjax head + `L_cond`（默认 0）+ shape/梯度烟测，再处理 replay 目标与解码器瘦身/540 回归。

### 综合验收（20261208 晚）

- 单测：门闸 19、静态目标 5、条件-效应 10、持久 head 11、replay 10、条件契约 56，共 **111 项全部通过**。
- 真实数据目标复算：165429 为 156 单元/27 跃迁；静态目标运行 258/16；门闸运行 131/17。
- 目标里已包含门闸因果链：
  - 静态目标运行 step1：`track:apt_5:behind_door` 三个机器人 reachable `1→0`（门关）；
  - step2：g1 reachable `0→1`（门开），三个机器人 task_ready `0→1`；
  - 门闸运行 step1：6 个 `closed_door_clear=false` 对应 6 个 `known_false`。
- 仍存在：interactable 在跨帧监督中为 0；静态目标位姿尚未进入 compiler receipt 的显式 Fact（来源链待补）；新增事实的 schema/版本 fail-closed 策略待定。
- 结论：模块/数据层效果已达到可开始下一步的程度；下一步是 `c3_dreamerv3_graph_agent.py` 的 Ninjax head + `L_cond` 烟测，以及 replay 的 `[E,R,10,3]` 目标接入。

## Replay-only 探针（条件目标进入训练数据的第一小步）

- 新模块：`graph_scorer/graph_scorer/c3/world_model/condition_effect_probe.py`
  - `condition_target`：`[16,4,10,3]` float32；
  - `condition_mask`：同 shape bool；
  - 仅作为 Replay 扩展字段，不进入 `obs_space`。
- `GraphAgent.ext_space` 增加开关 `condition_effect_probe`（默认 False）：
  - 打开时只追加上述两个 replay-only key；
  - 不进入 GraphEncoder、Set-Actor、RSSM 的输入。
- 验证：`test_condition_effect_probe.py` 4 项通过（shape/dtype、与 obs/act 不相交、dummy 数据、Dreamer Replay 存取往返）。
- 当前状态：探针代码未提交；下一步是短 rollout 写入 dummy 目标，再替换为真实 `[E,R,10,3]` 目标，最后接 Ninjax 条件-效应 head 和 `L_cond=0` 烟测。

### 训练数据行注入 hook

- `condition_effect_probe.inject_probe_row(row)`：复制 transition 并追加 dummy `condition_target/mask`，已有目标时拒绝覆盖。
- `train_c3_dreamerv3_official.py` 增加 `--condition-effect-probe`（默认关闭）：
  - `add_replay` 在开关打开时注入 dummy 字段；
  - agent 配置同步设置 `condition_effect_probe=True`，使 `ext_space` 声明对应 replay-only space；
  - 不改变 `obs_space`、GraphEncoder、Set-Actor、RSSM。
- 验证：探针 5 项单测通过；训练脚本 `py_compile` 通过。
- 当前未提交；下一步是短 rollout 实际写入/采样，再替换为真实 `[E,R,10,3]` 目标。

## 同源条件目标接入 env/replay（两段式烟测）

- 新模块：`condition_effect_targets.py`
  - `CONDITION_SHAPE=(32,4,10,3)`；把 `TransitionSupervision.labels/mask` pad 到固定形状；
  - 超出容量直接报错，不静默截断。
- `ObservedPlanEnv` 增加默认关闭的 `condition_effect_targets`：
  - 在同一决策边界调用 `delivered_condition_frame` + `tensorize_frame` + `transition_supervision`；
  - 第一个观测写零目标/零 mask，后续写 t→t+1 的真实目标；
  - 不进入 `obs_space`，只作为 replay-only 字段。
- fixture `make_env` 支持该开关；两段式烟测：
  - c3-habitat 跑 5 步 fixture，`condition_target/mask` 形状 `[32,4,10,3]`，mask_sum=3；
  - 保存 rows 后在 c3-dreamer 写入 Dreamer Replay，采样形状 `[1,4,32,4,10,3]`，key 完整。
- 环境说明：c3-habitat 有 torch/yaml，c3-dreamer 有 portal/cloudpickle/elements；因此烟测拆成两段，避免跨 Python 3.10/3.11 导入。
- 当前未提交；下一步是把训练 spec/CLI 切到真实 `condition_effect_targets`（而不是 dummy），再接 Ninjax 条件-效应 head + `L_cond=0`。

## 训练真实目标接线

- `c3_dreamerv3_habitat_env.make_env` 增加 `condition_effect_targets`，只传给 `ObservedPlanEnv`，不污染 provider。
- `train_c3_dreamerv3_official.py` 增加 `--condition-effect-targets`：
  - 写入 worker spec kwargs，让 env 在同一决策边界生成真实目标；
  - 设置 agent `condition_effect_probe=True` 以声明 replay-only ext_space；
  - `add_replay` 在真实模式下检查 `condition_target/mask`，缺失直接 fail-closed；dummy 模式只在 row 缺字段时注入。
- 验证：env/trainer `py_compile` 通过；探针 5 项单测通过；CLI 帮助可见 `--condition-effect-targets`。
- 当前未提交；下一步是 `GraphAgent` 的 Ninjax 条件-效应 head + `L_cond=0` 的 shape/梯度烟测。

## Ninjax 条件-效应 head 接入

- 新模块：`condition_effect_ninjax.py`
  - `ConditionEffectHead(nj.Module)`：RSSM `deter+stoch` → base 向量；
  - entity/robot/skill/channel 低秩 embedding 求和后投影，单次点积输出 `[B,T,32,4,10,3]`；
  - 掩码 Class-Balanced Focal BCE（γ=2），跃迁单元 4× 加权。
- `GraphAgent`：
  - 新增 `condition_effect_scale`（默认 0）；只有 `probe/targets` 打开且 scale>0 时才构造 head；
  - head 加入 `self.modules`，`scales['condition']` 同步；
  - `loss` 仅在 head 启用时增加 `condition` 项，旧 loss/graph 不变。
- 训练脚本：新增 `--condition-effect-scale`（默认 0），与 `--condition-effect-probe/--condition-effect-targets` 联动；scale>0 但未开数据模式会 fail-closed。
- 验证：Ninjax head 单测 3 项通过（shape、梯度、mask 忽略）；agent/trainer 编译通过；CLI flag 可见。
- 当前未提交；下一步是 `L_cond=0` 等价性/一步 learner 烟测，以及解码器瘦身与 540/540 回归。

## 条件-效应 head 对齐与真实 Dev Replay

- 主 head 改为从 `z_{t+1}` 预测 `c_{t+1}`；新增 Δp 分支 `[z_t, φ(a_t), z_{t+1}]`；
- 实体嵌入改用稳定 `condition_entity_id`（context key 哈希），不再用 tensor 行号；
- `GraphAgent` 增加 `condition_delta_scale`，`L_cond`/`L_delta` 默认 0，head 只在 scale>0 时构造；
- Ninjax 单测 3 项通过（shape、梯度、mask 忽略）；agent/trainer 编译通过；`--condition-delta-scale` 可见。
- 真实 Dev Replay：apt_5 回合 4 个观测边界，`condition_target/mask` `[32,4,10,3]`，mask_sum=96，实体 ID 稳定；保存 rows 后在 c3-dreamer 写入 Replay，采样形状 `[1,4,32,4,10,3]`，key 完整。

### 仍缺（按选中的 Layer 2 文字）

1. **540/540 置换回归**：已用旧工作区原始训练池 spec 复跑通过（semantic 540/540、legacy 18/540，详见上节）。
2. **取代旧 candidatevalid 预测头**：head 目前是新增；替换需要把 F^ent 映射到候选合法掩码，和 Section 2.4 的想象 mask 强耦合，尚未做。
3. **L_cond 训练/AP/Brier**：loss/掩码/4× 权重已实现，但 scale 默认 0，没有训练、没有开环跃迁评估。
4. **interactable 通道**：跨帧监督仍为 0，数据缺口。

## 540/540 置换回归复跑（M1 语义不受影响）

- 资产来源：旧工作区 `/home/aslam/sunrh/RSI-Dreamer/experiments/menu_compare_20261206_212701/original_specs/`，三个 spec 均带 `task_origin=original_benchmark_training_pool`。
- 补齐缺失脚本：`graph_scorer/scripts/compare_menu_permutation.py`、`graph_scorer/scripts/verify_c2_policy.py`（从本地同路径复制到 lift-v2）。
- 采集：`Coding/20261208_200319/menu_capture`（3 原始任务 × 3 决策步；候选数 38/64/24/64/64/64/19/64/64）。
- 比对：`Coding/20261208_200319/menu_compare`，3 个初始化种子 × 每 case 20 次置换，共 540 次同模型内比对。
- 结果（`report.json`，`status=passed`）：
  - **semantic**：choice 一致 540/540；logit max abs 0；dynamics 输出 0 变化。
  - **legacy**：choice 一致 18/540（fixed）/17/540（e2e），说明旧编码器确实依赖菜单顺序。
  - repeat 控制：语义 state token 与 logit 重复误差 ≤ 7.2e-7。
- 结论：M1 的置换等变 Set-Actor + 纯语义 RSSM 在改动后仍保持 540/540，满足 Layer 2 的前置回归条件。
- 日志：`Coding/20261208_200319/menu_compare.log`（完整输出，仅本地/服务器保留）。

## 产物

- spec：`Coding/20261208_200319/door_far_spec.json`、`door_far2_spec.json`、`door_openonly_spec.json`、`door_far3_spec.json`
- 诊断：`dump_pairs.py`、`Coding/20261208_192705/diagnose_contexts.py`（已支持任意 evidence 根目录）
- 采集输出：`outputs/nsr_interact_a/seed_20261209_try/`、`seed_20261210_far2/`、`seed_20261211_openonly/`、`seed_20261212_far3/`、`seed_20261213_far3/`、`seed_20261214_far3/`
- 烟测 JSON：`Coding/20261208_200319/smoke_seed20261212_far3.json`、`smoke_seed20261213_far3.json`、`smoke_seed20261214_far3.json`

## 失败项 / 限制

- `door_openonly_spec.json` 没有产生多步交互 binding；机器人大量 HOLD，不导航。
- far3 仍有部分种子 interactable 为 0；是否稳定取决于门 track 确认时机器人是否已在交互距离内。
- 尚未确认真正的 interactable unknown→true 翻转；需补翻转统计。

## 仍待完成

- 补 `changes_by_channel` 翻转统计（0→1 / 1→0）。
- 决定是否把 far3 作为正式 Dev 采集变体，并补更多种子/场景。
- 若需要 interactable unknown→true，考虑缩短单段时长或让机器人在 track 确认时仍在远处；这属于采集策略调整，不是场景重做。
- 是否提交本会话 spec/记录，待用户明确授权。
