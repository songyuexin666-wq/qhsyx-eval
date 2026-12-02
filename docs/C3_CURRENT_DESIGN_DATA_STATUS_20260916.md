# C³-Explore 当前设计框架、训练状态与数据说明

更新日期：2026-09-16（北京时间）

适用代码：70 维相对电梯动作 ABI，当前分支 `iclr-2027`

主要训练基线：提交 `8ec28ed`；教师与菜单修复：`b3282cc`；7k 续训入口：`bd6cf4b`

## 0. 当前结论

截至本文更新时间，系统的环境、规划、图观测、DreamerV3 训练、教师数据采集和 Replay 混合链路均已跑通。相对电梯动作已经按“一次上升一层／下降一层”实现，任务前驱和完成顺序已经硬验收，评估模式已经使用贪心动作，合法交互单动作也不会再被 64 槽菜单截断。

当前最新模型是从 5k 检查点继续训练得到的 **7k 检查点**。它已完成 7,000 个环境步和 186 次参数更新，训练过程正常，图编码器参数确实变化；但 **7k 尚未做新的冻结开环和贪心闭环评估**。因此现在只能说训练链路正常，不能说 Actor 已经学会在正确时机选择 `SELECT`，也不能说抓放或三层往返已经收敛。

当前不应直接扩跑到 100k。正确的下一道门是先评估 7k：如果贪心 Actor 仍在合法 `SELECT` 出现时选择 0 次，就应加入只作用于教师状态的动作监督损失，再做小预算复测；继续堆环境步不会自动补上这条直接监督。

| 项目 | 当前状态 | 证据边界 |
|---|---|---|
| 相对电梯动作 `上行一层/下行一层` | 已实现并通过真实 Habitat 往返 | 固定规则策略可完成 `0→1→2→1→0`，不代表学习策略已掌握 |
| TaskIR 前驱和完成顺序 | 已修复 | 未完成前驱时动作不可执行，终局还检查真实完成顺序 |
| `eval` 贪心动作 | 已修复 | 训练仍按 Dreamer 策略采样，评估使用观测合法动作上的 argmax |
| SELECT 被菜单截断 | 已修复 | 交互单动作优先进入 64 槽菜单 |
| A1 动作表征 | 已按用户要求重定义 | 不再编码绝对目标层；最后两维编码上行/下行 |
| A4 抓放执行正确性 | 已修复错误归因和伪成功风险 | PLACE 的真实机身净空失败仍很多，成功率问题尚未解决 |
| 定向上下行数据 | 已加入隔离 Replay | 26 个成功教师回合、52 次上行、52 次下行，场景多样性仍窄 |
| 7k 续训 | 已完成 | 训练正常；闭环效果待评估 |
| 100k 正式长训 | 未启动 | 是否扩跑应由 7k 闭环结果决定 |

## 1. 系统目标与决策边界

C³-Explore 的任务是让三台异构机器人在 Habitat 中协同探索并完成结构化任务：

- `g1`：可导航、开关门、按键、抓取、放置、爬楼梯；
- `go2`：可导航和爬楼梯；
- `wheeled`：可导航，不能操作物体或爬楼梯。

策略不是每个物理 tick 输出速度，而是每个高层决策段选择一个**三机器人联合计划**。正式配置每段为 60 个 Habitat tick；相机与物理循环为 10 Hz，因此一个高层段最多覆盖约 6 秒物理时间。低层执行器再把联合计划展开为导航、交互和设施状态变化。

用户指令先形成 TaskIR v3，包括子任务、优先级、语义查询、偏好和前驱关系。Actor 使用的是图中的结构化任务信息和候选动作语义，不是原始自然语言 token 序列。任务说明决定“要完成什么”，PlanningSnapshot 决定“当前哪些动作真实合法”，Actor 决定“在合法计划中先执行哪一个”。

## 2. 端到端设计框架

```mermaid
flowchart LR
    A[任务说明与 TaskIR v3] --> B[Habitat RGB-D 与物理状态]
    B --> C[已交付世界状态\n占据图/前沿/语义/设施/任务/历史]
    A --> C
    C --> D[PlanningSnapshot\n能力/路线/前驱/交互前提]
    D --> E[最多 64 个合法联合计划]
    C --> F[异构图与固定形状观测]
    E --> F
    F --> G[GraphEncoder]
    G --> H[DreamerV3 RSSM]
    H --> I[Actor + 合法性遮罩]
    I --> J[选中一个联合计划]
    J --> K[Habitat 宏动作执行]
    K --> L[真实回执/奖励/下一观测]
    L --> M[Replay]
    M --> N[世界模型与 Actor-Critic 更新]
    N --> G
```

这里有两条重要边界：

1. 规划合法性只使用已经交付给策略的观测、任务状态和路线事实，不把未来结果或隐藏目标真值泄漏给 Actor。
2. 训练数据保存连续的 `(观测, 所选联合计划, 原始奖励, 下一观测)`，世界模型学习状态转移；它不生成视频，也不直接预测底层速度控制。

## 3. 世界状态、图观测与动作空间

### 3.1 已交付世界状态

每个决策边界聚合以下信息：

- 三台机器人的位姿、楼层、能力、存活状态和通信关系；
- RGB-D 建立的占据栅格、已探索区域和前沿簇；
- 带漏检、位置噪声和延迟的语义目标；
- 门、电梯、抓取物、放置容器等技能状态；
- TaskIR 子任务、语义查询、完成状态和前驱状态；
- 已遍历拓扑、近期历史和候选路线事实。

训练规范中的语义噪声为：15% 漏检、位置标准差 0.08 m、置信度均值 0.85、最多延迟 2 段、8 段后视为陈旧。训练没有把模拟器的无噪目标姿态直接暴露给策略。

### 3.2 固定形状图观测

当前冻结集和训练 Replay 的主要张量形状如下：

| 字段 | 形状 | 含义 |
|---|---:|---|
| `graphnodes` | 36,120 | 516 个节点 × 70 维 |
| `graphmask` / `graphtypes` | 516 | 节点存在性与节点类型 |
| `graphedges` | 57,344 | 2,048 条边 × 28 维打包表示 |
| `edgemask` | 2,048 | 边存在性 |
| `candidates` | 11,328 | 64 个计划 × 3 台机器人 × 59 维控制描述 |
| `candidatevalid` | 64 | 当前观测下的计划合法性 |
| `candidatecontext` | 4,096 | 64 个计划 × 64 维稳定动作语义 |
| `frameage` | 6 | 观测时效信息 |

516 个节点槽由机器人、团队、前沿、任务、区域、门户、语义、历史和三台机器人的遍历拓扑组成。每个图节点的 70 维为：最多 36 维基础异构图特征、8 维技能/能力 ABI、26 维技能与设施状态。

26 维状态后缀包含是否观测、抓取/放置/开门/按键状态、设施类型和状态、当前楼层、设施当前已选楼层、服务楼层、乘客、容量、路线是否启用，以及最后两维的：

- `select_floor_step == +1`：上行一层；
- `select_floor_step == -1`：下行一层。

非 SELECT 目标的这两维都是 0。这里没有“去 2 楼”“去 3 楼”的绝对按钮编码；动作含义只表示相对方向。

### 3.3 联合计划菜单

每个机器人最多先保留 8 个原子候选，联合计划菜单最多 64 槽。当前排序为：

1. 保持当前计划；
2. 交互类单机器人动作；
3. 其他单机器人动作；
4. 含交互动作的联合计划；
5. 其他联合计划。

这个顺序保证合法 CALL、SELECT、OPEN、PICK、PLACE 等原子交互不会被大量前沿组合挤出菜单。Actor 的离散动作只是选择 0–63 中的一个槽位。

全局技能 ABI 固定为：

`HOLD, GOTO, OPEN, CLOSE, PRESS_BUTTON, PICK, PLACE, CLIMB_STAIRS`

能力门禁按机器人硬检查。Actor 无法让 Go2 抓杯子，也无法让 wheeled 爬楼梯。

## 4. 导航、交互和多楼层规则

### 4.1 导航坐标与可达性

同层路线规划主要在 X/Z 平面进行；Y 用于判断楼层和防止跨层错误连接。按钮、抓取物和容器的技能距离前提按平面距离判断，不再因为目标高度不同而直接拒绝动作。

“靠近目标即可交互”仍然不等于“身体能到达”。G1 机身半径为 0.36 m，而一部分资产 NavMesh 的 baked 半径约为 0.10 m。执行器因此会：

- 在已交付占据图上寻找目标附近的接近点；
- 优先搜索距观测目标 0.7 m 内的点，必要时放宽到 1.15 m；
- 对整段路线每 0.05 m 检查一次机身净空；
- 最多做 4 次接触驱动绕行；
- 最终仍不满足抓放半径时返回真实失败，不伪造成功。

所以 A4 的代码错误已经修复，但 PLACE 仍可能因为狭窄通道或接近点不足而真实失败。这是当前任务分布和路线可执行性问题。

### 4.2 电梯动作

SELECT 已重定义为相邻楼层动作：

```text
arrival_floor = current_floor + floor_step
floor_step ∈ {-1, +1}
```

顶部的上行和底部的下行会被判非法。三层完整往返必须逐次执行：

```text
0 → 1 → 2 → 1 → 0
```

每一段都有自己的 CALL、SELECT 和 TaskIR 前驱。SELECT 还要求出发层覆盖达到 95%、电梯门和路线状态正确、规定乘员已经登梯。Go2 的楼梯动作不受电梯 SELECT 覆盖门禁约束。

### 4.3 任务顺序

`TaskOrderTracker` 记录真实完成时刻。前驱未完成时，后继动作不会进入合法菜单；技能执行前再次检查前驱；终局成功同时要求：

- 所有语义查询完成；
- 所有覆盖任务完成；
- 实际完成顺序有效；
- 没有被顺序验收拒绝的任务。

这修复了旧版本能按错误楼层顺序执行、环境仍判成功的问题。

## 5. DreamerV3 模型与训练方式

### 5.1 为什么当前仍使用 DreamerV3

当前系统固定在 DreamerV3 上游提交 `e3f02248693a79dc8b0ebd62c93683888ddaccfe`。项目已经围绕它实现了图编码器、图解码器、离散联合计划、候选合法性遮罩、Replay schema、RSSM 上下文和冻结评估。

当前最直接的问题是跨层数据稀缺、Actor 排序和想象合法性，而不是 DreamerV3 缺少一个模型名称上的版本升级。迁移到 Dreamer 4 会使现有 70 维 checkpoint 和 Replay 训练链路需要重新适配，也不会自动生成缺失的上下行经验或教师动作监督。因此当前先保留 DreamerV3，完成受控的数据与策略验收。

### 5.2 模型组成

虽然启动参数名为 `size12m`，加入定制图模块后的实际可训练参数为 **42,325,665**：

| 模块 | 参数量 |
|---|---:|
| GraphEncoder | 21,283,328 |
| GraphDecoder | 10,221,410 |
| RSSM dynamics | 7,785,472 |
| Value | 853,503 |
| Actor policy | 804,416 |
| Reward head | 721,407 |
| Continue head | 656,129 |

RSSM 使用 2,048 维确定性状态和 `32×16` 离散随机状态。GraphEncoder 把当前异构图和 64 个候选动作编码为后验状态；Dynamics 学习选择一个联合计划后的潜在转移；Decoder 重建节点、掩码、候选合法性和相关状态；Reward/Continue 预测回报与终止；Actor/Critic 在潜在想象中优化。

### 5.3 真实动作与想象动作的合法性

- 真实环境推理：使用观测里的 `candidatevalid` 硬遮罩；
- 潜在想象：使用 Decoder 的候选合法性 logit，阈值为 0，并至少保留预测 logit 最高的一个动作；
- 训练模式：从遮罩后的 Actor 分布采样；
- 评估模式：在观测合法动作上选择最高 logit 的计划。

5k 闭环中 Decoder 对真实合法 SELECT 的召回约为 60%，说明想象阶段仍可能屏蔽部分 SELECT 梯度。7k 是否改善尚未测量。

### 5.4 损失与想象

世界模型联合优化动态/表征损失，并重建：

- 活跃图节点及节点状态；
- 图节点存在掩码；
- 候选合法性；
- 64 维候选动作语义；
- 帧时效、奖励和继续概率。

Actor/Critic 从每条长度 32 序列的最后 4 个后验状态开始，想象 15 步。当前仍是单一 reward head；设施事件若位于窗口中部，未必成为 Actor 想象起点。

### 5.5 奖励

`success_first` 和 `balanced` 的主要权重相同：

| 分量 | 权重 |
|---|---:|
| 任务首次完成 | +20 |
| 任务失败 | −20 |
| 新完成任务单元比例 | +4 |
| 覆盖势增量 | +6 |
| 每个高层决策 | −2 |
| 时间 | −1 |
| 通信断连比例 | −2 |
| 碰撞 | −0.5 |
| 能耗 | −0.25 |

覆盖奖励仍使用 `sqrt(min(coverage/target, 1))` 的势差。教师数据没有修改这些权重，也没有给 SELECT 额外奖励。覆盖势的凹性与“出发层达到 95% 才允许 SELECT”的硬门禁仍存在目标不完全一致的风险。

## 6. 教师数据到底加入了什么

当前教师 `observed_task_progress_teacher_v1` 是确定性规则策略，不是另一个已训练模型。它只读取已经交付给 Actor 的：

- 当前合法联合计划；
- TaskIR 前驱和完成状态；
- 当前可见的任务绑定；
- 当前前沿候选。

教师优先选择“已经就绪但尚未完成”的任务动作；相关动作还没出现在合法菜单时，才选择并行前沿探索。同分计划由显式 seed、step 和计划内容哈希稳定排序。它不读取未来结果或隐藏目标位置。

保存的是完整成功回合，不只是四个 SELECT 时刻。每个回合包含探索、CALL、SELECT、定位等连续转移，以及对应的 Dreamer `dyn/deter` 和 `dyn/stoch` 上下文。

当前标准 Dreamer 训练**没有行为克隆损失**，也没有 `-log π(a_teacher|s)`。教师动作只通过以下路径影响模型：

```text
成功教师轨迹 → 混入 Replay → 世界模型学到转移和奖励
             → Actor 在学到的潜在模型中做想象 → 间接改变动作排序
```

因此“Replay 中有教师轨迹”不等于“Actor 被直接要求复现教师动作”。这正是 7k 必须闭环验收的原因。

## 7. 数据集与隔离关系

### 7.1 原始场景池

远端清单：

`/data/user/leviccdong/c3_dreamer/datasets/training_scenes_50/MANIFEST.json`

原始清单共 50 个场景。正式训练规范排除 5 个冻结场景，实际训练池为 45 个：

| 类别 | 原始数量 | 正式训练数量 | 内容 |
|---|---:|---:|---|
| `elevator_multifloor` | 3 | 2 | 动态电梯探索、三层结构化电梯任务 |
| `openable_doors` | 5 | 4 | ReplicaCAD 公寓开门与门后巡检 |
| `interactive_objects_cups` | 5 | 4 | MP3D+YCB 找杯子及经筛选的抓放任务 |
| `general_physical` | 37 | 35 | ReplicaCAD 多布局普通探索 |
| **合计** | **50** | **45** | 两个 Habitat worker 按回合轮换 |

正式排除的 5 个场景为：

- `g1_simple_two_floor_elevator`；
- `apt_5`；
- `WYY7iVyf5p8`；
- `v3_sc2_staging_18`；
- `v3_sc3_staging_18`。

训练规范在 [`iclr_8ec28ed_relative_train.json`](../deploy/dreamer/iclr_8ec28ed_relative_train.json)。三层训练电梯为 `habitat_three_floor_asset`，包含 `0→1→2` 和 `0→1→2→1→0` 变体。另一个动态电梯场景当前用于普通覆盖探索，没有同样的结构化往返任务。

杯子任务经过机身净空和真实 Habitat 回归筛选。训练池中的 i5noyd、ULsKa、yqstnu 保留验证过的抓放组合；pRbA 没有通过抓放净空筛选，只保留找杯子任务。静态筛选不能保证学习策略在所有随机状态下完成抓放。

### 7.2 冻结评估集

路径：

`/data/user/leviccdong/c3_dreamer/evaluations/iclr_8ec28ed_relative_frozen`

关键属性：

- schema：`c3_frozen_observed_openloop`；
- 固定 seed：`20270015`；
- burn-in：8；最大开环预测 horizon：20；
- 10 个 episode；
- 内容哈希：`78d53a1ccd494b25b6bc067814cf420acad672201e6f6a909d296c97ef1ca202`；
- `training_replay_excluded=true`，训练规范也按场景排除；
- 评估 horizon 为 1、5、10、20。

| 冻结条件 | 回合数 |
|---|---:|
| `apt_5` 开门任务 | 2 |
| `v3_sc3_staging_18` 普通探索 | 2 |
| `v3_sc2_staging_18` 普通探索 | 2 |
| 两层电梯 `all_floors_1` | 1 |
| 两层电梯 `all_floors_1_0` | 1 |
| WYY 找杯子 | 1 |
| WYY 抓放杯子 | 1 |

冻结集严格隔离，但样本量很小，尤其电梯和抓放各只有少数回合。它适合做固定回归和发现明显退化，不足以给出高置信度成功率。

### 7.3 5k 在线训练数据

运行目录：

`/data/user/leviccdong/c3_dreamer/runs/iclr_8ec28ed_relative_stage5k`

5k 阶段得到：

- 5,000 环境步；
- 124 次参数更新；
- 312 个训练回合，272 个任务完成，表面完成率 87.2%；
- 只有 3 次真实跨层，且全部上行；
- PLACE：18 次尝试，11 次因 `physical_interaction_route_body_clearance` 失败；
- OPEN：35 次尝试，4 次同类失败；
- PICK：9 次，无失败。

这说明总体完成率被大量普通探索和较容易任务主导，不能代表电梯或抓放能力。

5k 冻结开环结果为：

| horizon | candidate-valid F1 | graph-mask F1 | 设施状态准确率 |
|---:|---:|---:|---:|
| 1 | 0.714 | 0.187 | 0/5 |
| 5 | 0.755 | 0.236 | 1/4 |
| 10 | 0.648 | 0.325 | 0/3 |
| 20 | 0.733 | 0.374 | 无有效设施节点 |

后验状态上的 SELECT 合法性审计为 3/3，但样本仅 3 个。h1 SELECT 方向准确率为 0.4，不能认为方向模型已收敛。

5k 贪心闭环的两层电梯正向/返程各跑 64 段：合法 SELECT 分别出现 23 和 27 个决策时刻，Actor 均选择 0 次；Decoder 对这些合法 SELECT 的召回分别为 14/23 和 16/27。两回合均未完成。

### 7.4 定向上下行教师数据

采集场景为训练池中的 `habitat_three_floor_asset`，固定任务变体：

`habitat_three_floor_asset:team:all_floors_1_2_1_0`

两个独立采集目录：

- `/data/user/leviccdong/c3_dreamer/diagnostics/relative_crossfloor_20260915/data_a`
- `/data/user/leviccdong/c3_dreamer/diagnostics/relative_crossfloor_20260915/data_b`

| 数据 | 采集回合 | 导入成功回合 | 上行 | 下行 | manifest SHA-256 |
|---|---:|---:|---:|---:|---|
| data_a | 13 | 13 | 26 | 26 | `0e9b5b1c84b042741ecf965c30f9f3c73def5f4e8de93a58119c473439890507` |
| data_b | 14 | 13 | 26 | 26 | `7e7c897aef4a43fae39acc2c20fb74a91283d53b115e5aeae1cd1bf732a43b6f` |
| **合计** | **27** | **26** | **52** | **52** | 1 个超时失败回合未导入 |

导入器逐回合检查：训练场景归属、任务变体、源 checkpoint/config 哈希、文件哈希、任务完成、所选动作合法、每次跨层相差一层、上行/下行计数。失败回合不会因为包含部分成功跨层而进入教师集。

这批数据有 1,211 个唯一 Replay 行和 104 次真实跨层，方向完全平衡；但它们只来自一个三层资产、一条固定往返任务。它们提供方向与连续换层经验，没有提供足够的电梯资产、任务顺序和负样本多样性。

### 7.5 混合 Replay

隔离 fork：

`/data/user/leviccdong/c3_dreamer/diagnostics/relative_crossfloor_20260915/replay_mixed4`

构建时从 5k 的最终 checkpoint `20260915T090625F326239` 和原 Replay 复制，不原位修改 5k 运行：

| 项目 | 数值 |
|---|---:|
| 原 Replay 可计数项 | 4,872 |
| 教师唯一行 | 1,211 |
| 教师重复权重 | ×4 |
| 加入的行 | 4,844 |
| 混合后可计数项 | 9,684 |
| 构建时 Replay 文件 | 158 |
| 构建时 Replay 大小 | 136,511,063 bytes |
| Replay 树 SHA-256 | `45296419aa8092dd64ac2df44107eb68ee6ab1d115654d47c14c0712950f0ffe` |

`×4` 是重复采样权重，不是 4 倍独立经验。7k 续训继续向同一 fork 写入新的在线轨迹；训练结束后目录有 190 个 NPZ chunk，文件名记录的行数总和为 11,844，大小约 161.6 MB。这个总和包含 Replay 的回合/分块记账，不能直接当作独立环境步数。

### 7.6 数据之间的关系

```mermaid
flowchart TD
    A[50 场景原始清单] --> B[排除 5 个冻结场景]
    B --> C[45 场景在线训练池]
    C --> D[5k 在线 Replay]
    C --> E[三层训练场景教师采集]
    E --> F[26 个成功教师回合]
    D --> G[隔离复制]
    F -->|重复权重 ×4| G[replay_mixed4]
    G --> H[5k → 7k 短程续训]
    I[5 个留出场景\n10 个冻结回合] --> J[开环与闭环评估]
    H --> J
```

冻结数据没有进入 Replay。教师数据来自训练场景，不是用冻结场景调训练。原 5k 目录和 checkpoint 保持为历史基线。

## 8. 最新 7k 训练状态

Slurm 作业 `626161` 已在 `ACD1-14` 正常完成，使用 3 张 GPU：

- GPU0：JAX learner，NVIDIA H100 80GB；
- GPU1、GPU2：两个 Habitat worker；
- CPU：12 核；
- batch：`8×32=256`；
- imagination：15 步，从序列最后 4 个状态开始；
- train ratio：8；
- 新增环境步：2,000；
- 新增参数更新：62；
- 累计：7,000 步、186 次更新；
- 采集加训练时间：3,041.3 秒，约 50.7 分钟；
- 实际 train ratio：7.936；
- 图编码器参数变化 L2：0.07812；
- 想象非法动作率最大值：0；
- 双 worker 轨迹多样性检查通过。

最新 checkpoint：

`/data/user/leviccdong/c3_dreamer/diagnostics/relative_crossfloor_20260915/replay_mixed4/ckpt/20260916T132925F856932`

该目录当前只保留最新 checkpoint。虽然续训入口设置每 500 环境步保存，但上游 checkpoint 管理默认 `keep=1`，5.5k、6k、6.5k 中间权重已经被清理，不能再用它们绘制检查点曲线。

新增 2k 在线阶段的技能回执显示：

- 6 次真实电梯跨层，全部上行，0 次下行；
- OPEN 13 次，12 次成功、1 次机身净空失败；
- PICK 3 次，3 次成功；
- PLACE 10 次，2 次成功、8 次机身净空失败。

这些回执来自训练模式的随机采样策略，不能替代贪心闭环评估。它们说明参数更新和真实跨层仍在发生，也说明 PLACE 的可执行性仍是明显短板。

## 9. 已修复问题与仍存在问题

### 9.1 已修复或已验证

1. **A1 绝对目的层表征问题**：根据最终需求改为相对上行/下行；70 维节点和候选动作语义可区分方向。
2. **A2 任务顺序验收**：前驱硬门禁、执行期复查、终局顺序检查均已加入。
3. **A3 eval 仍采样**：评估改为观测合法候选上的 argmax。
4. **合法 SELECT 被菜单截断**：交互单动作优先保留。
5. **A4 端点假可达与错误失败归因**：执行器检查 G1 全身净空、尝试观测内绕行并报告真实失败原因。
6. **跨层方向数据极少且单向**：已增加 52 上行、52 下行的成功教师转移。
7. **冻结集不测抓放**：当前冻结集包含 WYY 抓放杯子回合。
8. **旧 TaskIR 可错序完成**：真实 Habitat 固定规则往返已按声明顺序通过。

### 9.2 尚未解决或尚未证明

1. **7k Actor 效果未知**：没有新的贪心闭环结果，不能说 SELECT 排序已修复。
2. **没有行为克隆**：教师只通过 Replay 间接影响 Actor。
3. **想象合法性可能继续屏蔽 SELECT**：5k 闭环真实合法 SELECT 召回约 60%；7k 待测。
4. **覆盖势与 95% 门禁仍不完全一致**：奖励使用凹的平方根势，可能偏好先铺开其他区域。
5. **想象起点覆盖不足**：只取序列最后 4 个状态，窗口中部的设施事件可能进不了 Actor 想象起点。
6. **奖励头仍是单头**：终止奖励、任务进度、覆盖和成本共用一个预测头。
7. **教师分布窄**：只有一个三层场景和固定往返顺序；`×4` 没增加独立样本。
8. **PLACE 仍大量真实失败**：执行器会诚实拒绝不可通路线，但训练分布中的抓放可完成率仍低。
9. **冻结集统计量小**：10 个回合不足以区分小幅性能变化。
10. **中间 checkpoint 不存在**：当前只能比较 5k 与 7k，无法回溯 5.5k/6k/6.5k。

## 10. 下一步验收顺序

在追加训练前，应按以下顺序执行：

1. 用 7k checkpoint 重跑当前 10 回合冻结开环，比较 candidate-valid、graph-mask、设施状态和方向指标；
2. 用修正后的贪心评估器跑两层前向、两层返程和三层往返，多 seed 记录：合法 SELECT 次数、SELECT 被选次数、最佳 SELECT 与最终动作 logit 差、真实上下行回执、任务顺序和完成率；
3. 单独报告 PLACE/PICK/OPEN 的尝试数、真实成功数和失败原因；
4. 如果合法 SELECT 仍多次出现而选择数接近 0，在教师状态上加入动作交叉熵 `-log π(a_teacher|s)`，先做 1k–2k 小预算消融；
5. 只有闭环排序和真实任务成功率改善后，才扩大到 10k/20k；没有必要把 100k 当作固定完成条件。

7k 的通过标准应看真实闭环动作和任务成功，不应只用聚合 F1 或训练损失。开环结构指标改善与闭环动作排序并非同一件事。

## 11. 主要入口与产物

本地代码与说明：

- 训练场景解析：[`c3_dreamerv3_scene_pool.py`](../graph_scorer/scripts/c3_dreamerv3_scene_pool.py)
- Habitat 环境、奖励与执行：[`c3_dreamerv3_habitat_env.py`](../graph_scorer/scripts/c3_dreamerv3_habitat_env.py)
- 图观测：[`raw_graph.py`](../graph_scorer/graph_scorer/c3/world_model/raw_graph.py)
- Dreamer 图 Agent：[`c3_dreamerv3_graph_agent.py`](../graph_scorer/scripts/c3_dreamerv3_graph_agent.py)
- 计划菜单：[`action_space.py`](../graph_scorer/graph_scorer/c3/planning/action_space.py)
- 教师采集：[`collect_c3_crossfloor.py`](../graph_scorer/scripts/collect_c3_crossfloor.py)
- Replay 构建：[`prepare_c3_crossfloor_replay.py`](../graph_scorer/scripts/prepare_c3_crossfloor_replay.py)
- 7k 续训：[`iclr_relative_teacher_finetune.slurm`](../deploy/dreamer/iclr_relative_teacher_finetune.slurm)
- 相对电梯设计：[`C3_RELATIVE_ELEVATOR_20260915.md`](C3_RELATIVE_ELEVATOR_20260915.md)
- A1/A4 修复：[`C3_A1_A4_FIX_20260914.md`](C3_A1_A4_FIX_20260914.md)

远端核心目录：

| 内容 | 路径 |
|---|---|
| 50 场景清单 | `/data/user/leviccdong/c3_dreamer/datasets/training_scenes_50/MANIFEST.json` |
| 5k 基线 | `/data/user/leviccdong/c3_dreamer/runs/iclr_8ec28ed_relative_stage5k` |
| 70 维冻结集 | `/data/user/leviccdong/c3_dreamer/evaluations/iclr_8ec28ed_relative_frozen` |
| 5k 冻结报告 | `/data/user/leviccdong/c3_dreamer/evaluations/iclr_8ec28ed_relative_stage5000/report.json` |
| 教师 data_a/data_b | `/data/user/leviccdong/c3_dreamer/diagnostics/relative_crossfloor_20260915/` |
| 混合 Replay 与 7k checkpoint | `/data/user/leviccdong/c3_dreamer/diagnostics/relative_crossfloor_20260915/replay_mixed4` |

本文描述的是 2026-09-16 的可审计状态。后续只有在 7k 评估产物落盘后，才能更新“Actor 是否学会 SELECT”和“是否可以扩跑正式训练”这两个结论。
