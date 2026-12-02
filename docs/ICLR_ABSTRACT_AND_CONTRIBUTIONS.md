# C³-Explore：ICLR 摘要、创新点与论文故事

## 推荐标题

**C³-Explore: Learning Long-Horizon Team Feasibility over Executable Joint Plans**

中文可表述为：**C³-Explore：在可执行联合计划上学习多机器人长期可行性**。

## 一条主线

多机器人长期探索真正困难的地方，不只是奖励稀疏，而是一个机器人此刻的交互会改变其他机器人之后能否行动：G1 开门会为轮式机器人建立新通路，操作电梯会改变整个团队的可达楼层。纯几何前沿分配只看眼前收益，扁平强化学习又要在巨大且大量非法的动作空间中试错。C³-Explore 让确定性规划器负责提出当前观测下可执行的少量联合计划，让图世界模型学习这些计划会怎样改变未来团队可行性，再由 Actor–Critic选择长期价值最高的计划。论文要回答的核心问题是：**能否在不向策略泄露未来地图和仿真真值的前提下，把可靠的短程执行与学习得到的长期团队决策接起来？**

## 英文摘要（当前证据约束版）

Long-horizon multi-robot exploration is difficult not only because rewards are sparse, but because an interaction by one robot can change what the entire team can do later. Opening a door may create a route for a wheeled robot, while operating an elevator changes cross-floor reachability for every agent. We present **C³-Explore**, a model-based agent that reasons over executable joint plans instead of raw motor commands. At each decision boundary, a capability- and route-aware planner constructs at most 64 legal plans for three heterogeneous robots from delivered RGB-D observations, occupancy, semantic tracks, task constraints, and traversal history. A relational graph encoder and DreamerV3 recurrent state-space model learn the action-conditioned evolution of team state, facility effects, plan legality, reward, and continuation; an actor–critic then optimizes long-horizon team return through latent imagination. The policy never observes exact simulator object poses, future maps, or future action menus. We pair the method with a leakage-controlled Habitat protocol covering doors, object relocation, elevators, and multi-floor coverage, using a fixed 45-scene training split and five unseen validation scenes. In the current 7k-step study, C³-Explore completes 6 of 10 frozen closed-loop episodes and all four pure-coverage tasks. Directed cross-floor replay raises observed SELECT-legality recall to 79/79, while the actor selects SELECT in 0/79 opportunities, isolating policy credit assignment—rather than action generation or legality prediction—as the remaining cross-floor bottleneck. This separation yields a concrete diagnostic and training target for long-horizon embodied coordination.

这版摘要只使用已经完成的 7k 实验结果，没有把计划中的行为克隆消融写成既成事实。最终投稿前应在显式教师动作监督、多个随机种子和独立测试集完成后，替换最后三句，给出相对规划基线、无世界模型基线和关键消融的提升与置信区间。

最终实验完成后，结果段应沿着同一因果链改写，而不是堆指标。推荐句式是：

> Across unseen scenes and multiple seeds, C³-Explore improves long-horizon task success from **[baseline]** to **[ours]**, with the largest gain on interaction-dependent and cross-floor tasks. Ablations show that executable plan masking primarily prevents invalid exploration, graph dynamics improve facility-effect prediction, and teacher action supervision converts rare successful transitions into policy preference. Together, these results show that modeling how present interactions reshape future team feasibility is essential for efficient heterogeneous exploration.

方括号必须用最终独立测试结果替换，不能引用当前 5 场景验证集上的单次 6/10 作为论文主结论。

## 三项创新点

### 1. 在“可执行联合计划”上学习世界模型

系统不让策略直接搜索三台机器人的连续控制组合。能力模型、已观测路线、交互前置条件和资源约束先产生最多 64 个当前可执行的联合计划，Actor 只在这个受控接口上决策。这样既保留 A*/技能执行器的物理可靠性，又让学习器比较开门、抓放、电梯和探索对长期团队回报的影响。计划还携带稳定的物理语义，使 RSSM 学到的是动作含义，而不是容易随菜单位置变化的槽位编号。

### 2. 用关系图潜在动力学预测“未来团队可行性”

GraphEncoder 将机器人、区域、前沿、任务、语义目标、门户、设施和执行历史压缩到 DreamerV3 的后验状态；RSSM 根据已选联合计划预测下一潜在状态，并在内部连续想象 15 个高层决策段。Decoder 不只重建地图节点，还预测设施状态和未来候选合法性，Actor–Critic 因而能给当前几何收益很小、但会为队友打开未来路线的动作分配长期价值。这把传统探索中的即时前沿收益扩展为动作条件的团队可行性预测。

### 3. 面向长期协作的无泄漏数据与双层评估协议

训练策略只接收带可见性、15% 漏检、位置噪声、置信度和最多两个决策段延迟的语义观测；精确目标位置、未来地图和未来合法菜单都保留在 Habitat 内部。50 个场景固定划为 45 个训练场景和 5 个冻结验证场景，定向教师数据也只来自训练池。评估同时测量 1/5/10/20 段无未来观测的开环预测，以及贪心闭环中的任务成功、任务顺序、真实设施效果和逐层覆盖。这套协议能够区分“世界模型认得一个动作”“Actor 愿意选择它”和“技能在环境中真正成功”三个常被聚合指标混淆的环节。

## 论文结构建议

1. **动机**：门和电梯把多机器人探索从静态区域分配变成会改变未来动作集合的长期决策问题。
2. **方法**：观测信念与 TaskIR 构图；规划器提出可执行联合计划；图 Dreamer 学转移和长期价值；技能执行器回到 Habitat 获得真实后果。
3. **关键实验**：先证明相同算力下，高层计划接口优于扁平或仅前沿策略；再证明图世界模型对门、电梯和抓放的长期任务成功有增益；最后用教师数据、教师动作监督和完整方法的消融解释跨层学习。
4. **诊断价值**：用 SELECT 的“观测合法、Decoder 判合法、Actor 不选择、环境未转层”四段证据定位失败层，而不是用总体 F1 掩盖闭环失败。
5. **最终结论**：短程规划保证当下可执行，世界模型负责跨越多次交互评估未来团队可行性，两者通过固定联合计划接口形成可训练、可审计的闭环。

## 投稿前必须补齐的证据

- 实现教师样本上的 Actor 交叉熵，并做 1k–2k 短程消融；首先要求冻结电梯回合出现 SELECT、真实上行和下行。
- 至少比较规则/优先规划器、无 RSSM 的模型自由策略、无关系图、无教师数据、只有教师 Replay、Replay 加动作监督和完整模型。
- 报告多个训练随机种子的均值与区间；开发用的 5 个冻结场景只能作为验证集，最终测试需使用从未参与调参的新场景。
- 除总体成功率外，分别报告覆盖、门、杯子和电梯，避免普通覆盖数量掩盖稀有交互失败。
- 测量样本效率和墙钟成本，报告环境步、梯度更新数、GPU 分工和推理时间，避免只用“训练到 100k”描述预算。
