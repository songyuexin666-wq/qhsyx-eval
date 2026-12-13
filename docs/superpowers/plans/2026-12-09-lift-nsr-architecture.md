# LIFT 独立动态语义可行性推理器 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将未来候选槽位合法性预测改为动作条件化的语义/物理条件预测，由独立推理器计算计划可执行性，并接入动态经验、解释和协同决策。

**Architecture:** 世界模型学习动作如何改变条件；独立规则推理器消费这些条件，产生计划级结果。当前证据与预测条件分离，经验 KB 校正执行成功概率。首版保留真实执行硬门禁，推理器接入想象、评分与解释。

**Tech Stack:** 沿用 Python、NumPy、现有 JAX/DreamerV3、Habitat；不引入 OWL 服务或额外数据库。

**Spec:** 用户最新明确的完整架构意图；20261208 四人分工；既有 `docs/superpowers/specs/2026-12-09-yingqi-nsr-infra-design.md` 中已确认边界。此路线已获完整实现授权（含原队友职责），仅推送婴齐分支；其他成员分支不代推。Task1–4已独立审查，Task5工程已交付待root审查。实际接口以SDD各task-interface.json为准；正式研究主张仍未验证。

## Global Constraints

- 所有实现与运行产物位于 `/home/aslam/workspaces/yingqi-ijcai2027-20261207`；NSR 使用 `nsr-repo`，旧 QA 使用冻结源码。
- 首版保留真实执行前硬合法性门禁；NSR 不改变默认技能、奖励、64 段上限与每声明楼层 95% 覆盖标准。
- 原 A60/B120 保持封存；另建 NSR 压力协议；旧失败、原分母及证据保留。
- `<1e-6` 双态等价只针对纯规则子项；含 KB/残差的经验成功概率单独验证，不作为硬可行性真值。
- unknown、not_applicable、padding 分开处理；缺失证据不伪造为负标签；Forecast 不得进入真实监督标签或实际 KB 更新。
- 动态条件事实与经验可靠性是两个对象：前者随已交付观测更新，后者由已交付执行回执更新；失败计数本身不是完整语义世界状态。
- 原四人分工为历史协作规划；用户已授权本分支完整架构工程交付。正式多seed研究与论文结论仍须另行实验，不能用工程smoke替代。
- 本聊天最终提交仅推送 `feat/yingqi-nsr-infra`；未经指示不推队友分支或 main。
- 参数量、提速、避坑率、协同收益均为待测目标，不能写成已实现结果。

## Review Focus

1. 实体路由名称变化或对象重生：持久身份与 generation 对齐，不能按槽位延续记忆。（任务 1、3）
2. 延迟、重复、跨 episode 回执：仅更新对应真实已执行动作一次，不污染更早观察。（任务 3）
3. 全 unknown 或无可执行想象动作：保持缺证状态，回退语义 HOLD，不能用随机槽位顶替。（任务 2）
4. 经验概率与合法性混淆：规则真值、执行成功、模型预测使用不同字段和监督分母。（任务 2、3、5）
5. 同时修改解码器、BC 和推理器导致收益归因错误：保留隔离消融与固定数据/交互预算。（任务 5）

## 代码地图

以下路径相对新的 NSR 仓库根目录。

| 范围 | 文件 | 动作 |
|---|---|---|
| 证据和条件 | `graph_scorer/graph_scorer/c3/planning/feasibility_contract.py`、`feasibility_adapter.py`、`feasibility_tensor.py` | 复用；扩展来源版本，不重写三件套 |
| 条件生产/执行 | `graph_scorer/scripts/c3_dreamerv3_habitat_env.py`、`c3_dreamerv3_worker.py`、`prepare_c3_teacher_replay.py` | 接真实已交付证据、相邻帧监督与生命周期 |
| 世界模型 | `graph_scorer/scripts/c3_semantic_set.py`、`c3_dreamerv3_graph_agent.py` | 条件头、损失、想象与 Critic 接入 |
| 独立推理器 | `graph_scorer/scripts/c3_feasibility_reasoner.py` | 新建 JAX 纯张量模块 |
| 动态经验/解释 | `graph_scorer/graph_scorer/c3/planning/feasibility_kb.py`、`symbolic_explainer.py` | 新建 |
| 输入 | `graph_scorer/graph_scorer/c3/world_model/raw_graph.py` | 版本化 KB 特征与既有 C6 消融 |
| 评测与审计 | `graph_scorer/scripts/evaluate_c3_world_model.py`、`evaluate_c3_policy.py`、`c3_evaluation_contract.py`、`c3_training_provenance.py`、`c3_holdout_audit.py`、`profile_c3_latency_and_menu.py` | 复用已有入口，增量扩展 |

### Task 1: 抽出条件与规则边界，打通真实数据

**负责人：** 瑞鸿主导真实证据；婴齐迁移已有基础设施与审计。

**接口：** 继续使用 `adapt_snapshot(snapshot, evidence, robot_ids)` 返回 `ConditionFrame`；使用 `tensorize_frame` 与 `transition_supervision(before, after)`。条件轴为 `[E,R,10,3]`，通道固定为 reachable/interactable/task_ready。

- [x] 在独立 NSR 工作树合入最新条件三件套与已有基础设施，逐块解决四个已知冲突文件，保留来源提交与原 QA 冻结源码。
- [x] 为真实 Dev 生产者补 Boundary、持久 identity/generation、机器人 manifest、compiler 与 route/interaction 证据。未知来源保持 unknown，不能把“菜单合法”当作全部条件证据。
- [x] 补 `graph_scorer/tests/test_nsr_delivered_integration.py`：断言路由改名不破坏真实身份配对；generation 改变不配对；未来回执不进入当前帧；无法配对的监督 mask 为 false。先验证失败，再接入生产者。
- [x] 用真实 Dev 相邻帧检查 known 覆盖率、配对率、原因分布；运行对应测试并提交。输出实际证据样例与覆盖报告。

**完成标准：** 能从真实已交付观测产生可信条件及相邻步监督；旧合法菜单行为保持一致。不是只有合成数据测试通过。

### Task 2: 实现“动作改变条件，规则推导计划”的最小闭环

**负责人：** 瑞鸿模型与 JAX 推理器；婴齐 CPU 参考与接口验收。

**接口提案：** `ConditionEffectHead` 从动作后的 latent 输出 `[E,R,10,3]` 条件概率。独立 `DifferentiableFeasibilityReasoner` 消费概率、适用/已知掩码、候选 control 到实体/机器人/技能的索引，输出逐候选 `rule_prob`、`known` 及通道贡献。此阶段 KB 校正独立，不嵌进纯规则返回值。

- [x] 在 `test_condition_effect_head.py` 写动作条件化与菜单置换测试；断言 unknown 不进入损失分母，padding 不贡献损失，0→1 与 1→0 分别统计。
- [x] 用现有相邻帧监督实现条件头；Focal 参数 gamma=2.0、跃迁样本权重 4。显式跃迁头输出两个事件概率 unlock/block，不把 sigmoid 输出误称为可正可负的条件差值；此为需与瑞鸿确认的接口提案。
- [x] 在 `test_differentiable_reasoner.py` 写确定条件的 CPU/JAX 对照：已知二值规则误差 `<1e-6`，N/A 为逻辑中性项，unknown 保留不确定性。联合控制按真实 control 索引聚合，不能按菜单槽位记忆。
- [x] 实现纯 JAX 推理器并接入 RSSM 想象；预测条件替代旧 candidatevalid 槽位头的功能。未来动作只由已声明技能/目标模板及预测条件构造，不读取未来真实菜单。
- [x] 验证 `jax.jit`/scan、有效非饱和样本的梯度有限且能回传、全空想象掩码回退语义 HOLD；完成最小 Dev smoke 后提交。

**完成标准：** 同一候选动作经过不同条件状态会产生相应不同的规则可执行结果；世界模型输出的是条件，而非槽位合法标签。真实执行仍经过原硬门禁。

### Task 3: 加入动态语义状态与经验 KB

**负责人：** 婴齐 KB/输入；瑞鸿消费与残差训练。

**接口提案：** `DynamicSemanticKB.reset(episode_id)`、`update(event, delivered_boundary)`、`facts(boundary)`、`state_dict()`。event 必须包含动作前边界、计划/机器人/技能、持久实体身份及 generation、embodiment、回执唯一标识、来源 hash、执行状态、collision_count 和明确失败原因。不得接受 Forecast 作为 event。

- [x] 在 `test_dynamic_kb_updates.py` 先验证初始 kappa=0.8，三次明确失败后严格单调下降，一次明确成功后回升，reset 恢复初值；重复事件不重计，错 episode/未来事件拒绝，未知结果不更新成功/失败计数。
- [x] 实现 alpha0=2.0、beta0=0.5、decay=0.95、failure_weight=1.5。六原因槽为 clearance/reach/nav_stall/collision/precondition/timeout；无法归类独立审计。碰撞一次不自动解释为“高碰撞卡死”。
- [x] 增加 `FactSource.EMPIRICAL_KB` 与明确 schema 迁移，保持硬条件来源白名单不接受经验值。env reset 清空，执行结束后才供下一观察消费；每个 worker 独立实例。
- [x] 为 raw_graph 增加版本化 `kb_reliability`：float32 `[E,R,10,7]`，第一维特征为 kappa，其后六项为失败次数除以 max(1,已分类失败总数)；另有 bool `[E,R,10]` 有效掩码。无持久身份的项无效，不能伪装成有经验。已有 C6 三开关与 KB 开关分别记录。
- [x] 在 `test_nsr_kb_integration.py` 验证跨 worker 隔离、重排等变、关闭扩展保留旧输入 ABI、旧 Replay 不静默读取新 schema。训练原型先验默认关闭，开启须有训练来源 hash。
- [x] 瑞鸿接入 `rule_prob * sigmoid(logit(kappa) + lambda_res * residual)`；验收零残差且规则为真时输出 0.8，不能要求为 1。执行成功损失与硬合法性监督分开。运行测试并提交。

**完成标准：** 真实反馈能更新后续风险判断，且不污染规则真值或跨测试 episode 泄露。规则乘法项为 0 时残差无法恢复该计划，不宣称已解决规则误拒。

### Task 4: 白盒解释与长期协同接入

**负责人：** 婴齐解释器；瑞鸿 Critic/在线重排；浩轩诊断。

**接口提案：** `SymbolicFeasibilityExplainer.explain(frame, plan, *, kb_facts=(), forecasts=None, scores=None) -> dict`。输出计划/control 身份、已知阻塞与未知原因、证据引用、规则概率/经验概率/综合评分及可用性。预测必须绑定同一 origin、候选动作、horizon、实体和模型版本。

- [x] 在 `test_explainer_attribution.py` 写多阻塞、缺证、无 Forecast 测试：无预测时概率/反事实增益为空；通道级概率不得伪造为 Check 概率。
- [x] 实现解释器，直接复用 Condition.checks/reason。反事实解锁建议需要同一起点的配对动作预测；只有规则关系时标为未验证建议。
- [x] 瑞鸿将各机器人解锁条件与交互可执行摘要接入 Critic/slowval；在已合法候选内做 Top-8 重排，交互保底最多 4 个，H_plan=0/1/3/5，固定 padding=8。
- [x] 用开门、按梯、工具交接等真实有证据场景，验证 A 的动作改变 B 的条件预测；分别报告条件变化、推理变化与任务收益，不用一条解释文本替代协同证据。
- [x] 跑解释、重排和置换回归测试，输出真实样例 JSON 并提交。轻量解码器、BC 退火作为独立开关增量验证，避免同时改变全部模块后无法归因。

**完成标准：** 能解释计划何处受阻，以及有依据地预测哪个动作能改变队友条件；不承诺 Critic 必然获得正收益。

### Task 5: 更新 benchmark 接入、验证主张、审查交付

**负责人：** 婴齐评估基础设施，玥鑫正式基线/多 seed，瑞鸿协作微实验，浩轩结论审阅。

**接口：** 继续使用 C1 不可变 checkpoint 与 episode_metrics_v2；扩展 experiment manifest 绑定规则版本、条件 schema、KB 参数/先验/初始化、模型版本和开关。原 QA 与正式模型成绩分别存储。

- [ ] 在 `test_nsr_evaluation_contract.py` 固定缺预测时结果为 unavailable、有效分母为 0；任何 schema/先验/规则 hash 不匹配均拒跑，不能填零充数。
- [ ] 复用 C1/C2/C5/C6，补 KB 来源与 reset 审计；评测 H=1/5/10/20 条件 AP/Brier 与跃迁指标、真实任务完成率/碰撞/步数、采样预算及分阶段延迟。
- [ ] 解释性：500 个去重非法候选核对 Check/reason，报告分层分母与一致率。样本效率：固定模型容量、解码器、BC、教师池和环境预算，对比 NSR/BlackBox/No-Feas。长期协同：固定场景配对干预，报告其他机器人条件与后续任务变化。
- [ ] 新建独立压力协议，固定 Dev 资产、规则屏蔽、故障位置/随机流、替代动作及度量窗口；比较静态规则/动态 KB/KB+残差。不存在替代动作或缺反馈的样例不得悄悄剔除。实际执行门禁保持。
- [ ] 迁移后跑相关回归，完成 Ponytail 审查与真实 smoke，输出已通过/缺依赖/未达标清单。婴齐代码按已授权范围推送 `feat/yingqi-nsr-infra` 并核对远端 SHA；队友代码按其分支协作，不代推。

**完成标准：** 工程接口与测试通过可交付；论文主张必须由真实对照实验另行支持。原文性能阈值是验收目标，未达到需如实报告。

## 对当前 benchmark 的影响

- 保留：原 A60/B120 场景、TaskIR、种子、扰动、奖励、预算、硬门禁，以及全部历史结果。
- 继续：独立冻结 v3 参考策略 QA。独立核验90条已完成，31 witness_success/59 unresolved/0 operational_error/missing；A21/60、B默认10/30，不代表B120全扰动或模型成绩。
- 修改：正式模型 adapter、输入 schema、checkpoint/规则/KB 绑定、解释与条件指标、profile。修改发生在 NSR 工作树，另起结果目录。
- 新增：NSR 压力协议、条件跃迁与协作微实验。使用独立协议 ID；不修改原封套再沿用旧 hash。
- 重新评测：新模型在同一冻结 A/B 上产生新成绩。旧 QA 见证不是 NSR 模型成绩；旧成绩不覆盖。若未来改变实际硬门禁/技能/任务或预算，须另建 benchmark 版本并统一重测对照。

## 执行与估时

先完成任务 1–2 的最小闭环，再加入任务 3–4，最后任务 5 做集成验收。KB 与解释器的纯模块工作可以先准备，实际接入依赖真实证据和模型接口。
用户已批准完整实施并在暂停后恢复；Task1–5工程实现、受控Dev检查已执行。正式研究配置另行批准。沿用已采用的分任务实现、独立审查与最终 Ponytail 流程。
研发总工期须在真实 Dev 条件覆盖、模型更新耗时和最小闭环 smoke 后估算；当前可测的旧 QA 剩余 84 条运行约 4–6 小时，不代表 NSR 架构开发时间。

## 计划自检

已覆盖条件抽取、动作条件预测、纯规则推理、动态 KB、解释、协同决策和三项研究主张的实验；原分工仍保留为历史，完整工程实现由本分支按用户授权交付。Review Focus 五项均有归属任务。实际实现前各负责人固定其接口细节与测试命令；本路线不把未交付接口当成可直接运行代码。

### Task 6: 十万条回放的无损内存压缩（用户新增，2026-12-09）

用户明确保留 NSR / BlackBox / No-Feas 的100000条Replay容量，要求先实现压缩再运行，不采用缩容。现测1210982 bytes/transition，仅原始数组约121.10GB；不能把磁盘文件压缩当作内存压缩，也不能据单条reset宣称全量容量可运行。

- 复用实际上游Replay接口和现有依赖，先核对采样、并发worker、序列边界、priority与checkpoint保存恢复语义。
- 默认无损压缩：恢复后的dtype、shape、数值与mask逐字节一致，不量化、不丢字段、不改变环境/优化预算、终止与采样规则；三组同设置。
- 不先预分配完整100000条原始数组，不让每个小批次解压全库。新增存储格式明确版本与来源绑定，坏块/恢复不兼容显式报错。
- 真实保存数据测压缩比、常驻内存、采样解压时间；报告样本范围/代表性和瞬时batch开销。没有实际完整配置证据，不声称默认24GB训练可运行。
- 进行覆盖真实Replay调用、序列与checkpoint恢复的有意义回归；Task6独立审查后进入唯一一次完整架构全分支Ponytail审查和已授权功能分支推送。

Task5评测工程继续；Task6串行实施，正式100000条运行须等压缩与资源验证完成。具体最小存储设计待replay-compression-facts.md事实核查，避免改写采样器或引入无关框架。

## Task5工程验收现状（研究验收单独保留）
实际评测、来源/reset拒跑、公平三arm、压力和物理配对入口已交付；Task2实测template计时项已关闭。Task5原清单中的500归因目标目前75/500，正式样本效率/压力/协同实验未做；这些未勾选项是科学/样本/最终review限制，不是仍在等待模型接口。测试与来源hash见task-5-report/interface。原QA协议不变，最终全分支审查与推送在下述已批准Task6完成之后。
