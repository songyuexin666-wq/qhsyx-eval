# LIFT-NSR 最终合流基线状态与按步骤零冲突分工方案

> **统一代码仓库**：`https://github.com/13825776683/IJCAI.git`（`main` 已合入瑞鸿最新验证版 `fcd3ce7` 与婴齐经独立审查通过的 NSR Tasks 1–5 完整版 `7147b3a`，全套跨环境回归 **277 passed / 0 failed**）。  
> **统筹模式**：本文档**不设固定日历排期、不预先绑定单一投稿会议**，全部工作严格按 **Step A → Step H** 的前置依赖与单人所有权推进；最终目标会议由**浩轩**依据实验完成度与定量结果在 **Step H** 统一拍板。

---

## 一、截至目前已完成并验证的工作清单（严禁重复开发）

以下模块均已合并至 `main` 并通过跨环境自动化回归验证（全仓 182 个 `.py` 文件 AST 零错误、`c3-dreamer` 真实 `pytest` **242 passed, 9 skipped, 0 failed**、`c3-habitat` 真实 `pytest` **35 passed, 0 failed**）：

1. **M1 置换等变策略与语义动力学底座（已完成）**
   - 无槽位候选物理语义契约（`candidate_semantics.py`）、结构化门禁与执行回执（`feasibility_evidence.py`）；
   - 置换等变 `Set-Actor` 与纯语义 `Action RSSM`（`c3_semantic_set.py`、`c3_dreamerv3_graph_agent.py`），实测菜单洗牌一致率 **540/540 (100%)**。
2. **Layer 1 统一 6 态证据契约与真实因果采集（已完成）**
   - `feasibility_contract.py (v3)`（`reachable / interactable / task_ready` 3 通道 × 10 技能 + 6 态防伪掩码，同时保留 `joint_resource_authority` 与 `entity_families`）；
   - `feasibility_adapter.py`、`feasibility_tensor.py`（`[E, R, 10, 3]` 张量与 `TransitionSupervision`）；
   - 瑞鸿真实证据链路：`feasibility_delivery.py`、`closed_door_gate.py`（闭门门禁）、`persistent_conditions.py`（超活跃绑定持久实体条件）、`task_goal_conditions.py`、`operator_query_conditions.py`（持久操作查询，已对齐统一单车可达性 scope）。
3. **Layer 1/3 动态语义知识库与执行残差底座（已完成，独立审查 SpecPASS）**
   - `dynamic_semantic_kb.py`（Beta/EMA 经验置信度与 6 维失败直方图、`env.reset()` 强制清空与 `kb_reset.json` 审计）；
   - `c3_empirical.py`（`ExecutionResidualHead` 执行残差学习）与 `raw_graph.py`（KB 特征注入 + **C6 三正交记忆开关**）。
4. **Layer 2 条件-效应预测头与正确性修复（工程已完成，科学性能待攻关）**
   - 统一主干头 `c3_condition_effect.py` 与瑞鸿正确性修复版 `condition_effect_ninjax.py`（已别名为 `ConditionEffectNinjaxHead` 无遮蔽共存：含联合 MLP、实体/动作精确对齐、0→1 净整跃迁步 4× 加权）+ `candidate_feasibility.py`（候选掩码与语义 `HOLD` 回退）；
   - **诚实边界标注**：一步 Δ 分支已获得初步 Dev 正证据，但**主条件状态头在严格开环 `h1/h5` 下的泛化排序尚未超越强先验**（这是下一阶段 Step C 的唯一核心攻关点）。
5. **Layer 3/4 可微推理器、白盒解释器与协作策略（工程已完成，独立审查 SpecPASS）**
   - GPU 可微软逻辑推理器 `c3_feasibility_reasoner.py`（纯 JAX 未来模板推演）；
   - 白盒符号归因解释器 `symbolic_feasibility_explainer.py` + `explain_c3_feasibility.py`（实测 75/75 非法候选 `Check/reason` 一致率 100%）；
   - 协作决策与训练策略 `c3_nsr_policy.py`（Critic 未知安全摘要、Top-8 在线重排、轻量解码器、BC 自动退火与优势过滤）。
6. **工程审计门禁、公平评测体系与 QA 底座（已完成）**
   - **C1**（折扣 Return + 不可变 ckpt 锁定：`c3_evaluation_contract.py` / `evaluate_c3_policy.py`）、**C2**（采样与 BC 解耦：`c3_training_provenance.py`）、**C5**（独立性审计：`c3_holdout_audit.py`）；
   - 三臂共享主干公平消融入口（`nsr / blackbox / no_feas`：`c3_nsr_baselines.py` / `c3_nsr_experiments.py` / `c3_nsr_evaluation.py`）、残缺规则压力入口（`c3_nsr_stress.py`）、配对反事实入口（`run_c3_nsr_pair.py`）与延迟剖析入口（`profile_c3_latency_and_menu.py`）；
   - **Suite 可解性 QA v3 全部 90/90 回合独立核验完成**（31 witness_success / 59 unresolved / 0 operational_error）；
   - 玥鑫统一实验入口、`PolicyAdapter`、双卡 `run_registry.csv` 及多轮 2000 步 Dev smoke（含 `slot_ablation`）与初步 Dev 评估已跑通（待 push 备份并对齐最新 `main`）。

---

## 二、零冲突单人所有权边界（绝对互斥规则）

为彻底杜绝“两人同时改同一层”的重工现象，严格执行**四不越界铁律**：

| 成员 | 专属分支 | 唯一负责边界（Single Owner） | 明确禁止触碰范围 |
|---|---|---|---|
| **婴齐**（前期收口退场） | `feat/yingqi-nsr-infra` | 仅负责 **Replay 100k 无损压缩（Task 6）** 与 **Suite-A/B 正式封存移交**，完成后书面交接退出 | 不再新增模型结构、不调训练超参、不跑正式对比实验 |
| **瑞鸿**（核心模型与专项实验） | `feat/ruihong-lift-nsr` | 仅负责 **统一主干条件头泛化攻关、Dev 闭环胜出、架构冻结**，以及冻结后的 **Suite-C 微实验 / 消融 B / Pareto & p95** | 不碰正式封存 Suite-A/B 测试集、不重复写基线训练器、不再另建平行于 `c3_condition_effect.py` 的第二套 NSR 链路 |
| **玥鑫**（主实验与独立裁判） | `feat/yuexin-baselines-eval` | 仅负责 **保管封存 Suite-A/B、全部基线与主表多 Seed 训练、消融 A（样本效率）、一次性开封评测与统计制表** | 不修改核心世界模型/推理器架构代码 |
| **浩轩**（统筹/主笔/会议决策） | `feat/haoxuan-paper-diag` | 仅负责 **论文通用主体撰写、白盒归因诊断反哺、架构冻结与实验封版签收、最终投稿会议拍板与终稿交付** | 不修改底层训练器与 Replay 引擎代码 |

---

## 三、按步骤推进路线图（Step A → Step H，无日历绑死）

```
[Step A: 婴齐 Replay 100k 压缩] ──┐
[Step B: 婴齐 Suite-A/B 封存退场] ─┼──► [Step E: 玥鑫接管 Suite 并先行跑通基线] ──┐
[Step C: 瑞鸿统一主干泛化与Dev闭环]─┤                                               ├──► [Step F: 玥鑫主实验+消融A+开封统计] ──┐
[Step G: 浩轩白盒诊断与通用初稿]  ──┴──► [Step D: 瑞鸿冻结模型 + Suite-C + 消融B] ──┘                                       ├──► [Step H: 浩轩定档选会与终稿交付]
```

| 步骤 | 唯一负责人 | 前置依赖 | 具体执行内容 | 完成判据（Pass Gate） |
|---|---|---|---|---|
| **Step A** | **婴齐** | 最新 `main` | 恢复已暂停的 Task 6 WIP（`952ac9e` 无损 zlib Replay 压缩），补齐保存语义/Prefetch/caller 测试与独立审查，运行 **100,000 容量无损内存压测**并合入 `main`。 | 100k 容量无 OOM、字节级无损还原、独立审查通过、合入 `main` 回归全绿。 |
| **Step B** | **婴齐** | QA v3 报告（已完成） | 基于已完成的 90 回合 QA v3 正式核定并封存不可变 **Suite-A（未见场景）**与 **Suite-B（新任务+扰动+残缺规则）**哈希包，跑通 1 次 `c3_nsr_benchmark.py derive` 校验后移交玥鑫，并交付 1 页《交接清单》**正式退场**。 | 玥鑫签收不可变 Suite-A/B 哈希包（对瑞鸿盲测）；浩轩与瑞鸿签收交接清单。 |
| **Step C** | **瑞鸿** | 最新 `main` + Step A | 仅基于 `main` 统一主干，集中攻克**主条件状态头在严格开环 `h1/h5` 的泛化瓶颈**（改进跨房间条件表征与监督校准），校准阈值 `τ`，并在 **Dev 5 场景集**跑通完整 `LIFT-NSR`（KB + 推理器 + Critic 摘要 + Top-8 重排 + 退火 BC）闭环验证。 | ① 严格开环 `h1/h5` unlock AP 显著优于 `persistence` 与 `train-prior`；② Dev 闭环交互完成率（含 cups）与碰撞优于 `DreamerV3-Graph` 与旧版 `LIFT v1`；③ 无净收益的子模块果断关闭裁剪。 |
| **Step D** | **瑞鸿** | Step C 通过 + 浩轩签收冻结 | 将 Step C 胜出版本合入 `main` 并打不可变标签 **`v2.1-nsr-frozen`**；冻结后依次完成三项专项实验：① **Suite-C 反事实协作微实验**（`split_floor / tool_return`）；② **杀手消融 B（残缺规则库下静态规则 vs 动态 KB+残差自修正）**；③ 零训练成本 `H_plan` Pareto 曲线与 `K=8..64` / p95 延迟剖析，并产出技术附录与匿名复现包。 | 三项专项实验均产出带不可变哈希的报告 JSON；残缺规则下动态 KB 避坑率与完成率显著优于静态规则。 |
| **Step E** | **玥鑫** | Step B（Suite 封存） | 先将本地 7 提交（`bb57bdf`）push 备份再 `merge origin/main` 对齐最新统一入口；接管封存 Suite-A/B 后，**无需等待 Step C 冻结**，直接并行完成全部基线的多 Seed 训练与评测准备：`Priority`、`PPO`、`PPO + Same-Teacher BC`、`MAPPO + BC`、`DreamerV3-Graph (no_feas)`。 | 全部基线按统一任务池、观测 ABI、教师池与环境预算完成训练并登记 `run_registry.csv`。 |
| **Step F** | **玥鑫** | Step D 冻结标签 + Step E | 拉取 `v2.1-nsr-frozen`，使用完全一致的多 Seed 与预算跑完 **`LIFT-NSR`** 与 **`M2-BlackBox（杀手消融 A：不同环境步样本效率曲线）`**；全部模型训练冻结后，**一次性开封 Suite-A & Suite-B** 执行全配对闭环与开环评估，自动生成主表、分场景表、配对 Bootstrap 95% CI 与 `table_provenance.json`。 | 不可变 `experiment_manifest.json` 校验通过，零静默跳过，每项指标均可溯源到具体 checkpoint 与日志哈希。 |
| **Step G** | **浩轩** | 最新 `main`（与 Step A–E 并行） | ① 维护**会议无关**的通用论文主体（Abstract 骨架、Intro、Related Work、Method Sec 3：任意 $N$ 机器人 POMDP、6 态防伪契约、条件演化、动态 KB 与可微推理器）；② 调用已入库的 `explain_c3_feasibility.py` 对 Step C 的 Dev 闭环做白盒失败归因反哺（将归因审计样本由 75 扩至 500）；③ 主持 Step C→D 的 `v2.1-nsr-frozen` 架构冻结评审。 | 通用主体初稿就位；500 样本白盒归因一致率统计完成；架构冻结签字落盘。 |
| **Step H** | **浩轩** | Step D + Step F 全部锁数 | 汇总主表（Suite-A/B）、消融 A（样本效率）、消融 B（残缺规则自修正）、Suite-C（反事实协作）与白盒解释案例热力图，按下方**成果定档与选会决策矩阵**拍板目标会议，随后套用目标会议 LaTeX 模板完成制图、压页、诚实 Limitations、双盲审查与提交。 | 论文每条主张与数字 100% 绑定 `table_provenance.json`，完成目标会议正式投稿。 |

---

## 四、供浩轩拍板的“成果定档与投稿会议决策矩阵”（Step H 使用）

| 最终实验成果档位 | 核心达标信号 | 建议叙事定位与目标会议策略 |
|---|---|---|
| **Tier-A（全线强突破）** | Suite-A/B 主表 3-seed 显著优于全部基线（CI 不重叠）+ 消融 A 样本效率显著胜出 + 消融 B 残缺规则自愈显著胜出 + Suite-C 因果链闭环 + 归因一致率 ≥90% | 主打“**Neuro-Symbolic Condition-Effect World Model + Dynamic Feasibility Reasoner**”完整故事，直接冲击 **AI / RL / 机器人顶级综合会议主轨**（如 NeurIPS / ICML / ICLR / IJCAI / AAAI / RSS / CoRL，视届时截稿窗口择优）。 |
| **Tier-B（系统与可解释性突出、部分指标持平）** | 主表稳赢旧版与纯 RL、与强 BC 持平或局部胜出，但**白盒归因、残缺规则自愈（消融 B）与长程跨机器人协作（Suite-C）证据极强** | 聚焦“**异构多机器人可解释可行性推理与安全协作规划**”，优先瞄准 **机器人/多智能体顶会**（如 ICRA / IROS / CoRL / AAMAS / RA-L）或 AI 顶会的应用/机器人专题轨。 |
| **Tier-C（仅工程底座完成、主状态头泛化未破局）** | Step C 严格开环主状态头仍未稳定超越强先验，或 Dev/Suite-A 增益不稳定 | **果断暂缓仓促投稿**，回退至 Step C 补足跨场景数据多样性与条件表征，避免重复遭遇审稿人关于“可行性预测跑不过静态先验”的硬伤拒稿。 |

---

## 五、全员立即同步命令（统一对齐最终 `main`）

```bash
# 1. 先把自己分支尚未推送的本地提交 push 备份（尤其玥鑫的 bb57bdf）
git push origin feat/<你的分支名>

# 2. 拉取已验证全绿的最终合流 main 并合入个人分支
git fetch origin
git checkout feat/<你的分支名>
git merge origin/main
```
