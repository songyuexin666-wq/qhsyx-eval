# LIFT-NSR 整体代码框架与四人精细分工流程（2026-12-08 统一基线版）

> **统一代码仓库**：`https://github.com/13825776683/IJCAI.git`（已将瑞鸿已验收的 C1–C3 `5e898f7` 与 M2 阶段 1–3 `3c8c354` 完整同步至 `main`，全队即日起统一基于本仓库分支协作！）  
> **投稿倒计时**：IJCAI 2027 摘要截止 `2027-01-04 23:59 AoE`（余 27 天）；全文含附录截止 `2027-01-11 23:59 AoE`（余 34 天）；**Gate 1 架构冻结：`2026-12-14 晚`**。

---

## 一、已同步至 `IJCAI/main` 的现成代码基线（直接复用，严禁重复造轮子！）

截至 `2026-12-08`，以下经过严格验收的核心代码**均已合入 `13825776683/IJCAI` 的 `main` 分支**：

1. **M1 + C1 证据底座（同步自 `5e898f7`，14 个功能文件，50 项核心单测 + 540/540 菜单洗牌 100% 一致）**：
   - `graph_scorer/graph_scorer/c3/planning/candidate_semantics.py`：无槽位候选物理语义契约；
   - `graph_scorer/graph_scorer/c3/planning/feasibility_evidence.py`：结构化 `admission_record`（门禁证据）与 `execution_record`（真实执行成败与碰撞回执）；
   - `graph_scorer/scripts/c3_semantic_set.py` + `c3_dreamerv3_graph_agent.py`：置换等变 **Set-Actor** + 纯语义 **Action RSSM**；
   - `raw_graph.py`、`high_level_skills.py`、`upstream_observed.py`、`train_c3_dreamerv3_official.py`、`evaluate_c3_policy.py`、`evaluate_c3_world_model.py` 等配套更新。
2. **Layer 1 条件契约与证据张量底座（同步自 `3c8c354`，3 个新模块，45 项验证全绿）**：
   - `graph_scorer/graph_scorer/c3/planning/feasibility_contract.py`：定义 `SCHEMA_VERSION = 'entity_skill_feasibility_v1'`、`CHANNELS = ('reachable', 'interactable', 'task_ready')`、10 类 `RequestArm` 技能、6 种标签掩码状态（`padding / not_applicable / unknown_applicability / unknown_value / known_false / known_true`，严禁把“未知”伪造成“假”）、`Boundary`、`Fact`、`Check`、`Condition(state, scope, checks, reason)`、`conjunction`、`Forecast`、`EntityContext`；
   - `graph_scorer/graph_scorer/c3/planning/feasibility_adapter.py`：`EvidenceBook`（仅接受同边界、带 SHA256 证据的 `Fact`）、`ConditionFrame`、`adapt_snapshot`（提取门/按钮/PICK/PLACE/楼梯等条件及具体阻塞原因）；
   - `graph_scorer/graph_scorer/c3/planning/feasibility_tensor.py`：`TensorBatch`（`[E, R, 10, 3]` 张量 + `skill_avail`）、`TransitionSupervision`（相邻步实体上下文精准配对）、带 SHA256 审计的 NPZ Replay 读写。
3. **历史基线参考脚本（已同步至 `feat/yuexin-baselines-eval` 分支）**：
   - `baselines/legacy/train_c3_{ppo,mappo,modelfree}_baseline.py`
   - `baselines/ppo_bc_graph_gru/trainer_source.py`（匹配 `GraphEncoder256×3+GRU256` 的循环 `PPO+BC` 首轮实现）

---

## 二、LIFT-NSR 整体四层代码框架（直接长在 `5e898f7 + 3c8c354` 之上）

核心思路：**世界模型不再黑箱预测无意义的菜单槽位长度，而是学习当前动作如何改变结构化的语义/物理条件（`reachable / interactable / task_ready` 及其底层门/梯/持有/净空条件），再由双态等价的动态语义可行性推理器结合动态知识库 $\mathcal{K}_t$ 推导出未来可行性与白盒阻塞原因。**

| 层级 | 文件模块 | 当前状态 | 本轮增量改造内容 |
|---|---|---|---|
| **Layer 1：证据边界、条件契约与动态语义知识库** | **已有**：`feasibility_contract.py`、`feasibility_adapter.py`、`feasibility_tensor.py`、`feasibility_evidence.py`<br>**新增**：`feasibility_kb.py`、`symbolic_explainer.py`<br>**改造**：`raw_graph.py`、`action_space.py` | **基础已完成（`3c8c354`）**<br>动态 KB 与解释器由**婴齐**接续补齐 | 1. 在 `feasibility_contract.py` 新增 `FactSource.EMPIRICAL_KB`；<br>2. 新增 `feasibility_kb.py`（`DynamicSemanticKB`）：接收 `execution_record` 动态更新 `(EntityContext/target_kind, embodiment, skill)` 的 Beta/EMA 可行置信度 $\kappa_t$ 与 6 维失败原因直方图，并在 `env.reset()` 强制清空防泄露；<br>3. 新增 `symbolic_explainer.py`：直接消费 `Condition.checks/reason` 与模型 `Forecast` 输出白盒瓶颈归因与解锁建议；<br>4. 在 `raw_graph.py` 注入 `kb_reliability` 并拆分 C6 正交开关（`include_history / include_topology / adaptive_history_enabled`）。 |
| **Layer 2：条件-效应世界模型** | **已有**：`c3_semantic_set.py`（Set-Actor + 纯语义 RSSM）<br>**改造**：`c3_dreamerv3_graph_agent.py` | **M1 已完成（`5e898f7`）**<br>条件预测头与解码器瘦身由**瑞鸿**主攻 | 1. 接入真实 Dev 采集/编译/manifest 回执到 `EvidenceBook`（`M2-real-dev-evidence-integration`）；<br>2. 新增 `ConditionEffectHead`：从潜状态 $z_{t+1}$ 预测 `[E, R, 10, 3]` 条件概率 $\hat{c}_{t+1}$ 及跃迁增量 $\Delta \hat{c}_{t+1}$，仅在 `TransitionSupervision` 的 `known & applicable & applicability_known` 有效掩码上计算 Class-Balanced Focal BCE；<br>3. 瘦身任务子图解码器（取消 192 拓扑 + 96 历史全量重建，全模型由 42.33M → **≤18M**，提速 2×+）。 |
| **Layer 3：GPU 可微语义可行性推理器（JAX）** | **新增**：`scripts/c3_feasibility_reasoner.py` | 由**瑞鸿**实现，与**婴齐**联合做双态等价核验 | 纯 JAX 张量运算（零 CPU 回调，<0.5ms/步）：<br>• **规则软逻辑项（与 `feasibility_contract.conjunction` 双态等价）**：$\hat{\ell}_{\text{rule}}(e,r,s) = \prod_{c \in \{\text{reach, interact, task\_ready}\}} \hat{p}_{e,r,s,c}$；<br>• **动态知识库 + 神经残差校正项**：$\hat{\ell} = \hat{\ell}_{\text{rule}} \cdot \sigma(\text{logit}(\kappa_t) + \lambda_{\text{res}} g_\psi(z_{t+h}, \phi(a_k), f_{\text{hist}}))$（专门补齐残缺/隐性物理约束，正面防 EJho 死规则质疑）；<br>• 想象空掩码回退显式语义 `HOLD`（C4）。 |
| **Layer 4：可行性条件化决策、M3 重排与 M4a 退火 BC** | **改造**：`c3_dreamerv3_graph_agent.py`、`train_c3_dreamerv3_official.py` | 由**瑞鸿**主攻（C2 解耦由**婴齐**配合） | 1. **Feasibility-Conditioned Critic**：将各机器人解锁实体数与跨车条件增益 $\Delta F$ 拼入 Critic；<br>2. **M3 在线 Top-8 条件推演重排**（交互保底，GPU 并行展开 $H_{\text{plan}} \in \{0,1,3,5\}$ 步，增量 p95 约 5–15ms）；<br>3. **M4a**：修复纯导航步软目标全标 1.0 缺陷 + 自动退火/优势过滤 BC + C2 采样/BC 彻底解耦。 |

---

## 三、逐阶段验证门禁（Step 1 → Step 6）

| 阶段 | 负责 | 具体验证项 | 自动化脚本与通过门槛 |
|---|---|---|---|
| **Step 1（12/08）** | 瑞鸿 + 婴齐 | 1. 真实 Dev 回执接入 `EvidenceBook`，统计 `known` 覆盖率与相邻步转移匹配率；<br>2. `C6` 三正交开关单测 + 0 上帝视角泄露校验。 | 真实 Dev 转移匹配率与 `known` 覆盖审计报告；`test_orthogonal_ablations.py` 全绿。 |
| **Step 2（12/09–10）** | 婴齐 | 1. `DynamicSemanticKB` 失败降权、成功回升、跨 episode 清空隔离；<br>2. **残缺规则测试**（关闭净空检查后 2–3 次失败回执自动降权避坑）；<br>3. C1（折扣 Return + 不可变 ckpt）、C2（BC×采样 2×2 解耦）、C5（严格 scene-disjoint + 轨迹指纹）。 | `test_dynamic_kb_updates.py`、`test_return_and_ckpt_binding.py`、`test_bc_sampling_decoupling.py`、`test_holdout_independence_v2.py` 全绿；残缺规则避坑率 ≥90%。 |
| **Step 3（12/09–11）** | 瑞鸿 | 1. `ConditionEffectHead` 1/5/10/20 步开环条件跃迁 AP；<br>2. 全模型参数量 ≤18M、单步更新提速 ≥40%；<br>3. 菜单置换等变回归保持 **540/540 (100%)**。 | `test_condition_effect_head.py`；条件跃迁 AP 显著高于 `persistence` 与 `train-prior`。 |
| **Step 4（12/11–12）** | 瑞鸿 + 婴齐 | 1. GPU JAX `DifferentiableFeasibilityReasoner` 与 CPU `feasibility_contract.conjunction` 二值误差 `<1e-6`；<br>2. 梯度贯通无 NaN，15 步想象额外开销 `<10%`；<br>3. 500 非法候选白盒瓶颈归因一致率 `≥90%`。 | `test_differentiable_reasoner.py`、`test_explainer_attribution.py` 全绿。 |
| **Step 5（12/12–14 · Gate 1）** | 瑞鸿（浩轩验收） | 1. M4a 纯导航软目标 3 反例通过；<br>2. Dev 5 场景闭环：`LIFT-NSR` 优于 `LIFT v1` 与 `DreamerV3-Graph`（扭转 cups 倒挂）；<br>3. M3 重排 `H=0/1/3/5` 增量 p95 `<20ms`。 | **12/14 晚冻结 `v2.1-nsr-frozen`**（无收益子模块当晚果断裁剪）。 |
| **Step 6（12/15–25 · Gate 2）** | 玥鑫 + 瑞鸿 + 浩轩 | 1. 主表 3-seed（Suite-A 未见场景 + Suite-B 扰动）：`LIFT-NSR` vs `DreamerV3-Graph` vs `PPO+同老师BC` vs `MAPPO+BC` vs `Priority`；<br>2. **杀手消融 A**（样本效率：NSR vs BlackBox vs No-Feas）；<br>3. **杀手消融 B**（残缺规则自修正：动态 KB+残差 vs 静态规则）；<br>4. **Suite-C 反事实协作微实验**（依托 `split_floor/tool_return`）+ `K=8..64` & p95。 | 不可变 `experiment_manifest.json` + 配对 Bootstrap 95% CI 全通过。 |

---

## 四、四人实名精细分工与分支归属（统一仓库 `13825776683/IJCAI`）

| 成员 | 参与周期 | 专属分支 | 核心职责与交付物（已扣除瑞鸿完成的 `5e898f7 + 3c8c354`） |
|---|---|---|---|
| **婴齐** | **仅前期**<br>`12/08–12/14` | `feat/yingqi-nsr-infra` | 无需重写条件契约，直接基于已同步的 `feasibility_contract/adapter/tensor` 聚焦高价值闭环交付：<br>• `12/08–09`：实现 `feasibility_kb.py`（`DynamicSemanticKB`）+ `symbolic_explainer.py` + `raw_graph.py` 注入与 C6 正交开关，跑通 Step 2 单测；<br>• `12/10–11`：落地 **C1**（折扣 Return + 不可变 ckpt）、**C2**（BC/采样解耦）、**C5**（独立性审计 v2），联合玥鑫封存 **Suite-A/B** 移交玥鑫；<br>• `12/12–13`：优化 `action_space.py` 多样性排序 + 交付一键 `profile_c3_latency_and_menu.py`（K 截断 + p95 + 归因准确率）并配合瑞鸿完成 Step 4 双态等价核验；<br>• `12/14`：合入 `v2.1-nsr-frozen`、书面交接后**圆满退出**。 |
| **瑞鸿** | 全程<br>`12/08–01/10` | `feat/ruihong-lift-nsr` | • `12/08–10`：完成真实 Dev 回执接入 `EvidenceBook` + `ConditionEffectHead` + 解码器瘦身（≤18M）+ Step 3 验证；<br>• `12/11–12`：实现纯 JAX `c3_feasibility_reasoner.py` + Feasibility-Conditioned Critic + Step 4 验证；<br>• `12/13–14`：实现 M3 在线 Top-8 重排 + M4a 纯导航软目标/自动退火 BC + Dev 集 Gate 1 冻结 `v2.1-nsr-frozen`；<br>• `12/15–25`：跑完 **Suite-C 反事实微实验（`split_floor/tool_return`）** + **杀手消融 B（残缺规则自修正）** + 零成本 `H_plan=0/1/3/5` Pareto 与 p95/K 剖析；<br>• `12/26–01/10`：技术附录与匿名复现代码包。 |
| **玥鑫** | 全程<br>`12/08–01/10`<br>（**独立裁判**） | `feat/yuexin-baselines-eval` | • `12/08–11`：基于已迁入本分支的 `baselines/` 封装统一 `PolicyAdapter`（覆盖 `Priority`、`PPO`、`PPO+Same-Teacher BC`、`MAPPO+BC`、`DreamerV3-Graph`、`M2-BlackBox`），标定双 TITAN RTX 算力，12/11 接收并封存 **Suite-A/B**（对瑞鸿盲测）；<br>• `12/12–14`：**抢跑 `Priority` 评测与 `PPO+BC` / `MAPPO+BC` 3-seed 训练**（消化 ~40% GPU 队列）；<br>• `12/15–25`：主导双卡排程跑完 `LIFT-NSR` / `M2-BlackBox`（消融 A） / `DreamerV3-Graph` 3-seed 训练并一次性开封 Suite-A/B 配对评测；<br>• `12/26–01/10`：自动制表、配对 Bootstrap 95% CI 与 `table_provenance.json` 全量核验。 |
| **浩轩** | 全程<br>`12/08–01/10`<br>（**Release 官**） | `feat/haoxuan-paper-diag` | • `12/08–11`：三审追踪矩阵 + 重写 Sec 3.1/3.2 神经符号形式化（任意 $N$ 机器人 POMDP、条件演化 + 6 态证据契约 + 可微软逻辑推理器）+ IJCAI 7+2 页双栏 LaTeX 骨架与 Intro/Related/Method 初稿；<br>• `12/12–14`：结合白盒解释器做 Dev 失败归因反哺瑞鸿 + 重绘 Fig 1/2 新架构图 + 主持 **Gate 1（12/14）**与婴齐交接验收；<br>• `12/15–25`：实时绘制样本效率曲线（消融 A）、残缺规则自修正图（消融 B）、白盒条件→可行性解锁热力图、Pareto 曲线 + 主持 **Gate 2（12/25）**；<br>• `12/26–01/10`：Sec 4/5 与诚实 Limitations（删旧表 2b）、**01/04 摘要提交**、**01/09 压页 7+2 页与双盲审查、01/10 上传全文**。 |
