# LIFT-NSR 合流主干架构与四人最新分工方案（2026-12-10 统一合流版）

> **统一代码仓库**：`https://github.com/13825776683/IJCAI.git`（**`main` 已完成瑞鸿 `97b378f` 与婴齐经独立审查通过的 NSR Tasks 1–5 `7147b3a` 的无损合流，且全套跨环境回归 277 项测试 0 失败通过！**）
> **投稿倒计时**：Gate 1 架构冻结 **`2026-12-14 晚`（仅余 4 天）**；Gate 2 实验封版 **`2026-12-25 晚`（余 15 天）**；IJCAI 2027 摘要截止 **`2027-01-04 23:59 AoE`（余 25 天）**；全文含附录截止 **`2027-01-11 23:59 AoE`（余 32 天）**。

---

## 一、瑞鸿与婴齐重合代码合流说明（已合并至 `main` 并全绿验真）

在 `2026-12-08` 至 `2026-12-10` 期间，瑞鸿（`feat/ruihong-lift-nsr @ 97b378f`）与婴齐（`nsr-repo @ 7147b3a`，经独立审查 `SpecPASS / QualityShip`；未审的 Task 6 压缩 WIP `952ac9e` 未强合入 `main`）在 `39935f4` 之上各自推进了百余文件。经逐文件审计，双方仅 **12 个代码文件**存在重合（其中 `compare_menu_permutation.py` 与 `verify_c2_policy.py` 逐字节一致，仅 **6 个文件**产生文本冲突），现已全部完成无损合流：

| 冲突/合流模块 | 瑞鸿保留资产（`97b378f`） | 婴齐保留资产（`7147b3a`） | 合流消解与防错机制 |
|---|---|---|---|
| `feasibility_contract.py` & `task_goal_conditions.py` | `CONTEXT_VERSION = v3`、`entity_families=['delivered_binding','compiler_task_goal']` | `FactSource.EMPIRICAL_KB`、`joint_resource_authority='original_hard_execution_gate'`、单车可达性 scope | 两者字段全部保留；将 `task_goal_conditions.py` 的可达性 scope 统一对齐为 `delivered_single_robot_path_reachability`，杜绝张量校验报错。 |
| `feasibility_adapter.py` & `decision.py` & `observations.py` & `sim_semantics.py` & `snapshot.py` | 闭门门禁（`closed_door_gate.py`）、持久实体条件（`persistent_conditions.py`）、`static_hints`、`condition_sources`、`typed_semantics` | 独立单车可达性、`model_history_rows`、实体 `persistent_identity` & `identity_generation`、`MENU_CONTRACT_VERSION` | 全部无损叠加并共存，零语义覆盖。 |
| `upstream_observed.py` & `c3_dreamerv3_habitat_env.py` | `emit_m2_evidence`、`condition_effect_targets`、`condition_manifest.json` 审计 | `nsr_enabled`、`kb_enabled`（`DynamicSemanticKB`）、白盒解释器逐帧输出、C6 正交记忆开关 | 按配置开关正交隔离，两套观测扩展与审计回执均完整可用。 |
| `c3_dreamerv3_graph_agent.py` & `train_c3_dreamerv3_official.py` | `ConditionEffectNinjaxHead`（别名防遮蔽）、`candidate_feasibility.py` 候选掩码与 `HOLD` 回退 | `c3_condition_effect.ConditionEffectHead`、`DifferentiableFeasibilityReasoner`、`ExecutionResidualHead`、`c3_nsr_policy.py`（Critic 摘要/Top-8 重排/轻量解码器/BC 退火）、C1/C2/C5 溯源与门禁 | 解决 `ConditionEffectHead` 同名导入遮蔽 bug；显式互斥保护 `nsr_schema` 与 `condition_candidate_mask`；Replay 回调链无损串联。 |

**合流后实测回归验证（远端服务器隔离环境 `/tmp/ijcai_merge_verify`）**：
- 全仓 **181 个 `.py` 文件** AST 语法检查 100% 通过，零冲突标记；
- `c3-dreamer`（JAX）：核心 `pytest` 15 组 **167 passed, 9 skipped, 0 failed** + 基础测试 **75 passed, 0 failed** + 瑞鸿/婴齐双头共存与 `candidate_feasibility` 烟测通过；
- `c3-habitat`（Habitat）：环境/KB/候选 ABI/观测集成 `pytest` **35 passed, 0 failed**；
- **合计 277 项真实测试通过、0 失败**。

---

## 二、唯一主干架构拍板（终结双线重工，冲刺 12/14 Gate 1）

即日起全队基于最新 `main` 开发，**严禁再平行维护两套 NSR 主链路**，明确唯一主干分工边界如下：

1. **基础设施、KB、推理器、解释器、评测与审计主干（直接复用婴齐已入 `main` 的 7147b3a 全栈模块）**：
   - 动态知识库：`dynamic_semantic_kb.py` + `c3_empirical.py`（Beta/EMA 置信度 + 神经残差 + episode 重置隔离）；
   - GPU 可微推理器与白盒解释器：`c3_feasibility_reasoner.py` + `symbolic_feasibility_explainer.py` + `explain_c3_feasibility.py`；
   - 协作策略、重排与退火：`c3_nsr_policy.py`（Critic 摘要、Top-8 重排、轻量解码器、BC 退火/过滤）；
   - 工程门禁与评测体系：`c3_holdout_audit.py`（C5）、`c3_evaluation_contract.py`（C1）、`c3_training_provenance.py`（C2）、`c3_benchmark_suites.py`、`c3_nsr_evaluation.py`、`c3_nsr_experiments.py`、`c3_nsr_baselines.py`、`c3_nsr_stress.py`、`profile_c3_latency_and_menu.py`。
2. **条件特征泛化与世界模型性能攻关（由瑞鸿直接接入统一主干 `c3_condition_effect.py` / `SemanticSetAgent`）**：
   - 瑞鸿已精准定位主状态头跨房间泛化的核心瓶颈（Dev 查询 ID 在训练中重合度仅 `17.3%–27.9%`），正在验证 **54 维纯物理语义查询特征（`condition_query_features.py`）** 替代 ID 嵌入；
   - 验证有效后，**直接将该 54 维物理查询特征与真实因果事件采集器（`closed_door_gate.py` + `operator_query_conditions.py`）接入统一主干的 `c3_condition_effect.py` / `nsr_delivered.py`**，形成唯一、可跨房间泛化的 **`v2.1-nsr-frozen`**！

---

## 三、最新四人精细分工（2026-12-10 → 2027-01-10，距 Gate 1 仅余 4 天）

> **核心调整说明**：婴齐原定 `12/08–12/14` 的绝大多数核心交付（C1/C2/C5/C6、DynamicSemanticKB、可微推理器、白盒解释器、协作策略、公平消融与基准框架、QA v3 90 回合验收）**已提前高质量完成并合入 `main`**！剩余 4 天聚焦收口、去重与交接；瑞鸿集中火力攻克唯一科学卡点（物理查询泛化 + Dev 闭环胜出）；玥鑫立即用空闲双卡抢跑基线；浩轩全面提速论文与图表框架。

| 成员 | 参与周期 | 专属分支（先 `git merge origin/main`） | 12/10–12/14（Gate 1 冻结前 4 天）精确职责 | 12/15–01/10（实验与投稿期）精确职责 |
|---|---|---|---|---|
| **婴齐** | **仅前期**<br>`12/10–12/14`<br>（12/14 交接退出） | `feat/yingqi-nsr-infra` | 1. **`12/10–11`（Replay 内存压缩 Task 6 验收）**：完成 `952ac9e` 无损 zlib Replay 压缩的独立审查与 100k 容量内存压测（解决单条 1.23MB → 100k 爆内存风险），合入 `main`；<br>2. **`12/11–12`（Suite-A/B 正式封存移交）**：基于已跑完的 QA v3（90 回合）核定最终封存 Suite-A/B 协议与哈希，正式移交**玥鑫**；<br>3. **`12/13–14`（配合瑞鸿接口收口与退场交接）**：配合瑞鸿将 54 维物理查询接进统一主干并跑通 `v2.1-nsr-frozen` 回归，交付 1 页《交接清单》后**圆满退出**。 | **已退出**（不承担中后期实验与写作）。 |
| **瑞鸿** | 全程<br>`12/10–01/10` | `feat/ruihong-lift-nsr` | 1. **`12/10–11`（攻克物理查询泛化卡点）**：收口当前 `identity vs physical (54维)` GPU 对照结果；若物理查询显著抬升 `h1/h5` 主状态 unlock AP，立即将 `condition_query_features.py` + `operator_query_conditions.py` 接入统一主干 `c3_condition_effect.py`；<br>2. **`12/12–13`（统一主干 Dev 闭环与瘦身）**：在统一 `main` 主干上完成 `LIFT-NSR`（含 KB + 推理器 + Critic 摘要 + Top-8 重排 + M4a 退火 BC + 轻量解码器）的 Dev 5 场景闭环验证与阈值 `τ` 校准，确保在 Dev 上显著优于 `DreamerV3-Graph` 与 `LIFT v1`；<br>3. **`12/14 晚`（Gate 1 冻结）**：合入 `main` 并打标签 **`v2.1-nsr-frozen`**（无收益子开关当晚果断裁剪）。 | • `12/15–25`：主导 **Suite-C 反事实协作微实验（`split_floor/tool_return`）** + **杀手消融 B（残缺规则库下静态规则 vs 动态 KB+残差自修正）** + `H_plan=0/1/3/5` 零成本 Pareto 与 `K=8..64` / p95 延迟剖析；<br>• `12/26–01/10`：技术附录与匿名复现代码包。 |
| **玥鑫** | 全程<br>`12/10–01/10`<br>（**独立裁判**） | `feat/yuexin-baselines-eval` | 1. **`12/10`（推送并对齐新 `main`）**：将本地 7 个提交（至 `bb57bdf`）先 push 备份，再 `merge origin/main` 对齐最新统一入口（融合 `c3_nsr_baselines.py` / `c3_nsr_experiments.py`）；<br>2. **`12/11`（接收封存 Suite-A/B）**：验收婴齐移交的不可变 Suite-A/B（对瑞鸿严格盲测）；<br>3. **`12/12–14`（趁双卡空闲立即抢跑基线！）**：在两张 TITAN RTX 24GB 上抢先跑完 `Priority` 评测及 `PPO+Same-Teacher BC`、`MAPPO+BC`、`DreamerV3-Graph` 的 3-seed 训练，提前消化 ~50% GPU 队列。 | • `12/15–25`：拉取 `v2.1-nsr-frozen`，按 `GPU0 Learner + GPU1 Workers` 跑完 **`LIFT-NSR` 与 `M2-BlackBox`（杀手消融 A：2k/5k/10k/20k 样本效率）** 3-seed 训练；全部完成后**一次性开封 Suite-A & B** 配对评测，12/25 冻结 `experiment_manifest.json`；<br>• `12/26–01/10`：一键制表、配对 Bootstrap 95% CI 与 `table_provenance.json` 全量核验。 |
| **浩轩** | 全程<br>`12/10–01/10`<br>（**Release 官**） | `feat/haoxuan-paper-diag` | 1. **`12/10–11`（同步推送论文骨架 + 方法重写）**：基于最新 `main` 的 6 态契约 + 54 维物理查询 + 动态 KB + 可微软逻辑推理器，完成 IJCAI 7+2 页双栏 LaTeX 骨架及 Intro / Related / Method（Sec 3.1–3.2）初稿并推送至 `feat/haoxuan-paper-diag`；<br>2. **`12/12–13`（白盒归因诊断反哺 + 新架构图）**：调用已入库的 `explain_c3_feasibility.py` 对瑞鸿 Dev 闭环做失败归因反哺，重绘 Fig 1/2 架构图；<br>3. **`12/14 晚`（主持 Gate 1 与婴齐退场签收）**：验收所有门禁与单测，签收婴齐交接文档并锁定 `v2.1-nsr-frozen`。 | • `12/15–25`：实时产出样本效率曲线（消融 A）、残缺规则自修正图（消融 B）、白盒条件→可行性解锁热力图（Case Study）、Pareto 曲线；12/25 主持 **Gate 2 实验封版**；<br>• `12/26–01/10`：完成 Sec 4/5 与诚实 Limitations，**01/04 提交摘要**、**01/09 压页至 7+2 页与双盲审查**、**01/10 提前 24h 上传全文**。 |

---

## 四、合流后各成员一键同步命令（请今日执行）

```bash
# 1. 拉取最新已合流并验证通过的 main
git fetch origin

# 2. 在各自的个人分支上合入最新 main（不要直接在 main 上开发）
git checkout feat/<你的分支名>
git merge origin/main
```

> **资源红线**：服务器当前磁盘余量 **345 GB（80%）**，新实验统一写入 `/home/aslam/c3/outputs_ijcai2027/`，仅保留 `best + latest` 权重；双 TITAN RTX 开训前必查 `nvidia-smi` 并在 `run_registry.csv` 登记。
