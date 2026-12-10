# Coding 会话 20261209_120553

- 开始时间：2026-12-09 12:05:53 CST
- 工作说明：Layer 2 候选头替换与想象掩码接线
- 仓库：`/home/aslam/sunrh/lift-v2`
- 分支：`feat/ruihong-lift-nsr`
- 基线提交：`466f616fc1a544c1b36268933982d6ba367686fd`
- 范围：代码实现 + 本地/服务器烟测；未训练、未提交、未推送

## 1. ConditionEffectHead 接入 semantic_set

- 修复此前只有 `GraphAgent` 构造/训练条件头、而实际实验使用的 `SemanticSetAgent` 完全没有条件损失的问题。
- `SemanticSetAgent` 现在读取 `condition_effect_probe/scale/delta_scale/condition_candidate_mask`，在模块列表中加入 `self.cond`，并在 `loss` 中对 `z_{t+1}` 计算 `L_cond/L_delta`。
- 兼容：条件开关默认关闭时，loss keys、参数量、旧图完全不变。

## 2. 候选头替换：F^ent 映射到候选合法掩码

- 新模块 `graph_scorer/graph_scorer/c3/world_model/candidate_feasibility.py`：
  - 用 `(target_id, skill)` 把每个 `(plan, robot)` control 映射到 `EntityContext` 行；不依赖菜单/图索引。
  - 仅对需要物理目标的 control 做认证；KEEP/HOLD 非必需。
  - 三通道取最小概率 ≥ τ 判为可行；缺少映射时保留观测 mask，绝不把 unknown 标成不可行。
  - 无任何非 HOLD 候选可行时，回退到语义 HOLD 槽，并返回 `empty/fallback` 指标。
- env 侧 `condition_effect_targets` 新增 replay 字段：
  `condition_candidate_row/skill/required/hold_slot`（`upstream_observed.py`），由 `decision.plan_menu` 与 `frame.contexts` 生成。
- `condition_effect_probe.py` 支持按 candidate capacity 声明/注入这些字段。
- `train_c3_dreamerv3_official.py` 新增 `--condition-candidate-mask`；要求 `semantic_set + probe/target 模式 + 非零 head scale`，target 模式缺字段 fail-closed。
- `SemanticSetAgent` 想象阶段用 `ConditionEffectHead(z_t)` 重新计算候选 mask，冻结候选池但允许 mask 随潜状态收缩；指标：
  `imag/condition_empty_mask_rate`、`imag/condition_fallback_hold_rate`、`imag/condition_masked_fraction`。
- `ext_space` 与 env 已提供的条件字段去重，避免 `condition_target` 在 `self.spaces` 中重复。

## 3. 验证

- `test_semantic_condition_head.py`：`SemanticSetAgent` 构造条件头、`L_cond/L_delta` 有限、想象 mask 指标存在；通过。
- `test_candidate_feasibility.py`：映射、三通道 mask、空 mask→HOLD 回退、未映射保留 observed；通过。
- 原 `test_condition_effect_ninjax.py` 3 项、`test_condition_effect_probe.py` 5 项：通过。
- `graph_scorer/tests/test_semantic_set_agent.py` 4 项、`test_semantic_action_dynamics.py` 11 项：通过。
- fixture 环境：已输出 `condition_candidate_*` 四个字段。
- 端到端合约烟测（contract_test_only，semantic_set + targets + mask，24 步、2 次更新）通过：
  - `new_updates=256`（train ratio 调度），`max_imag_invalid_action_rate=0.0`；
  - `training_metrics.jsonl` 出现非零 `loss/condition`，以及 `imag/condition_empty_mask_rate`、`imag/condition_fallback_hold_rate`。
- 540/540 置换回归（改动后默认路径）：semantic **540/540**、legacy 18/540；语义 logit 与 dynamics 差异仍为 0。
  产物：`Coding/20261209_120553/menu_compare_after_cond/`。

## 4. 参数核验（M4b 前置）

用真实 capture 几何（516 节点、70 宽）构造 full-size 模型：

| size | decoder units/layers | total | decoder |
| --- | --- | --- | --- |
| size12m | 256 / 3 | 20.36M | 10.20M |
| size12m | 512 / 2 | 30.53M | 20.37M |
| size25m | 384 / 3 | 32.81M | 15.88M |

- 42.33M 的来源已核实：`docs/C3_CURRENT_DESIGN_DATA_STATUS_20260916.md` §5.2 记录精确值 **42,325,665**，拆分为 GraphEncoder 21.28M / GraphDecoder 10.22M / RSSM 7.79M 等；README:337 引用为“约 42.33M”。该测量对应 **legacy GraphAgent**（含 candidatevalid 头、legacy 候选编码），不是当前 `semantic_set`。
- 另有 `docs/DREAMER_SPEED_DIAGNOSIS_20260914.md` 记录的 **42.06M**（release `8e0f2d7`、作业 `618398`），与 42.33M 是不同 run/版本，二者不可混用。
- 当前 `semantic_set` 在相同 516 节点几何下实测 20.36M（encoder 4.03M），说明 42.33M→≤18M 的门槛不能直接套到 semantic_set 路径；M4b 需要先确定“相对哪个基线”验收。
- 同几何重建 legacy `GraphAgent`：total 37.21M、encoder **21,283,328**、decoder **10,221,410**，与设计文档的 encoder/decoder 数字逐位一致；与 42.33M 的差额来自 RSSM/heads 配置，不是 encoder/decoder。
- encoder 21.28M 的来源是 legacy `GraphEncoder` 把 64 个候选的 joint token（64×256）拼进输出 token，再做 1024 宽输出层（约 19.99M）；这不是本轮改动引入的。`semantic_set` 的 `state_only=True` 不拼候选 token，encoder 只有 4.03M。
- 无论哪个基线，要达到 ≤18M 都需按节点类型裁剪 `graphnodes` 输出头，而不是只调 units/layers；该部分尚未实现。

## 5. 真实 Dev 回放与 episode/step 哈希绑定

- 采集：`door_far3_spec.json` + `apt_5`，教师动作驱动 25 个决策步；`real_dev_rows.npz` 含全部观测、`plan`、`condition_target/mask/entity_id`、候选映射 sidecar。
- 新增 `condition_manifest.jsonl`（每步）和 `condition_manifest.json`（聚合）：
  - 每步记录 `episode_id`、`observation_sha256`、`previous_observation_sha256`、`information_cutoff`、target/mask/entity/candidate mapping 的 SHA256；
  - 聚合记录 `records_sha256`。
- 绑定校验 `verify_condition_manifest.py` 通过：25 步，`records_sha256=550658…` 与聚合 manifest 一致。
- `real_dev_rows.json` 已记录 `episode_id`、`rows_sha256=9fc13a…`、`condition_manifest_sha256=550658…`。

## 6. 真实 Dev 短训练（L_cond / L_delta）

- 配置：`size1m`、25 步整段、120 次更新、`condition_candidate_threshold=0.05`。
- 结果：
  - `L_cond` 均值 0.383 → **0.315**；
  - `L_delta` 均值 1.590 → **0.166**；
  - 两者均下降，说明条件头和 Δp 分支确实在学习。
- 产物：`Coding/20261209_120553/real_train/report.json`、`params.npz`。
- `imag/condition_masked_fraction` 原实现把 padding 槽位算进分母（约 0.95 的假象）；已改为只在观测合法候选上统计。

## 7. 开环 AP/Brier（单 episode 烟测，不是门槛通过）

`real_eval/report.json`，25 步，h=1/5/10/20；下表为 AP（Brier 见文件）：

| h | channel | open-loop AP | persistence | train-prior | 正/总 |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | reachable | 0.155 | 0.353 | 0.338 | 60/359 |
| 1 | interactable | 0.500 | 1.000 | 1.000 | 1/3 |
| 1 | task_ready | 0.932 | 0.952 | 0.838 | 492/564 |
| 5 | reachable | 0.133 | 0.204 | 0.172 | 45/326 |
| 5 | task_ready | 0.912 | 0.949 | 0.870 | 444/504 |
| 10 | reachable | 0.103 | 0.174 | 0.207 | 33/264 |
| 10 | task_ready | 0.885 | 0.950 | 0.886 | 354/399 |
| 20 | reachable | 0.133 | 0.228 | 0.205 | 13/89 |
| 20 | task_ready | 0.922 | 0.933 | 0.914 | 129/144 |

- 结论：评估链路已跑通，但**单 episode 门槛未过**。`task_ready` 只略高于 train-prior，`reachable` 低于 persistence/prior，`interactable` 正例太少（h≥5 无有效单元）。
- 原因是单 episode、25 步、120 次过拟合更新；不能作为 Step 3 的正式结论。

## 7.1 多 episode 复跑（4 episodes，Step 3 的正式口径）

- 采集 `real_dev_multi`：5 个种子，其中 `20261233` 第 9 步提前结束被排除；用 `20261231/32/34/35` 共 4×25 步。
- 训练 `multi_train`：batch=4、300 次更新；`L_cond` 0.529→**0.209**，`L_delta` 1.71→**0.037**；mask 比例 0.39–0.63。
- 评估 `multi_eval`：h=1/5/10/20，state 与 unlock（`c_t=0` 的 0→1）两种口径。

**unlock AP（h=1/5，Step 3 的“条件跃迁”口径）**

| h | channel | open-loop | persistence | train-prior | 正/总 |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | reachable | **0.458** | 0.249 | 0.249 | 236/879 |
| 1 | interactable | **0.550** | 0.294 | 0.294 | 40/176 |
| 1 | task_ready | **0.888** | 0.743 | 0.743 | 789/1077 |
| 5 | reachable | **0.437** | 0.233 | 0.233 | 242/839 |
| 5 | interactable | **0.515** | 0.296 | 0.296 | 37/157 |
| 5 | task_ready | **0.901** | 0.815 | 0.815 | 903/1143 |

**state AP（h=1/5）**

| h | channel | open-loop | persistence | train-prior |
| --- | --- | ---: | ---: | ---: |
| 1 | reachable | 0.500 | 0.422 | 0.300 |
| 1 | interactable | 0.623 | 0.622 | 0.357 |
| 1 | task_ready | 0.943 | 0.938 | 0.856 |
| 5 | reachable | 0.469 | 0.292 | 0.251 |
| 5 | interactable | 0.600 | 0.613 | 0.360 |
| 5 | task_ready | 0.943 | 0.933 | 0.874 |

- **unlock AP 在 h1/h5 对三个通道都显著高于 persistence 与 train-prior**，这是 Step 3 真正要验证的“解锁跃迁”能力。
- state AP 多数也高于两个基线；唯一例外是 h5 interactable（0.600 vs persistence 0.613，基本持平）。
- Brier：open-loop 约 0.23–0.33，明显优于 persistence 的 0.73–2.43；但 task_ready 的 train-prior Brier 更低（0.11 左右），说明概率校准仍受类别不平衡影响。
- 结论：**按 unlock AP 口径，h1/h5 门槛通过；按 state AP 口径，除 h5 interactable 外也通过**。这是 4 episode 的结果，仍应扩到更多场景后再定稿。

## 8. 产物

- 代码：`candidate_feasibility.py`、`condition_effect_probe.py`、`upstream_observed.py`、`condition_effect_ninjax.py`、`c3_dreamerv3_graph_agent.py`、`train_c3_dreamerv3_official.py`
- 测试/脚本：`test_semantic_condition_head.py`、`test_candidate_feasibility.py`、`count_semantic_params.py`、`collect_real_dev_replay.py`、`train_condition_real_smoke.py`、`evaluate_condition_openloop.py`、`verify_condition_manifest.py`
- 真实 Dev：`real_dev_rows.npz`、`real_dev_rows.json`、`real_dev_env/`、`condition_manifest_verify.json`
- 多 episode：`real_dev_multi/`（4 条可用 episode + `summary.json`）
- 训练/评估：`real_train/`、`real_eval/`、`multi_train/`、`multi_eval/`
- 烟测：`smoke_logdir/`、`smoke_env/`、`worker_spec.json`
- 540/540 回归：`menu_compare_after_cond/`

## 失败项 / 限制

- 端到端烟测的失败均已修复：回放预算不足、`condition_target` 在 obs/ext 重复、想象 mask 变量遮蔽 loss 的 `valid`。
- 单 episode 结果只作历史记录；正式口径是 4 episode 的 `multi_eval`。
- 4 episode 仍来自同一场景（`apt_5`）的 4 个种子，场景多样性不足；`interactable` 正例仍少。
- state AP 的 h5 interactable 与 persistence 基本持平；Brier 对 task_ready 不如 train-prior。
- ConditionEffectHead 仍是硬阈值 mask；可微 reasoner（Layer 3）未接入。
- 阈值 0.05 是当前配置值，未做正式校准。

## 仍待完成

- 扩到更多 Dev 场景（elevator/cup 等）与更多 episode，复核 unlock AP 的稳定性。
- 正式校准候选 mask 阈值 τ，并决定空 mask 回退 HOLD 的在线行为。
- 接入可微 reasoner（Layer 3）。
- M4b 瘦身留到 AP/Brier 验收稳定后再做。
- 是否提交，待用户明确说明。

## 9. 上传前最终烟测与范围

- CRLF 修复：`c3_dreamerv3_habitat_env.py`、`c3_dreamerv3_contract_fixture.py` 曾被转换成 CRLF，实际有效 diff 只有 7 行；提交前已恢复 LF。
- 最终烟测（与提交同一份代码）：
  - `test_candidate_feasibility.py`：通过；
  - `test_semantic_condition_head.py`：通过；
  - `test_condition_effect_ninjax.py`：3 项通过；
  - `test_condition_effect_probe.py`：5 项通过；
  - 540/540：semantic **540/540**，legacy 18/540；产物 `menu_compare_final/`；
  - 端到端合约烟测（semantic_set + targets + mask + L_cond/L_delta）：通过，`FINAL_SMOKE_OK`，产物 `final_e2e_logdir/`、`final_e2e.log`。
- 本次提交范围：
  - 修改：`upstream_observed.py`、`c3_dreamerv3_graph_agent.py`、`c3_dreamerv3_habitat_env.py`、`c3_dreamerv3_contract_fixture.py`、`train_c3_dreamerv3_official.py`；
  - 新增模块：`candidate_feasibility.py`、`condition_effect_ninjax.py`、`condition_effect_probe.py`、`condition_effect_targets.py`；
  - 运行脚本：`compare_menu_permutation.py`、`verify_c2_policy.py`；
  - 会话记录：本次及上一会话 `session.md`。
- 未提交：`Coding/` 下数据/日志/测试脚本/backup、`graph_scorer/tests/` 新增测试、`persistent_effect_*` 辅助实验、接口说明文档（按用户偏好本地保留）。
- 跨场景 8 episode 训练在 GPU 上继续运行；其 AP/Brier 结果不阻塞本次代码提交。
- 目标远端：`https://github.com/13825776683/IJCAI.git`，分支 `feat/ruihong-lift-nsr`。

## 10. 跨场景 8 episode 训练与开环评估

- 数据：apt_5 4 条 + cup 2 条 + elevator 2 条，各 25 步；door 2 条（5/7 步）只做独立评估。
- 训练：`scene_train_gpu`，300 updates，batch=8；`L_cond` 0.705→**0.269**，`L_delta` 0.105→**0.014**。
- 联合评估 `scene_eval_all`，unlock AP（h=1/5）：

| h | channel | open-loop | persistence | train-prior |
| --- | --- | ---: | ---: | ---: |
| 1 | reachable | 0.669 | 0.438 | 0.438 |
| 1 | interactable | 0.340 | 0.294 | 0.294 |
| 1 | task_ready | 0.726 | 0.666 | 0.666 |
| 5 | reachable | 0.722 | 0.452 | 0.452 |
| 5 | interactable | 0.328 | 0.296 | 0.296 |
| 5 | task_ready | 0.769 | 0.751 | 0.751 |

- 分场景 task_ready unlock AP（h=1/5）：
  - apt_5：0.874 / 0.892
  - cup：0.806 / 0.857
  - elevator：0.604 / 0.623
  - door：0.735 / 0.761
- 限制：
  - cup/elevator 的 reachable unlock 只有正例，AP 无定义；
  - interactable 正例很少，APT 波动大；
  - door 只有 5/7 步，样本小；
  - state AP 的 task_ready 在 h1 仍略低于 persistence（0.857 vs 0.892），unlock 口径高于基线。
- 产物：`scene_train_gpu/report.json`、`params.npz`、`scene_eval_all/`、`scene_eval_{apt5,cup,elevator,door}/`、`scene_eval_summary.json`。
