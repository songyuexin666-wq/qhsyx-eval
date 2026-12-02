# 代码更新说明（2026-09-21）

> 本文档汇总本机（aslam@TITAN RTX 双卡工作站）当前这版 RSI-Dreamer 代码相对基线提交 `ba2763d`（iclr-2027 快照）的全部改动，随代码一并提交。验证与运行细节另见 `Coding/20260920_174831/session.md`、`Coding/20260921_135934/session.md`。

## 一、主控同步（2026-09-20，来源主控板 192.168.8.174 提交 de0f5fb）

移植自 `RSI-Dreamer-main(1).zip`（2026-09-20 下载）的 Teacher 监督与事件采样改动：

- `graph_scorer/scripts/c3_dreamerv3_graph_agent.py`：等价 Teacher 计划的软目标分布，新增 `bc/class_accuracy` 与目标熵指标。
- `graph_scorer/scripts/train_c3_dreamerv3_official.py`：按 SELECT/OPEN/PICK/PLACE/电梯跨门等事件分层采样 Teacher Replay（`TeacherSequenceSelector`），采样比例校验；fail-closed 参数校验（`MIN_EFFECTIVE_TEACHER_BC_SCALE=1e-4`、比例/行数约束）。
- 新增 `graph_scorer/scripts/collect_c3_teacher.py`（规则教师采集入口）、`graph_scorer/scripts/prepare_c3_teacher_replay.py`（带 teacher_mask 的 Replay 准备与审计）。
- `deploy/dreamer/run_teacher_bc_short.sh`：新增 `--teacher-sample-fraction`（默认 0.5）。
- `graph_scorer/tests/test_teacher_bc_runner.py`、`test_teacher_behavior_cloning.py`：等价计划分布、事件分层、参数 fail-closed 覆盖。

## 二、本机修复与新增（2026-09-20/21）

### 1. 修复：BC 关闭时混合 schema Replay 训练崩溃（真 bug，需回传主控）

- 文件：`graph_scorer/scripts/train_c3_dreamerv3_official.py`（`train()` 的 `update()` 回调）。
- 问题：6000 续训包的全部 Replay chunk 均带 `teacher_mask` 键；`agent.train` 断言批次键集与 `agent.spaces` 完全一致。BC 开启时 `ext_space` 声明 `teacher_mask` 故无恙；**BC 关闭（λ=0，即"Teacher Replay Only/No Teacher"消融条件）时不声明 → 首个训练更新必崩**。
- 修复：更新前将批次过滤到 `agent.spaces ∪ {seed}`；对 BC 开启路径零行为差异（`teacher_mask` 仍保留）。
- 验证：F 臂（λ=0）修复后 updates 155→161+ 正常训练。

### 2. 新增：`interaction_clearance_m`（PLACE/PICK 执行层净空修复）

- 文件：`graph_scorer/scripts/c3_dreamerv3_habitat_env.py`（`HabitatObservedProvider.__init__` 与交互接近路径两处净空检查）。
- 背景：训练采样中 PLACE 成功率仅 4–7%、杯子场景 PICK 38 连败，全部命为 `physical_interaction_route_body_clearance`——navmesh 已按机身半径烘焙侵蚀，接近路径再被要求 radius−0.01（≈0.35m）净空，台面/柜体目标双重挤压下不可达。
- 改动：`interaction_clearance_m`（默认 `None` = 原行为 `radius−0.01`，零差异）作为净空阈值；`try_step` 的 navmesh 守卫不变。经 `make_env(**kwargs)` 透传，worker spec 里配置即生效。
- 验证：`interaction_clearance_m=0.05` 下规则教师采集 12 回合，PICK 6/6 + PLACE 6/6 全成功零失败（旧语义 PICK 4/42）。

### 3. 新增：`memory_ablation`（核心消融①：去 32 步历史与已走拓扑）

- 文件：`graph_scorer/graph_scorer/c3/world_model/raw_graph.py`、`graph_scorer/scripts/c3_dreamerv3_habitat_env.py`（`make_env` 透传）。
- 行为：默认 `False` 且与改动前逐字节一致（含基线对照脚本验证）；开启时 history 节点与 traversed-topology（BFS）段的特征/mask 置零、相关边剔除，张量形状/dtype/容量不变 → 6000 权重可直接加载续训。
- 验证：开关关闭零差异（9 个观测键逐字节相等）、开启语义正确（消融段全零、边表无越界、候选计划不变）、`test_world_model_observations.py`+`test_traversed_topology.py` 18 passed。

### 4. 本机运维适配（2026-09-17，此前已在本机修改）

- `deploy/dreamer/create_conda_environments.sh`、`habitat_python_conda.sh`、`prepare_official.sh`、`Coding/start_session.sh`：本机环境坑适配（冒牌 mamba、PATH 波浪号、libstdc++、worker 管道），详见 `本机迁移与使用说明.md`。

## 三、验证状态（截至 2026-09-21 晚）

- 六条训练分支从 6000 checkpoint 续训正常（λ=0.03×3 种子、λ=0.1、Teacher Replay Only、记忆消融）。
- 闭环冻结评估（actor greedy，10 回合）：总计 90% 完成率、覆盖 0.975（电梯/开门/一般场景 100%，cups 受净空问题影响 50%）。
- 开环冻结评估：A/B/C/D 臂候选有效性 0.92–0.95（基线 0.767）、graphmask F1 0.40–0.48（基线 0.221）。
- 规则 baseline（priority）闭环：10/10、覆盖 0.982。
