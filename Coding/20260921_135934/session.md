# Coding 会话 20260921_135934

- 开始时间：2026-09-21 13:59:34 CST
- 工作说明：记忆消融开关
- 仓库：/home/aslam/RSI-Dreamer
- 分支：main
- 基线提交：ba2763d344353d631b976fe6a6185d9558413acf

## 结果

已完成。新增 `memory_ablation` 观测开关（默认 `False`，默认路径与基线逐字节一致）。

消融语义（开启时）：history 节点槽位保留但按现有 graphmask 语义标记为缺席
（特征置零、mask 置 0，types 保留类型 id，与"空 history 节点集"编码一致）；
traversed-topology 槽位同样置零/mask 置 0/types 归 0（与"空拓扑"编码一致）；
边表剔除所有触及这两段槽位的边（robot↔history、history↔portal 四种关系 +
topology 三种合成关系），其余边保持原行内容与相对顺序；candidates /
candidatevalid / frameage / candidatecontext 不变。张量形状、字段、dtype、
容量全部不变，6000 checkpoint 编码器权重可继续加载。

## 涉及文件

- `graph_scorer/graph_scorer/c3/world_model/raw_graph.py`：
  `RawGraphFeatures.__init__` 新增 `memory_ablation=False`（严格 bool 校验）；
  `__call__` 三处守卫：history 节点特征/mask 填充、含 history 端点的边关系、
  topology BFS 打包（开启时视为空拓扑）。
- `graph_scorer/scripts/c3_dreamerv3_habitat_env.py`：`make_env` 新增
  `memory_ablation=False`，转发给 `ObservedPlanEnv`（经其 `**capacities`
  透传至 `RawGraphFeatures`）；多余 kwargs 仍只进 `HabitatObservedProvider`，
  开关不会泄漏进 provider。
- `Coding/20260921_135934/files/verify_memory_ablation.py`：CPU 验证脚本（留存）。

## 验证（全部 CPU，未碰 GPU/在跑训练）

- `py_compile` 两个改动文件：通过。
- 验证脚本（fixtures 复用 test_world_model_observations/test_traversed_topology）：
  1. 开关关 vs git HEAD 基线（exec 加载 HEAD 版 raw_graph.py 同进程对比）：
     9 个观测键全部逐字节相等；
  2. 开关开：history[164:260]/topology[260:452] 特征与 mask 全零，其余段不变，
     边表 41→17 且无残留越界索引，候选相关键不变；
  3. 无记忆观测下开关为恒等（逐字节相等）；
  4. `make_env(memory_ablation=True)` 透传至 `RawGraphFeatures`（FakeProvider
     猴子补丁验证，无需 Habitat）。
- 现有测试：`test_world_model_observations.py` + `test_traversed_topology.py`
  18 passed；`test_dreamerv3_environment.py` 66 个用例可正常收集。

## 生效方式

在 worker spec 的 `kwargs` 里加 `"memory_ablation": true` 即可生效
（spec kwargs → `make_env` → `ObservedPlanEnv` → `RawGraphFeatures`），
训练器与 worker 主流程零改动。

## 遗留事项

- 未做真实训练 smoke（按任务要求只做静态/单元验证）。
- 离线评估/审计脚本（evaluate_c3_policy.py 等）自构编码器、默认关闭，未接线
  开关；如需评估侧消融需另行加参数。
