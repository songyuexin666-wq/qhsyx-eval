# Coding 会话 20261208_012322

- 开始时间：2026-12-08 01:23:22，北京时间。
- 工作说明：M2 阶段 1–3 实现与逐阶段验收。
- 服务器：仅 aslam@100.89.164.67。
- 仓库：/home/aslam/RSI-Dreamer。
- 分支：ruihong-lift-v2；开始基线 5e898f7a678913e2a4309ae6bbd13349b69c08a6。

## 阶段 1：条件接口与验收

新增 graph_scorer/graph_scorer/c3/planning/feasibility_contract.py。明确 Boundary、不可变 Fact、带阻塞原因的 Condition、独立 Forecast；固定实体任务上下文/机器人/技能/通道语义与六种标签掩码状态。已知判断必须带证据，模型预测不能冒充已交付事实。

7 项检查通过后进入阶段 2。最终在本地、aslam c3-dreamer 和 c3-habitat 均通过。

## 阶段 2：证据适配与验收

新增 graph_scorer/graph_scorer/c3/planning/feasibility_adapter.py。EvidenceBook 仅接受同一决策边界且来源/scope 匹配的事实；adapt_snapshot 从未做菜单裁剪的快照生成条件。路线缺失、未交付、地图版本过期、默认布尔值、技能清单不完整均保持未知；缺少需求证据不制造能力负例。区分同一目标的任务上下文，失活机器人保留 roster 行；PLACE 参数不完整禁用跨步配对。解释记录保留证据和具体阻塞条件。

首轮 14 项通过后进入阶段 3；补充源/scope、PLACE 参数、无证据需求及地图新鲜度反例后，最终 18 项全部通过（本地与两套服务器环境）。门、按梯按钮、PICK/PLACE、楼梯案例使用项目真实数据类构造合成输入，不冒充真实 Habitat rollout。

## 阶段 3：张量、转移监督与 Replay 验收

新增 graph_scorer/graph_scorer/c3/planning/feasibility_tensor.py。提供 [E,R,10,3] 张量、current_inputs 白名单、独立 TransitionSupervision，按实体上下文及 robot_id 配对相邻帧；换代、消失、参数不完整或变化时不制造负例。skill_avail 单独存储。Replay 为显式 NPZ+审计 sidecar，严格校验 schema/词表/normalizer、dtype、掩码、时间、scope、证据目录及 payload SHA256；拒绝旧数据静默迁移和覆盖已有记录。

首轮 18 项通过；补充参数完整性和 scope 反例后，最终 20 项通过（本地与两套服务器环境）。临时 Replay 文件由 TemporaryDirectory 清理，无大产物。

## 汇总与产物

- 最终 45 项：阶段 1=7，阶段 2=18，阶段 3=20；本地、aslam learner、aslam Habitat 均通过，无失败/跳过。
- 本地验收入口：python -m unittest discover -s Coding/20261208_012322 -p 'test_m2_*.py' -v。
- 服务器验收通过标准输入执行，没有落地新增测试脚本；没有安装新依赖。
- runtime schema_sha256：4896c33003776bbaa6562d3a619fd1f416e8f84423c6f40fd7babbfd13e116d9。
- 规格、配套 JSON、验收报告及新增测试仅保留本地；摘要位于本地 Coding/20261208_012322/acceptance_summary.json。服务器仅保留运行模块及本 session.md。
- 本次提交仅含三个新增功能模块和本记录；原仓既有六份跟踪文件的未提交改动及未跟踪文件均保留，不合入本次提交。不操作其他人的分支，不推送任何 GitHub 分支。

## 尚待完成与验收范围

本轮完成可独立调用的阶段 1–3 数据层；没有修改 Planner 放行逻辑，未向原采集器、原 Dreamer Replay 或 Agent 默认注入新字段。旧快照缺乏显式来源的字段保持未知，而非伪造训练标签。

下一步须把真实采集/编译/manifest 回执接到 EvidenceBook，测量真实 Dev 数据的 known 覆盖率和转移匹配率，再接阶段 4 的预测头及阶段 5 的 Critic/想象。这次没有完成真实 Habitat rollout、端到端训练、预测 AP 或任务成功率验收。现有 binding 只为其声明技能生成条件，其余技能保持适用性未知；联合资源可行性和实际执行成功不由本矩阵认证。32 维动作前缀也不属于本轮实现。
