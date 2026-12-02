# Coding 会话 20260913_184053

- 开始时间：2026-09-13 18:40:53 CST
- 工作说明：重放 PLACE 端点失败轨迹并定位物理导航原因
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：c1a940ce33e51dc14366c2e6f78a19d225d52bae

## 结果

完成正式 release `8e0f2d7` 的一条 `PLACE` 失败轨迹的精确 Habitat 重放，未更改训练作业或 release。

### 重放对象与一致性

- 原作业 `618398`，worker 0，第 28 个 episode，`habitat-observed:f93ca2840d494ca7bf037ab4388b47bd`；场景 `ULsKaCPVFJR`，变体 `pick_place_cup`，seed `1798257848`。从原 `policy_actions.jsonl` 读取执行槽位，固定 provider/writer UUID，并在独立 Slurm `619839` 上用相同场景、spec、源码重放前 7 段。
- 作业 `619839` `COMPLETED 0:0`，用时 42 秒。7/7 段的前观测 SHA、选中计划 ID 均与原记录相同，G1 终点三维距离偏差均为 0。原始 `PLACE` 对应重放段 3、5、6，三次失败完全复现。

### 原因

- 第一次 `PLACE` 的已交付 A* 路线有 16 个路点，规划终点的 X/Z 为 `(7.6453, 11.2749)`，距 receptacle 约 0.656 米，本应满足 G1 的 1.3 米水平操作范围。
- G1 从 `(7.7844, 14.1197)` 只走到约 `(7.6479, 13.5486)`。下一路点 `(7.6453, 13.2749)` 的 NavMesh 净空为 **0.20378 米**；NavMesh 已烘焙半径约 0.10 米，G1 额外要求 **0.26000 米**（执行门槛约 0.25 米）。`_commit_high_level_route_endpoints` 的净空门禁拒绝该路点，G1 最终距目标约 2.865 米；随后技能的 X/Z 操作范围验收失败。这不是目标 Y 高度造成。
- 后两次重试的路线各有 11 个路点，仍以同一个 `(7.6453, 13.2749)` 为下一路点，净空仍为 0.20378 米；G1 没有实质位移，距目标约 2.815 米。交互路线端点失败目前未写入 `navigation_failure`，而被记为 `navigation_endpoint_outside_skill_precondition`，导致根因在回执中不明显。
- 只读 NavMesh 网格抽查在目标 1.3 米范围内找到满足净空的独立点，但在扫描的局部矩形内尚未找到从停点连通的 G1 安全路径；这不是完整楼层的可行性证明。现有结论限于此 episode 的已选路线：**已交付二维地图认定路线可用，物理 NavMesh/本体净空拒绝其中的必经路点**。不能据此断言所有 `PLACE` 失败都由相同几何瓶颈造成。

### 产物与待办

- 外部目录：`/data/user/leviccdong/c3_dreamer/runs/iclr_8e0f2d7_place_replay_f93ca284/`。`replay_report.json` 10,142 字节，SHA-256 `7572c30be81820ae74fe2f474570a644076ec19913ea8d76c93b643e9d313262`；`route_diagnostics.jsonl` 3,462 字节，SHA-256 `d79a197fefe16d9a2e4a15bbf13b5f7a2cbb0178190fc3ef2861b938b48e004c`。重放脚本和 Slurm 输出也在该目录。
- 后续应区分两项：真实执行时将交互端点净空失败明确反馈给规划/训练，避免同一路点无进展重试；并检查场景目标对 G1 身体半径是否存在同层安全接近路径，若存在则修正候选路线/端点选择。修改需新 release 与资格验证，不能热替换当前训练。
- 本次没有改动仓库训练代码，也没有改动原有未提交的 `docs/PROJECT_HANDOFF.md`。
