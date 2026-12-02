# A1 目的层表征与 A4 抓放端点根因核查（2026-09-14）

本报告核对当前代码、原始 0→14k 与续训 14k→20k 两组 Habitat 回执，并用原续训 release 精确重放三个场景的抓放失败轨迹。结论适用于这些代码与数据；没有把相关性当成每个失败的相同底层原因。

## 结论

**A1 仍未修复，但原清单把 `_sync_facility_targets()` 说成“改写 SELECT 目标层”并不准确。** 它改的是 `served_floor` 和按钮锚点的高度，表示当前可上电梯的楼层；配置里的目标 `destination_floor` 仍保存在每个 SELECT target 上，原子执行 `_press_elevator()` 读取的也是它。真正缺口在导出：`policy_state()` 对每个 target 的 `destination_floor` 取的是**设施当前运行状态**，未选层时为 `-1`，不是这个 SELECT target 的目的层。`RawGraphFeatures` 随后把该字段编码进设施节点与动作上下文，却没有稳定的“该动作要去几层”字段。操作标签本身不因此被执行错；风险是不同目的层动作的数值语义难区分。

**A4 仍未修复，执行终点超出 G1 的平面 1.3 米操作范围是这批失败的直接触发条件。** 在续训 14k→20k，PLACE 73/73、PICK 30/30、OPEN 24/24 次失败都超过 1.3 米，成功回执的终点均在范围内；失败还全部伴随至少 10 次碰撞。三个不同场景的 PLACE/PICK 精确重放都确认了相同的上游链：交付 A* 已找到操作范围内的终点，但低层运动碰撞，剩余路线第一个 waypoint 被 NavMesh 机身净空检查拒绝；交互动作没有独立导航失败码，最终只报通用 `navigation_endpoint_outside_skill_precondition`。

## A1：哪个楼层字段丢失

1. 场景任务创建不同 SELECT target 时，各自配置 `facility.destination_floor`，其标签也分别指向目标层。`HighLevelSkillExecutor.reset()` 将该值存入 `self.targets[target_id]['destination_floor']`；`_press_elevator()` 后续用这个内部值执行真正的层间转移。
2. `_sync_facility_targets()` 把 SELECT 的 `served_floor` 与交互位置的 Y 坐标同步到设施**当前层**。这是让按钮成为当前层登梯锚点的设计，不能把 `served_floor` 当“我要去的楼层”。
3. `policy_state()` 导出 `destination_floor=facility['destination_floor']`。设施在尚未选择目的层时为 `-1`；同一设施所有 SELECT 共用它。`raw_graph.py` 的 24 维技能状态偏移 16 使用这个导出值，64 维 `candidatecontext` 又从目标/任务节点等数值投影得到，并不从内部 target 读取目的层。任务数值特征里的 `task.floor` 表示当前执行层，语义目标的文字标签没有直接进入这些数值槽位。

最小复现 [`audit_select_destination.py`](../Coding/20260914_230511/audit_select_destination.py) 同时创建去 1、2 层的 SELECT：内部目标层分别为 1、2，`policy_state()` 对两者都输出 `-1`，其余导出状态完全相同，结果见 [`select_destination_probe.json`](../Coding/20260914_230511/evidence/select_destination_probe.json)。真实冻结集中有 126 帧同时包含至少两个 SELECT 节点，其中 59 帧两节点的 24 维设施状态相同，但**完整数值节点相同的是 0/126 帧**；观测姿态、置信度等基础字段仍提供间接区分。复核脚本 [`audit_frozen_select_nodes.py`](../Coding/20260914_230511/audit_frozen_select_nodes.py) 的结果见 [`frozen_select_nodes.json`](../Coding/20260914_230511/evidence/frozen_select_nodes.json)。因此不能说完整动作上下文必然相同，更不能断言设施转移“完全不可学”。也不能由此把设施预测 0/5 全部归因于 A1；原 20k 跨层样本极少是另一独立因素。

修复应在观测/动作语义里明确加入 target 自身的 `destination_floor`，同时保留设施当前 destination 作为状态；两者名字和槽位须分开。这会改变观测 ABI，应以新数据与新权重评估，不能把旧 20k 直接作为同输入对照。

## A4：失败在哪一层发生

G1 的技能 `continuous_capability[4]` 是 1.3 米，`_within_reach()` 只计算机器人与目标的 **X/Z 平面距离**；目标、把手或桌面高度不参与这个原子技能前置距离。导航 `goal_tolerance_m=0.8` 米，比 1.3 米小 0.5 米，正常到达规划终点时应有余量。`navigation_endpoint_outside_skill_precondition` 是所有 `skills.admissible(..., robot_xyz=position)` 不通过时共用的报错，本身不能区分距离、观测、持有或目标状态；以下回执的距离证据证明了距离这一项已足够导致失败。

| 数据段 | 技能 | 成功/尝试 | 失败终点 >1.3 米 | 失败且碰撞 ≥10 次 | 失败后基本未移动（≤0.1 米） |
|---|---|---:|---:|---:|---:|
| 0→14k | PLACE | 7/132 | 125/125 | 125/125 | 106/125 |
| 0→14k | PICK | 13/38 | 25/25 | 25/25 | 21/25 |
| 0→14k | OPEN | 27/43 | 16/16 | 16/16 | 13/16 |
| 14k→20k | PLACE | 10/83 | 73/73 | 73/73 | 44/73 |
| 14k→20k | PICK | 20/50 | 30/30 | 30/30 | 12/30 |
| 14k→20k | OPEN | 47/71 | 24/24 | 24/24 | 14/24 |

14k→20k 的 PLACE 失败距离中位数 2.468 米（范围 1.398–3.975），PICK 中位数 1.639 米（1.315–2.350）。失败的 PLACE 73/73、PICK 30/30 从真实终点到目标，在**静态** Habitat NavMesh 上都存在同层同岛路径；四个杯子场景的放置目标附近也都能采样到满足机身净空的同岛位置，采样结果见 [`receptacle_navmesh.json`](../Coding/20260914_230511/evidence/receptacle_navmesh.json)。因此不能把这些目标直接判成静态地形不可达。静态 NavMesh 路径存在不保证交付 RGB-D 地图有同一条可执行路线，更不保证动态门/碰撞下能走过去。OPEN 的门目标在该静态 NavMesh 检查中成功与失败回执均为 0 条路径，这个量对门任务没有区分力，不用于判断门是否可开。

三次精确重放都使用原 `iclr_2e47298_nondet` release、原始 episode seed 与原始 `plan_id` 序列，并逐段对齐三台机器人的真实终点；总计 **99/99 条机器人段回执**的机器人 ID、方案 ID 和终点与原训练记录一致。提交原因由隔离诊断脚本在原路线提交前检查每个待走 waypoint，再交由原函数执行。G1 半径 0.36 米、这些 NavMesh 的已烘焙半径 0.10 米，对应额外净空阈值约 **0.26 米**。

| 场景/技能 | 三机器人回执对齐 | 规划终点距目标 | 首个待提交 waypoint 净空 | 实际终点距目标 | 原回执碰撞数 |
|---|---:|---:|---:|---:|---:|
| pRbA PLACE，第 15 段 | 45/45 | 0.803 米 | **0.025 米** | **2.164 米** | 219 |
| ULsKa PLACE，第 8 段 | 24/24 | 0.683 米 | **0.160 米** | **2.825 米** | 192 |
| i5noyd PICK，第 10 段 | 30/30 | 0.729 米 | **0.240 米** | **2.350 米** | 256 |

三次均在路线进度索引 1 的第一个剩余 waypoint 触发 `body_clearance_blocks`；原函数提交前后位姿一致，原子技能因距离超限失败。pRbA 第 11 段及 ULsKa 第 4 段的 PICK 则成功，说明抓取/持有逻辑并非普遍无法运行。详细路线与原样位姿见 [`pRbA 重放`](../Coding/20260914_230511/evidence/route_diagnostics.json)、[`ULsKa 重放`](../Coding/20260914_230511/evidence/route_diagnostics_ulska.json)、[`i5noyd 重放`](../Coding/20260914_230511/evidence/route_diagnostics_i5noyd.json)；原始回执与完整重放输出保存在下方数据目录。

这些轨迹直接证明：**已交付 A* 路线与物理可执行净空不一致，低层控制又没有绕开阻塞点，任务级路线提交在第一个阻塞点停止；交互动作不记录具体停止原因，错误被折叠为技能前置失败。** 当前代码中 `_commit_high_level_route_endpoints()` 只把 `physical_route_endpoint_blocked` 写给 `ASSIGN_FRONTIER/ASSIGN_STATIC`，PICK/PLACE/OPEN 不写；执行时也不重规划阻塞的交互路线。无法仅凭现有记录进一步断言不一致最初来自 RGB-D 栅格分辨率、观测噪声、位姿漂移或其他某一个因素，其他失败也未逐条精确重放。

修复优先级应是：给交互路线记录**规划终点、实际终点、首个阻塞 waypoint 与原因**；让阻塞后的低层运动/交付地图重规划或明确返回导航失败，再校验执行终点是否进入 1.3 米范围。不能通过单纯放宽操作半径掩盖 2–4 米处的失败，也不应把未交付的 NavMesh 最短路作为策略可见的训练输入。回归至少覆盖 pRbA/ULsKa 放置与 i5noyd 抓取，并按真实技能成功率统计。

## 复核入口与数据边界

- 代码：[`high_level_skills.py`](../graph_scorer/graph_scorer/c3/world_model/high_level_skills.py)、[`raw_graph.py`](../graph_scorer/graph_scorer/c3/world_model/raw_graph.py)、[`c3_dreamerv3_habitat_env.py`](../graph_scorer/scripts/c3_dreamerv3_habitat_env.py)。当前相关逻辑与重放所用原 release 一致，本文没有修改生产执行代码或训练权重。
- 脚本：[`audit_skill_preconditions.py`](../Coding/20260914_230511/audit_skill_preconditions.py)、[`audit_interaction_navmesh.py`](../Coding/20260914_230511/audit_interaction_navmesh.py)、[`probe_mp3d_receptacle_navmesh.py`](../Coding/20260914_230511/probe_mp3d_receptacle_navmesh.py)、[`replay_interaction_route.py`](../Coding/20260914_230511/replay_interaction_route.py)。汇总数据见 [`resume_summary.json`](../Coding/20260914_230511/evidence/resume_summary.json) 与 [`original_summary.json`](../Coding/20260914_230511/evidence/original_summary.json)。
- 大型原始数据与重放完整输出：`/data/user/leviccdong/c3_dreamer/diagnostics/skill_preconditions_20260914/`；原训练回执来自 `/data/user/leviccdong/c3_dreamer/runs/iclr_65d9a6c_frontier_100k/` 和 `/data/user/leviccdong/c3_dreamer/runs/iclr_2e47298_resume_100k/`。前者是 0→14k，后者是 14k→20k，两段未按时间重叠合并。精确重放 Slurm 作业 `622464`、`622486`、`622487` 均成功退出。
