# Coding 会话 20260914_230511

- 开始时间：2026-09-14 23:05:11 CST
- 工作说明：核查A1目的层表征与A4抓放前置失败的实际根因
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：10989cf3d03bae175735560d3306f4822042342b

## 结果

- 新增 `docs/C3_A1_A4_ROOT_CAUSE_20260914.md`，复核 A1 与 A4 的代码链、历史回执、静态 NavMesh 和三条严格对齐的隔离重放；本次只做诊断，未修改生产执行代码、训练配置或权重。
- A1：`_sync_facility_targets()` 同步的是当前登梯层/按钮位置，未改内部目标层；目的层缺口出在 `policy_state()` 将设施当前 `destination_floor` 当成各 SELECT target 的导出字段。最小复现中内部 1/2 层目标对应导出 `-1/-1`；真实冻结集 126 帧多 SELECT 中 59 帧出现相同 24 维设施状态，但完整数值节点相同为 0/126。此证据不证明完整动作上下文相同，也不单独解释设施预测 0/5。
- A4：0→14k 与 14k→20k 两组回执的 PLACE/PICK/OPEN 失败终点全部超过 G1 的 1.3 米 X/Z 操作范围，且全部至少 10 次碰撞。续训 PLACE 73/73、PICK 30/30 失败从真实终点到目标都有静态 NavMesh 同层同岛路径；四个杯子场景的 receptacle 附近存在机身净空合格的落脚点。静态可达不保证交付路线可执行。
- 原 release `iclr_2e47298_nondet` 的精确重放：pRbA PLACE 作业 `622464` 的前三机器人段回执 45/45 对齐，规划终点 0.803 米、实际终点 2.164 米、219 次碰撞，第一个待提交 waypoint 净空 0.025 米而所需约 0.26 米；ULsKa PLACE 作业 `622486` 的 24/24 对齐，0.683→2.825 米、192 次碰撞、净空 0.160 米；i5noyd PICK 作业 `622487` 的 30/30 对齐，0.729→2.350 米、256 次碰撞、净空 0.240 米。三次均在进度索引 1 因 `body_clearance_blocks` 停止，随后折叠为通用技能前置失败。三作业均成功退出。
- 新增诊断脚本 `audit_select_destination.py`、`audit_frozen_select_nodes.py`、`audit_skill_preconditions.py`、`audit_interaction_navmesh.py`、`probe_mp3d_receptacle_navmesh.py`、`summarize_a4.py`、`replay_interaction_route.py` 和隔离 Slurm 脚本。验证：脚本语法编译、JSON 解析、`git diff --check` 通过；三条重放逐段对齐原回执。第一次 i5noyd 重放因原 worker 1 的 GPU 序号 1 与隔离单 GPU allocation 不符失败；诊断脚本改用可见 GPU 0 后重跑成功，episode seed、plan_id 和终点全部对齐。
- 大型原始数据与完整重放输出位于 `/data/user/leviccdong/c3_dreamer/diagnostics/skill_preconditions_20260914/`。原回执审计 `original_0k_14k.json` 214285 字节、SHA256 `13ea6e245306adccbc117ff6aeb4ea4ace1245ca7009d2bfe0be79979436dc2b`，续训审计 `resume_14k_20k.json` 204624 字节、SHA256 `826486ece40cfbb987749d29104664fcd2a6e49956d4339b6d53c1dbb356645c`；静态路径检查 `original_navmesh.json` 130973 字节、SHA256 `73c9f4b2c6faaab4a08d13074d36ef008d24fa833be39b491d1210089cd6ee20`，`interaction_navmesh.json` 125609 字节、SHA256 `d9176b03c70dab9dd3d10683771f5383a1526215dacdd1c07878ae5e2057d18a`。三条精确重放的紧凑路线 JSON 已复制到本会话 `evidence/`，各文件 SHA256 以仓库中的产物为准。
- 未完成：尚未逐条重放全部历史失败，未从每帧交付地图溯源路线与物理净空分歧的最初原因；A1 的观测 ABI 修复、A4 的路线重规划与技能成功率回归均需后续实现。
