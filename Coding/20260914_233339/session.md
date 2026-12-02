# Coding 会话 20260914_233339

- 开始时间：2026-09-14 23:33:39 CST
- 工作说明：修复A1选层目标表征与A4抓放导航阻塞
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：dbac5c6002feadb46d3f0072baae09969f988fd6

## 结果

- A1：`high_level_skills.py` 输出 SELECT 按钮自身的 `target_destination_floor`，保留设施当前 `destination_floor`；`raw_graph.py` 技能状态 24→25、节点宽度 68→69，候选语义获得目标层；观测契约、GraphAgent 节点重建与 SELECT 开环指标、评估审计脚本同步更新。旧 20k checkpoint/replay 不兼容新 ABI，未重启训练。
- A4：交互路线遭物理阻塞后仅凭已交付地图最多绕行 4 次；回执保留规划/执行终点、目标距离、阻塞路点及绕行次数，并以 `physical_interaction_route_*` 明确标注终点失败。原 release 三条故障段精确复测未伪造抓放成功：ULsKa、i5noyd、pRbA 原目标附近的局部净空可达筛查都未进入 1.3 m。根因是 NavMesh baked 半径约 0.10 m，G1 半径 0.36 m，旧“NavMesh 有路径”结论不足以证明机身可通过。
- 杯子课程：新增 `c3_mp3d_body_reachable_pairs.json` 并让 `c3_dreamerv3_scene_pool.py` 核对 episode 数据 SHA-256、选择通过静态净空和 Habitat 抓放复测的 WYY、i5noyd、ULsKa 组合。pRbA 六组同层候选均未通过净空筛查；yqstnu 静态通过但 20 段未出现可选 PLACE；两场景改为仅定位杯子。详细分析见 `docs/C3_A1_A4_FIX_20260914.md`。
- 验证：HPC 候选源码 `graph_scorer/tests` 全部 **83 passed**；真实 Habitat 三层场景 SELECT 目标层 1/2、当前目的层 -1、节点宽度 69；JAX CPU 环境新 ABI GraphAgent 初始化成功。真实 Habitat 技能优先回归：i5noyd episode 395 PICK 第 3 段 / PLACE 第 4 段成功（PICK 绕行 1 次）；ULsKa episode 303 第 1/3 段成功；WYY episode 4 第 1/3 段成功。yqstnu episode 366 第 1 段 PICK 成功，20 段无 PLACE。Python 语法和 `git diff --check` 通过。
- 诊断数据：`/data/user/leviccdong/c3_dreamer/diagnostics/a1_a4_fix_20260914/` 约 68 MiB，含逐段回执和单故障段对照。关键筛查 `variant_candidates_all5.json` 78,772 B，SHA-256 `cf542f1acd80bc05c46d072ce182035ef929f73ad6c8441f3a4bf8436c16b3cf`；真实 SELECT 观测 `real_select_observation/select_observation.json` 470 B，SHA-256 `4d6663e214f5f2e247d0f56bb5e80d8791bd643294fb645369d8a355dc7f2f3f`；JAX 初始化 `jax_init/jax_init.json` 104 B，SHA-256 `5974f0bb8620c8afa8fe8b2e5ec49c1e42cde3269c39a77fe4701cade2ddeea2`。
- 首次整段候选重放因先前执行路径改变使历史 plan ID 第 3 段不再入菜单，改用原 release 完整走到故障段、只在该段替换执行方法的精确对照。未完成新 release 的训练收敛或闭环策略成功率评估；yqstnu 的目标发现/规划单独待查。`docs/PROJECT_HANDOFF.md` 是进入会话前已有用户改动，未编辑或纳入本提交。
