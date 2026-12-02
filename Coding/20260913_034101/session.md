# Coding 会话 20260913_034101

- 开始时间：2026-09-13 03:41:01 CST
- 工作说明：检查iclr-2027正式训练状态与参数更新
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：ea3fe8f9a9d783ef028404c13aef498443dbee54

## 结果

- 正式训练作业 `618008` 于 2026-09-13 03:36 CST 失败，停在 3322/100000 环境步；当前没有 C³/Dreamer 作业运行。失败标记为 worker 0 的未完成任务连续 20 个菜单只有全员 HOLD。运行产物：`/data/user/leviccdong/c3_dreamer/runs/iclr_65d9a6c_frontier_100k`。
- 失败前记录 71 次参数更新，最新梯度范数、参数更新量及策略数值均有限。定位到 `apt_2` 回合中，轮式机器人一次普通 GOTO 被 NavMesh 从约 0.12 m 高度吸附到约 0.81 m，随后目标任务未完成且可行计划耗尽。
- 修改 `graph_scorer/scripts/c3_dreamerv3_habitat_env.py`：高层路线与底层移动共用 0.35 m 同层容差；RGB-D 采集前验证机器人实际高度与声明楼层一致，避免跨层错误观测污染地图。
- 在 `graph_scorer/tests/test_dreamerv3_environment.py` 增加跨层吸附和观测采集回归测试；仓库测试 73 项通过，`git diff --check` 通过。
- 旧失败作业不能视为训练完成；修复后的真实场景验证与新作业状态见下。
- 将提交 `713f92c` 部署至 `/data/user/leviccdong/c3_dreamer/releases/iclr_713f92c`。真实 Habitat 定向重放作业 `618291` 已完成（0:0），使用原失败回合的 `apt_2` 场景、episode seed `1247429840` 和原动作槽位；新代码 12 段完成任务，轮式机器人相对声明楼层最大高度偏差约 0.00063 m。重放轨迹在第 5 段后因候选菜单变化而分叉，因此该结果验证新路径，不等同于旧轨迹逐段精确复现。产物：`/data/user/leviccdong/c3_dreamer/runs/iclr_713f92c_apt2_replay`。
- 新的三卡资格验证已提交为 Slurm 作业 `618301`（2048 步），正式 100k 作业 `618302` 使用 `afterok:618301` 依赖，仅在资格验证成功时启动。对应产物目录：`/data/user/leviccdong/c3_dreamer/runs/iclr_713f92c_qual2048` 和 `/data/user/leviccdong/c3_dreamer/runs/iclr_713f92c_frontier_100k`。当前资格验证仍在运行，正式训练尚未启动；待检查资格验证更新量和失败标记。
