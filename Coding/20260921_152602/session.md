# Coding 会话 20260921_152602

- 修改时间：2026-09-21 15:26:02 Asia/Shanghai
- 主控板：`xiejiaxue@192.168.8.174`
- 目标分支：`main`
- 基线提交：`cfc66f6`
- 目标：补齐全部任务技能统计，并保证 Teacher Replay 对关键技能进行分层学习。

## 变更

- `monitor_c3_training.py`：固定输出 HOLD、GOTO、OPEN、CLOSE、PRESS_BUTTON、PICK、PLACE、CLIMB_STAIRS；合并 PRESS/PRESS_BUTTON；增加失败数、失败原因、`skill_stats.json` 和 `skill_stats.csv`。
- `c3_dreamerv3_habitat_env.py`：为非交互动作补充可审计技能回执，后续训练可统计 GOTO、HOLD 和楼梯动作。
- `c3_dreamerv3_habitat_env.py`：同步主控板已生效的 `skill_dense_v3_manipulation` 奖励，PICK/PLACE 成功额外 +5、失败 -3，并加入路线进度和通用技能成败项。
- `train_c3_dreamerv3_official.py`：Teacher Replay 事件桶扩展到完整动作 ABI，并继续按非空技能桶均匀抽样。
- `prepare_c3_teacher_replay.py`：解析实际执行的 teacher plan，支持 `--required-teacher-skill SKILL=COUNT`；任一必需技能行数不足时拒绝构建训练 Replay。
- `adaptive_history.py`、`team_memory.py`、`snapshot.py`、`decision.py`：同步主控板已启用的事件感知自适应历史预算；保留完整证据账本和拓扑，只压缩策略可见历史，并优先保留交互、失败与跨层事件。
- 新增技能统计与 Teacher skill 行数测试。

## 运行状态

- 训练从完整 50k checkpoint 接续至 100k，主进程 PID `55599`。
- 有效 teacher 数据：apt_0 开门 12 个成功回合；三层电梯 4 个成功回合、12 次跨层；yqstnu 抓放持续采集中。
- i5noyd 16 个未完成抓放回合已排除，不作为 teacher 数据。
- 当前训练目录：`/home/xiejiaxue/c3_runs/ris-dreamer-continued-100k-20260920/`
- 新 teacher 目录：`/home/xiejiaxue/c3_runs/teacher-balanced-20260921/`

## 验证

- Python 语法编译通过。
- `git diff --check` 通过。
- 技能解析器独立样例通过：PICK、PLACE、PRESS_BUTTON、SELECT 均正确计数。
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ... pytest-3`：六组相关回归共 92 项全部通过。

## 快照

`files/` 保存本次修改后的运行脚本、Adaptive History 模块和测试文件；实际运行代码仍位于仓库原有路径。
