# Coding 会话 20260913_045317

- 开始时间：2026-09-13 04:53:17 CST
- 工作说明：遍历全部Habitat场景并排查训练运行风险
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：5b675d00e3b6f77ca91853c997e70297f70a666f

## 结果

- 训练清单解析出 50 个场景、56 个场景任务配置（3 电梯、5 门、5 杯子、37 常规），资产和 NavMesh 路径均可解析。完整回合四路并行预检 Slurm `618353` 正在运行，产物目录：`/data/user/leviccdong/c3_dreamer/runs/iclr_713f92c_all_scene_preflight`。
- 暂时挂起尚未启动的正式 100k 作业 `618302`，避免场景预检发现故障前启动旧 release。原三卡资格验证 `618301` 继续运行。
- 预检发现 `i5noydFURQK` 抓放配置执行完抓放后，覆盖约 65%，连续 21 次只剩全员 HOLD；训练守卫会在 20 次中断。该场景的 NavMesh 同层可达栅格约 45.28 平方米，4 邻接与 8 邻接面积差约 0.04 平方米，未发现覆盖分母的大幅误算；剩余前沿均无通过净空检查的已观测路线。
- 修改 `graph_scorer/scripts/c3_dreamerv3_habitat_env.py`：对连续 8 次仅有 HOLD 的未完成回合明确终止并给任务失败惩罚，日志记录 `no_executable_plan`，保留训练驱动原有 20 次守卫。修改 `graph_scorer/tests/test_dreamerv3_environment.py`：补充该边界回归。现有测试 74 项通过，`git diff --check` 通过。
- 首轮旧 release 预检用于定位故障；最终版本的完整结果与后续训练作业见下。
- 最终代码 release `8e0f2d7` 在 HPC 上重新跑完全部 50 个场景、56 个配置的完整回合预检；四个 Slurm shard `618399_0` 至 `618399_3` 均以 0:0 完成。56/56 无资产加载、观测、执行或 worker 错误；最长连续仅 HOLD 为 7。48 个配置完成任务，8 个在 64 段内任务失败，分别为 `i5noydFURQK` 的搜索/抓放、`habitat_three_floor_asset` 两种顺序、`apt_3`、`pRbA3pwrgk9` 抓放、`ULsKaCPVFJR` 搜索/抓放。完整报告：`/data/user/leviccdong/c3_dreamer/runs/iclr_8e0f2d7_all_scene_validation/summary.json`，24870 字节，SHA-256 `d24db40fba5962b4b40913e28d5626285c0aa7c77964546dbc3261282d6b7214`；大型日志和回合产物留在同一外部目录。
- 已用修复版对 `i5noydFURQK` 抓放死局单独重放：第 50 段以 `no_executable_plan` 和任务失败惩罚退出，最长仅 HOLD 为 7，Slurm `618372_8` 以 0:0 完成。三层电梯巡检目标由 NavMesh 确认可从各层电梯口到达；未完成任务不能直接归因于资产缺失。
- 试验性降低观测地图的规划净空后，两个 `i5noydFURQK` 配置仍未完成，物理路线阻断次数增加；该试验已撤回，没有进入分支。真实执行的机器人净空约束保持不变。
- 已取消旧代码对应的待运行 100k 作业 `618302` 和旧资格验证 `618301`。新三卡资格验证 `618397` 使用最终代码和冻结留出集，已启动且两个 Habitat worker 正在采集；截至检查约 497 环境步，仍在预填充，尚无新的 learner 指标。新 100k 作业 `618398` 以 `afterok:618397` 为依赖，只有验证成功才启动。仍待核对新版 learner 参数更新、资格验证最终状态和正式 100k 的持续稳定性；预检通过不等于 8 个困难配置的任务目标已解决。
