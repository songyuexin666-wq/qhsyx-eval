# Coding 会话 20260913_174146

- 开始时间：2026-09-13 17:41:46 CST
- 工作说明：接手 iclr-2027：核查正式训练与冻结评分，定位并修复交互技能端点失败
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：57b2e38915f030ae44dfb6d62aafc45aec1a2dce

## 结果

已完成首轮接手核查与失败定位；未改动训练代码、正在运行的 release 或 HPC 作业。

### 训练和评分（2026-09-13 17:48 CST）

- 正式作业 `618398` 为 RUNNING，固定代码 release `8e0f2d7`。最新指标约 8479/100000 环境步、233 次更新、7456 eligible 步，更新比率 0.03125；`opt/update_rms=3.64e-6`，想象非法动作率 0，未发现非有限指标或 `data_failure.json`。两个 worker 的奖励文件继续刷新。
- 两个 worker 累计分别有 261、353 次训练回合任务完成，完成回合的最低楼层覆盖率均不低于 95%；另有 `episode_horizon` 40、41 次，`no_executable_plan` 共 2 次。这些不是留出场景的闭环成功率。
- 当前 `ckpt/latest` 为 `20260913T170631F950663`。已完成的独立评分作业 `619726` 使用的是较早的 `20260913T154301F984778`，冻结集 SHA-256 为 `0f09e50bf47d4091bde4a3e93f53531a7fd687d6710743c1744a4909eccbabf7`，报告路径 `/data/user/leviccdong/c3_dreamer/evaluations/iclr_8e0f2d7_live_score/report.json`；不能把其指标归到最新 checkpoint。

### 交互失败定位

- 从 `/data/user/leviccdong/c3_dreamer/runs/iclr_8e0f2d7_frontier_100k/habitat_workers/worker_*/execution_receipts.jsonl` 和 `skill_receipts.jsonl` 对齐静态目标坐标。当前样本中 `PLACE` 失败 150 次、成功 16 次；`PICK` 失败 56 次、成功 27 次；`OPEN` 失败 50 次、成功 62 次；按钮失败 8 次、成功 18 次。失败回执的 `PRESS` 与成功回执的 `PRESS_BUTTON` 已合并。此处为 17:45 左右的动态累计，后续会增长。
- 所有上述失败的最终水平距离都大于 G1 的 1.3 米技能操作范围；成功回执均在范围内。重复端点很突出：`ULsKaCPVFJR` 放置失败 67 次，其中 51 次停在约 `(7.66, 13.49)`，距目标约 2.8 米；`pRbA3pwrgk9` 放置失败 63 次，常停在距目标约 2.4 米的位置。它们的 `navigation_failure` 字段仍为空，因为当前 `_commit_high_level_route_endpoints` 只对 `ASSIGN_FRONTIER/ASSIGN_STATIC` 标记物理路线端点失败，交互动作直到 `admissible` 才报告技能前置失败。
- 使用 release `8e0f2d7` 的场景配置和 Habitat NavMesh 只读探测：`ULsKaCPVFJR` 失败停靠点到 receptacle 的 NavMesh 路径存在，约 2.81 米；`pRbA3pwrgk9` 的相应路径也存在，约 3.75 米。这排除了将这两个目标直接判为全局不同连通岛的简单解释，但不证明当前已交付占据图含有可执行的同一路径。`apt_4` 的一个失败停靠点与门锚点的 NavMesh snap 位于不同岛，说明场景/机器人位置也会影响失败。

### 待完成

- 对 `PLACE` 的一条失败轨迹固定 episode seed、目标和已交付网格，重放所选路线的每个 waypoint，比较 `try_step`、净空、同层门禁、目标操作范围与对应 NavMesh 路径；再决定应修改底层路线兑现、交互端点门禁/失败反馈，还是场景任务锚点。不要以放大 1.3 米操作范围代替物理修复。
- 修复后运行针对性现有测试和真实 Habitat 子集验证；任何新训练需另建 release 和资格验证，当前 `618398` 不会自动加载本地修改。扩充冻结集并对新 checkpoint 独立评分仍是后续工作。

本次没有执行代码变更、测试、训练或新的评分作业；未触碰原本未提交的 `docs/PROJECT_HANDOFF.md` 修改。
