# Coding 会话 20260915_125248

- 开始时间：2026-09-15 12:52:48 CST
- 工作说明：检查逐层电梯阶段式正式训练状态
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：60170fba7990d78952a81cdc761404ec53105d88

## 结果

5,000 步阶段训练及两次冻结开环评估均已成功完成。训练作业 `623167`（0→2,048）和 `623169`（2,048→5,000）、评估作业 `623168`/`623170` 均以 0 退出；当前没有继续到 100,000 步的训练任务。

- 5,000 步检查点：`/data/user/leviccdong/c3_dreamer/runs/iclr_8ec28ed_relative_stage5k`，累计 124 次参数更新；续训段实际 train ratio 7.978，图编码器参数变化 L2 0.23257，想象非法动作率 0，双 worker 轨迹多样性检查通过。两段训练有效速度约 2,100 环境步/小时。
- 开环变化（2,048→5,000）：candidate-valid F1 在 h1/h5/h10/h20 从 0.656/0.615/0.618/0.694 升到 0.714/0.755/0.648/0.733；graph-mask F1 从 0.176/0.222/0.257/0.346 升到 0.187/0.236/0.325/0.374。SELECT 合法性召回从 2/3 升到 3/3，但样本只有 3 个。设施状态 h1 仍为 0，方向 h1 准确率仅 0.4，设施楼层 MAE 反而变差，因此不能判定电梯能力收敛。
- 训练回执：312 个回合中 272 个完成（87.2%），但只产生 3 次真实跨层且全为上行；PLACE 18 次中 11 次因 `physical_interaction_route_body_clearance` 失败，OPEN 35 次中同类失败 4 次，PICK 9 次无失败。普通任务完成率不能代表电梯或抓放已经可用。
- 新增两层电梯前向/返程贪心闭环重放脚本 `deploy/dreamer/iclr_8ec28ed_relative_closedloop.slurm`。作业 `623755`/`623756` 均执行 64 段后超时，任务未完成，最低楼层覆盖为 0；两者仅完成首层覆盖和呼梯，技能回执中均没有 SELECT。输出在 `/data/user/leviccdong/c3_dreamer/evaluations/iclr_8ec28ed_relative_closedloop/episode_0` 和 `episode_5`。
- 重放时定位到独立的评估审计 Bug：`evaluate_c3_policy.observed_candidate_audit()` 仍硬编码旧的 25 维技能状态尾部，新相对电梯 ABI 已是 26 维，导致 CALL/SELECT 候选分类和排序日志错位。已改为读取 `raw_graph.SKILL_STATE_WIDTH`，并增加 70 维 CALL/SELECT 回归；训练、动作选择和上面的闭环失败结论不受该审计字段影响。
- 验证：`graph_scorer/tests/test_dreamerv3_environment.py` 64 项全部通过；Slurm 脚本通过 `bash -n`。仍需用修正后的审计器重跑两个电梯回合，取得合法 SELECT 出现次数和 Actor 排名差距；在补足上下行数据并改善 PLACE 路径前，不应直接扩展到 100,000 步。
- 首次修正审计作业 `623773`/`623774` 在动作执行前失败：直接从 `raw_graph` 导入常量连带依赖 PyTorch，而 JAX-only 环境未安装 PyTorch。该尝试没有写动作或改变检查点。随后改为评估器轻量常量，并在测试中与图生产端常量做相等断言；上述 64 项测试复跑通过。
- 最终审计修复提交 `795ad19` 已发布到只读 release `/data/user/leviccdong/c3_dreamer/releases/iclr_795ad19_relative_audit`（文件清单聚合 SHA-256 `68f7366cf397624f0b08734ce20f8d5a767f6b1657856a6367facebc5a2c0bc2`），并在 JAX-only 环境验证可导入且宽度为 26。
- 修正后的闭环作业 `623783`/`623784` 均成功。前向与返程回合各运行 64 段后仍失败，合法 SELECT 分别在 23/27 个决策时刻出现，Actor 均选择 0 次；所选动作相对最佳 SELECT 的 logit 差平均为 0.01752/0.01399。Decoder 对这些真实合法 SELECT 的预测召回为 14/23（60.9%）和 16/27（59.3%）。因此当前直接原因是 Actor 排序没有把 SELECT 提到首位，同时想象合法性头仍屏蔽约 40% 的 SELECT 梯度。输出为 `/data/user/leviccdong/c3_dreamer/evaluations/iclr_8ec28ed_relative_closedloop/fixed795_episode_{0,5}`。
