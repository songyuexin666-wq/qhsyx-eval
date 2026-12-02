# Coding 会话 20260913_164546

- 开始时间：2026-09-13 16:45:46 CST
- 工作说明：复查正式训练状态
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：222b7461aa0aa6b432a7304fbe6731fb84848db5

## 结果

- 正式 100k 作业 Slurm 618398 在 3 GPU 资源上持续 RUNNING；核查时约 7743/100000 环境步、210 次更新，两个 Habitat worker 的数据持续写入，指标延迟约 29 秒。
- 参数更新 RMS 3.40e-06，全部指标有限，`imag/invalid_action_rate=0`，未见 traceback、OOM 或 `data_failure.json`。动力学损失约 9.81→1.00、奖励损失约 5.54→4.93；价值损失升至约 7.16，尚不能据此认定策略收敛。
- 目前训练轨迹记录 573 次任务完成，完成时每层最低覆盖率均达到 95%；另有 75 次 episode horizon 和 2 次 no_executable_plan 失败，训练样本表现不能替代冻结留出评估。
- 产物：`/data/user/leviccdong/c3_dreamer/runs/iclr_8e0f2d7_frontier_100k`。未修改训练代码；仍待完成 100k 及冻结多步预测和任务效果评估。
