# Coding session 20260920_203855

- 修改时间：2026-09-20 20:38:55 Asia/Shanghai
- 目标：训练期间实时更新主要指标、曲线和数值稳定性状态。

## 变更

- 新增 `graph_scorer/scripts/monitor_c3_training.py`。
- 持续读取 `training_metrics.jsonl`，生成 `training_curves.csv`、`training_curves.png` 和 `convergence_status.json`。
- 处理断点续训造成的 step 回退，自动标记新的 metric segment。
- 监控 BC loss、BC accuracy、教师行数、policy/dynamics/value/reward loss、梯度范数、参数更新幅度和 imagined invalid action rate。
- `converged` 只表示数值稳定窗口通过，不替代同一独立 holdout 上的 task/skill 成功率验收。

## 存储策略

- 主控板 T7 已挂载在 `/media/xiejiaxue/T7`，可用约 836G。
- 当前活动 Replay 约 682M，训练中不强制搬动活动 Replay，避免打开的 chunk 和恢复路径失效。
- 旧 6000-step 运行目录约 23G，先归档到 T7，校验后再考虑释放系统盘空间。

## 验证

- `python3 -m py_compile graph_scorer/scripts/monitor_c3_training.py`：通过。
