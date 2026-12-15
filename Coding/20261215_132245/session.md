# Coding 会话 20261215_132245

- 开始时间：2026-12-15 13:22:45 CST
- 工作说明：排查 Dev 冻结初始观测不一致
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：23960217127e915e2ef2f3342d7ea8cdfbb45a55

## 结果

- 定位回合随机 ID 影响 NSR 上下文排序。评估与 PPO 从经校验的首帧元数据恢复回合身份，worker 与 Habitat 按回合取值，保留首帧严格校验并报告差异字段。
- 评估契约及 M1/M2 Dev 测试 28 项通过。../private_transfer/recover_dev_frozen_start.sh 通过脚本语法和补丁检查。
- 未运行服务器 Habitat。待核实冻结回合首帧是否完全复现及最终结果。
