# Coding 会话 20261215_150238

- 开始时间：2026-12-15 15:02:38 CST
- 工作说明：修复 NSR 想象训练退化及教师监督，验证 Dev 训练闭环
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：ac7b2a57dc15f2c3a243ada5658e1e4bacb8ac7c

## 结果

- 核对 740aa32 的 29 条记录，全部 HOLD，策略损失为零。调整 c3_condition_effect、c3_feasibility_reasoner、c3_nsr_policy、Graph Agent 与语义教师，加入受约束的未来候选恢复、回执监督和按技能统计。保留真实合法菜单、奖励及退火。同步 Dev 配置、训练、采集、评估与来源校验。
- 141 项回归通过，另两项 CPU 联合训练对照通过。相同合成输入开启恢复后，选择率从 0 变为 1，策略损失从 0 变为约 0.00692，严格空集率仍为 1。详见 baselines/STEP_C2.md。未运行服务器 Habitat，真实收益、教师技能覆盖、跨楼层和抓放表现仍待验证。
- 交付路径 ../private_transfer/lift_dev_repair.bundle 和 ../private_transfer/run_lift_dev_repair.sh，校验值另存于同目录。未推送或修改团队分支。
