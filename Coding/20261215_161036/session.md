# Coding 会话 20261215_161036

- 开始时间：2026-12-15 16:10:36 CST
- 工作说明：诊断并补齐训练池关键交互示范采集和可验证覆盖
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：290243f3bd8bd7916dcd1eee985fafafcfce0409

## 结果

- 在 baselines/c2_ready.py 和 run_yuexin_experiment.py 增加训练任务覆盖检查、菜单可选步数、未知回执和同一步机器人失败归因。区分找杯子和抓放任务，避免把联合失败误当作某个机器人失败。
- 在 collect_c3_semantic_teacher.py 增加可选交互优先教师，按已声明变体轮转，使用已交付候选及路线信息，保留全部回合。c3_holdout_audit.py 绑定新教师来源。未改动 Priority、奖励、标签、BC 损失或模型。
- 更新 STEP_C2.md 与 test_c2_dev.py、test_step_ef.py。C2、Step E/F、语义教师与语义候选主机测试共 36 项通过。离线入口保存在仓库外的 private_transfer/key_teacher.sh。
- 未连接服务器或重跑 Habitat。待核对实际训练池、OPEN 逐机器人回执、采集覆盖及下游更新。旧训练和原始教师保持不变。
