# Coding 会话 20261217_102722

- 开始时间：2026-12-17 10:27:22 CST
- 工作说明：D1 前沿目标语义并列修复、旧权重复评与短训验证
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：6ad86d848d25ecf03ebf4c05eb807529fc116e43

## 结果

- candidate_semantics、raw_graph、upstream_observed 和 nsr_delivered 统一读取已交付目标相对坐标。c3_nsr_policy 仅在等价组跨短名单边界时回退。评估入口和 worker 分开处理空候选与并列，记录几何散列、重排边界和初态检查，修正执行后的 RSSM 输入。
- c3_nsr_evaluation、baselines/d1_dev.py、run_d1_dev.sh 和 STEP_D1.md 增加受限旧版本 Dev 复评及独立 2k 短训。原始配置、模型、冻结数据保持只读。增量包 ../private_transfer/d1_goal_repair.bundle。
- 构造共享路径末点及互换前沿的回归样例，验证旧描述相同、新描述分离及菜单置换。209 项回归通过，旧提交 16 个绑定源与当前 19 个源兼容验证通过。CPU 合成小模型短训 30 次更新，异步返回 29 组指标，非法想象率最大值 0，教师权重从 0.4 降至 0，重绑定后下一次决策合法。日志 /private/tmp/d1-goal-final.log 和 /private/tmp/d1goal-mini.log。
- SSH 未能核验主机身份，未进入服务器、未推送。实际第 4 号回合第 22 步未重放，10k 同权复评、真实 Habitat 短训、Graph 对照待运行。旧教师输入仍沿用原编码，冻结前需重采或重新编码。未访问封存集。
