# Coding 会话 20261216_154902

- 开始时间：2026-12-16 15:49:02 CST
- 工作说明：D1 长训与实验二隐患复查、修复及回归
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：e433539742f0e8f5b718d5af4451cbb0bc355438

## 结果

- 在个人分支修复 D1 完成判定、最终模型与日志校验、复评缓存和启动会话冲突。涉及 Coding/start_session.sh、baselines 的 d1_dev、bc2_review、实验启动入口及 STEP_D1.md。
- graph_scorer 的语义教师按技能记录有效成功回执，训练与评估拦截异常执行概率。H3 按决策区分严格翻转、并列和零概率。未调整正常风险公式、教师权重或长训预算。
- 回归覆盖模型与策略 130 项、基线和集成 198 项。初次集成发现临时目录别名和服务器专用解释器路径问题，修复测试适配。沙箱内合并测试有一次 OpenMP 共享内存失败，沙箱外同组全部通过。日志在 /private/tmp/d1audit_ml.log、/private/tmp/d1audit_extra2.log。
- 交付增量包 ../private_transfer/d1_audited.bundle，基于 637f31b。未推送、未连接服务器。真实教师采样、GPU 延迟与闭环收益待 10k Dev 验证。旧 LIFT v1 来源仍待核验。
