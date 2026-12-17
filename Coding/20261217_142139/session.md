# Coding 会话 20261217_142139

- 开始时间：2026-12-17 14:21:39 CST
- 工作说明：D1 修复导航失败记忆、教师监督、交互风险与候选诊断
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：6b56aa5fb30c54552f3c3dbf1369c910f143115d

## 结果

- 在 baselines 的 D1 启动器、配置与预检中接入 2000 步短训修复，使用独立标签，更新 STEP_D1.md。长训默认配置不变。
- 在 graph_scorer/scripts 的 Habitat 执行器及 c3_d1_repair.py 增加导航阻塞记忆、前沿谱系、受准入约束的候选恢复和分任务诊断。调整语义教师、Actor 和训练评估入口，过滤失败及缺失回执的联合模仿，保留局部成功监督，对正概率风险使用有界惩罚。
- baselines 与图模型相关测试通过 329 项。独立进程隔离测试在沙箱内中止，单独在沙箱外通过。完善归因后重跑 test_d1_repair.py 的 7 项测试均通过。启动器 Bash 语法检查通过。
- CPU 合成小模型训练 30 次更新，收集到 29 次异步指标，教师权重降至零，观测到的非法想象动作率为零。临时日志位于 /private/tmp/d1-repair-142139-final.log 和 /private/tmp/d1repair-mini-142139-final.log。
- 未连接服务器，未使用封存评估集或重采教师。待运行 Dev 短训和 H3/H0 配对闭环，检查回执覆盖、碰撞、交互和任务完成率。旧教师坐标兼容性仍需实测。
