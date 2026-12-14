# Coding 会话 20261214_155435

- 开始时间：2026-12-14 15:54:35 CST
- 工作说明：重分配方案 Step C2 本地算法优化和 Dev 验证
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：ce9a8065e07d1a75a1118fe64bcd0e3257229635

## 结果

- 基于含 ff36576 与 bb57bdf 的个人分支，按重分配方案实现 C2。未连接服务器、推送或读取 Suite-A/B。未修改 Layer 2、Replay 及执行硬门禁。
- 训练与推理涉及 graph_scorer/scripts 的 c3_semantic_teacher、c3_semantic_set、c3_empirical、c3_nsr_policy、c3_dreamerv3_graph_agent、train_c3_dreamerv3_official。修复导航目标扩散和并列优势过滤，新增图节点低秩投影、执行风险重排、可调模板阈值及同步训练计时。
- 评估涉及 evaluate_c3_policy、c3_nsr_stress、c3_nsr_experiments、run_c3_nsr_pair。增加失败后替代动作统计与两类固定起点分叉协议。baselines 的统一入口和 c2_dev_report 接入试验，配置与说明见 c2_dev.json、STEP_C2.md。
- 本地 CPU 测试分组 167 项、最终复核 108 项通过，存在重叠。新增测试在 graph_scorer/tests/test_yuexin_c2.py 和 baselines/tests/test_c2_dev.py。首次联合更新发现 Ninjax 优化器键排序冲突，修复后 4 次小模型更新、BC 退火与 H=3 选动作通过。小模型同宽解码器 8656 → 2810 参数，仅验证机制。
- 待办为真实 Dev 任务/教师与设备实测，包括 cups、18M 与 GPU 加速、三臂避坑率、H=0/1/3/5 增量 p95 和 Suite-C 物理分叉。示例系数尚未调优。
