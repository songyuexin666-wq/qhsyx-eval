# Coding 会话 20261216_114212

- 开始时间：2026-12-16 11:42:12 CST
- 工作说明：定位早期 M1 与实验二差异，修正教师和风险决策
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：640e50cfca3e89c16cceca4d6c6170cefa883054

## 结果

- 对照 bb57bdf 的 M1 采样路径、637f31b 的 H0/H3 逐回合记录、640e50c 实验二训练配置。H3 超时占 384/400 次决策。缺少旧 M1 原始回合和 640e50c 的配对结果，未做跨版本因果判定。
- graph_scorer/scripts 中的语义教师、训练入口与 Agent 及 baselines 的 guarded 配置新增可选交互保护。失败联合交互不参与 BC，成功交互使用加权，保留导航的价值过滤并统计目标语义概率。原实验二默认配置不变。
- c3_nsr_policy.py、evaluate_c3_policy.py、baselines/bc2_review.py 和 run_bc2_dev.sh 支持只读核对、同检查点 H3 末端有界风险复评及候选分数追踪。c2_ready.py 增加成功和失败决策预算，单独输出原实验二对照。
- 本地 CPU 回归分组共 179 项通过，含 JAX 更新和推理、教师过滤、风险、配对比较、评估契约。扩展测试发现旧 Priority 无 kwargs 会报错，兼容后重跑通过。Bash 语法、训练中断后复评模拟通过。
- 交付本地增量包 private_transfer/bc2_guarded.bundle。未改服务器或发布到远端，待服务器核对 M1 报告、执行 Dev 训练与固定模型复评，未验证真实收益。
