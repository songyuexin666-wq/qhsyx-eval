# Coding 会话 20261213_124413

- 开始时间：2026-12-13 12:44:13 CST
- 工作说明：核查主线同步和零冲突方案 Step E/F 实验就绪情况
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：bb57bdfe24ac67291f0aa4bd07b8a80e0e238a72

## 结果

- 版本核对：远端 main 与本机 team/main 都是 ff36576，查询未见 v2.1-nsr-frozen。本地实验分支从 bb57bdf 合入主线，保留原有未提交会话，不推送、不启动服务器实验。
- 合并涉及 graph_scorer/scripts 下的 train_c3_dreamerv3_official.py、evaluate_c3_policy.py、evaluate_c3_world_model.py。沿用主线模型、C5 复验和快照，保留实验侧环境种子、仅排除审计、模型摘要校验、Priority 无权重评测和 PPO 共用初始观测检查。baselines 下调整预检、评估折扣 0.997、状态说明及相关测试。未调整训练奖励、优化目标或核心模型。
- 本机临时环境 Python 3.12 / JAX CPU。286 个跟踪 Python 文件语法通过。选定扩大回归 234 通过，最后一次相关子集回归 166 通过（有重叠）。两项硬编码服务器解释器的测试另在临时副本仅替换解释器执行，2 通过。另以合成输入验证 Priority 出表及解析训练配置。初测发现旧测试未带 v2 审计、可达性 scope 变更、旧入口校验及本地路径差异，已处理。未进行真实 Habitat/GPU 或 Suite 实测。
- 对照 docs/LIFT_NSR_FINAL_MERGED_PLAN_AND_DIVISION.md 第 65–66 行。尚需签收 A/B 封存证明，区分 Step E 与 F 门禁，接入 v2 审计和各 seed 的证据、统一三臂与两项 BC 基线，完成开环适用指标和配对统计溯源。当前旧 Dreamer 入口未启用 no_feas。
