# Coding 会话 20261209_104432

- 开始时间：2026-12-09 10:44:32 CST
- 工作说明：实现正式实验门禁与统一基线训练评估入口
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：a4ebc16a852a6410a3943ea2e8f1d82cdf8424c6

## 结果

- 增加冻结协议核验与正式训练凭据，绑定 Gate 1 提交、三组训练 seed、共享决策预算、训练配置、Dev 与 Suite-A/B、评估折扣及 checkpoint。正式训练只读取 Dev，不打开 Suite-A/B 回合文件。
- 统一入口支持 Priority 评估、PPO 和 DreamerV3-Graph 的训练与评估。PPO 兼容原观测和 semantic_v2，正式训练每个配对 seed 使用一致的 worker 种子。评估记录折扣与未折扣回报、时间、碰撞、能耗、决策 p95，并核对冻结起点。PPO+BC pilot 可配置 worker Python 和卡位。
- 验证：7 项实验入口测试、3 项 TaskIR 回归、9 个 Python 文件 AST 与 Git diff 检查通过。模拟 worker 验证 Priority 不依赖 checkpoint，冻结起点和回报及成本正确。初次模拟夹具漏填旧评估器要求的最低楼层覆盖字段，补齐后通过。
- 待完成：真实冻结标签与 Suite 移交后的 Habitat/JAX 烟测、轨迹内容级去重、统一配对统计、语义 PPO+BC、MAPPO+BC、可训练 M2-BlackBox 与 LIFT-NSR。未启动真实训练或评估。
