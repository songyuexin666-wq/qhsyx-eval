# Coding 会话 20261209_110639

- 开始时间：2026-12-09 11:06:39 CST
- 工作说明：收敛 Dev 短跑训练闭环与 M1/M2 验收
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：9c10339fcf73e3343663d910516703ad65814e13

## 结果

- 修复 Dev 短跑的保留集 ABI 冲突：对训练单独记录排除审计用途，保留原哈希、回合和场景排除校验。正式路径和闭环评估继续校验观测 ABI。新增无 GPU 训练启动的 check 命令，提前验证解释器、上游代码、Dev 数据和输出盘条件。
- 用已有 slot_id_ablation 增加 M1 配对短跑，沿用同一语义 Actor、worker seed、步数和超参。未改动 Actor、RSSM、损失或奖励。
- 新增 M2 Replay 只读审计，报告匹配实体、已知覆盖和可达性变化，区分 0→1 与未知变已知。M2 训练接入仍未进行。
- 验证：8 项实验入口、2 项 M1/M2 契约测试和 3 项 TaskIR 回归通过，另验证 shell 语法和实际计划参数。M2 初次合成夹具遗漏必需的证据目录，补齐证据后通过。
- 本机缺少真实 Habitat/JAX 环境，未启动 GPU 训练、未推送。服务器使用文档内 check 与同 seed 两组短跑完成实际验收。
