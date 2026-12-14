# Coding 会话 20261214_150354

- 开始时间：2026-12-14 15:03:55 CST
- 工作说明：Step A 实际 Dev 训练入口及保存恢复验收
- 仓库：/home/aslam/workspaces/yingqi-ijcai2027-20261207/nsr-repo
- 分支：feat/yingqi-nsr-infra
- 基线提交：5a53a9de00919e7528a03492585d3c2d088f5ebc

## 结果

在 apt_5 开发场景上运行官方训练入口。使用 size1m、单 worker、B1/T4、语义动作、NSR、KB、zlib1 和 100000 容量。完成 12 步及 3 次 GPU 参数更新，GNN 更新 L2 为 4.3361e-5。启动时 HEAD 为 5a53a9d，训练器和运行时锁文件哈希已核对匹配 d9bed6d。

新的 CPU 进程从 checkpoint 恢复 Replay、step 和 updates，核过清单、标签、7 个序列起点以及全部 11 行的逐字段形状、dtype、字节。未重启整个模型。最后一条待下一帧的在线记录尚未形成有标签的经验。实际记录比历史数据多 dyn/stoch、dyn/deter 两列。

产物在工作区 results/step-a-dev/apt5-01 下的 launch.json、run.log、gpu.csv、restore-check.json、learner/。进程最大 RSS 1691992 KiB，3 秒采样的设备总占用峰值分别为 791、1092 MiB。其他场景的导航文件警告及 CUDA 编译器版本提示保留在日志中。apt_5 所需文件存在。此结果只覆盖短程集成。
