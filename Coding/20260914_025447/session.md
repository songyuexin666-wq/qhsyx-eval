# Coding 会话 20260914_025447

- 开始时间：2026-09-14 02:54:47 CST
- 工作说明：定位 Dreamer 单次更新 109 秒瓶颈并测 Habitat 自然吞吐
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：908f6da282cbbefb9176cdd94991c3aa84d5c369

## 结果

正式 Slurm `618398` 在 2026-09-14 02:57 CST 因 worker 0 第 550 回在
`v3_sc3_staging_14` 找不到同层出生点而失败，结束时 14,879 步、433 次更新；
最近完整 checkpoint 为 14,000 步、405 次更新。它不是仍在训练。

用真实 Replay、checkpoint 和 H100 隔离计时：原配置 batch `8×32` 稳态更新
110.174 秒，Replay 取样 0.0016 秒；batch `24×32` 稳态更新 315.518 秒，
并无接近免费的 3 倍 batch。2 秒 JAX/CUPTI trace 包含 498,416 次 GPU
kernel 启动，设备执行时间主要是 `loop_*` 动态切片、写回、加法和归约。
确定性配置下 train HLO 有 24 个每次 524,288 迭代的 `scatter-add`
循环；源于图编码器 gather 与 segment 聚合。图索引扁平化仍留下同样
24 个循环，稳态仅改善到 102.006 秒，故未纳入正式模型代码。
最初尝试覆盖整次 110 秒的 CUPTI trace 时诊断作业出现大量丢缓冲区
警告，已取消该诊断作业；随后改抓 2 秒窗口成功，无丢事件警告。

根因是固定上游 `embodied/jax/internal.py` 默认打开
`--xla_gpu_deterministic_ops=true`，使 GPU scatter 串行化。仅在隔离进程
将 `jax.deterministic=False` 后，原模型稳态更新为 0.411/0.370 秒，
新 HLO 只剩正常的 32 步真实序列和 15 步想象循环。代码新增显式
`--nondeterministic-gpu` 选项，写入配置和 manifest；浮点归约次序将不再
逐次确定，需要按新实验版本验证训练效果。

单独 worker 运行 30 分钟得到 657 步、1,312.6 步/小时，明显高于正式
训练时两个 worker 合计约 700 多步/小时；但它用优先行为而非保存
Actor，改变回合与场景分布，不能单凭这一差异证明 learner 反向节流。
同一失败 episode 已重放：请求楼层占 NavMesh 全局点 0.96%，同时满足
净空的点占 0.73%；原 512 次抽样碰巧失败。局部环新增近距离半径，
全局尝试提升到每档 2048 次；同一 episode 重置成功。

改动：`graph_scorer/scripts/train_c3_dreamerv3_official.py`、
`c3_dreamerv3_habitat_env.py`、
`graph_scorer/tests/test_dreamerv3_environment.py`；诊断脚本在
`graph_scorer/scripts/benchmark_c3_{learner_update,worker_throughput}*`、
`analyze_c3_jax_trace.py`、`reproduce_c3_worker_spawn*`。
本地环境测试 54 项通过；失败 episode 的旧版复现、新版成功均在 HPC 验证。
完整 GPU 初始化顺序复核 `620641` 也为 0.427/0.377 秒，
`opt/updates` 从 406 增至 407、`opt/update_rms` 约 5.8e-6、梯度范数有限、
想象非法动作率 0。其完整单次更新 trace 在 0.422 秒内有 7,403 次 GPU
kernel；前三类并行 `input_scatter_fusion` 合计占记录的设备执行时间约 91.6%，
每类每层仅一次，取代了原来数十万次的串行小 kernel。

大型诊断产物在 `/home/jj/data/c3_dreamer_measurements/`：
`c3_update_trace_620552_2s.json.gz`，13,785,551 B，SHA-256
`d2cb2ad5cacf462411dc3bae8a2c048caa3fa26726d122233b1b53ad7d607138`；
`c3_train_hlo_620570.txt`，14,211,436 B，SHA-256
`251bc772f0f54e669d9d1c62fd96fe61055340ac4bb2a2b0bb30390eda3e8c05`；
`c3_train_hlo_nondet_620621.txt`，18,208,654 B，SHA-256
`ff12c479259fd2bfddc600dadd5f3bd2efb262588eecc00f124e5e79efaed3b8`。
`c3_update_trace_nondet_620641.json.gz`，196,560 B，SHA-256
`daf98e2abedea7b475633bae86afbfc33482367672419e984d5061f867d8e52c`。
HPC 明细位于 `/data/user/leviccdong/c3_dreamer/diagnostics/learner_profile_20260914/`
和 `/data/user/leviccdong/c3_dreamer/diagnostics/worker_throughput_20260914/`。
用户原有 `docs/PROJECT_HANDOFF.md` 工作区修改保持未动。

后续 10 次更新对照（不计编译首轮）：关闭确定性限制后 batch 8 的 9 次
稳态中位数 0.3781 秒，batch 24 为 1.1008 秒，仍约为 2.91 倍。
详细分析写入 `docs/DREAMER_SPEED_DIAGNOSIS_20260914.md`。

实现提交 `2e47298`，已从提交归档部署成独立 release
`/data/user/leviccdong/c3_dreamer/releases/iclr_2e47298_nondet`。
发布包 `c3_release_2e47298.tar.gz` 为 6,638,227 B，SHA-256
`3629bd658b0e3c58ecb5d6e2c00f88e9cd169a8b7058b2465306ad13a624b75a`。
100k 续训目录单独复制原 checkpoint 和 Replay；485 MB agent 文件的
SHA-256 原件/复制件一致，为
`49dae4abfebd4ff0ab02def390c3fa93e04bfc8cb9f732c7c6d43a7fe141b917`。
HPC `620654` 用单 GPU 共用渲染完成短程恢复验证；最初 `620661` 设
`afterok:620654` 依赖，计划启动 3 GPU 100k 续训。
原拟 3 GPU debug 验证触发 Slurm `QOSMaxGRESPerUser`，改用单 GPU
debug 短程验证。`620654` 已正常完成 14,064 步/407 次更新，
新增 64 步/2 次更新，图编码器权重变化 L2 `0.0095854`、
`opt/update_rms=5.97e-6`、想象非法动作率 0；
`620661` 的依赖已解除，但三卡排队预计更晚。基于单卡共用验证和
learner 每 32 环境步约 0.38 秒的成本，已提交两卡续训 `620715`：
learner 与 worker 0 共用 GPU 0，worker 1 使用 GPU 1；三卡 `620661`
已取消，避免重复训练。`620715` 已于北京时间 04:36:36 在
`ACD1-12` 开始两卡续训。
新增保存 Actor 驱动的独立 worker 对照 `620663`，完成 39 步/916.72 秒，即
153.15 步/小时，其中策略推理 5.33 秒、Habitat worker 911.36 秒。
JAX 与 Habitat 共用单卡且只轮到前两个场景，不能外推到两 worker
分卡的全场景吞吐。优先行为 1,312.6 步/小时不能代表 Actor 自然上限。
单卡常驻 JAX 模型、执行优先行为的对照 `620688` 在 5 分钟跑
103 步、1,230.1 步/小时，说明单纯共用 GPU/显存不是差异主因。
逐步调用 Actor 但覆盖优先行为的对照 `620708` 用来分离
动作选择和 GPU 进程切换开销；完成 122 步/302.30 秒，即
1,452.88 步/小时，策略调用累计 13.28 秒。故逐步 GPU 进程切换
不能解释 Actor 实际动作的约八倍速度差。`620691` 抓了 worker cProfile；
首个进程的 30 步样本有 4,446 次 A* `_route` 调用，路线事实构建
累计 62.0 秒、路线搜索 39.5 秒、规范化和 SHA 计算约 31.3 秒；
cProfile 对大量 Python 调用有扰动，绝对时间不能直接外推。
`620691` 已正常完成，5 分钟 Actor 轨迹做了 86 步、1,030 步/小时，
与另一次 15 分钟 Actor 轨迹 153 步/小时差异很大；需要跨场景正式窗口。
`620715` 已完成编译并加载 14,000 步 checkpoint，仍需
等跨场景采样窗口再估算实际完成时间。启动约 8 分钟时已到
14,032 步/406 次更新，新增 32 步/1 次更新；首条训练指标按上游
报告频率尚无标量项，短程验证的第二次更新有有限梯度指标。
剩余 85,968 步要在 Slurm 7 天限时内完成，平均需超过约
512 步/小时；目前初始场景窗口不足以估算全程。
