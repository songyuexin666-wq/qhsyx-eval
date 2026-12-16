# Coding 会话 20261216_111539

- 开始时间：2026-12-16 11:15:39 CST
- 工作说明：实验二：同教师数据对照学长 BC 并上传个人分支
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：637f31be29b03944c2ffff46335b99db4cde2900

## 结果

- baselines/c2_dev_bc2.json 只关闭 receipt_bc、partial_bc。通过 bc2_dev.py、c2_ready.py 和 run_bc2_dev.sh 复用 637f31b 教师与冻结 Dev，核对实际训练参数，独立输出 H3/H0 及逐回合差异。保留原始实验入口。
- baselines/tests/test_bc2_dev.py 和 graph_scorer/tests/test_yuexin_c2.py 覆盖输入漂移、命令差异、配对检查、关闭回执辅助后的 CPU JAX 更新。基线 49 项与模型 32 项通过，模拟脚本验证中断后复用模型和完成后防重跑。日志 /private/tmp/bc2_baselines.log、/private/tmp/bc2_jax.log。
- 待服务器运行 check 和 run，尚无新 GPU 或闭环结果。
