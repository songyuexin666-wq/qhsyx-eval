# Coding 会话 20261219_221218

- 开始时间：2026-12-19 22:12:19 CST
- 工作说明：定位 Graph 空转、语义搜索提前终止和在线策略开销，优先评估
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：16d3af4c1575c9c147fbf5675f62f872157d2f93

## 结果

- baselines/d1_inference.py 新增按联合技能汇总概率的 Graph 解码、可见搜索前沿视点收益和 H0 单设备打包推理。保持 HOLD、动作合法性和执行回写。
- baselines/d1_fixed.py、baselines/run_d1_dev.sh、graph_scorer/scripts/evaluate_c3_policy.py 新增 audit / probe，绑定原 10k Dev 模型及配置，逐步核对 H0，复评独立存储。训练、默认评估、奖励、环境及条件 ABI 未改。
- baselines/tests/test_d1_fixed.py 等本地回归 173 项通过。测试中发现的两种 Graph 模式参数混用已修正。Shell 语法、Python 编译和受保护源码一致性检查通过。
- CPU 小模型 64 槽合成输入，交替计时 100 对，H0 P95 2.54 → 1.21 ms，动作相同、logits 容差内一致。临时日志 /private/tmp/d1-fixed-regression.log、/private/tmp/paired-h0-d1.log。
- 本地缺少服务器权重和场景。待在原 Dev 上核验 Graph 等待分布、H3 查找与覆盖失败原因、H0 逐动作一致性及 GPU 延迟。未启动长训或正式评估。
