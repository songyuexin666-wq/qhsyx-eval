# Coding 会话 20261220_012750

- 开始时间：2026-12-20 01:27:50 CST
- 工作说明：H3 Search 固定权重等价推理加速与比较协议核查
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：060db3fac735794d304df43ca5171c790b20414c

## 结果

- 变更文件为 baselines/d1_fixed.py、graph_scorer/scripts/evaluate_c3_policy.py、baselines/tests/test_d1_fixed.py。新增独立 search_packed 固定权重复评，复用分组传输，保留 H3 搜索、Top-8、三步推演与回执。训练、执行器、Dreamer 采样和原评估默认行为保持不变。
- 以 060db3fa 的 H3-Search 为对照，核对权重、初态、逐步动作、搜索改选、回合指标及计时数，变动则拒绝作为等价加速结果。产物为新 D1 目录内 fixed/search_packed.json。
- 本地测试通过 14 项专项与 177 项回归（含专项）。CPU 小模型合成搜索 153 次选择一致，150 次配对计时 P95 44.71 降至 39.38 ms。日志位于 /private/tmp/d1-h3-012750.log、/private/tmp/d1-h3-012750-regression.log、/private/tmp/h3-search-012750.log。
- 暂无测试失败。待 GPU 空闲后固定 10k 权重复评 Dev，核验全部动作与 P95 < 20 ms。未调用外部模型评估、未重训。
