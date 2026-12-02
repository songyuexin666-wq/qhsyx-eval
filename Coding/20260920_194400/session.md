# Coding session 20260920_194400

- 修改时间：2026-09-20 19:44:00 Asia/Shanghai
- 目标：实现可审计的独立 holdout 测试结论流程。
- 代码位置：`graph_scorer/scripts/prepare_c3_independent_holdout.py`

## 变更

- 新增独立测试集封存工具：校验 holdout 场景/变体确实被训练 spec 排除。
- 校验训练 seed 与测试 seed 不同，并对训练 Replay 文件及其 JSON 元数据做 SHA-256 去重检查。
- 通过审计后写入 `independence.status=verified`，重新计算 `frozen_sha256`。
- 开环、闭环评估增加 `--require-independent` 门禁，并把独立性记录写入报告。
- 闭环汇总新增总完成率 Wilson 95% 区间、每个 skill 的成功率/样本数/区间和决策步数统计。
- 增加训练 Replay 哈希重叠、正常封存和评估门禁的回归测试。

## 验证

- `python3 -m py_compile`：通过。
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=.:graph_scorer:graph_scorer/scripts python3 -m pytest -q graph_scorer/tests/test_dreamerv3_environment.py -k 'independent_holdout or policy_candidate_audit'`：3 passed。
- 系统 pytest 默认插件仍有旧版 anyio 与 pytest 不兼容问题；已通过关闭自动插件加载验证目标用例。
