# Task3 C2/C6 与真实来源生产者

- 修改：独立teacher采样/BC、固定模型历史/拓扑消融、严格recent32；解析后worker spec冻结、真实teacher输入与reset完整历史、模型checkpoint pin、TaskIR生成priority<=3且版本化。
- RED：controls 7 failed；provenance 3 failed；mutable-cache指纹1 failed。日志在workspace/logs/task3_red_*.log。
- 阶段GREEN：learner C2/C6 25 passed/1 torch skipped；Habitat memory16 passed；环境68 passed（原六个baseline故障均已修复）。
- 真实池：45scenes/49variants全部通过生产TaskIR解析和依赖解析，results/task3_training_taskir_preflight.json、logs/task3_real_pool.log。
- 集成发现：上游Replay空tail successor需显式保存清单以供C5严格区分缺失中间chunk；正在补齐实际Replay/C5集成回归。尚未正式训练、采集大suite、修改共享资产/环境或push。

- 完成：实际Replay.add/update/save、真实teacher NPZ导入到C5 finalize通过；empty-tail inventory严格验证，完整reset历史stepid/淘汰/resume反例覆盖。
- 最终：learner完整一次205 passed/1 skipped（Torch项在Habitat补跑）；Habitat三文件+memory switches共90 passed。focused增量44 passed。bash -n与git diff --check通过。
- 报告：.superpowers/sdd/2026-12-07-yingqi-benchmark-implementation/task-3-report.md。边界：semantic teacher/M4明确不支持；旧缺history/frozen/lineage证据拒绝；无正式训练或大suite采集；Task5调度另行处理。
