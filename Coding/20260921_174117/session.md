# Coding 会话 20260921_174117

- 开始时间：2026-09-21 17:41:17 CST
- 工作说明：完善分层采集、skill配额与1000步checkpoint周期记录
- 仓库：/home/bob/RSI-Dreamer
- 分支：main
- 基线提交：89ac9d9abdd6243c392a9d45e41cf76e684a1b3c

## 结果

已完成采集与 checkpoint 周期改造。

## 变更

- `collect_c3_teacher.py` 增加按 skill 的成功配额、尝试/成功/失败统计、失败原因分桶、`collection_progress.jsonl` 和每周期 JSON 快照。
- 电梯、ReplicaCAD 开门、杯子抓放任务分别默认要求 `PRESS_BUTTON`、`OPEN`、`PICK+PLACE` 成功样本达到配额后才结束；支持 `--required-skill SKILL=COUNT` 覆盖。
- 采集任务的交互子任务优先级提高，降低覆盖/GOTO 对采集预算的挤占。
- 训练脚本保留默认 `--save-every 1000`，周期保存后记录 `checkpoint_history.jsonl` 和原子更新的 `checkpoint_status.json`，包含环境步、更新次数和 checkpoint id。
- 增加采集统计单元测试。

## 验证

- 三个修改脚本通过 `python3 -m py_compile`。
- `git diff --check` 通过。
- 本机 pytest 无法直接运行：系统 pytest 插件版本不兼容，且本机未安装 JAX；需要在主控板的 `c3_dreamer_env` 中运行集成测试。
- 当前主控板训练进程未停止，仍使用已有命令中的 `--save-every 5000`；本次代码不会追改运行中进程，后续新启动/续训使用 1000。
