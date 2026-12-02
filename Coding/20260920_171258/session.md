# Coding 会话 20260920_171258

- 修改时间：2026-09-20 17:12:58 Asia/Shanghai
- 修改来源：主控板 `192.168.8.174` 当前项目提交 `de0f5fb`
- 目标仓库：`GodYYDS0417/RSI-Dreamer` 的 `main`
- 基线提交：`15fde7c`
- 说明：只移植已完成的 Teacher 监督与事件采样改动，不覆盖主分支主体结构。

## 变更

- `c3_dreamerv3_graph_agent.py`：为等价 Teacher 计划生成软目标分布，增加 `bc/class_accuracy` 和目标熵指标。
- `train_c3_dreamerv3_official.py`：按 SELECT、OPEN、PICK、PLACE、电梯/跨门等事件分层采样 Teacher Replay，并校验采样比例。
- `collect_c3_teacher.py`：新增 Teacher 数据采集入口。
- `prepare_c3_teacher_replay.py`：新增带 `teacher_mask` 的 Replay 准备和审计入口。
- `run_teacher_bc_short.sh`：默认 Teacher 序列采样比例为 0.5。
- 两个 Teacher 测试：覆盖等价计划分布、事件分层和参数 fail-closed 校验。

## 验证

- `python3 -m py_compile`：通过。
- `python3 -m pytest -q graph_scorer/tests/test_teacher_bc_runner.py graph_scorer/tests/test_teacher_behavior_cloning.py`：未启动，系统 pytest 与已安装 anyio 插件不兼容（缺少 `_pytest.scope`）；不是代码断言失败。
- 未复制训练数据、Replay、checkpoint、日志或任何凭据。

## 代码快照

本目录 `files/` 保存本次移植后的七个源文件快照；实际运行代码仍位于仓库原有模块路径。
