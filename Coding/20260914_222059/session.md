# Coding 会话 20260914_222059

- 开始时间：2026-09-14 22:20:59 CST
- 工作说明：核查C3当前Bug清单是否仍存在并补测可验证项
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：05df9f3e1f86e1450958efa0659d98c071b1920d

## 结果

- 复核 A1–A4、B1–B5、C1–C5 的当前代码状态、原 20k 权重与隔离 Replay fork，形成 `docs/C3_BUG_LIST_REAUDIT_20260914.md`。未改动用户正在编辑的 `docs/PROJECT_HANDOFF.md`。
- 新增纯 NumPy `audit_c3_frozen_baselines.py`，对冻结集逐文件校验 SHA，按原开环报告的有效区间计算设施状态保持、常数类基线与 SELECT 节点设施字段重复。h20 起点单电梯设施状态保持为 0/5；严格同槽位可比 2 个，保持 0/2；目标状态 `DOOR_OPEN` 3 个、`ARRIVED` 2 个。126 帧有至少两个 SELECT 节点，59 帧设施字段重复。结果见 `evidence/frozen_baselines.json`。
- `GraphAgent.report` 新增只读的真实后验 SELECT 合法性类别计数，开环评分器可审计完整冻结回合。原 20k GPU 作业 `622350` 为前 28 帧，1/1；首轮完整回合作业 `622355` 为 4/4，退出成功。这不能代替自由想象状态的召回。
- `GraphAgent.policy(mode='eval')` 额外输出 Decoder 合法性 logit，闭环评估逐次记录合法 SELECT 的该 logit。严格顺序正序/反序回放作业 `622362_0`、`622362_5` 均在 64 段中有 5 次合法 SELECT、Decoder 5/5 判合法、Actor 0/5 选择，任务超时。逐次日志见 `evidence/actor_strict_forward_actions.jsonl` 与 `evidence/actor_strict_reverse_actions.jsonl`。两个作业均 `COMPLETED`，退出码 0。
- 为避免常规训练报告额外跑后验审计，最终实现只在评分器使用 `--audit-full-episode` 时开启该指标；配置门控版本的复跑作业 `622370` 已 `COMPLETED`、退出码 0，仍为真实合法 SELECT 4/4、h20 设施状态 0/5，最终报告覆盖保存于 `evidence/20k_frozen_full_report.json`。
- 验证：本地相关单元测试 67 项通过；4 个改动脚本通过 `py_compile`；`git diff --check` 通过。GPU 审计正常加载 42,059,929 参数的原 20k 检查点，无训练更新。

## 待完成

- 自由想象状态里的 SELECT 可行性与 Critic 反事实价值仍未测；原 20k 权重未重训，PLACE/PICK 端点未在本会话修复。
