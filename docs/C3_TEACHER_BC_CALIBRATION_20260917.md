# C³-Explore 教师 BC 校准与闭环验证（2026-09-17）

## 结论

教师 BC 已经真实改变 Actor 的跨层选择，而不是只让离线损失变好。推荐用
`teacher_bc_scale=0.03` 热身约 32 次 learner 更新，再把权重退火到接近 0；不要
使用未经校准的 `0.1` 长期训练。旧 5k Actor 在固定回放的 55 个 SELECT 教师状态
上命中 0 次，热身后命中 55/55；同一组冻结 Habitat 电梯任务从两个 64 段失败变成
上行 6 段成功、上行再下行 7 段成功。随后把 BC 权重降到 `1e-9` 再做 32 次 RL
更新，两个闭环结果和 55/55 SELECT 命中均保留，说明策略已经进入可由 RL 暂时
维持的行为区域。

这还不是最终收敛证明。电梯闭环只有两个固定回合，而且教师数据与评估使用同一类
两层电梯场景；它证明实现和学习闭环已经打通，不证明对新电梯布局的统计泛化。

## 固定输入

- 起点运行：`runs/iclr_8ec28ed_relative_stage5k`
- 起点 checkpoint：`20260915T090625F326239`
- 混合回放：原始 5000 行，加 4844 个教师行，共 9684 行
- 教师原始数据：26 个成功回合，52 次上行、52 次下行，1211 个唯一行
- 教师行有效动作：4740；终止或 padding 行：104
- 教师数据采集发生在 A1 目的层、A2 顺序门禁和 SELECT 菜单保留修复之后
- 冻结评估：`evaluations/iclr_8ec28ed_relative_frozen`

教师动作按同一时刻的 `plan[t]`、`candidatevalid[t]` 和
`candidatecontext[t]` 对齐。BC 只更新教师行上的 Actor policy head；教师标志不进
环境观测，也不改变 70 维图节点 ABI。

## 权重校准

诊断脚本 [audit_c3_teacher_bc_gradients.py](../graph_scorer/scripts/audit_c3_teacher_bc_gradients.py)
在同一个 replay batch 上分别求想象 RL、未缩放 BC 和 SELECT 教师动作 margin 对
`pol/*` 参数的梯度。比较发生在共享参数空间，避免直接比较来自不同状态集合的原始
logit 梯度。

旧 5k checkpoint 的 3 个 batch 结果：

| 指标 | 结果 |
|---|---:|
| 教师状态数（每批平均） | 166.0 |
| SELECT 教师状态总数 | 55 |
| 全部教师动作准确率 | 0.89% |
| SELECT 准确率 | 0/55 |
| SELECT 平均 margin | -0.0111 |
| `lambda=0.1` 时 BC/RL 梯度范数比 | 3.34 |
| 范数匹配 `lambda` | 0.0304 |
| RL/BC 梯度余弦 | -0.0298 |

因此 `0.1` 在起点约为 RL 梯度的 3.3 倍，明显偏强；实测等范数值约为 `0.03`。
三批中 RL 对 SELECT margin 两正一负，平均为正，所以起点没有证据支持“Critic
持续反对 SELECT”；不应在这个阶段先改奖励函数。

## 32 次 BC 热身

使用 [benchmark_c3_learner_update.py](../graph_scorer/scripts/benchmark_c3_learner_update.py)
调用与正式训练相同的 `agent.train()`，在固定混合回放上做 32 次更新，不添加新
Habitat 数据。首个调用用于异步编译，之后 31 个带指标的更新共看到 4207 个教师
行，合法率始终 100%，想象非法动作率始终为 0。前 5 次的加权教师准确率为
0.97%，最后 10 次为 10.09%。

- 热身权重：`teacher_bc_scale=0.03`
- 输出 checkpoint：`20260917T044331F937548`
- `agent.pkl` SHA256：`12622453e9888fbe7316e7c3a2532aa8e34a0e644bd8eec8cbb0cbfcd9f38bb4`

热身后的同批固定排名审计：

| 指标 | 热身前 | 热身后 |
|---|---:|---:|
| SELECT 准确率 | 0/55 | 55/55 |
| SELECT 平均 margin | -0.0111 | +0.0328 |
| 当前 `lambda=0.03` 的 BC/RL 范数比 | — | 0.35 |
| 保持合成 SELECT 梯度为正的临界 `lambda` | — | 约 0.0174 |

热身后 RL 在这三个 batch 上平均会把 SELECT margin 降低 0.100，而 BC 提升
0.171，合成仍提升 0.072。这说明 `0.03` 在热身末期仍有作用，但已不再压过整个
RL 梯度。

## 闭环因果对照

下面四次评估使用同一个冻结数据集、相同 episode seed、贪心 Actor 和 64 段上限。

| 冻结任务 | 旧 5k checkpoint | 32 次 BC 热身后 |
|---|---:|---:|
| 两层上行 | 64 段失败，最低楼层覆盖 0 | 6 段成功，最低楼层覆盖 97.66% |
| 上行再下行 | 64 段失败，最低楼层覆盖 0 | 7 段成功，最低楼层覆盖 96.36% |

上行任务的验收顺序为 `call_floor0 → cover_floor0 → select_up → inspect_floor1 →
cover_floor1`；往返任务额外按顺序执行 `call_floor1 → select_down → inspect_floor0`。
两次 `task_order_valid` 都为真。

## 退火留存测试

从 BC 热身 checkpoint 出发，把 BC 权重设为 `1e-9`，再做 32 次相同的 RL 更新：

- 输出 checkpoint：`20260917T045130F893847`
- `agent.pkl` SHA256：`e236b45bbf1fcaf322ab3756098002d9a2bd6910e5d7c9681b7b7c2d630cbbbe`
- SELECT 准确率：55/55
- SELECT 平均 margin：+0.0398
- 两个电梯闭环：仍分别为 6 段和 7 段成功

因此这次短期留存测试没有出现“撤掉 BC 就回退”。正式训练可以在 32 次热身后退火，
同时继续记录 SELECT margin、闭环跨层成功率和 RL 的 SELECT 梯度符号；不能仅凭这
32 次更新断言长期训练永远不会遗忘。

## 10 回合冻结回归

最终留存 checkpoint 在全部冻结回合上为 9/10 成功，平均覆盖率 97.30%，平均最低
楼层覆盖率 97.00%，平均 14.5 个决策段。结果如下：

| 回合 | 场景/任务 | 结果 | 段数 | 覆盖率 |
|---:|---|---:|---:|---:|
| 0 | 两层电梯上行 | 成功 | 6 | 98.83% |
| 1 | apt_5 | 成功 | 15 | 99.90% |
| 2 | 探索并找杯子 | 失败：episode horizon | 64 | 95.75% |
| 3 | v3_sc3_staging_18 | 成功 | 2 | 95.40% |
| 4 | v3_sc2_staging_18 | 成功 | 4 | 99.31% |
| 5 | 两层电梯往返 | 成功 | 7 | 98.18% |
| 6 | apt_5 | 成功 | 15 | 98.85% |
| 7 | 抓取并放置杯子 | 成功 | 15 | 95.01% |
| 8 | v3_sc3_staging_18 | 成功 | 10 | 95.10% |
| 9 | v3_sc2_staging_18 | 成功 | 7 | 96.67% |

旧 5k checkpoint 只对电梯回合 0 和 5 留有完全相同协议的闭环报告，因此只有这两项
可以作严格前后因果对照。其余八项报告用于检查最终 checkpoint 的绝对回归表现，
不能宣称相对旧 5k 无退化。

## 正式训练决定

1. 从修复后的 5k checkpoint 和已审计混合回放开始。
2. 先用 `teacher_bc_scale=0.03` 做约 32 次 learner 更新。
3. 保存并跑两个固定电梯回合；要求 SELECT 命中、上下行成功且顺序合法。
4. 通过后把 BC 退火到近零，继续 RL；每个里程碑重复 SELECT 排名和闭环检查。
5. 不使用 `0.1` 长期训练，也暂不新增可达性奖励。若后续出现 SELECT margin 和闭环
   成功同时回退，再检查 Critic、想象合法性和奖励头，而不是直接无限增大 BC。

远端证据位于
`/data/user/leviccdong/c3_dreamer/diagnostics/teacher_bc_calibration_20260917/`。
梯度报告 SHA256 分别为
`37c41e4be8e23f30ec5563db506891dd29cd0c1c0eae536636ece42fa2f01236`（热身后）和
`56124b4cd40ef32e6c83669dae991aff55c85c05edc9b3660ea487de14096fa7`（退火留存后）。

## 测试过程中修复的工具问题

- 梯度审计现在复用设备上的 RNG、通过 JIT 走正式 learner 路径，并显式执行
  GPU→CPU 结果拷贝，兼容 Dreamer 的严格 JAX transfer guard。
- 便携短训脚本会把 YAML 中的 `100000.0` 等离散配置显式转成整数，避免
  `--replay-size` 在迁移机器上启动失败。
- 隔离 learner 日志新增 BC loss、教师数、教师准确率和合法教师比例。

相关提交：`ddd53a6`、`32fa993`、`7773852`、`e049f1a`、`458c248`、`8210ceb`、
`a6ee2ea`。
