# C³-Explore 7k 正式评估（2026-09-16）

## 结论

7k checkpoint 在 10 个冻结闭环回合中完成 **6/10**，但两个电梯回合均失败。真实闭环中，SELECT 在 **79 个决策时刻合法出现，Actor 选择 0 次**；Decoder 对这 79 个时刻的 SELECT 合法性预测全部为正。加入平衡上下行教师 Replay 后，模型已经能识别 SELECT 可用，但 Actor 的动作排序没有学会选择它。因此现在不应直接扩跑到 20k 或 100k；下一项受控实验应给教师动作增加显式交叉熵监督，再做 1k–2k 小预算消融。

## 评估合同

- 开环 Slurm 作业：`626622`，正常结束；
- 闭环 Slurm 数组：`626623_[0-9]`，10 个任务全部正常结束；
- checkpoint：`20260916T132925F856932`；
- checkpoint agent SHA-256：`41355d0d66aedd6e094d50ffc40027e23f2ffb5051e097b33fc16f2db8943ab1`；
- 冻结集 SHA-256：`78d53a1ccd494b25b6bc067814cf420acad672201e6f6a909d296c97ef1ca202`；
- 闭环动作选择：观测合法候选内的确定性 `argmax`；
- 冻结回合没有写入 Replay；
- 开环报告 SHA-256：`22776892e686fc087ecae848604e68ce35c56ddc10fe2e9f7cd7288514cca6ff`；
- 闭环汇总 SHA-256：`9dcfb6550f06e4bdc8eb28334c341e9bf2991bb86632703b4d01bbe62e110912`。

远端报告：

```text
/data/user/leviccdong/c3_dreamer/evaluations/iclr_relative_7k/openloop/report.json
/data/user/leviccdong/c3_dreamer/evaluations/iclr_relative_7k/closedloop_summary.json
```

## 闭环结果

| 任务类别 | 完成 | 结果 |
|---|---:|---|
| 两层电梯 | 0/2 | 均呼梯成功，但始终不选 SELECT，64 段超时 |
| 开门、覆盖、门后检查 | 1/2 | 两次 OPEN 均成功；一回合缺少门后检查而超时 |
| 杯子语义任务 | 1/2 | 找杯任务失败；PICK→PLACE→覆盖任务成功 |
| 普通覆盖 | 4/4 | 全部成功 |
| **总计** | **6/10** | 4 个失败均为 `episode_horizon` |

整体统计：319 个高层决策段，平均覆盖率 `0.8870`，平均最低楼层覆盖率 `0.7870`，平均回报 `6.4851`。正式闭环中实际执行的交互全部成功：CALL 2/2、OPEN 2/2、PICK 1/1、PLACE 1/1；没有执行任何 SELECT，也没有发生真实楼层转移。

抓放成功回合在 12 段内依次完成 `pick_cup → place_cup → cover_building`，最终覆盖率为 `0.9531`。这证明当前端点与高层抓放链路存在可完成路径，但单个回合不能推翻训练采样中 PLACE 低成功率的问题。

## SELECT 排序诊断

| 指标 | 5k 电梯闭环 | 7k 电梯闭环 |
|---|---:|---:|
| SELECT 合法决策时刻 | 50 | 79 |
| Actor 选择 SELECT | 0 | 0 |
| Decoder 将 SELECT 判为合法 | 30/50 | 79/79 |
| 所选动作 logit − 最佳 SELECT logit，中位数 | 0.01503 | 0.01518 |

合法时刻数量取决于策略形成的轨迹，不能当作同分母性能指标；但两个关键事实不依赖分母：7k 的 Decoder 在本次实际闭环状态中没有屏蔽 SELECT，而贪心 Actor 在每一次机会中都把其他动作排在 SELECT 前面。7k 的差值范围为 `0.00227–0.02846`，数值不大，但确定性 argmax 下足以造成 79/79 全部落空。平衡教师 Replay 修复了闭环合法性预测，却没有改变 Actor 的相对排序。

## 开环 5k → 7k

| 指标 | 5k | 7k |
|---|---:|---:|
| h1 candidate-valid F1 | 0.714 | 0.813 |
| h5 candidate-valid F1 | 0.755 | 0.822 |
| h10 candidate-valid F1 | 0.648 | 0.775 |
| h20 candidate-valid F1 | 0.733 | 0.877 |
| h1 graph-mask F1 | 0.187 | 0.206 |
| h5 graph-mask F1 | 0.236 | 0.277 |
| h10 graph-mask F1 | 0.325 | 0.351 |
| h20 graph-mask F1 | 0.374 | 0.413 |
| h1 facility-state accuracy | 0.000 | 0.600 |
| h5 facility-state accuracy | 0.250 | 0.500 |
| h10 facility-state accuracy | 0.000 | 0.333 |
| h20 facility-state accuracy | 0.000 | 0.000 |

世界模型的候选合法性、图掩码和短中期设施状态预测总体改善。方向预测仍不稳定：冻结开环中可计数的方向目标极少，h1 从 `0.4` 降至 `0.2`，h5 从 `0` 到 `0.083`，h10 从 `0` 到 `0.125`，h20 没有方向样本。完整后验审计只有 3 个 SELECT 事件，5k 为 3/3，7k 为 2/3；这与闭环 79/79 的结果一起说明该指标样本太少，不能单独决定是否扩训。奖励 MAE也没有一致改善。

## 判断与下一步

这次实验已经回答了“仅把成功教师轨迹混入 Replay 是否足够”：**不够**。Replay 会训练世界模型，也会间接改变想象状态，但当前没有行为克隆损失去直接提高教师动作概率。7k 已经识别 SELECT 合法，却仍将其他动作的 logit 稳定排在它上面；继续用同一目标盲目增加环境步数没有解决机制依据。

下一步应保持环境、冻结集和 70 维 ABI不变，只在教师样本上增加 `-log π(a_teacher|s)`，并明确区分在线样本与教师样本的权重；先从7k做 1k–2k 短程消融，验收标准为两个电梯回合的 SELECT 选择率、真实楼层转移和任务完成率，同时监控普通覆盖与抓放是否退化。若显式监督后仍为 0/79，再检查想象回报与覆盖塑形，而不是继续增加训练总步数。
