# Step D1 合流版 Dev 长训

在包含团队提交 `6540293` 的个人分支运行。只用原有的未封存 Dev 环境和训练教师。脚本复用 `C2_ROOT/c2_env.sh`，默认读取原来的 637f31b 教师、训练池和校验清单。目标是先做 10k 单种子诊断，再由长训表现决定是否增加预算。20k 是一次独立训练，不能视为从 10k 续训。

## 先做一次 2000 步修复验证

在服务器更新到本提交后，使用新标签。短训只运行 LIFT-NSR，预检成功后训练一次，用同一份新权重在相同的 10 个 Dev 初态上分别评估 H3 和 H0。

```bash
export D1_TAG=calibration2 D1_SEED=20261208
bash baselines/run_d1_dev.sh check-short && bash baselines/run_d1_dev.sh short
```

本次短训用新权重。环境奖励、任务完成判定、技能前置条件和冻结初态保持不变。预期 30 次更新，教师系数由 0.4 在 24 次更新内退火到零。保留导航价值过滤和交互权重 12。对有成功回执且目标已映射的交互，用 75% 的权重学习相同机器人、技能、实体的候选集合总概率，另 25% 保留原联合动作交叉熵。未经确认的整条轨迹不能直接充当成功示范。

另开终端查看进度。

```bash
D1_TAG=calibration2 D1_STEPS=2000 D1_SEED=20261208 D1_METHOD=lift_nsr bash baselines/run_d1_dev.sh monitor
```

- 预检需能读取原教师目录下的 `habitat/**/nsr_native_receipts.jsonl` 并验证摘要。沿用原教师编码，未重新采集。失败与未知联合动作退出正向联合模仿，失败联合动作中有回执的成功分量可单独学习。世界模型仍能学习失败记录。
- 训练与评估使用相同执行器。连续卡住后保留时间成本，按机器人和楼层短期记忆阻塞点，尝试在已观测地图中绕行。首次观测后，允许恢复被截断且通过准入检查的任务单动作。Actor 和重排采用有界风险惩罚，权重分别为 0.10 和 0.25，均待实测。
- 默认结果在 `$C2_ROOT/d1_<提交前8位>_s20261208_b2000/calibration2/lift_nsr/`。查看 `summary.json` 中 `monitor.verified_bc.failed_navigation_kept` 是否为 0，同时检查拒绝样本和局部监督数量。`paired.json` 的 `h3.diagnostics` 和 `h0.diagnostics` 记录各回合的阻塞、空转、绕行结果和任务候选。结合 `evaluation/actions.jsonl` 查看风险调整前后分数。
- 比较两组的任务完成、碰撞、每决策碰撞、阻塞、耗时和抓放结果。减少无效前进本身就能降低碰撞计数，需要结合绕行成功和任务完成判断实际改善。多项改动同时启用，无法从这次短训单独确定某个组件的收益。
- 修复配置仅由本次 D1 短训启用。长训默认配置保持原样。新版本修改了模型和执行器源码，勿用历史权重代替这次新训，也不要绕过源码校验。以下旧权重兼容流程请在历史版本 `6b56aa5` 使用。

### 如何判断这轮修改是否有效

1. 查看 `summary.json` 的 `future.counts`。两步分别看有可执行动作时的 `nonhold`、`nonhold_available` 和 `prior_reversal_to_hold`。未来动作按可用主动候选中最高的执行估计作相对比较，HOLD 保持中性。合法性掩码仍有效，允许主动等待。
2. 检查 `future.ranking` 的 `strict_reversal_to_noninteraction`、`forecast_strict_interaction`、`interaction_selected` 和 `dev_review`。对正执行估计的合法候选，以当前候选分数标准差为单位。令 p 为综合执行估计，e 为最弱成员经验可靠度较先验 0.8 的相对降幅，最小为 0。当前决策的扣分为 `σ × [e + w × (1-p) × (0.25+0.75e)]`。零概率仍强扣分。仅对已绑定、前置条件满足、无已知阻塞且 e=0 的任务候选加 `0.35σp`。这是待验证的排序参数。H3 日志分别记录 `forecast`、`task_credit`、`risk_cost`、`value`，可逐步核对收益及改判原因。
3. `monitor.interaction_group` 统计活跃教师更新中语义组严格胜出的次数。它与精确联合动作命中率分开，不能替代闭环执行成功率。结合 `diagnostics` 检查召梯、乘员全部到位、选层、巡检、返程，以及开门后巡检和先抓后放。遇阻的导航每段最多尝试两次局部绕行，电梯登乘失败应有失败回执。
4. 在同一台 GPU 比较完整策略 P95 和任务完成率。D1 仍使用 Top-8、H3，复用规则与执行预测，按需运行候选恢复。不得把 CPU 子模块耗时当作 GPU 闭环延迟。

## 历史流程 · 共享路径末点修复后的 Dev 复评

在服务器已有 `6ad86d8` 的 10k 训练且评估因语义并列中断时，用相同的种子、标签和 C2_ROOT。以下两条命令依次复用模型评估、单独短训。两者均不启动 Graph 长训。

```bash
export D1_STEPS=10000 D1_SEED=20261208 D1_TAG=first
bash baselines/run_d1_dev.sh recheck &&
bash baselines/run_d1_dev.sh short
```

- `recheck` 只重做已训练 LIFT-NSR 的配对 H3/H0，旧评估的残缺回合不会拼入。无完整训练回执时中止。读取旧目录的配置、训练清单和文件摘要，在新提交目录分别记录训练和评估版本。原权重、旧报告和冻结数据保持原样。
- `short` 只新训一次 2000 步 LIFT-NSR，预计更新 30 次，优化器预热 2 次，价值过滤预热 8 次，教师在第 15 次更新时退火至零。完成后评估 H3/H0。监控时用 `D1_STEPS=2000 D1_METHOD=lift_nsr bash baselines/run_d1_dev.sh monitor`。输出与 10k 分开，不能合做等预算对照。
- 两种编码的维度相同。当前候选和未来模板都使用已交付目标的相对坐标，缺失时回退到已交付路径末点。只有相同分数及描述键的候选跨过 8 个名额时，短名单才因并列退回 Actor。Dev 贪心决策最后仍并列时，对已交付的机器人目标和路径几何做确定性散列，并将执行动作写回 RSSM。空菜单、真实几何仍无法区分时保留报错。
- 旧 Dev 初态如有差异，从当前环境的同一快照重建旧坐标编码，再逐字段核验冻结哈希。配对比较仍使用新输入哈希。查看 `physical_tie_count`、`shortlist_boundary_ties`、`legacy_reset_checks` 和动作日志的 `physical_tie`。新编码可能改变早期决策，不能假定更新后仍访问原回合第 22 步。
- 旧训练及其教师回放使用原坐标编码，复评用于检查兼容性，不能作为目标编码从头训练的收益证据。新短训沿用原教师数据，在线观测采用新坐标。正式实验前应重采或从交付图重新编码教师，重新冻结版本和评估输入。
- 要补齐完整 D1 时执行下方 `run`。同标签旧 LIFT 模型通过校验后复用，未完成的 DreamerV3-Graph 10k 会单独启动。旧 LIFT v1 需要真实来源。若没有旧 10k 完成记录且只想看效果，请只用 `short`。

## 启动和检查

在服务器项目根目录用 Bash 执行。启动器会记录 Coding 会话。两个模型共用两张 GPU，按顺序运行。检查阶段会核对工作区、输入哈希、训练场景与 Dev 隔离、成功交互教师覆盖、双 GPU 与磁盘空间。

```bash
export D1_STEPS=10000 D1_SEED=20261208 D1_TAG=first
bash baselines/run_d1_dev.sh check
bash baselines/run_d1_dev.sh run
```

在相同环境的另一个终端执行 `bash baselines/run_d1_dev.sh monitor`。运行期间可使用 `D1_WATCH_SECONDS=60 bash baselines/run_d1_dev.sh monitor` 在单个会话中每分钟查看一次，工作锁释放后自动退出。仅跑一个模型时设置 `D1_METHOD=lift_nsr` 或 `D1_METHOD=dreamerv3_graph`。同版本、种子、步数和标签下的 run 复用完整训练和已完成评估。训练中止后保留原目录，改用新的 D1_TAG 从零开始。评估中止后沿用原标签补评。长训未完成时不要更换代码。

## 训练预算

| 环境步数 | 预计更新数 | 优化器预热 | 价值过滤预热 | 教师退火结束 |
| --- | --- | --- | --- | --- |
| 10000 | 280 | 22 | 70 | 140 |
| 20000 | 593 | 47 | 148 | 297 |

更新数按照第 1024 步开始累积、每 32 个有效环境步更新一次估算。回放不足会推迟实际更新。完整模型显式开启 float32、C1 条件传播、几何均值门控、Top-8 兜底、H3 重排、KB 和协作 Critic。教师系数 0.4，成功联合交互权重 12。保留实验二的交互保护。普通导航使用价值过滤。两项同时变化的训练不能用于单独归因教师收益。

## 检查报告

输出在 `$C2_ROOT/d1_<提交前8位>_s<种子>_b<步数>/<标签>/`。每个模型的 summary.json 记录训练与评估位置。完整模型额外提供 paired.json，比对同一权重的 H3 与 H0。H3 的 future 字段按实际所选分支统计后续两步的非 HOLD、可选非 HOLD、先验使原本偏好的非 HOLD 转为 HOLD 的次数。回退单独统计。它们是想象动作，不能当成真实执行成功。

comparison.json 比较完整模型 H3 与无教师的历史 M1 DreamerV3-Graph。两组共用完整初态校验、场景、种子和步数，输入与教师的差异属于方法差异。分析完成率、碰撞、每决策碰撞、抓放成败、Return 以及绝对 p95。10 回合中抓放只有 1 回合，不能推断稳定胜出。monitor 的 1% HOLD 回退阈值是诊断提示。历史 2k 的 40% 仅供参考。

若有可校验的旧 LIFT v1 Dev 结果，设置 D1_V1_EVAL 为评估运行目录，D1_V1_SHA256 为独立确认的模型摘要。需有 lift_v1 训练和评估清单、评估回执、最终模型与报告。再次运行 run 会复用已完成阶段并另存 comparison_with_v1.json。没有可核验来源时保持缺项。

H3 仍反复否决交互时可执行 `bash baselines/run_d1_dev.sh bounded`。复用同一检查点和原始 H3，仅改变最终正概率的风险扣分。risk.json 单独列出收益和碰撞变化。该复评不参与自动选优。

## 如何核对本次结果

- `training.path` 只表示训练已创建。进程成功退出且最终检查点、步数、更新日志、训练配置和设备通过核验后，入口才会写出 `training.complete.json`。复用时重新计算文件摘要。已有目录缺少完成回执时先核对运行状态和日志，不能把中途检查点直接改名作为最终模型。
- `comparison.json` 的 `matched_update_budget` 会标明两个模型是否都达到预计更新数。若为 false，请同时报告实际更新数与回放就绪时间，不宜解释为等更新预算的提升。
- `summary.json` 中的 `monitor.confirmed_by_skill` 统计 BC 权重大于零时保留下来的成功联合回执行。重采样会重复计入，一行可能包含多个技能。请结合教师预检中按原始轨迹统计的技能覆盖、`active_interaction_accuracy` 和真实执行结果判读。
- `future.ranking.mixed` 是同时存在交互、非交互有效推演的决策次数。仅当最优交互扣分前严格胜出、扣分后严格落后时，才累加 `strict_reversal_to_noninteraction`。同一次决策只计一次。并列和回退单列。`reversal_with_zero_probability` 表示当时所有预测领先的交互都被赋予零执行概率。这种情况应优先复核规则和输入。改用 bounded 仍保留零概率惩罚。
- H3 的动作日志、评估回执和报告参与校验。复用时出现摘要冲突，请保留原始目录核对，避免手工覆盖旧报告。旧版运行不自动升级为本版实验。

## 冻结之后

在主签发布 v2.1-nsr-frozen 前不运行正式实验，不读取 Suite-A/B。Step E/F 使用 STEP_E_F.md 的统一入口，预算按 20%、50%、100% 登记。当前正式矩阵以 no_feas 为统一主干的 Dreamer 对照。历史 M1 和旧 LIFT v1 的 Dev 报告不能直接放入正式主表。

在另行声明的 Dev 压力协议中，c3_nsr_stress.missing_rules(seed, count) 可生成 8 或 12 条删减项。分母为 8 个非 HOLD/KEEP 技能与 3 个条件构成的 24 个技能条件组合。统计时同时检查受影响的实际决策和回执。该计数不等于物理规则库文件的删除比例。原固定协议的单通道遮挡保持原样。实际动作准入、仿真器和封存数据不变。Suite-C 继续使用 run_c3_nsr_pair.py 的 split_floor 与 tool_return 双分支协议。
