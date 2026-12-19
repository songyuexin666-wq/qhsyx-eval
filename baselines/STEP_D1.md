# Step D1-Final · 合流版 Dev 10k 复核

团队代码起点为 `8c7969f`。个人分支在该版本上接通长训与评估。实际训练和评估的提交号单独记录。启动前检查主线祖先以及环境、模型、三通道实现、Dreamer 运行库和默认配置的一致性。只使用已验证的 Dev 十回合与训练池，冻结前保持 Suite-A/B 封存。

## 启动

在服务器个人仓库已同步本次提交、保留原 C2_ROOT/c2_env.sh 和原教师目录时执行。默认检查两张 GPU、150 GiB 可用磁盘、Python 环境、校验清单、教师原生回执、交互成功示范和场景隔离。

```bash
export D1_STEPS=10000 D1_SEED=20261208 D1_TAG=final D1_METHOD=both
bash baselines/run_d1_dev.sh check && bash baselines/run_d1_dev.sh run
```

运行顺序为 LIFT-NSR 训练、同一检查点 H3 和 H0 评估、DreamerV3-Graph 训练和评估。相同版本、种子、预算和标签下，重复 run 仅复用有完整回执且通过校验的阶段。不得复用历史 10k 权重。训练中断时保留原目录，检查日志后更换 D1_TAG 从零启动。评估中断时可以保留标签重跑。不要在运行中切换代码。

另开终端查看进度。

```bash
D1_TAG=final D1_STEPS=10000 D1_SEED=20261208 D1_METHOD=both D1_WATCH_SECONDS=60 bash baselines/run_d1_dev.sh monitor
```

## 实验条件

- 两组都用 float32、两路环境、1024 步预填充、训练比例 8、批次 8 × 32、优化器预热 22 次。预期各 280 次更新。实际更新数与预期有偏差时在报告中列明。
- 两组共享停滞保护、轨迹记录、交互接触记忆和登梯执行器。Graph 按原 M1 方法训练，无教师与 NSR。评估先对全观测校验初态，再只给 Graph 它训练时使用的字段。
- LIFT-NSR 使用修复版教师分组与局部监督、直接语义评分、风险校准和 H3。沿用长训退火参数，教师初始系数 0.4，交互权重 12，价值过滤预热 70 次，退火周期 140 次。H3 与 H0 可以检验本次重排效果，跨模型差值包含教师等多项差异。
- 仅在 D1-Final 中按回合编号固定策略随机计数区间，每局最多 64 个决策。固定的是随机输入，GPU 训练本身不保证逐位确定。首次策略调用按原协议排除编译，其余每个决策都计入 P95。
- 训练日志按实际更新号写回 Dreamer 异步指标，结束时读取最后一组并检查所有最终参数。monitor 在训练过程中允许暂时落后一个更新。

## 验收

查看启动时打印的 D1 目录下 `comparison.json` 的 `d1_final`、`lift_nsr/paired.json` 和 `dreamerv3_graph/summary.json`。

1. 三组逐回合核对完成、实际换层、开门和先抓后放的原生回执。开门记录只能证明技能执行，门后巡检需另核任务顺序。十回合来自五个场景，配对输赢和精确检验仅供 Dev 诊断。
2. 结合接触数、每决策接触、能耗、完成率分析，区分电梯与其余回合。方案未指定成本阈值，由负责人复核。
3. 看全部有效更新的 HOLD 回退均值、峰值与非零次数。完全为零单列，任何非零需复核，不自动判定失败。检查教师监控中的分组命中率、失败导航保留数和 H0 真实交互。
4. H0、H3 的完整策略 GPU P95 分别需小于 20 ms。CPU 微基准不能代替闭环指标。
5. 有已核验的旧 LIFT v1 评估目录和检查点摘要时设置 D1_V1_EVAL 与 D1_V1_SHA256。仅在预算、种子、初态和协议一致时计算配对差异，否则作为历史参考。无可核验来源时保留缺项。
6. 输出保持 pending_review，不打标签。冻结前确认正式入口的模型/执行器配置与 D1 一致，特别核对历史 Graph 与 no_feas 的差异、旧 LIFT v1 的评估入口、MAPPO 的 BC 设置及三个固定种子。原有 Step E/F 代码的阶段命名与新分工不同，不能直接按旧清单解封。

## 既有 2k 短训诊断（可选）

在服务器更新到本提交后，使用新标签。短训只运行 LIFT-NSR，预检成功后训练一次，用同一份新权重在相同的 10 个 Dev 初态上分别评估 H3 和 H0。

```bash
export D1_TAG=coordination3 D1_SEED=20261208
bash baselines/run_d1_dev.sh check-short && bash baselines/run_d1_dev.sh short
```

本次短训用新权重。环境奖励、任务完成判定、技能前置条件和冻结初态保持不变。预期 30 次更新，教师系数由 0.4 在 24 次更新内退火到零。保留导航价值过滤和交互权重 12。对有成功回执且目标已映射的交互，用 75% 的权重学习相同机器人、技能、实体的候选集合总概率，另 25% 保留原联合动作交叉熵。仅在有合法组外竞争者时，再加 0.5 倍排序损失，要求组内最高分领先组外最高分 0.2。混合菜单的失败联合示范只在替代动作保留已验证的交互时提供局部监督。纯导航菜单保留原有局部监督。

另开终端查看进度。

```bash
D1_TAG=coordination3 D1_STEPS=2000 D1_SEED=20261208 D1_METHOD=lift_nsr bash baselines/run_d1_dev.sh monitor
```

- 预检需能读取原教师目录下的 `habitat/**/nsr_native_receipts.jsonl` 并验证摘要。沿用原教师编码，未重新采集。失败与未知联合动作退出正向联合模仿，失败联合动作中有回执的成功分量可单独学习。世界模型仍能学习失败记录。
- 训练与评估使用相同执行器。连续卡住后保留时间成本，按机器人和楼层短期记忆阻塞点，尝试在已观测地图中绕行。首次观测后，允许恢复被截断且通过准入检查的任务单动作。Actor 和重排采用有界风险惩罚，权重分别为 0.10 和 0.25，均待实测。
- 默认结果在 `$C2_ROOT/d1_<提交前8位>_s20261208_b2000/coordination3/lift_nsr/`。查看 `summary.json` 中 `monitor.verified_bc.failed_navigation_kept` 是否为 0，同时检查拒绝样本和局部监督数量。`paired.json` 的 `h3.diagnostics` 和 `h0.diagnostics` 记录各回合的阻塞、空转、绕行结果和任务候选。结合 `evaluation/actions.jsonl` 查看风险调整前后分数。
- 比较两组的任务完成、碰撞、每决策碰撞、阻塞、耗时和抓放结果。减少无效前进本身就能降低碰撞计数，需要结合绕行成功和任务完成判断实际改善。多项改动同时启用，无法从这次短训单独确定某个组件的收益。
- 修复配置也用于本次 D1-Final。新版本修改了模型和执行器源码，勿用历史权重代替这次新训，也不要绕过源码校验。

### 如何判断这轮修改是否有效

1. 查看 `summary.json` 的 `future.counts`。两步分别看有可执行动作时的 `nonhold`、`nonhold_available` 和 `prior_reversal_to_hold`。未来动作按可用主动候选中最高的执行估计作相对比较，HOLD 保持中性。合法性掩码仍有效，允许主动等待。
2. 检查 `future.ranking` 的 `strict_reversal_to_noninteraction`、`forecast_strict_interaction`、`interaction_selected` 和 `dev_review`。对正执行估计的合法候选，以当前候选分数标准差为单位。令 p 为综合执行估计，e 为最弱成员经验可靠度较先验 0.8 的相对降幅，最小为 0。当前决策的扣分为 `σ × [e + w × (1-p) × (0.25+0.75e)]`。零概率仍强扣分。仅对已绑定、前置条件满足、无已知阻塞且 e=0 的任务候选加 `0.35σp`。这是待验证的排序参数。H3 日志分别记录 `forecast`、`task_credit`、`risk_cost`、`value`，可逐步核对收益及改判原因。
3. `monitor.interaction_group` 统计活跃教师更新中语义组严格胜出的次数。它与精确联合动作命中率分开，不能替代闭环执行成功率。结合 `diagnostics` 检查召梯、乘员全部到位、选层、巡检、返程，以及开门后巡检和先抓后放。遇阻的导航每段最多尝试两次局部绕行，电梯登乘失败应有失败回执。
4. 在同一台 GPU 比较完整策略 P95 和任务完成率。D1 仍使用 Top-8、H3，复用规则与执行预测，按需运行候选恢复。不得把 CPU 子模块耗时当作 GPU 闭环延迟。

### 与 e0fe616 配对结果对照

- 同一训练产物的 H0、H3 在 `paired.json`。先看 H0 的 `raw_actor` 是否选出交互，再比较 H3 的闭环成功、Return、时间和碰撞。此前 H0 为 4/10，H3 为 8/10。短训单种子只能作为开发诊断。
- `d1_direct_score` 在 Actor 上增加一个零初始化的共享线性层，读取候选语义编码的均方根归一化结果，训练后对每个候选贡献一个可学习的分数。初始贡献为零，不使用动作编号或额外教师输入。必须重新训练。
- `summary.json.monitor.interaction_rank` 记录有竞争的有效教师行数、严格胜出次数、原始分差均值和未乘系数的排序损失均值。分差大于 0 表示组内最佳超过所有组外候选。空集合没有排名。
- `diagnostics` 给出每回合决策数、能耗、各机器人接触次数与能耗。登梯时沿已交付路线接近，操作员仍须能够到达按钮，乘员仍须位于同楼层合法区域，登梯前不再统一搬到门口。`boarding` 给出逐次选层决策、阻塞乘员、失败原因和真实换层标记。若有尝试，`execution.boarding_contact_fraction` 和 `boarding_energy_fraction` 统计登梯段占该回合的比例。二者不含召梯和其他楼层探索动作。
- 对同一航点，保留原地连续三次接触停止，并检查最近六次前进的净推进量，转向不清空窗口。回合仍按实际接触和模拟功率计费，检查 `progress_stops`、`stalled_idle_ticks` 及到达结果，避免将原地空转当作改善。
- H3 只在当前决策内共享原始模板编码和静态投影。每个推演分支仍独立计算动态条件、风险、价值和动作选择。GPU P95 沿用原计时协议。

## 冻结之后

在主签发布 v2.1-nsr-frozen 前不运行正式实验，不读取 Suite-A/B。Step E/F 使用 STEP_E_F.md 的统一入口，预算按 20%、50%、100% 登记。旧正式矩阵以 no_feas 为统一主干的 Dreamer 对照，需先按新分工核定。历史 M1 和旧 LIFT v1 的 Dev 报告不能直接放入正式主表。

在另行声明的 Dev 压力协议中，c3_nsr_stress.missing_rules(seed, count) 可生成 8 或 12 条删减项。分母为 8 个非 HOLD/KEEP 技能与 3 个条件构成的 24 个技能条件组合。统计时同时检查受影响的实际决策和回执。该计数不等于物理规则库文件的删除比例。原固定协议的单通道遮挡保持原样。实际动作准入、仿真器和封存数据不变。Suite-C 继续使用 run_c3_nsr_pair.py 的 split_floor 与 tool_return 双分支协议。

## 12 月 20 日冻结候选复评

原始 run、probe 和 comparison.json 保持不变。candidate 只评估已完成的 10k Dev 模型，默认读取 16d3af4c 的 final。后续另一份兼容 D1-Final 完整训练可以显式设置 D1_SOURCE_SHA 为训练提交全长和 D1_SOURCE_TAG 为原输出标签。训练与评估都需以团队 8c7969f 为祖先。候选报告分别保留两个提交，不代替同版本原始验收。

```bash
cd /home/aslam/yuexin/IJCAI
export D1_SEED=20261208 D1_STEPS=10000 D1_TAG=freeze_review
export D1_REPEATS=3 D1_H0_SAMPLE=1
bash baselines/run_d1_dev.sh find-v1
bash baselines/run_d1_dev.sh candidate-check && bash baselines/run_d1_dev.sh candidate
```

- 预检复核权重、训练日志、原始评估、Dev 身份、设备和磁盘。它会写入 plan.json 与不含开封凭据的 study_draft.json，不启动训练或模拟器。
- 每次使用全新进程执行 10 回合。先做一次未打包 H3-Search 和一次 Graph 原生采样，再交替运行打包 H3、H0 各三次。可选的 H0 原生采样仅作诊断，默认关闭。采样沿用模型采样分支，无梯度更新。上述指令共 9 轮，90 回合，来自同一组 10 个初态。
- 固定同一 GPU 和负载，避免其他 GPU 作业并发。只排除各进程首次编译，逐轮计算策略 P95。首轮用于任务对比，重复轮次用于验证延迟和决策一致性，每轮均展示。每轮必须单独低于 20 ms 才通过对应延迟检查。重复计时不能增加统计样本量。
- H3 打包结果与本轮未打包 H3-Search 检查逐决策动作、搜索改选及任务结果。H0 打包结果与原始 H0 核对。跨方法核对初态。同权重 H3 和 H0 的差值还包含视点搜索。原始 H3 和原始 H0 用于观察加搜索之前的差值。
- 中断后同版本、同配置、同标签重新运行 candidate，已完成轮次会复核回执，不重复计时。需要完全新的一组复测时改 D1_TAG。保持原训练目录、原始评估、动作日志和模型文件。不要清空它们。
- find-v1 只列出个人 smoke 目录下标明 lift_v1 和 dev 的候选清单。需要独立验证过的历史评估目录 D1_V1_EVAL 和权重文件摘要 D1_V1_SHA256。二者齐全后用相同环境执行 candidate-report 生成 review_with_v1.json 和 .md，无需再跑评估。无来源保留缺项。
- 验收报告保持 pending_review。人工确认执行成本、不同评估版本、历史对照和协议后再交给负责人审核。输出均保存在本次 D1_DIR 下的 candidate 子目录。

```bash
root=${C2_ROOT:-/home/aslam/c3/outputs_ijcai2027/yuexin/c2_complete_20261214_224726}
dir="$root/d1_$(git rev-parse --short=8 HEAD)_s${D1_SEED}_b10000/$D1_TAG/candidate"
find "$dir" -maxdepth 1 -name '*.eval' | wc -l
cat "$dir/review.md"
```
