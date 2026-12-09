# Task4 白盒解释与长期协同接口

默认仍使用既有 NSR/KB 路径。以下策略、Critic、decoder、BC 开关彼此独立；未经验证的概率或收益不会变成硬合法性或真实监督。原执行门禁、奖励、技能与任务覆盖标准不变。

## 解释与真实入口

`SymbolicFeasibilityExplainer.explain(frame, plan, *, kb_facts=(), forecasts=None, scores=None)` 直接使用 Condition 的 checks/reason。已知 false 条件保留全部阻塞，unknown/conflicting_evidence 不声明已知阻塞；Check 的 probability 始终为空。`rule_truth`、当前规则软评分、经验评分、组合评分及未来预测分别存储。

NSR worker 每个边界保存 `nsr/frame_NNNNNN.npz`、`menu_NNNNNN.json`、`explanations_NNNNNN.jsonl`。无预测时 future_probability / counterfactual_gain 为空。KB 事实仅以经验作用域输出。

可独立生成 JSON：

```bash
PYTHONPATH=graph_scorer:graph_scorer/scripts python graph_scorer/scripts/explain_c3_feasibility.py \
  --frame /path/nsr/frame_000005.npz --plan /path/open-plan.json \
  --forecasts /path/forecasts.json --output /path/explanation.json
```

`--forecasts` 和 `--scores` 可省略。计划 JSON 必须给出完整 plan_id / controls，不猜旧槽位。真实策略评估入口 `evaluate_c3_policy.py --nsr-explanations` 在 greedy actor 模式逐步保存解释；需要同 ABI 的 NSR checkpoint 与观测集。

`BoundForecast` 绑定完整 Boundary（含 episode）、frame 摘要、实体 context key / generation / target、robot / skill / channel、干预 action 摘要、horizon、实际 model version、origin latent 摘要和 trained/untrained 声明。混合模型、起点 latent 或 horizon 被拒绝。同起点两种已识别干预预测的差才输出 paired_model_prediction；规则建议标 unverified_rule_dependency，不生成预测增益。`c3_nsr_diagnostics` 在 host 上绑定实际参数、配置、源码摘要与模型输出，审计 ID 不进入模型 obs。

## 预测与在线重排

`SemanticSetAgent.forecast_conditions(origin_feat, origin_obs, first_plan, horizon, origin_template_actions=None, action_valid=None)` 返回 condition/unlock/block 的概率 `[B,128,3,10,3]`、最终 prior state、matched `[B]`、reward/discount 与 rollout_mode（0=prior_policy，1=origin_action_sequence）。horizon 是正的静态 Python int。

第一步使用 origin 实际候选槽位。默认后续动作由同一 origin 模板和预测 prior 的策略产生；显式序列形状为 `[B,H-1]`，只允许 origin 模板槽位，必须同时传 action_valid。描述符始终来自 origin / predicted state，不读未来真菜单、route 或状态。不可映射干预返回 matched=false、概率 NaN，host 导出会跳过；绝不悄悄改为 HOLD。`map_origin_template_actions` 只用未来已执行动作的身份和 context key，将其映射回 origin；多 active 等 K385 不能表示的动作明确 unavailable。Task5 可复用该接口，正式 H1/5/10/20 评价由 Task5 实现。

训练 CLI 开关：

- `--nsr-rerank-enabled --nsr-plan-horizon {0,1,3,5}`：在真实合法候选内选固定 padding=8 的 shortlist，最多保留 4 个交互候选作为保底，剩余位置按原策略分数填充。H0 使用已有候选 value；正 horizon 使用 prior 累计奖励和 slowval bootstrap，折扣遵循 upstream contdisc。没有可用重排预测时退回原合法策略。
- `--nsr-critic-summary`：`robot_condition_critic_summary_v2`，R3 × 11 = 33 维；每机器人包含三通道已知通过/阻塞/未知摘要和交互可执行/覆盖摘要，同时接入 val / slowval 的真实 TD 与想象损失。没有额外收益承诺。
- `--lightweight-decoder-units N`：N>0 时仅把既有 decoder 宽度设为 N、隐藏层数设为 1，重建输出/损失不变。默认 0 保持原 decoder。

Critic v2 仅统计实体声明的 context_skill。未知适用性计入 unknown，只有已知 N/A 可中性化；没有独立已知阻塞时，未知适用性使交互 coverage / executable 保持未知（摘要值0）。已知阻塞可确定不可执行。v1 检查点的摘要语义不同，开启本选项时拒绝旧声明，需使用 v2 配置重新训练。33维形状不变，默认关闭路径不变。

可选配置及 schema 写入 integration / action_input_schema / config；恢复时严格比较，不能用新宽度静默加载旧 checkpoint。默认关闭不添加这些可选配置字段。

## 独立语义教师数据与 BC

`collect_c3_semantic_teacher.py --worker-spec ... --train-pool ... --worker-python ... --worker-gpu-offset ... --output ...` 只从 numeric policy obs 选择合法动作，采集全部 episode，不查询 TaskIR completion-state 或按成功筛选。`declared_semantic_teacher_train_pool_v1` 必须显式声明 split=train、source_id、delivered_policy_observation_only_v1 和 scene/variant 列表。原 worker spec 的排除约束先由原 freezer 严格应用，然后仅从允许池选子集；保存原输入哈希与真实单 worker spec。

`c3_semantic_teacher_replay_v1` 保存 actor/source/seed、真实 reset、frame 及完整动作/descriptor 摘要。`train_c3_dreamerv3_official.py --teacher-dataset ... --semantic-teacher-train-pool ...` 实际调用 scratch importer，校验 scene/task/source、精确 dtype/shape、合法槽位、完整 control/context 映射、选中 descriptor 摘要、逐帧真实 transition 标签。不能对齐时拒绝，不猜 slot；旧 solvability QA 不是该教师池。

- `--teacher-sampling-enabled` / `--no-teacher-sampling-enabled` 与 `--teacher-bc-scale` 继续独立。
- `--teacher-bc-anneal-updates U --teacher-bc-final-scale F`：按实际 optimizer update 从初始 scale 线性退火到 F，默认 U=0 关闭退火。
- `--teacher-bc-filter-enabled --teacher-bc-filter-margin M`：只保留 Q_teacher ≥ Q_actor_argmax − M 的对齐教师行；分母明确报告 filter_denominator。
- `--teacher-bc-soft-targets`：以机器人交互 skill / context 相同为语义类，支持探索数量相同权重 1、不同权重 .35，其余合法候选 .02；沿用已有 legacy BC 权重。默认 one-hot。

BC 的 requested/aligned/filter_kept/usable 各有实际计数；终止行、非法动作和缺 provenance 不参与损失。在线行始终 teacher_mask=false。数据采样开关不会被 BC 退火悄悄改变。

## 当前证据边界

真实训练接口 smoke 来自已声明训练池的 v3_sc0_staging_00：提前终止，2 个观测、1 个有效动作，全部导入；3 次 optimizer update，仅证明数据链路，不证明教师质量。apt_5 Dev 只用于诊断，没有改成 teacher。native OPEN completed 后原 door context 消失、behind-door 无匹配前后 context，因此实际队友条件变化 unavailable。相同 origin / 参数 / latent 的未训练动作配对预测证明调用链，不证明因果精度或协同收益。实际该段 collision_count=383、task_completion=0 原样保留；按梯和工具交接未验证。没有多 seed / 提速 / 参数效率 / 避坑率或任务收益声明。


## Fix round1 证据核查

四份既有 Dev 的唯一起点可匹配实体都是 OPEN 门目标。go2 / wheeled 的 OPEN 支持已知为假，只有 g1 支持；behind-door 不在起点实体 context 内。完成 OPEN 后门 context 与 identity/generation 证据消失，观测虽然保存 opened=false→true，但 skill_state 没有 generation，不能派生严格匹配的真实队友 Condition。此前 wheeled reachable=false→true 同期该机器人自身 GOTO，不能归因队友动作。route builder 依赖已交付 occupancy 与各机器人自身起点/半径，没有显式把其他机器人 pose 当成路径占据。

因此真实队友条件变化尚无实证，保留为 Task5 科学验收限制；审查已撤回将其作为 Task4 阻断项的判断（brief 要求“分别报告”，没有强制物理配对验收）。没有新采集、扩展生产 context 或构造不存在的起点目标。已有未训练配对预测仍仅证明调用链。完整原记录核查及 source SHA256：`results/nsr-task4/fix1-existing-dev-evidence.json`（工作空间父目录）。完整在线 checkpoint→Habitat evaluator 仍未运行，CLI/exporter 测试不代表该全流程通过。
