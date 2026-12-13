# Task5 工程交付与实验入口

本轮交付评测、三组公平对照、压力协议和物理配对的真实代码入口。没有正式模型成绩、样本效率增益、自修正或物理协同收益结论。正式预算、seed 列表和压力配置须另行确定；CLI 的 `--execute` 才启动训练/评测。完整测试、产物及逐文件 hash 见 `.superpowers/sdd/2026-12-09-lift-nsr-architecture/task-5-report.md` 和 `task-5-interface.json`。

## 评测与封存数据

使用 learner Python 和既有 PYTHONPATH；Habitat 继续使用独立 worker Python。实际 `evaluate_c3_world_model.py score` 依据训练的 `agent.nsr_schema` 进入 NSR forecast；`evaluate_c3_policy.py` 保留 C1 episode_metrics_v2、实际完成率/碰撞/步数，并增加同步 policy/worker 阶段耗时（首次 lazy compile 单独标记）。

1. 用 `evaluate_c3_world_model.py collect` 新建 NSR ABI 数据集；保存逐帧条件 NPZ/JSON、实际菜单和原生 KB reset，全部 hash 写入冻结 manifest。旧 Task3 无 reset sidecar 的数据不能补造为新正式数据。
2. 对原封存 A/B 的透明扩展，执行 `c3_nsr_benchmark.py --output derivation.json derive --parent-directory PARENT --extended-directory EXTENDED --parent-spec OLD_SPEC --extended-spec NSR_SPEC`。先独立采集扩展，再核验完整旧 ABI 投影、轨迹动作、任务/种子/配额逐项一致；worker spec 只允许 NSR/KB 观测扩展。派生 schema v2 内嵌父子 spec 原始 UTF-8 字节及 hash，每次验收重新检查 hash 和仅允许扩展的差异；缺证明的旧 v1 派生 manifest 拒绝。原 parent 不修改。无法重现时拒绝，不能忽略不一致继续。
3. `c3_benchmark_suites.py audit-view` 接受已验证的派生数据；仍用原 parent spec 对照封存协议的 A60/B30 condition quota、任务与种子，再复制绑定的 NSR sidecars。按原 C5 流程逐 run finalize 独立性审计。
4. `c3_nsr_benchmark.py --output experiment.json bind --run RUN --dataset DATASET --scope formal_independent --checkpoint-id ID` 建立不可变配置绑定，并立即验证。Dev 工程检查显式用 `dev_engineering_smoke`；该标签不产生独立性证明。
5. 在原 world-model `score` 或 policy evaluator 命令增加 `--nsr-experiment experiment.json` 和相同 `--checkpoint-id ID`。checkpoint/config/integration、条件/规则/模型/KB 源码、NSR ABI、先验/reset 或 C5 来源不匹配即拒绝。原型 KB 没有受审 importer，明确不支持。

H1/5/10/20 指标汇总实际预测-标签对，AP 同阈值 ties 合并；每个通道有有效分母、positive_count 与 Brier。unlock/block 是 H-1→H 最后一步事件。未来真实 frame/menu 仅供身份映射与标签，rollout 的状态相关 descriptor 只来自 origin。无法映射的未来 context/joint control 不替换 HOLD，预测 unavailable；缺预测的 evaluated_count=0，AP/Brier=null。BlackBox/No-Feas 不伪装拥有 NSR 条件预测头。

## 公平三组

`c3_nsr_experiments.py fair-train --config CONFIG --output NEW_DIR` 输出可复核命令；加 `--execute` 顺序调用真实 trainer，并在结束后审计实际 config/integration/主干参数。CONFIG 使用 schema `c3_nsr_fair_experiment_v1`、明确 scope、learner_python 与 common_args argv。必须显式给 worker-spec/worker-python、steps、seed、batch-size/length、imag-length/last、replay-size、teacher-bc-scale、teacher sampling 开关和 lightweight-decoder-units。其余 shared CLI 一样绑定；实际 parser 验证参数。共用 KB-off、非压力 worker spec，附加 critic summary/rerank 全组关闭。教师 sampling 与 BC 独立，启用教师时继续既有 NSR semantic teacher train-pool 和来源校验。

BlackBox 在同 RSSM 动作先验和 origin 候选 descriptor 上直接输出候选级未来可行性，标签仅为已交付 NSR-covered conjunction，不代表全部联合硬门禁。No-Feas 没有条件/BlackBox 头和相关损失，想象只保留结构候选。三组同 encoder/RSSM/decoder/policy 主干，单独报告 condition/BlackBox/execution head 参数；总参数不要求相同，真实执行门禁均保留。

完成训练后 `fair-audit --config runs.json --output NEW_AUDIT` 可重审（配置含 runs 的 nsr/blackbox/no_feas 路径）。`fair-evaluate --config CONFIG --output NEW_EVAL [--execute]` 使用 schema `c3_nsr_fair_evaluation_v1`，含 learner_python、runs、各组 experiment_manifests、统一 evaluation_args（dataset、worker-spec/python、upstream、episodes、max-segments、action-selection、policy-platform），调用真实 policy evaluator。`fair-summary --output EVAL_DIR` 验证冻结 reset/配额/选择方式/预算一致，报告完成率、碰撞、实际步数和 checkpoint hash。需在多个获批预算/seed 配置上执行后才能研究样本效率。

## 独立压力与配对

`c3_nsr_experiments.py stress --config CONFIG --output NEW_DIR` 生成独立 stress-worker.json 和三组命令。配置 schema `c3_nsr_stress_experiment_v1`，含 learner_python、worker_spec、evaluation_args 和 protocol。protocol 必须给 schema=`c3_nsr_stress_v1`、独立 `nsr-stress-` ID、scope、scene_sha256、固定 target_id/robot_id/skill、seed/failure_probability/window、替代动作身份 SHA 列表（允许空）、规则通道 mask、arms=[static_rules,dynamic_kb,kb_residual]。不得复用封存 A/B hash。先用此精确 stress-worker 单独 collect/finalize/bind，再执行可复核 commands.json 中的命令；未来数值需另批。`stress-summary --output DIR` 保留全部 episode、无反馈和无替代动作的分母。

规则屏蔽只修改模型推理输入副本。故障在原生 task readiness、navigation 和 endpoint admissibility 通过后、技能执行前，以固定目标的调用序号 RNG 注入；报告明确为 synthetic post-admission。第0个执行 segment 位于窗口内，episode reset 重置流。真正门禁拒绝的候选没有注入反馈，不声称从这种样例学会纠正硬规则。动态 KB 与残差比较共用同 checkpoint，静态规则将经验乘子设1并关闭残差，动态 KB 仅关闭残差；KB+残差保留。逐 episode 保存 fault rows。

`run_c3_nsr_pair.py --config CONFIG --output NEW_DIR` 真正创建两个独立 worker，固定单场景/任务/reset、相同已观察 prefix、只改变声明 actor 的一个物理命令（用实际菜单中的 action identity），共用 observation-only 后续策略。配置 schema=`c3_nsr_pair_protocol_v1`、protocol_id=`nsr-pair-...`、scope、worker_spec/python/timeout、prefix_actions、actions={baseline,intervention}、window、followup_seed、actor_robot。验证 reset/origin/seed 一致及场景/spec 未变化，逐步报告 origin 可匹配的其他机器人条件和后续任务变化；无匹配不剔除。它是验收入口，未执行新的配对物理研究。

## 已测与未达标

- 真实 apt_5 reset，E128/R3/K385、B1，construction median 2.429158ms/p95 2.459716ms。真实 observation 1,187,725B，其中 NSR+KB 716,718B。GPU1 是共享 Habitat 渲染负载，构造计时在 CPU。
- 同真实输入的 compiled future-pool：CPU、B1、小网络 deter64/hidden32/stoch4/classes4/set_units16，median 3.263641ms/p95 3.532571ms，排除编译。默认 B8/T32/imag_last8/H15 的24GB训练fit未测。
- 修复前 v1 Replay 历史测量为1,210,982B/transition。review fix1 增加未来适用性监督两字段23,040B；真实9行重建样本实测1,234,022B/transition，100000条原始123,402,200,000B，另有索引/分配器开销。用户选择保留100000并先做无损内存压缩，见新增 Task6；本轮未缩容量或量化，未启动100k训练。
- 保存 Dev 9行真实预测：H1的8个窗口可配对，每通道15标签；H5的4窗口均无origin动作context匹配，H10/20无窗口。模型未训练，非独立测试，仅验证接口与真实分母。
- 解释 collector 找到75个去重非法候选，Check/reason一致75/75；500目标尚缺425。不是执行成功率。
- 物理配对科学证据不足：原door已OPEN、仅g1支持OPEN、behind-door目标在origin不可见、旧skill-state缺generation，已有wheeled变化伴随自身运动，不能归因于队友。正式三组训练、多seed、压力收益、物理协同都待实验方案。
- 瑞鸿8e7aac5已查阅未整体合并；当前已批准输入和真实门禁边界保持。
- QA v3独立审计90条：31 witness_success、59 unresolved、0 operational_error/missing（A21/60、B默认10/30，非B120全扰动），不是模型成绩；formal_ready=false。见 QA_V3_RESULT_20261209.md。

## review fix1 数据版本与兼容性

I1/I2已修复并完成定向回归，等待root独立复审。BlackBox未来整体可行性标签保留匹配future context的真实N/A；unknown和padding不推断为N/A。新`c3_nsr_transition_targets_v2`的`nsr_next_applicable`、`nsr_next_applicability_known`均为bool[128,3,10,3]、仅Replay/教师监督使用，三arm同存储预算。当前观测/rollout descriptor/KB输入未添加未来信息。旧checkpoint绑定、Replay或teacher缺v2元数据/字段即拒绝；不要向旧-1标签补造N/A。新collector写`nsr_target_schema`，semantic binding audit逐帧重验。

`W/results/nsr-task5/fix1-reconstructed-targets`保留9行真实保存帧推导的新schema工程数据与父SHA/身份映射证明；原字段全部保留。旧Dev无KB reset/训练测试独立性限制仍在，它不是正式teacher或模型效果证据。Task6应以新schema重新profile，Replay容量仍为100000。修复测试：核心learner55pass、相关导入/C5入口12pass、Habitat producer12pass；原RED与GREEN、命令、actualhash在SDD报告。M1历史navmesh日志噪音deferred，原日志不删。
