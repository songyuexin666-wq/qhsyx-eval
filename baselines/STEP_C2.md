# 玥鑫的 Step C2 本地实现与 Dev 验收

依据 12 月 14 日重分配方案。当前分支已包含主干 38d3af1 和个人 bb57bdf。只使用 Dev。本文给出起始配置，训练预算、阈值和损失权重都尚未通过真实场景选优。新代码改变了模型运行时来源摘要，旧 checkpoint 仍须通过主线绑定校验，不能靠重写摘要强行复用。

## 12 月 15 日的 Dev 修复

先用相同训练池、教师文件、冻结 Dev 和 2000 步预算跑一次新训练。旧训练版本 740aa32 的 29 条有效日志里，想象全部回退 HOLD，策略损失恒为零。原始 forecast_mean 含未监督位置，不适合作为有效条件准确率。新配置的两个开关均可独立关闭，缺省时沿用旧逻辑。原始回执、硬执行约束、奖励和 20 次更新的退火预算保持不变。

- `recover_uncertain` 只在世界模型的未来模板上生效，包括训练想象和在线前瞻的后续步骤。绝对阈值筛选后无非 HOLD 选择时，要求结构有效、实体绑定正确、无已知技能禁用、单个条件最低分至少为 τ/2。在这些模板中保留乘积达到最佳分 τ 倍的正分候选，仍使用原始规则分数与 KB 可靠度评分。没有合格候选时继续 HOLD。阈值是待验证的 Dev 启发式。真实首步继续在合法联合菜单中选择。
- `receipt_bc` 在过滤型 BC 生效。已经确认失败的联合动作不参与模仿。对齐且具有成功联合回执的交互示范可以越过早期价值过滤，使用批内非确认行数与确认行数之比进行加权，限于 1 至 4 倍，再按总权重归一。未知回执保持原价值过滤。回执只用于训练监督。没有成功的 PICK 或 PLACE 时，增加权重不会产生新示范。
- 采集器可选 `--cover-declared-variants`，仅在声明的训练任务中按轮转顺序扩充预算。先检查训练池实际列出的任务，切勿将 Dev 场景补入训练池。更换教师数据需另建输出目录，并单独标记数据变化。
- 检查 `dev_summary.json` 的 `learning_health`。先看 structural_count、supported_count，再看 strict_empty、recovered、fallback_hold、choice_rate 与策略熵。严格筛选持续为空时，即便恢复率很高也不能认定推理器已收敛。每个条件通道的 Brier 和均值必须结合 count 解读，count 为零的批次不纳入统计。失败回合提供待完成目标和各技能可选、实际选择的决策次数。
- 如需定位在线重排影响，可用 `"$PY" baselines/c2_ready.py run --trained-run "$TRAIN_DIR" --eval-horizon 0` 复用本版同一检查点。该操作保留训练阶段的世界模型、当前动作的风险修正以及 KB。不能跨版本改写来源绑定。

## 想象动作掩码一致性

语义 Actor 为每步想象及最后的自举状态保存实际采样掩码。计算策略对数概率、熵、候选编码和 KB 残差时复用该掩码，仍重新计算可微分的打分。真实首步选择、NSR 阈值和教师过滤均保持原样。

- `imag/invalid_action_rate` 检查所选动作是否在实际采样掩码和结构候选中。非零时立即停止训练。空掩码会同时反映在 `imag/empty_sampling_mask_rate` 中。
- `imag/mask_disagreement_rate` 统计重算掩码与原掩码存在任意差异的行比例。`imag/recomputed_rejection_rate` 统计采样合法、重算后却被拒绝的所选动作比例。两者可帮助排查临界值附近的翻转。若差异持续或很大，应检查状态对齐和精度。
- 原 290243f 未保存逐步采样掩码，无法逆推出失败时的两份掩码。运行时文件摘要变化，需保留旧目录并以相同输入新开训练，不修改旧绑定。先用原教师完成对照，再单独换教师。

## 关键交互教师数据

在仓库根目录使用服务器的 C2 环境变量和下文的 PYTHONPATH。保留旧训练和旧教师。审计只读原始文件，不启动 Habitat。新采集使用 GPU 1，等旧任务释放资源后再运行。

```bash
bash Coding/start_session.sh "关键交互教师采集"
"$PY" -u baselines/c2_ready.py teacher-audit
new_teacher="$(mktemp -d "$C2_ROOT/interaction.XXXXXX")/teacher"
"$PY" -u baselines/c2_ready.py teacher-collect --output "$new_teacher" &&
  DEV_KB_TEACHER="$new_teacher" "$PY" -u baselines/c2_ready.py check
```

按以下顺序排查。训练配置中没有抓放时，先核对训练场景的可达性筛选和排除项。允许但没声明时，针对允许的训练任务单独生成新版声明，保留旧声明。已声明却没有采集时，按轮转覆盖所有已声明变体。不得使用 Dev 作为教师来源。

每个技能按决策步计数。同一步有两个机器人执行同一技能只计一次。available 统计至少一个合法候选包含该技能的步数，跳过末帧。selected 分成 joint_success、joint_failure 和 joint_unknown。原始机器人回执只用于追查失败，不能替换联合标签。用 `teacher-audit --output "$new_teacher"` 可复查。

新采集开启 `--cover-declared-variants --interaction-focused`，每回合最多 64 个决策。优先使用没有已知卡死信息的任务交互，在已有候选中偏好并发动作较少、已知路线较短的方案，不额外拼装动作。保留全部回合。该策略独立于 Priority。新入口以 PRESS、PICK、PLACE、OPEN 各至少一次成功联合回执作为这次 Dev 补采的最低检查。CLOSE 仅统计。覆盖缺口会停止后续检查并保留数据。最低检查只说明存在正例，不能说明训练中已采样或学会。比较时记录教师轨迹数量、更新次数、各技能 BC count/kept 和退火前实际权重。改变数据和教师选择策略的联合实验不能单独归因于其中一项。

## 当前先跑一次完整 Dev 闭环

暂缓下方消融。只用独立 Dev 数据，训练池教师需带 KB 扩展。设置 DEV_TRAIN_SPEC、TRAIN_POOL、DEV_KB_TEACHER、DEV_EVAL_SPEC、DEV_DATA 与实际变体 CUPS_ID。前十个回合需包含该任务，检查汇总的 scenes 是否覆盖五场景。使用服务器 c3-dreamer 环境，GPU0 学习，GPU1 仿真。

```bash
bash Coding/start_session.sh "C2 Dev 单次验收"
PY=/home/aslam/anaconda3/envs/c3-dreamer/bin/python
nvidia-smi
df -h /home/aslam/c3/outputs_ijcai2027
"$PY" baselines/c2_ready.py check && "$PY" baselines/c2_ready.py run
```

默认单种子 2000 步、语义教师过滤和退火、H=3 贪心闭环。输出位于评估运行目录 dev_summary.json。训练成功但评估失败时，保持代码和参数不变，用 `"$PY" baselines/c2_ready.py run --trained-run "$TRAIN_DIR"` 复用训练目录。单次结果只有绝对延迟，无增量延迟与对照收益。不得直接进入主表。

## 从观测到一次决策

1. 环境先给当前可执行联合候选和语义描述。图编码器和 RSSM 从历史动作、当前观测得到团队隐状态。Actor 给候选打分，候选的槽号只负责执行时回查。
2. Layer 2 预测条件张量，末四维为实体、机器人、技能和三个条件。生产配置是 [128,3,10,3]。Layer 3 根据技能和适用性计算规则概率。动态知识库按已收到的真实执行回执维护每个目标、机器人类型、技能的可靠度，回合间清空。预测结果不能写成事实。
3. Layer 4 把可行性摘要提供给 Critic。M3 在合法菜单内先保留最多 4 个交互动作，再填到 8 个，用同一世界模型批量推演。最后只执行首动作，下一轮根据新观测重新选。
4. 训练同时使用环境轨迹和带标记的教师数据。BC 只作用于对齐且非终止的教师动作，梯度更新 Actor。低秩重建仍保留图节点、图掩码和帧龄的损失。没有改 Layer 2、环境奖励、硬规则和 Replay 引擎。

## 四个实测问题

| 模块 | 原问题 | 当前处理与对照 |
|---|---|---|
| M4a | 纯导航按交互掩码和前沿数量分组，不同目的地拿到相同权重。优势过滤在 Actor 并列时依赖槽号 | 逐机器人比对技能与映射实体，无法确认时导航退回硬目标。教师动作至少保留 80% 概率。交互允许相同任务不同支援动作，对同一目标技能更换执行者仅给予少量平滑。并列时与最高的并列 Q 比较。按 optimizer update 退火，另记导航保留率的分子分母和教师概率质量 |
| M4b | 单层窄解码器仍直接投影到完整图节点，输出矩阵大 | 可选低秩分解，宽度 U、输出 D、秩 r 时将 UD 个核权重改为 Ur+rD。graph_rank 为 0 时不分解。capacity.json 分列解码器参数与全模型参数，均给出 18M 检查 |
| 消融 B | 正残差可能覆盖连续失败证据。旧统计只知道尝试次数 | 可选 failure_gain 限制决策时的乐观修正，保留原后验与原校准概率。对第 2 和第 3 次注入失败分别记录第一个同时存在故障动作与预注册替代动作的决策。只有实际选中不含故障控制的替代动作才算成功 |
| M3 | 旧最终排序只看回报与尾值，可能丢掉第一步风险。每次挑选重复计算描述符 | 保留首步执行风险，缓存物理平局键。H 为 0 时走 Actor。仅在想象模板上应用阈值，实际动作依然受可执行菜单约束 |
| Suite-C | 单个分叉缺少两类场景汇总，正差值可能只是防止队友原有能力丢失 | 固定场景、任务、种子和前缀。两个分支都必须有两个规定动作，且仅指定机器人改变控制。按队友匹配已知且适用的条件，仅将起点为 0、对照为 0、干预为 1 计为新增解锁，同时统计反向损失、无法匹配及提前终止 |

有 KB 时，先计算校准概率 sigmoid(logit(κ)+λ_res·residual)。failure_gain 大于零时，决策用概率最多为 min(1,2·κ_min)^failure_gain，其中 κ_min 取有效控制中的最低值，避免把多机器人联合概率自然变小误判为连续失败。再乘规则概率得到首步执行概率 p。排序使用 J = 预测折扣奖励和 + 累积折扣 × 末端价值 + risk_weight × log(max(p,1e-8))。风险权重为零可恢复原回报排序。该项是待验证的风险偏好，可能与奖励中的失败惩罚重复，必须单独对照。

## 本地与 Dev 操作

仓库根目录、项目 Python 环境，先执行以下命令。plan 只生成命令，不连接服务器或启动训练。

```bash
bash Coding/start_session.sh "Step C2 Dev 检查"
export PYTHONPATH="$PWD/graph_scorer:$PWD/graph_scorer/scripts:$PWD/third_party/dreamerv3"
python -m pytest -q baselines/tests/test_c2_dev.py graph_scorer/tests/test_yuexin_c2.py
python baselines/run_yuexin_experiment.py plan --phase smoke --method lift_nsr \
  --worker-spec "$DEV_TRAIN_SPEC" --teacher "$DEV_KB_TEACHER" --teacher-pool "$TRAIN_POOL" \
  --full-config baselines/c2_dev.json --dev-decoder-units 128 --dev-profile --steps 2000
```

真实运行前核实硬件与磁盘，使用统一入口 check 和 run 登记。示例的 20 次退火为短跑检查值，长训练需按实际更新预算调整。先做无 BC、硬标签固定 BC、仅软目标、软目标加过滤及退火四组。无 BC 去掉教师参数并关闭过滤、软目标和退火。其余组匹配教师池、seed、预算与场景。用明确的 cups 任务变体 ID 核查完成率、碰撞与回报。

解码器对照要保留相同的教师与计划设置，分别设宽度 0 秩 0、宽度 128 秩 0、宽度 128 秩 32，全部开启 --dev-profile。去掉首次预热后，比较设备同步的更新中位耗时，同步开销计入两组。报告另列采集加训练总耗时。CPU 数据不能触发 GPU 提速结论。

```bash
python baselines/c2_dev_report.py decoder "$DENSE_RUN" "$LIGHT_RUN" --output "$OUT/decoder.json"
python baselines/c2_dev_report.py cups "$CONTROL_EVAL" "$BC_EVAL" --cups-variant "$CUPS_ID" --output "$OUT/cups.json"
for H in 0 1 3 5
do
  python baselines/run_yuexin_experiment.py plan --method lift_nsr --stage eval --seed "$SEED" \
    --checkpoint "$AGENT" --worker-spec "$DEV_TRAIN_SPEC" --eval-spec "$DEV_EVAL_SPEC" \
    --holdout "$DEV_DATA" --dev-horizon "$H" --dev-tau 0.5
done
python baselines/c2_dev_report.py pareto "$E0" "$E1" "$E3" "$E5" --output "$OUT/pareto.json"
```

报告参数是每次 run 的目录。每组 H 必须绑定同一 checkpoint 和同序回合。延迟是同步计时、去掉首次编译后的闭环 p95 与 H=0 的 p95 之差。不同策略可能走不同路径，不能解读为同状态下的纯算子耗时。至少 20 个预热后样本且 CUDA 时才检查增量是否小于 20 ms。切换 τ 后重新跑一组，H=1 没有后续模板选择。

## 消融 B 与 Suite-C

使用独立 Dev 压力数据。主线 c3_nsr_stress_v1 需预注册固定 robot_id、target_id、skill、scene_sha256、seed、故障概率、window、rule_mask 和 alternatives 物理动作 ID。用 c3_nsr_experiments.py stress 先生成 stress-worker.json，再按此配置采集独立压力集并绑定模型。另建运行目录用相同配置执行 --execute。三臂共用 checkpoint 和输入，evaluation_args 用 --action-selection greedy，--max-segments 与 window 一致，调整 --dev-plan-horizon、--dev-failure-gain、--dev-lambda-res。静态组去除经验，动态组关闭残差，第三组保留两者。stress-summary 同时给出可比决策条件下的避坑率、全回合保守比例和任务完成率。以全回合避坑率达到 90% 且高于静态组判定，未触发、无替代和提前结束不算避坑成功。

Suite-C 使用 `python graph_scorer/scripts/run_c3_nsr_pair.py --config "$PAIR_CONFIG" --output "$OUT/suite_c"`。顶层 schema 为 c3_suite_c_v1，scope 为 dev_engineering_smoke，cases 至少包含 split_floor 和 tool_return 各一项。每项指定 kind、worker_sha256、scene_sha256、task_sha256 和 pair。前两项摘要取文件字节，任务摘要用主线 sha256_hex 计算 worker_spec.kwargs.taskir。pair 沿用 c3_nsr_pair_protocol_v1，增加 suite_c 等于 kind，填写唯一 nsr-pair- 开头的 protocol_id、scope、worker_spec、worker_python、worker_timeout、prefix_actions、actions、window、followup_seed 和 actor_robot。actions 内 baseline 和 intervention 必须填两个不同的物理动作摘要。场景真实语义和动作需由 Dev 任务清单指定，不能用槽位号或伪造目标代替。该协议验证同观测分叉，无法单凭观测哈希证明所有模拟器隐藏状态相同。

## 合入 38d3af1 后的 M4a 教师实验

在服务器个人仓库根目录运行。仅对未封存 Dev 做调试。训练 worker 使用声明的训练场景，教师仅来自训练池。不要使用 Suite A/B、QA 或旧版 M1 轨迹。先设置 DEV_TRAIN_SPEC（训练 worker JSON）、TRAIN_POOL（声明的训练池 JSON）、DEV_KB_TEACHER（含 manifest.json 的语义教师目录）。如需采集，在可用 GPU 与输出空间核验后，用 kwargs.kb_enabled=true 的训练 worker 配置运行下列命令。输出必须为新的个人目录，保留全部回合。

```bash
bash Coding/start_session.sh "C2 Dev 教师实验"
export LEARNER_PYTHON=/home/aslam/anaconda3/envs/c3-dreamer/bin/python
export WORKER_PYTHON=/home/aslam/c3/bin/c3-habitat-python
export PYTHONPATH="$PWD/graph_scorer:$PWD/graph_scorer/scripts:$PWD/third_party/dreamerv3"
nvidia-smi
df -h /home/aslam/c3/outputs_ijcai2027
# 仅在缺少同源 KB 教师数据时执行
"$LEARNER_PYTHON" graph_scorer/scripts/collect_c3_semantic_teacher.py \
  --worker-spec "${DEV_TRAIN_SPEC:?}" --train-pool "${TRAIN_POOL:?}" --worker-python "$WORKER_PYTHON" \
  --worker-gpu-offset 1 --output "${DEV_KB_TEACHER:?}" --episodes 32 --max-segments 64 --seed 20261208
```

六臂依次为无教师、只采样教师、固定硬标签、语义软标签、增加优势过滤、再叠加退火。sample 与 hard 分离教师轨迹进入 Replay 的影响和 BC 梯度的影响。过滤组将低于 Actor 参考值减 margin 的备选概率归还教师首选。参考值来自候选 TD 头，早期估值噪声可能导致误过滤。默认权重 0.03，第 20 个 optimizer step 起 annealed 权重为零，其他 BC 组保持常数。仅用于 2000 步短跑。长跑复制 c2_dev.json，以 C2_CONFIG 指向新文件，按实际更新预算预先设定 anneal_updates。不同组共用该配置。

```bash
export SEED=20261208 STEPS=2000
for a in none sample hard soft filtered annealed; do
  bash baselines/run_c2_teacher_dev.sh check "$a" || break
done
# 先单跑退火组，检查 result.json，再串行运行其余组
bash baselines/run_c2_teacher_dev.sh run annealed
for a in none sample hard soft filtered; do
  bash baselines/run_c2_teacher_dev.sh run "$a" || break
done
```

检查 result.json 的 teacher_bc.semantic_audit。active_teacher_rows 应大于零，退火结束后 last_effective_scale 应为零。nav_kept/nav_count 是有效权重期间的导航保留比例，nav_soft_count/nav_kept 衡量保留后真正发生平滑的比例。分母为零时不报告比率。退火后教师 Replay 采样仍开启。active_updates 是有正权重的已回传更新数，异步日志可能少末次。

每组指定 AGENT 为该组 RUN/ckpt/ID/agent.pkl，使用相同的 DEV_EVAL_SPEC 和 DEV_DATA（带 KB 字段的未封存 Dev 评估目录），固定 H=0 分离 Actor 收益。默认前 10 回合须包含声明的 cups 变体。按实际输出目录指定 HARD_EVAL、ANNEALED_EVAL 和真实 CUPS_ID，报告输出文件不可复用。

```bash
H=0 bash baselines/run_c2_teacher_dev.sh check eval
H=0 bash baselines/run_c2_teacher_dev.sh run eval
"$LEARNER_PYTHON" baselines/c2_dev_report.py cups "$HARD_EVAL" "$ANNEALED_EVAL" \
  --cups-variant "$CUPS_ID" --output "$ANNEALED_EVAL/cups_vs_hard.json"
```

同样比较 none 与 hard、none 与 annealed、sample 与 hard、hard 与 soft、soft 与 filtered、filtered 与 annealed。优先看配对任务完成率，同时看碰撞与回报。只有硬 BC 相对无教师出现退化，才讨论是否消除了负迁移。短跑只判断链路和信号，正式判断前需相同预算多种子复核。

## 比较后续团队更新

保留个人提交，用相同的 Dev 配置分别训练和评估。新版需保留同一评估入口，在各自提交下重新运行。不要在正式套件上据此选择版本。下面的参数是两个评估目录，须保留它们各自关联的训练目录、最终权重和运行清单。

```bash
python baselines/compare_dev_versions.py "$PERSONAL_EVAL" "$CANDIDATE_EVAL" \
  --cups-id "$CUPS_ID" --output "$CANDIDATE_EVAL/against_personal.json"
```

差值方向为新版减个人版。要求预算、更新数、训练配置、设备、教师来源、冻结 Dev 数据、场景起点和评估设置一致。只能比较同一训练和评估协议下的代码改动；更换架构开关或数据需另行设计对照。先看完成率、cups 与碰撞，再结合回报及去除编译后的 p95。单种子结果仅用于排查，禁止自动覆盖个人版本。跨版本工具不修改正式绑定和同提交消融检查。
