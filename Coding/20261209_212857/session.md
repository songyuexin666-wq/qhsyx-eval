# 持续因果条件采集与复验（2026-12-09）
- 工作空间/home/aslam/sunrh/lift-v2；基线97b378f，保留上一轮未提交修复；本轮已先运行Coding/start_session.sh。
- 目标：补足真实、两端已知的0→1条件事件，按独立episode复验；未提交或推送。
- 最终状态：数据和实现验收通过，一步Δ分支获得初步Dev证据；主条件状态头h1/h5仍NO-GO。所有本轮任务已结束。

## 已发现与修改
- 历史20组有效条件记录中interactable 0→1为0；4组旧记录版本不兼容，完整结果historical_event_scan.json。
- 条件模式的Habitat入口原未强制emit_m2_evidence，直接worker spec可缺类型证据；已自动启用，显式False拒绝，3项入口测试通过。
- 新增operator_query_conditions.py：对当前已交付且有类型及身份锚点的实体做持续OPEN/CLOSE、PICK/PLACE、PRESS原子dispatch查询；不依赖活跃绑定。PLACE明确为当前库存存在任一物体的查询；不冒充具体物体的编译动作。
- 新查询的reachable/task_ready保持未知，原任务目标readiness沿用编译证据；不改合法动作菜单，候选映射忽略辅助查询，只使用真实编译绑定。
- 电梯仅从本边界的具体admission checks读取独立门控证明，不从admitted/menu存在推出可行；缺证据保留unknown。
- operator_query_conditions八项证据边界/能力/库存/门状态/回执完整性测试通过。
- 用真实已封存pilot回执重算：door得到CLOSE解锁1格；cups得到PLACE/PICK解锁各1格；elevator尚无完整交互门控证明。没有人工0/1标签。
- 条件头旧embedding来自包含episode的context key，跨回合语义被随机化；现分离condition_entity_id（严格回合内配对）和condition_query_id（公开目标/任务/技能定义的可迁移语义）。增加31位身份投影避免256桶固定别名；需从头训练schema v3。
- schema v3迁移只从每一帧的sealed context audit确定性派生query ID；逐帧重验旧target/mask/entity ID，不修改真实动作或观测，不使用未来帧。

## 数据与运行中任务
- 三类真实场景door/cups/elevator pilot已完成，固定种子20261301，仅作机制诊断。
- dataset_plan.json在采集前固定训练seed20261311与评估seed20261312各三场景，20步上限；按种子固定warmup和action period，保留动作后等待以覆盖h5，不按结果排除episode。
- 六条prospective采集正在运行，日志train/eval_{case}.log，数据保留对应目录；cache/tmp集中本会话目录。
- 新回归首轮暴露身份投影float32与默认bfloat16不兼容，已使用nn.cast修复，待复跑。

## 仍待完成
- 完成六条数据、schema v3来源链校验、真实已知解锁计数与独立划分校验。
- 可变长度真实episode无padding训练；独立h1/h5评估与基线对照。
- 最终540置换、端到端和条件回归；写明GO/NO-GO。
- 大型数据、权重、日志留服务器，仅回传指标及必要小文件，不使用SCP。

## 数据补齐与第一轮验收
- 六条固定episode全部保留；补充声明式门后目标两条，OPEN前真实closed_door_clear=False且前帧mask有效；随后各产生3格reachable 0→1。
- 又加入同初态真实HOLD对照两条，不假定标签为0，全部由观察与执行回执生成；总计10条episode（5训练/5开发评估），训练99步、评估107步，共206步，3个物理场景；OPEN/HOLD在各自split内使用配对初始种子，不能当作完全独立物理初态试验。
- dataset_plan/supplemental_plan/control_plan与dataset_audit_full.json完整记录，没有排除不利episode。h1评估正例：reachable3、interactable5、task_ready18格；格数含机器人重复，h5锚点也重叠，不能当独立样本数。
- 真实技能回执包括OPEN、PICK、PLACE、两次PRESS；电梯最终已交付机器人楼层均为1（三台机器人确实到二楼）。
- schema v3迁移逐帧验证target/mask/entity ID与TensorBatch完全一致；query ID只由当前审计字段派生，绑定来源观测链；全部10条manifest自哈希/聚合哈希、合法动作、语义ID全数据碰撞检查通过。
- 双线性头阶段训练120+80+100=300更新，分别添加门后可达性和真实HOLD对照；最终阶段按首末10个样本（每episode各2次）比较：L_cond 0.7690→0.6083，L_delta 0.1830→0.0983。
- eval_final为首次独立episode评估：h1 unlock主头AP为0.0353/0.0067/0.0242；查询先验0.0400/0.0842/0.1421；h5主头0.1228/0.0459/0.1892，查询先验0.2381/0.6953/0.5521。未通过；不能仅以loss下降认定成功。
- 新增train-only逐query/robot/skill/channel Beta(1,1)强先验，检查语义频率记忆；新增h1 openloop_delta，真实0→1口径；不把多步“任一时刻变化”混作末态标签。

## 联合MLP结构修正及受控诊断
- 发现旧头把e/r/s/channel嵌入相加后投影、与latent作未缩放点积，既限制交互表达，也不等价于原要求的联合MLP；初始logit饱和，focal loss远高于0-logit基线。
- ConditionEffectHead现采用分开的e/r/s/channel嵌入拼接，与latent特征联合进入2层64单元MLP，主/Δ分支独立读出，输出初始化scale0.1；gamma=2、有效掩码、0→1与4倍权重保持。
- 旧实现已归档bilinear_identity_head_v1.py以复现首次失败，不覆盖旧实验报告；旧head checkpoint不兼容新头，不能直接冒充新实现。
- 新联合MLP的11项核心回归、3项头部梯度检查及SemanticSetAgent接线通过；原M1 Encoder/RSSM/SetActor主体未变。
- train_joint_head_probe固定300步已训练世界模型，仅训练新条件头250步，使用相同五条训练episode，头部optimizer独立；没有继续拟合encoder/dynamics/policy。
- 该诊断是看到eval_final开发集结果后的结构修正，重用的开发评估集不再作为新盲测，不能用于宣称未见Test泛化。
- 诊断checkpoint用途：inference_parameters；全模型optimizer重新初始化，不是原全模型优化器可无损续训checkpoint。源WM哈希与训练参数见joint_head_probe/report.json。
- 头部训练末损失约L_cond=0.006958、L_delta=0.000134；eval_joint_head正在评估，区分posterior重建与prior开环推演。
- 联合MLP最终端到端烟测e2e_joint正在运行；此前e2e_v3和默认M1 540/540已完成。最终结果待补。

## 最终四倍权重契约修正
- 最后查出旧_masked_focal把weight也计入分母，会抵消增权；旧版本仅逐格加权而非整跃迁步4倍。
- 现已按有效mask格数归一化；仅当同一实体两端均有效且存在0→1时，整个跃迁步乘4。未知→已知、仅1→0和跨reset不触发。13项核心回归包含直接验证4×损失比例，另3项头部梯度检查通过。
- 用同一冻结WM、同一训练split，从250步联合头继续固定100步；世界模型/策略128个非cond非opt参数数组逐一与300步源模型完全相同。全模型300更新与头部350更新不能相加冒充650次端到端训练。
- 最终head诊断：首末10样本L_cond 0.013460→0.009441，L_delta 0.008001→0.000409；目标函数已不同于此前抵消权重的版本，不混比loss。

## 最终指标与分层结论
- 最终evaluate结果：eval_weight4/report.json；使用5条独立episode开发集（107步），架构诊断已参考该Dev集，不能宣称新盲测或未见场景泛化。
- h1一步Δ unlock AP：reachable **0.9167**，interactable **0.4288**，task_ready **0.7612**；强查询先验依次0.0400/0.0842/0.1421；正例分别3/5/18格。仅为小样本初步证据，含机器人重复。
- h1主状态头unlock AP：0.0118/0.0520/0.0164，仍弱于强先验。
- h5主状态头unlock AP：0.0890/0.2271/0.2160，仍弱于查询先验0.2381/0.6953/0.5521。h5无逐步Δ的同义指标，不把“至少一次翻转”混作末态解锁。
- 因此：真实因果事件覆盖、来源链、语义身份、联合MLP、净4倍损失和一步Δ分支已有工程验证；主条件状态头及多步潜态预测仍不满足验收，暂不进入正式Layer 3性能验收。
- 下一步应聚焦条件状态表征、prior rollout条件监督与校准，并另设新种子/场景的最终验证；不再把低loss或训练集回放当作成功。
- 最终e2e_weight4：256次更新，max_imag_invalid_action_rate=0.0，范围为合约烟测而非物理闭环性能证明。
- menu_compare_joint：semantic 540/540，logit/dynamics差异0；范围为默认M1架构置换敏感性，新头另有身份/菜单等变回归。

## 最终产物与清理
- final_summary.json保存所有阶段及最终指标、用途限制、权重路径/大小/SHA256；source_manifest.json记录最终源码哈希与基线97b378f。
- bilinear_identity_head_v1.py及joint_head_before_step_weight.py保留对应旧头/旧损失以复现失败，不改写历史报告。
- raw/v3数据、条件审计和当前/父checkpoint留服务器用于课程与诊断复现；模型和完整轨迹未回传。
- 本会话tmp目录已核验位于本会话内后清理，cleanup.json记录；有复用价值的cache保留在会话目录。
- 只回传必要指标和小文件，未使用SCP；无定时任务，无遗留运行任务，无Git提交或推送。

## 最后身份校验复验
- 缺少语义查询身份或时序实体身份时明确报错，删除行号回退，防止悄然破坏置换性质。该保护不改变已有合法输入的预测。
- 最终13项核心回归和3项条件头梯度测试均通过；最终源码diff空白检查通过。
