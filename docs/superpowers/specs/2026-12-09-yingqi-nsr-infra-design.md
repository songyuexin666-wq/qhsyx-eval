# 李婴齐 NSR 基础设施迁移与增量交付设计
日期：2026-12-09（北京时间）。状态：完整实现已获用户批准，Task1–4已独立审查，Task5工程交付待root审查，新增Task6无损内存压缩待实现。正式研究收益未验证。
本设计承接用户提供的 20261208 NSR 分工、参考论文及本会话已确认决策。主张与实测证据分开，文档中的性能门槛不是既有结果。

## 目标与已确认边界
- 在 git@github.com:13825776683/IJCAI.git 的 feat/yingqi-nsr-infra 分支交付完整已批准架构（含原队友模块）、动态 KB、白盒解释器、输入扩展、C1/C2/C5/C6 和剖析/压力协议；用户已授权最终推送此分支。
- 用户确认：首版真实执行前硬合法性门禁保持不变。NSR用于条件预测、候选评分、想象和解释；本任务不替代原生Planner、技能或奖励。
- 用户确认：原 A60/B120 保持封存；另建 NSR 压力协议。旧失败、原分母和全部冻结证据保留。
- 所有代码/运行产物落在 W=/home/aslam/workspaces/yingqi-ijcai2027-20261207。新分支工作树拟 W/nsr-repo，旧 R=W/repo 及冻结 QA source 分开。共享资产/环境/其他任务只读；不删除旧工作区。
- 服务器 GitHub 密钥无权限，本机标准SSH22已验证账户认证与仓库读取。临时本机bare镜像仅用于Git传输；最终经本机验证快进关系后推送指定分支，不复制私钥到服务器、不强推、不推main、不创建release、不向队友发消息。
- 原任务仍为高层技能，64段、每声明楼层95%，gamma=.997。QA完成状态扩展仅限QA，不进入正式模型。
- 旧5k/旧教师不消费。实际新模型/teacher/Replay/KB先验按其真实来源审计；缺失即unknown/blocked。
- 原始分工中瑞鸿负责ConditionEffectHead、JAX reasoner、Critic/在线重排和教师BC；用户随后授权本分支完整实现，上述工程模块已交付。缺预测仍报告unavailable，不编造科学收益。瑞鸿8e7aac5后续分支已查阅，因输入/门禁契约差异未整体合入。

## Approaches
1. 采用：增量迁移已有基础设施，接入独立经验KB与解释接口；保留原生执行门禁，NSR压力协议独立。它复用已验证工作并保留旧QA可复现性。
2. 暂不采用：直接替换执行门禁并重定义A/B；用户已选择保留门禁和原协议，且Layer1本身不涵盖全部联合资源约束。
3. 不采用：重写C1/C2/C5/C6或复制静态条件契约；分工明确要求复用。

## 仓库事实与迁移
读取时远端：main和feat/ruihong-lift-nsr为39935f4f071026664ea2d1143b267c487d48662c；feat/yingqi-nsr-infra与haoxuan为12398fb07c187302550c8b3b4e52f2735eccf52d；yuexin为94337cb45255590eead4817b11dd265805bb2406。
旧基础设施HEAD为984d968a08e25411d193fc3f58789788eddb07da。旧导入基线a7ee163与新main共有graph_scorer/deploy功能文件逐blob相同；新main增加条件三件套和实体身份修复，旧导入额外验收脚本/测试应保留。
真实共同祖先c6001e2。只读三方预检提示raw_graph、HabitatEnv、worker、trainer四文件冲突，按新增NSR三件套保留、既有基础设施修改保留的原则逐块解决；不能整目录覆盖新main。
在目标分支快进包含39935f4，再合入旧基础设施历史；逐项核对迁移树及测试，保留来源提交。不修改其他成员分支。推送前重新获取目标分支，若他人新增提交先合并/验证，不覆盖。
现有契约实际为 entity_skill_feasibility_v2（不是Word所写v1），实体context是实体/任务/技能范围；三件套仍是显式opt-in数据接口，不自动迁移Agent或Replay。

## 1. DynamicSemanticKB
- 新模块 feasibility_kb.py；扩展FactSource.EMPIRICAL_KB。以经验范围发布已交付历史统计，不能作为硬条件真值、未来监督或强制动作门禁。
- 默认每episode独立；reset(new_episode_id)清空实体统计、回执去重及步边界。不同vector env/worker持有不同实例。正式评估记录空初始化证明、更新回执hash及最终状态hash。
- key为经交付证据确认的实体identity+generation、embodiment、skill，并包含episode隔离。不能用易变target_id或菜单slot代替物理身份；缺乏持久identity时不得跨帧推断同一实体。以EntityContext/EvidenceBook显式对齐当前张量索引。
- 使用文档默认alpha0=2、beta0=.5、decay=.95、failure_weight=1.5；每次有效独立已交付回执更新一次。成功条件completed且collision_count明确为0；明确failed为失败。缺失/运行中/未知不记成功或失败。碰撞但未failed的情况单独记录，不能擅自把一次碰撞等同“高碰撞卡死”；物理失败判定沿用可交付执行状态。
- 6原因槽按clearance/reach/nav_stall/collision/precondition/timeout固定顺序；只统计明确回执原因，不由reward或隐藏场景推断，未归类原因计入可审计unknown，不能塞入错误槽。文档未指定直方图衰减，首版保留原始计数并在神经特征中输出明确版本化的归一化摘要。
- 回执必须绑定episode、动作前Boundary、plan、robot、技能/实体，且仅在相应执行完成后后续决策可见。重复、跨episode、错动作、未来tick、乱序须拒绝或确定性去重；失败重试可更新，不重计同一回执。
- 历史经验Fact面向当前Boundary重新发布，但携带真实历史事件hash与来源边界链，不能将Forecast包装成Fact。原condition adapter的硬事实source白名单不扩展为接受经验概率。
- 训练原型先验为显式可选模式：默认禁用；仅接受有训练来源、统计配置、内容hash、作用域记录的冻结文件。C5检查其训练场景和上游来源；测试统计不得回写训练先验。模型权重隐含学得参数与显式KB状态分别记录。
- 不宣称Beta/EMA是真实校准贝叶斯后验；只称经验置信度。

## 2. 模型输入与隔离
- raw_graph路径增加显式启用的kb_reliability扩展，独立于已有无槽位物理语义前缀，不改原前缀或旧Replay槽位含义。
- 输出含置信度及6槽摘要，并按[E,R,10]条件索引/掩码映射；候选级聚合必须依据候选真实controls，不按slot记忆。具体dtype/shape、归一化与缺失mask在实现计划中固定，随schema hash写入manifest。
- KB未启用时保持现有观测字节/ABI行为。启用后新schema显式声明，旧checkpoint/Replay不静默接受；缺少模型消费接口要明确报unsupported，不能把未使用字段算作KB模型集成成功。
- include_history/include_topology/adaptive_history_enabled三开关复用已验收实现。另设独立KB开关；history消融不自动清空KB，KB关闭不改硬菜单。正式消融记录全部开关组合，避免通过KB旁路误称“无记忆”。
- 文本解释、证据ID、hash、隐藏场景真值、当前动作未来回执不进入神经特征。

## 3. SymbolicFeasibilityExplainer
- 新symbolic_explainer.py，消费ConditionFrame/Checks、当前已交付KB统计、可选明确对齐的Forecast/模型评分，不调用隐藏simulator。
- 输出按plan及control/entity/robot/skill绑定的已知阻塞、未知原因、适用性、证据引用；有多个阻塞时保留，不假装只有唯一因果原因。
- 事实解释与预测解释分开。模型只给通道概率时，只能报告通道瓶颈，不臆造每个Check的预测概率。
- 模型未提供rule_prob/residual/final_prob时相应值null及原因；不从kappa伪造预测可执行概率。没有动作条件化配对Forecast时counterfactual_enabler为unavailable；可给出标为未验证的结构性建议，但不能给虚构Delta概率或承诺解锁。
- 归因一致率衡量对Condition.checks/reason的忠实输出，不称因果正确率。500样本审核包含候选来源、重复去重、known/unknown分层、有效分母、错误类别；样本不足如实报告不足，不复制凑500。
- CPU参考与JAX规则/模型已在本分支按完整授权交付；跨端工程证据见Task1–5报告，科学有效性仍须正式实验。

## 4. 推理契约（用户已确认公式验收口径）
用户确认：<1e-6双态等价仅针对纯规则子项；完整概率含经验校正，不要求等于布尔真值。g=0且默认kappa=.8时完整概率=.8，不是1。
已知且适用的检查用conjunction语义；not_applicable不作为失败；unknown_applicability/unknown_value保留缺证状态、不能伪标0/1或进入监督分母；padding完全排除。
规则条件/技能支持/联合资源约束的覆盖范围独立报告，不能由三通道全部true宣称完整联合执行可行。新main schema_manifest明确joint_resource_complete=false。
已知规则false不能通过乘法残差变成true；首版“自修正”仅指在原硬门禁允许的候选中依据经验降低风险，不声称修复规则误拒。
实现者根据现有类型完成CPU参考格式，不改变该语义；新schema/FactSource影响显式回归并写迁移文档。

## 5. C1/C2/C5与NSR评估接口
迁移已完成实现和测试；C1新增绑定规则库/KB配置及先验/输入schema/推理器版本hash，固定checkpoint及所有动态初始化契约。
C5审计新增训练原型KB与实际来源，检查episode reset和防跨worker污染。Audit未知不能由人工verified字符串放行。
评估扩展条件概率与跃迁H=1/5/10/20的有效窗口、已评窗口及unknown剔除计数，模型接口缺失报告null。字段/预测对齐契约与瑞鸿现有Layer1接口对齐。
profile复用K8/16/32/64合法oracle及CPU/GPU同步计时，增加KB更新、解释器及可用NSR模块阶段；缺失模块保留null。500归因样本统计与实际延迟样本分别报告，不冒称GPU推理已测。
样本效率曲线接口保留真实环境交互步、teacher预采集预算、训练update和方法/seed；整套方法对比与隔离推理器消融分开，不能把同时修改解码器/BC/重排的差异归因给NSR单模块。

## 6. 独立NSR压力协议
原A60/B120封套不改。压力协议是新版本/新目录，来源限定Dev/专用诊断资产，不据A/B模型成绩调参。
首版优先固定真实硬门禁和合法候选，在诊断规则输入中屏蔽一类有明确证据来源的净空条件；另设可复现执行失败模式，禁止屏蔽物理执行安全/合法性检查。故障不是把unknown伪装成false。
控制组静态规则、动态KB、动态KB+残差分别记录；残差尚未实现时不产生第三组伪成绩。相同任务/起点/故障调度/观测和交互预算，KB每集重置。
“2–3次失败后避坑>=90%”须有可用替代动作、明确已获得的失败反馈和固定后续选择窗口；无替代/无合法动作不静默排除。单元合成反例通过与真实Dev避坑率分开报告。不得强制为达到阈值挑选场景。
首次物理运行前固定资产清单、样本数、故障位置、随机流、失败定义和度量分母；这些需基于实际Dev接口产物完成预检，不能用文档目标填结果。先交付可审计协议生成/验证入口和小型真实smoke；缺依赖时提供明确阻塞与交接，不声称全面压力验收通过。

## 7. 旧benchmark继续与证据保存
v2冻结6cfc9d0的90条已独立核验：36成功54未解决；不覆写。
v3实现4939e65已完成独立scoped审查，Spec通过/qualityApproved。独立冻结source、全90新batch及预登记6preflight+84remaining；使用真实资源空闲核对后后台运行，保存全部尝试，不因NSR迁移改变其选择规则。
源码/协议/实际reset/决策历史/选择摘要独立核验后才报告可解性见证；旧pending release不手改accepted。不将QA作为LIFT-NSR成绩。

## 验证与交付
每个增量任务按真实数组/文件做关键RED→GREEN，做任务独立spec+Ponytail审查；迁移先核对关键文件和完整基础套件，后续只运行相关检查。共享环境不安装依赖。
交付：feat/yingqi-nsr-infra可快进提交、测试/审查报告、入口与schema文档、不可变协议/结果hash、缺失模型接口清单。服务器长作业独立运行，客户端不持续轮询数小时。
最终推送仅指定功能分支；推送后验证远端SHA一致。原私有绝对路径等研究开发证据不自动宣称匿名论文发布包。

## 2026-12-09 最终工程状态补记
Task5真实入口与操作见 docs/yingqi/NSR_TASK5_DELIVERY_20261209.md；该记录覆盖旧待接入描述。条件评测为origin身份控制的prior rollout，跃迁为H-1→H，AP pooled有效对。公平对照按用户批准的固定主干/独立头计数定义执行。QA已独立核验90条31成功59未解决，不是模型成绩；旧QA状态保留为历史。Replay100000保持不变，用户批准新增Task6无损内存压缩；未宣称默认24GB训练达标。最终review/push由root在Task6后完成。
