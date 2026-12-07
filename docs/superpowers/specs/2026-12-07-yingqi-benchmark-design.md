# 李婴齐前期 benchmark 与基础设施设计草案

状态：用户于2026-12-07确认B1，采用草案默认A60/B120与扰动0.35/5/0.10。生成正式测试成绩仍须真实冻结模型和完整审计证据。
日期：2026-12-07（北京时间）。

## 已确认的任务与边界

用户身份为李婴齐。依据本地《IJCAI2027_项目全景资产_S0同步方案与四人分工手册_20261207.docx》5.3，负责 S0、C1/C2/C5/C6、Suite-A/B 审计封存、菜单优化与延迟剖析、12/14 前可独立验收的交接包。瑞鸿负责核心模型及 Suite-C；玥鑫负责正式多 seed 训练、最终评估与统计。当前任务不把后者隐含转给婴齐。

用户已选择：以 git@github.com:13825776683/IJCAI.git 为 origin，在隔离分支合入服务器 C123 快照。新仓 main 基线为 c6001e2be9004fa6ce663d849f1fd162b3f35b70。

所有改动与输出只写入 /home/aslam/workspaces/yingqi-ijcai2027-20261207；repo 为独立 clone，分支 codex/yingqi-infra-audit，不与旧仓共享 .git。共享场景、模型、Conda 环境只读。旧仓脏补丁、独有基线与 C123 源文件哈希保存在 archive/。C123 源快照没有 .git，不伪称已取得 95a575e 的提交历史。

## 已核实的实现问题

1. evaluate_c3_world_model.score 没有执行 --require-independent；闭环只认 manifest 中的 verified 字符串。
2. prepare_c3_independent_holdout 用 scene 排除 OR variant 排除放行，未解析实际训练池；seed 检查比较的是行为 RNG seed，而非完整真实 reset 身份。
3. 轨迹审计只有文件字节 hash，重压缩或重新切 chunk 可逃过；没有完整教师/祖先谱系验证。
4. 开闭环评估隐式加载 latest，结束后重新读取 latest 写报告；持续训练可导致权重 ID 与结果错配。上游 keep=1 也会删除旧目录。
5. teacher selector 安装与 schema 审计依赖 teacher_bc_scale>0；sampling 与 BC 不能独立控制。
6. memory_ablation 同时去 history 与 topology；adaptive=False 仍执行事件保护；robot/team/frontier/portal 有历史派生特征旁路。
7. 现有 collection exhaustive menu 与在线菜单不是同一合法集合，不能直接充当截断率 oracle。

## 实施方案

### C1：固定权重与统一指标

评估开始时只解析一次 checkpoint_id，验证 done 与 agent.pkl，复制或引用已有不可变归档，在工作区内锁定快照和 SHA256。显式调用 Checkpoint.load(path=固定目录, keys=['agent'])，全程报告同一 ID/hash；Priority 方法不强制存在模型权重。

逐决策段计算 discounted_return=sum(0.997**t * reward_t)，t 从0开始；保留 undiscounted_return 与旧 return_ 兼容字段。统一写 episode_metrics_v2.jsonl，包含 suite/condition、实际 scene/variant/reset seed、初始观测 hash、checkpoint/config/code/data hash、成功、预算耗尽、碰撞、时间、能耗、覆盖率与失败原因。开闭环汇总脚本一起适配。

### C2：采样与 BC 分开

teacher_sampling_enabled 仅控制事件采样 selector。teacher_bc_scale 仅控制 BC loss 与相关学习指标。Replay schema/provenance 审查在任一开启时执行，resume manifest 保持稳定结构。验证四种组合。

当前 semantic_set 的教师导入器仍依赖旧 candidatevalid/candidates 与旧节点布局，且正 BC 被显式禁止。此模块不越权重做瑞鸿的 M4；对不支持的语义 Replay 组合明确报错，保留可验证的 legacy 路径，记录接入点供瑞鸿移植语义教师数据。

### C6：独立记忆开关

include_history 关闭模型输入中的历史节点、历史关系及直接历史派生汇总，保持图张量形状固定；include_topology 单独控制历经拓扑块。规划器使用的共享历史与菜单契约不因模型输入消融改变。frontier/portal 的已交付当前几何与历史统计分开处理。adaptive_history_enabled=False 使用纯最近窗口；开启时使用现有事件与预算机制。旧 memory_ablation 作为两者关闭的兼容别名，冲突参数报错。

### C5：可验证的独立性

A 的严格门禁必须比较实际生效训练池、教师数据与继承模型祖先使用过的场景身份，规范化路径别名，并核验场景内容身份；仅换 variant 或 seed 不算新场景。必须追溯源 run/checkpoint/source_datasets。缺少必需证据时输出 blocked/unknown，不产生 verified。

规范化轨迹内容指纹对齐 frozen obs__ 字段和 Replay 数组，明确版本、字段、dtype、shape、动作物理身份和边界，排除 stepid/压缩容器/teacher_mask 等存储元数据。支持 chunk 重组，不能把任意字节伪装 NPZ 的旧测试当作内容审计证据。

至少四个反例：同场景换任务、同内容重压缩/重切块、教师数据泄露、祖先泄露或谱系缺失。开闭环门禁都在创建 agent 前拒绝不合格数据；初始观测必须与冻结样本核对。

B 若采用 task-disjoint，必须单独标为 task-disjoint，绝不能被 A 的 scene-disjoint 门禁当作通过。

### 菜单与 profiling

先固定严格合法集合定义，共享能力/资源/coalition 验证，区分原子预裁剪和 K 裁剪。交互保底后按目标覆盖多样性与已交付路径距离排序。菜单契约版本化；旧 Replay 的 slot 不按新排序直接解释。

scripts/profile_c3_latency_and_menu.py 在同一 snapshot 上测 K=8/16/32/64，相对关闭原子预裁剪的严格全枚举集合计算总候选、交互/联合/coalition 分组漏失率。大候选空间达到显式安全上限时标记未完成，不能声称全枚举完成。

分别统计合法性/枚举、排序、图打包、host-device、policy、device-host、端到端。每个真实 shape 单独 warm-up，计时前后同步整棵 JAX 输出；编译与 reset 单列，稳态样本报 median/p95。CPU smoke 和真实 GPU profiling 清楚分开，禁止用 CPU 数字冒充 GPU 延迟。

## benchmark 协议草案 v0.1

### 共同规则

- 不改变原奖励及原成功标准：TaskIR/物理操作/先后约束均满足，且声明楼层覆盖达到95%。正式配对闭环最多64个决策段；未完成、技能失败、预算耗尽均保留分母。资产加载失败按预登记 QA 流程处理，不静默换场景。
- 保留旧45 Train和5 Dev定义。正式候选池逐一审计所有相关运行的教师/祖先谱系；“未列入这两个 manifest”仅是候选资格，尚不等于已证明从未使用。
- 新 seed 命名空间由 SHA256(namespace,suite,scene,task,repeat,stream)确定，导出实际32位值并做碰撞及历史 reset 身份检查。模型初始化、环境 reset、行为采样与扰动 RNG 分别记录。方法间使用同一冻结 episode 身份；扰动配对使用同一物理起点，但扰动流分开。
- 保留原观测噪声基线：漏检0.15、位置标准差0.08m、confidence 0.85±0.08、最大延迟2段、过期8段。
- 冻结清单同时锁定 scene/navmesh/object/TaskIR/spec、代码 ABI/menu/schema、物理 QA 结果和初始观测 hash；封存后内容不可原地修改。正式结果不回传给负责 Dev 调参的瑞鸿。玥鑫接管清单与正式统计；仅在本会话交付文件，不擅自发消息或提交 GitHub issue。

### Suite-A：严格新场景

候选池：MP3D+YCB 27场景中排除旧 Train/Dev 的5个，现有22个候选均有 GLB/navmesh 和 cup episode 元数据；当前可达性筛查只覆盖旧5场景，不能直接拿来证明新22场景可解。

建议规模：10个通过确定性物理 QA 与谱系审计的新 MP3D 房屋 × 2任务（find_cup、pick_place_cup）× 3个独立 reset，共60回合/检查点。

按预登记种子确定候选顺序，仅以加载、连通性、G1身体可达、物体/容器配置与任务可解性筛选；不看任何学习方法成绩。若合格场景不足10个，停止并提交可用清单，不自动降规模或填旧场景。

A 不声称“未见电梯泛化”或“新 ReplicaCAD 建筑泛化”：现有3电梯已列入旧 Train/Dev，ReplicaCAD staging 变体也可能共享基础建筑/几何。

### Suite-B：待用户决定的关键分支

**B1（建议，需明确改变 B 的独立性口径）：已见建筑上的新任务与鲁棒性。**

使用现有门/电梯等资产，锁定相对所有训练/教师记录未出现的新任务组合；已见场景允许，但必须明示 known-scene task/perturbation generalization。不是 scene-disjoint，也不以新 variant 名称替代实际 TaskIR/目标/依赖结构新颖性审计。split_floor/tool_return 已被用于开发，只可作为任务构建参考，不自动成为从未见过的正式任务。

建议5个场景/任务块 × 2个经审计的新任务组合 × 3个物理起点 × 4种条件，共120回合/检查点。4条件为：默认噪声；仅漏检提高至0.35；仅最大延迟提高至5段；仅可执行交互技能失败概率0.10。其他参数固定，包含clean条件以免把新任务效应与扰动混在一起。

技能失败注入仅在合法交互真实提交效果前抽样拒绝，不提交物理效果，返回真实失败回执，消耗本段时间/成本；默认概率0，导航不注入。该模块需要新增受测接口，不能把当前自然失败率误写成已支持可控0.10。

**B2：继续要求 B 与训练完全 scene-disjoint。**

沿用 A 通过 QA 的新 MP3D 房屋并明示 A/B 为相关的配对 suite；开发真正未在训练/教师中出现的新 TaskIR组合，并使用同样4种扰动条件。拟取5场景 × 2新组合 × 3起点 × 4条件=120回合/检查点。A/B可共享场景，但不能相加为15个独立房屋。B2不覆盖新电梯/门跨层机制，除非另获未经开发的新资产；具体新任务设计需另确认，不能把简单改名当新任务。

两方案都不把 reference 或 Priority 的成功率当作 LIFT 训练结果。物理 QA 只说明任务可解。正式对比必须等 v2.1-frozen 及玥鑫公平训练权重，不用旧 legacy checkpoint 冒充新架构。

### 规模、统计与时间

建议 A60+B120=180回合/模型检查点；5方法×3训练seed时共2700个闭环回合，开环诊断另计。所有方法/seed固定同一测试清单；按场景/任务块配对，episode复用不当作额外独立场景。正式统计及置信区间由玥鑫负责。

先测3个 smoke episode 的实测耗时、显存和磁盘增量，再给完整评估预算。当前没有可用的正式墙钟估计，不能以“脚本启动成功”宣称跑完实验。

## 验收与交接

1. S0：来源可追溯、旧仓备份、隔离分支、C123核心测试通过。
2. C1/C2/C6：手算折扣回报、latest变动、采样/BC四组合、记忆开关组合与固定窗口反例通过。
3. C5：四个泄露反例及开闭环预模型门禁通过；不足的真实谱系证据明确阻塞正式封存。
4. profiling：一次CPU smoke和条件允许时一次真实GPU样例，JSON包含K、设备、同步/warmup、集合完成标志与median/p95。
5. 完成代码后用 Ponytail review 检查调用方、边界、真实负载与必要测试；交付运行入口、测试结果、hash manifest、失败项与交接清单。用户自行决定是否推送/合并；不擅自改变团队主干或发布tag。

## 已确认及执行边界

- 用户已选择B1；A60/B120与扰动0.35/5/0.10按草案默认执行。
- A维持strict scene gate，B仅声明known-scene task/perturbation留出。实际任务清单依物理QA与谱系核查生成，不能把旧开发任务改名冒充新任务。

### 新版来源边界（用户于2026-12-07澄清）

新版采用从头训练并重新生成教师数据。旧5k权重、旧教师来源模型及其历史Replay不作为新版输入，也不要求恢复旧HPC记录。旧实验可归档或单独做legacy对照。C5只追溯正式新版实际使用的数据、权重与教师来源；若后续显式复用任何旧资产，才将相应祖先纳入审计。缺少不使用的旧实验记录不阻塞本轮代码、物理QA或训练前协议封存。

训练前只能封存prospective测试协议及物理QA身份；训练后针对实际新run/checkpoint/replay再执行正式独立性审计。不能用一份空的scratch声明替代实际训练证据。

### 开环预测接口分工（用户确认）

semantic_set 当前只提供 posterior 损失，未来1/5/10/20段预测输出接口由瑞鸿补。李婴齐的本轮交付负责benchmark接入契约和缺失标记，不新增模型预测能力。明确区分数据可用窗口数与实际模型已评估窗口数；缺失forecast时输出unavailable/null及原因，不能用0充当预测成绩。模型接口补齐前不宣称正式开环指标已跑完。

### 高层抓放技能边界（用户于2026-12-07续跑时确认）

本轮沿用当前有导航、身体可达及距离门禁的高层PICK/PLACE原子技能，记录携带/放置状态；不新增YCB刚体抓取控制。YCB资产/目标元数据、NavMesh与高层技能QA分别报告，不宣称真实刚体抓放验证。该选择保持原默认技能、奖励和成功定义。
