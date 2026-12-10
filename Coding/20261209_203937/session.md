# 修复条件监督与评估（2026-12-09）
- 服务器工作空间：/home/aslam/sunrh/lift-v2；基线97b378f。
- 会话通过Coding/start_session.sh创建；未提交或推送。
- 最终状态：代码修复及烟测通过；真实解锁/泛化验收未通过（NO-GO）。本轮训练、评估均已结束，无遗留运行任务。

## 主要修改
- condition_effect_targets.py：将TransitionSupervision按实体key和robot ID散射到当前布局；掩码显式要求known/applicable/applicability_known；身份使用非零31位稳定hash，嵌入查表单独取模，避免256桶身份碰撞导致错误匹配。
- upstream_observed.py：接入重新对齐后的标签。
- condition_effect_ninjax.py：按实体ID匹配前帧标签，仅有效两端0→1视作解锁；排除跨reset；主/增量损失均按解锁4倍加权；delta使用正确prevact[:,1:]。
- 本地实验脚本：采集schema v2；加载时incoming动作转换为Agent要求的outgoing动作；拒绝旧错位回放；批量stepid/consec形状修复。
- 评估：同分组AP；二元标签与概率范围断言；基线按实体及两端mask对齐；先验仅来自训练episode；训练评估重复episode/payload直接拒绝。

## 验证与进行中任务
- 既有ConditionEffectHead 3项及SemanticSetAgent烟测通过。
- 针对性回归6项、候选映射、probe 5项通过；新增unknown不加权断言待复跑。
- 首轮新AP测试只有浮点精确比较差异（0.8333333333333333 vs 0.8333333333333334），已改容差断言并通过。
- 新真实Dev采集real_dev_v2正在运行；计划2条训练、1条独立评估。
- 本轮540菜单置换回归menu_compare正在运行。
- 日志、数据、模型均留本轮服务器目录；不传输大文件。

## 仍待完成
- 完成新回放manifest校验及独立episode短训练/开环评估。
- 最终代码烟测与完整结果记录。

## 阶段验证补充
- 七项新回归全部通过，包含条件损失实体重排等变、候选mask菜单/实体双重重排等变。
- 本轮菜单置换回归：semantic 540/540；logit/dynamics差异0；产物menu_compare/report.json。
- 端到端e2e_logdir/result.json：new_updates=256，max_imag_invalid_action_rate=0.0。
- 最终provider补充manifest v2标记和有序机器人名册保护；final_fixture验证3个边界通过。
- real_dev_v2已采集3×25=75步，3份manifest逐步哈希全部校验通过；manifest_checks.json含大小及SHA256。
- 新版所有出行动作都在来源菜单合法；有效标签均为0/1；已验证2条训练与1条评估episode不重叠。
- train_v2正在运行120次GPU更新；train_v2.log记录进度，模型与原始回放保留服务器。
- 新回放在采集进程加载修复后对齐逻辑、补充manifest v2说明字段之前开始：NPZ明确为condition_replay_schema=2；此轮采集的manifest外壳仍标v1，实际张量布局与新schema一致，哈希校验通过。后续新进程输出manifest v2。

## 短训练执行调整
- 原train_v2烟测已产生有限指标（update5 L_cond=0.5512，L_delta=0.0396），但固定128行padding使首次训练耗时过长，已核验PID后仅终止本轮该进程；没有完成120更新，不能作为训练结论。
- 等待该旧烟测的评估进程检测到无report后正常报错退出，未运行评估。
- 为短实验增加trim_condition_padding：只裁去全部episode/时间均无实体ID的尾部空行，越界监督或候选映射直接拒绝；不改原始NPZ与哈希。
- 新回归验证裁剪前后L_cond/L_delta数值一致、所有活跃行保留；8项回归通过。
- 重跑train_compact_v2（120次更新）；独立评估输出eval_compact_v2，完成后记录最终结果。
- 源码、测试、数据和必要日志保留用于复现；无临时补丁脚本或大文件传输。

## CPU执行路径交叉验证
- cpu_crosscheck完成2次更新，返回有限L_cond=0.590265、L_delta=0.041096；这是执行检查，更新数不足，不作为学习或泛化结论。
- GPU train_compact_v2同样停留在早期慢更新，已仅停止本轮已核验PID；等待它的eval进程按无report报错退出，未产生正式评估。
- CPU/GPU update5：L_cond均0.5512434840；L_delta约0.0396235，说明裁剪padding/切换后端没有改变早期损失口径。
- 正式本轮短训练改为train_cpu_v2，120更新；eval_cpu_v2使用第三条未训练episode，h=1/5/10/20。
- CPU两步诊断权重已无后续用途，记录bytes/SHA256于cpu_crosscheck/checkpoint_cleanup.json后删除，保留report和日志。
- 训练/评估等待脚本均以5秒粒度检测，完成即退出，不创建定时任务。

## 最终结果（覆盖前文进行中状态）

### 实现与验证
- 六类问题已修复：实体布局错配、动作来源及时间偏移、delta将关闭误计为解锁、训练评估重叠、AP同分处理、基线/解锁混入未知与padding。
- 新回归8项、条件头3项、probe5项、候选映射与SemanticSetAgent接线均通过。
- 本轮semantic置换540/540；端到端256更新，想象非法动作率0；最终fixture的manifest v2多步验证通过。
- 三条真实Dev各25步（共75步），manifest逐步哈希和所有出行动作合法性检查通过。
- 最终功能代码为97b378f上的3个未提交模块修改；源码及规格SHA256见source_manifest.json。实验/验证脚本不入本轮Git提交范围。

### 新训练与独立评估
- 场景apt_5；20261231/20261232两条训练，20261234一条独立评估，episode及payload不重叠；原始回放schema v2。
- train_cpu_v2：120更新，首/末5个有效指标均值：L_cond 0.564291→0.396661；L_delta 0.037256→0.014604；均下降。
- eval_cpu_v2：h=1/5/10/20已全部执行；指标为真正开环，先验只由训练episode估计。
- h1 state AP（模型 / persistence）：reachable 0.1141 / 0.7556；interactable 0.3539 / 1.0000；task_ready 0.9644 / 1.0000。
- h5 state AP：reachable 0.0829 / 0.5000；interactable 0.3290 / 1.0000；task_ready 0.9607 / 1.0000。
- h1 unlock：reachable 2/185正例，AP 0.01565（常数基线0.01081）；interactable 0/40、task_ready 0/69，AP不可定义。
- h5 unlock三个通道均无正例；不能宣称解锁能力通过。
- 全部Brier均在[0,1]内，最大0.961653；h1状态模型Brier约0.475/0.451/0.274，仍劣于persistence。
- h20有效样本极少（reachable/interactable各3格），仅保留为链路结果，不能作为性能结论。

### 数据证据缺口与下一步
- 按身份和两端known掩码重新统计相邻0→1：训练两条合计reachable5格、interactable0格、task_ready3格；评估分别2/0/0格。task_ready按机器人重复计格，不能把格数当独立因果事件数。
- 因此损失下降证明优化链路正常，并不证明学会交互解锁；此前多episode/跨场景“unlock AP验收通过”因旧标签与评估错误作废。
- 下一步应采集有可追溯已知0→已知1的OPEN、电梯到层、PICK/PLACE及门后连通事件，包含对应负例，并按独立episode/场景划分重新验收。
- 当前仍为NO-GO：不能将本轮烟测当作正式Layer 3/规模训练的性能门槛通过；阈值0.05未校准，跨场景泛化未重验。

### 产物与清理
- 指标/来源：final_summary.json、source_manifest.json、manifest_checks.json；小型摘要已回本地。
- 服务器保留real_dev_v2、train_cpu_v2/report.json与params.npz、eval_cpu_v2/report.json及必要日志；权重大小及SHA256见final_summary.json。
- 慢GPU烟测已停止，其空输出目录清理，诊断日志保留；CPU两步诊断权重已记录大小与SHA256后删除。
- 无大文件传输，无SCP，无Git提交或推送，无自动定时任务。
