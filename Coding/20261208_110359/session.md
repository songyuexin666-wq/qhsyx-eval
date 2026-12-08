# 2026-12-08 benchmark续跑

用户明确继续，恢复已于12月7日21:28保存的工作。核对分支codex/yingqi-infra-audit，初始HEAD c6361bc，tracked clean；Task1/2已完成，不重复开发。Task3独立审查确认C6重建丢失mission，先做最小修复与复审；Task4/5随后顺序执行。

工作区PAUSED.json已改active，历史暂停备份保留。共享资产/环境/他人进程只读，无push/merge/tag。服务器剩余磁盘366GB。系统python3没有zoneinfo，状态记录改用固定UTC+8；未产生代码改动。

Task3最小修复4e6c189已提交，RED 6失败/2通过，focused GREEN34通过，独立复审进行中。已补充Task4 capped-oracle分母与未训练GPU架构计时的证据边界，记录在ignored task-4-context和ledger。

Task3复审通过，C3 milestone备份archive/c3_complete_20261208的bundle和evidence SHA均验证。Task4实现2383123独立审查中。root固定该源码副本运行真实GPU组件profiling成功30.80秒，maxRSS711508KiB；四K各10样本3预热，独立重算median/p95通过，结果results/menu_profile_gpu_architecture.json与menu_profile_gpu_validation.json。CPU fixture+未训练actor256units/零belief1024，只代表组件；全图编码/RSSM/完整模型延迟为空。GPU共享负载记录，既有驱动编译警告保留。SSH曾kex reset，复用连接恢复；未改服务器配置。

Task4独立审查通过；非阻断排序文案Minor列入最终Ponytail。继续Task5套件/物理QA/交接。

Task5基于预登记种子20261208生成v4协议，已启动60A/120B真实初始化；采集固定tree028762fe4fac4001657dce213eec476d93120fcb。B120与条件分片B30的实际初始观测/seed/三机姿态一致性检查通过168.058秒，证据results/b1_shard_reset_check。系统初始化出现短暂内核等待和nvidia-smi超时，自行恢复，未动其他作业。资源日志compute-app用量不包含graphics，不能解释成Habitat零显存。后续需完成180捕获/3smoke、真实worker重启一致性、封存及独立审查。

Task5代码e49cb82和文档7096cf1已提交并交独立审查。子进程完整spec实际触发E2BIG，改现有Pipe并实际大spec回归后，4次fullB/B30及重启全部匹配；对应source1adac和results/b1_worker_reset_check_v2，411.49秒/RSS1352056KiB。独立JSON统计验证协议/4分片/预登记选场通过。额外NVML XML graphics采样5有效/3超时，A/B采样最大658/910MiB（不是连续峰值），日志b1_gpu_graphics_samples.json。真实批量仍运行，未正式seal。

Task5启动超时经独立review发现大spec/Pipe及fork继承读端两反例，fixa0950e6/8976ae7各有真实RED/GREEN和scoped复审；round2通过，无新问题。A60实际capture全部完成，1915.21秒，runner1946.96秒/40493415bytes；B120与3smoke仍运行。物理来源树已持久化source tar并SHA校验，避免仅依赖无提交tree。根控制器一次远端shell引号错误未执行预期JSON注释，随后proper shell quoting重试成功，无production改变。

## 物理验收已完成（2026-12-08 12:50）

A60/B120全部实际reset成功；B30组四条件物理姿态完全配对，每scene/task均3个不同实际三机起点。3条Suite-A新semantic observed-priority smoke是5/64/64段，任务完成1/3，后两条episode_horizon；覆盖95.017%/81.855%/91.379%，没有删失败或改变分母。三条并不覆盖全部场景/任务的可解性，更不是LIFT新模型分数。独立核验实际初始状态与A捕获一致，逐段weighted reward与gamma=.997折扣重算一致，raw时间/能耗/碰撞统计保留。

证据：results/b1_independent_physical_validation.json；封套manifests/b1_physical_seal.json，seal_sha256=e6b1e789ccfa3c2b61442c0f4b814be1a99afc6082c964f891b31b377388dcb5。results/b1_physical_artifact_inventory.json绑定1348文件/254265986bytes；results/b1_seal_independent_validation.json再次独立核对全部嵌套文件hash。common协议未改。sourcearchive在archive/b1_qa_sources_20261208；results/task5_source_roles.json区分direct028tree、actualworker1adac与CPU启动取消fix8976ae7，不混淆运行来源。

资源：A捕获1915.21s（runner1946.96s）、40493415bytes；B捕获2270.73s（runner2302.24s）、50069018bytes；3smoke执行691.08s（time包含启动699.45s，runner含监测713.56s）、138474720bytes、maxRSS2402908KiB。两次XML采样记录logs/b1_{gpu_graphics_samples,smoke_gpu_graphics_samples}.json，smoke采样最高1308MiB，不是连续峰值；compute-apps中的0不代表零VRAM。

预算仅粗略占位：若后续180回合与这3个Priority样例同分布、相同共享负载及串行监测方式，按runner等比例约11.9小时/180回合；15个checkpoint约7.4天。模型前向耗时未计，样本仅3条且有共享初始化等待，不能作为正式训练/模型评估承诺。无需重跑已完成capture；正式新模型仍须单独冻结权重与逐run审计。

Task5代码独立审查及2轮启动修复复审通过；最后fix8976ae7，learner9pass/1skip、Habitat11pass/8skip互补，原完整套件235pass/17skip与116pass/2skip在启动修复前，不能写成最新全套。最终整分支Ponytail与最终全套另列后续结论。

阶段备份archive/b1_complete_20261208已验证bundle/gzip/全部SHA，headb658fbc，约94.8MB。docs/yingqi/DECISIONS.md按原顺序归档17项既有执行判断和不适用时成本。全分支Ponytail在进行中；已发现正式collect示例burnin0被现有CLI拒绝，等待完整报告后统一fix，不更改已封存证据。

Final broad review done; combined fix wave dispatched, all10findings. Physicalseal unchanged; tasksolvability pending user QA boundary. Root will run final full capability split and new source-bound group profiler afterfix.

Finalcombined454: fulllearner287pass17skip/Hab116pass9skip, final_verification.json. NewCPU/GPUprofileand48seriesindependentchecksPASS, results/final_menu_profile. UserapproveddedicatedA60+Bdefault30solvabilityQA; Task6newmoduleagentstarted, noactualQAyet. Singlefinalscopedrereviewrunning.

Unique finalscopedreview original10addressed, N1Important newaliasresetcoverage bypassconfirmed; breaker minimalfix carried transparentlyinto Task6 withtaskreview. O1 fork sourceadvancement limitationdeferred/documented. User additionallyapprovedQA-only existingtaskcompletion input; savedbrief/ledger, nohiddenmaporpositions.

2026-12-08T14:09:35.627892+08:00 用户要求14:20前暂停保存。已停止启动新任务/实验；Task6aced代码提交与定向测试已保存，独立审查和实际QA未开始。新恢复点已写RESUME/HANDOFF，准备gitbundle/evidence归档与SHA验证。
