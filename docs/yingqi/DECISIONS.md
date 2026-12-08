# 执行判断记录

按progress.md原始顺序保留全部17项判断，含用户明确选择。此处仅归档既有判断，不追加新的研究决策。源ledger与全部review报告保留在本独立工作区。

1. Ruling: Split baseline/test verification by installed capability; learner pytest uses workspace-only copied pure-Python tools and excludes only the PyTorch integration file, which runs in Habitat. No shared env changes. unittest discovery alone missed pytest functions and failed12 imports, so it is not whole-suite evidence.

   若判断不适用或有误：能力拆分若漏覆盖，会漏掉跨环境集成回归；需对照缺失依赖和skip逐项补跑。

2. Ruling: Physical navmesh inventory may run while Task1 is read-only;22/22new candidate navmeshes load. This is only candidate evidence, not new-scene independence or task solvability.

   若判断不适用或有误：NavMesh加载只证明资产入口；若误当可解性，会高估协议可用范围。

3. Ruling: Bfive candidate blocks are apt_0/2/3/4 plusg1_simple_two_floor_elevator; known means prior project development/history, not proven training of every selected model. g1_dynamic has no current facility bindings. Doorchains open-inspect-close and open-inspect-close-open; elevator legs0101 and01010. Preserve real targets, coverage and adjacent-only movements. Wrong physical assumptions cost QA rejection, never silent fallback to renamed old tasks.

   若判断不适用或有误：若场景设施假设不符，相关B任务需重新QA；不能用其他旧任务静默替代。

4. Ruling: NewTaskIR must satisfy existing priority<=3 schema; existing door/threefloor generators containpriority4. NewBprograms use legal values and a versioned TaskIR, rather than claiming legacy generators are sound.

   若判断不适用或有误：旧priority4数据不能按新合法程序静默解释；复用旧Replay需明确迁移。

5. Ruling: User clarified old5k/teacher-source models are not used after v2 refactor. New formal runs start scratch with newly generated auditable teachers; unused old HPC ancestry is out of scope, not a blocker. Audit actual inputs and any explicit future inheritance. Prospective test contracts may seal before formal per-run post-training audit; no empty scratch declaration counts as a trained run. Cost if wrong: any later legacy import requires a new lineage audit.

   若判断不适用或有误：若未来引入旧权重/旧teacher，必须重新追溯实际祖先并审计，不能沿用本轮scratch结论。

6. Ruling: Task1 must support actual mixed-scene training specs (ReplicaCAD/elevator scene_instance plus resolved stage identity), not just tinyGLB fixtures; otherwise all new scratch production runs would be unusable.

   若判断不适用或有误：混合场景身份若归一化错误，可能误拒绝或漏判泄露；需按真实stage/instance补审。

7. Ruling: Task2 includes openloop configured actor-class selection and explicit zero-window metrics. Existing score always constructs GraphAgent while C123 uses semantic_set; short successful real smoke has zeroh20windows. Same evaluation interface task, not a new training algorithm.

   若判断不适用或有误：缺未来输出只能报unavailable；否则会把后验重建误当开环预测。

8. Ruling: Task3 explicitly owns real lineage.json/reset_identities.json/teacher-import provenance producers and collector metadata required by Task1. Scratch initialization may consume newteacher data; keep historical inputs on later BC/sampling-off resume. These are production integration of existing C5 requirements, not restoration of unused old5k history.

   若判断不适用或有误：如漏保存实际输入或历史继承，后续run不能通过独立性审计，需补完整证据。

9. Ruling (explicituserchoice): semantic_set report currently posterioronly; new1/5/10/20forecast output interface belongsRuihong, not this task. Task2 completes benchmark contract and unavailable/null markers with eligible_vs_evaluated counts. Formal openloop scores pending ownerinterface/newtrainedcheckpoints, not blocked by unusedlegacy5k. Minimal C1 config.yaml hash added to Task1source evidence as loadedconfiguration mustbeaudited.

   若判断不适用或有误：正式开环成绩依赖瑞鸿提供未来预测接口；本轮不能替团队产出这些模型指标。

10. Ruling: Real45scene training metadata preflight now checks TaskIR structural contract:40/49valid,9invalid priorities4 (4door,2threefloor,3pickplace). Artifact results/new_training_taskir_preflight.json, final log logs/new_training_taskir_preflight_final.log. Initialdiagnostic misused _task_variants (returnsidentities), failedAttributeError recorded separately, correctedwithoutproductmutation. Task3 fixes actualnewv2 generators toexistingmax3 withversionedprogramcontract; no reward/success changes, no silentoldReplay reinterpretation. This is load-bearing for Bposttraining audit, not unrelated cleanup.

   若判断不适用或有误：合法化任务改变生成程序身份，历史数据需保留旧版本，不可重标成新任务。

11. Ruling: Task3 freezes actual resolved worker scene/task assignments for provenance. Re-evaluating only an old scene_manifest with later loadercode could change historical TaskIR identities after generatorfix; store inlineworker_scenes (afterexclusions, no conflictingmanifest) plusoriginalspec/hash evidence. Same principle fornewteacher producer.

   若判断不适用或有误：冻结解析后的spec增加记录量；若未保存，则后续loader变化会使旧谱系不可复现。

12. Ruling (explicit userreply): preserve current navigation-gated high-level PICK/PLACE,disclose noYCB rigid-bodygrasp. Task5QAonlyassets/bodyreach/highlevelskill; no newphysics ownershipneeded. Fileinventory15/15routecandidatecups present,results/mp3d_ycb_asset_inventory.json.

   若判断不适用或有误：此轮不支持真实刚体抓放结论；若论文需要该主张，须另做物理实现和验证。

13. Ruling: Task3mayminimally extendC5consumer for actualproducers. reset_identities_v2 currentReplay stepid view+hash-bound appendonly reset_history; Bcomparesfullhistory,includingevictedresets; v1 missingfullhistoryfails. Teacher/holdoutresetusesactualpostpathfinder spawn+robotpositions,notbaseassignment. Preservehistoricalresolvedspecs/resumeinputs. Costifwrong: stricternewformatmigration,notfalseverifiedolddata.

   若判断不适用或有误：新严格来源格式需要生产者/消费者同步；旧v1缺完整history时只能blocked。

14. Ruling: Task5repeatedleguniqueIDs meanslogicaltask/query/bindingIDs; repeatedsamephysicaldoor/buttonmustsharetargetidentity/state. SupersedesliteralplanphraseuniquetargetIDs whereitwouldinventobjects. Specphysical/defaultskillcontractprevails;testactualstate trace.

   若判断不适用或有误：错误理解可能制造不存在的门/按钮；重复技能必须按真实共享状态验证。

15. Ruling: Task4 capped-oracle denominator is unknown; observed counts may be reported but full miss fractions must be null or justified bounds. Actual GPU profiling can use explicitly untrained initialized semantic actor when no formal checkpoint exists; label architecture timing, never trained performance. Task4context records this.

   若判断不适用或有误：capped集合不能提供完整漏失率；未训练actor计时不能替代模型性能或完整policy延迟。

16. Task4 integration ruling: no formal new model checkpoint exists. Real SemanticSetPolicy with explicitly zero belief may provide labeled actor-component architecture timing; never claim complete Dreamer encoder/RSSM policy or closed-loop end-to-end latency. Unmeasured full-agent stages remain unavailable. Do not introduce separate named-Ninjax actor NPZ checkpoint format with no team consumer; future full checkpoints use existing C1 pin/make_agent contract. This preserves optional checkpoint scope without fabricating formal model performance.

   若判断不适用或有误：完整encoder/RSSM/policy延迟仍待真实checkpoint测量；组件计时只支持架构级参考。

17. Ruling: B120 common protocol remains immutable with30 physical/task pairs ×4conditions. Existing C5 frozen-dataset parser requires seed uniqueness within one dataset; formally collect/audit/evaluate B as4 condition datasets of30, preserving originalseed/episode/pair identity, then aggregate using common protocol. Initialreset capture still120B(+60A), no denominator reduction or extraindependentscenes. Verify exactunion120/noomission and paired actualposes. No change to Task1 seed gate required. Cost: four evaluation invocations and explicit common-protocol aggregation, documented HANDOFF.

   若判断不适用或有误：B需四次独立采集/审计/评估并按common汇总，增加调用成本；遗漏条件时必须拒绝汇总。

