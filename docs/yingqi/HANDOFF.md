# Task5 B1 交接（2026-12-08）

本轮已完成前瞻性 A60/B120 协议、180次真实reset、3条semantic smoke、实际subprocess worker重建核验及物理证据封存。smoke任务完成1/3、两条64段上限失败均保留。没有实际新训练checkpoint、teacher corpus或A/B模型分数；本协议不是已完成的逐模型独立性审计。

## 路径、身份与配额

所有命令在服务器 aslam@100.89.164.67 执行，输出只留工作区，共享资产/环境只读：

```bash
W=/home/aslam/workspaces/yingqi-ijcai2027-20261207
R="$W/repo"
P="$W/manifests/b1_protocol_v4"
H=/home/aslam/c3/bin/c3-habitat-python
L=/home/aslam/anaconda3/envs/c3-dreamer/bin/python
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$W/tmp" XDG_CACHE_HOME="$W/tmp/cache"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$W/tools/test-python:$R/graph_scorer:$R/graph_scorer/scripts:$R/third_party/dreamerv3"
cd "$R"
```

有效协议 `$P/protocol.json` 的 protocol_sha256：
`abb1a3bcc5512f5406414df6140eb48707e857d442632de993be305d8af45cff`。
A spec SHA256：`0af65b5ea45dcdeafcaee0b4074854d72f89efd848e2c9cc15b4f91eacc0b117`；
B：`384d253b9e0e4fd13c9aa8ab8fa450c21747a477d0423ef0c7845d8202f222aa`。
protocol.files 绑定全部内部文件。v1 保留错误 ABI 失败证据；v2/v3 是未采用的预备版本。
`$W/manifests/b1_condition_specs/index.json` 绑定四条件 spec，已验证各30、并集120、无遗漏重复、原任务/种子完全不变。协议目录约2.13MB，条件导出约1.61MB。

A 是10新场景×2任务×3reset=60。固定 selection_seed=20261208，按 SHA256(canonical([schema,seed,"A_candidate_order",scene_id])) 排序，相同 hash 以 scene_id 排序，只按既有物理 QA 过滤。candidate_qa.json 有全22排序/接受拒绝原因/资产hash；不足10个合格或缺资产会失败，不缩规模。选中顺序：
8194nk5LbLH、VLzqgDo317F、2n8kARJN3HM、cV4RVeZvu5T、E9uDoFAP3SH、EU6Fwq7SyZv、V2XKFyX4ASd、29hnd4uzFmX、5q7pvUzZiYa、s8pcmisQ38h。

B 是 apt_0/apt_2/apt_3/apt_4/g1_simple_two_floor_elevator 五个已知场景×2新程序×3reset×4条件=120。门程序 open→inspect→close / reopen；电梯0→1→0→1 / return0。重复逻辑任务有独立ID，但同真实门/按钮保持物理身份和共享状态。B不声称场景独立，也不假定未来每个模型都训练于五场景。

默认 noise：miss=.15、positionStd=.08m、confidence=.85、confidenceStd=.08、maxDelay=2、staleAfter=8；四条件仅分别修改 miss=.35、delay=5、interactionFailure=.10。物理reset seed按pair共享，semantic/failure RNG独立命名空间并每次实际应用。p0不消耗失败RNG；失败只在交互实际前提和导航通过后、效果前注入，保留真实receipt和尝试时间/能量，不执行物理效果。默认reward/success、95%coverage目标、64segments和gamma=.997不变。

## 已完成证据与限制

前瞻 novelty 对比源是 `/home/aslam/c3/data/c3-explore-data-v1/runtime/train_spec_clearance005.json` 指向的完整 train+Dev50 库存，固化为 declared_train_dev.json；实际排除Dev5后的45场景49variants预检在 `results/task3_training_taskir_preflight.json`。A比较ID/路径/文件/归一化几何；B比较Task1归一化图签名，旧 split_floor/tool_return 重命名不算新颖。未消费旧5k/旧teacher；未来实际新run/replay/新teacher必须逐run审计。

复用 `results/candidate_render_qa/summary.json` 22/22 RGBD/NavMesh 加载、`results/mp3d_pair_route_precheck.json` 15/22有抽样G1身体净空端点/连通路线、`results/mp3d_ycb_asset_inventory.json` 15资产文件库存。协议绑定这些hash。7个候选无合格pair；不重复加载同资产。PICK/PLACE保留高层carried/placed语义，不是刚体生成/真实抓取证明；receptacle handle不证明raw MP3D含对应cabinet mesh。

真实失败/零概率QA：`logs/task5_physical_final.log` 1passed、15deselected，wall65.72s，RSS1402516KiB；实际门关节不变、真实failed receipt、尝试成本、task未完成、p0默认一致、actualobs与C1同算法hash均通过。产物 `results/b1_interaction_failure_qa/files.json`，42文件约4.50MB目录占用，未采样专属GPU显存。

真实分片核验 `results/b1_shard_reset_check/summary.json`：B120 ordinal5与B30 miss ordinal0的 B:apt_0:t0:r0:miss 实际seed/三机poses/initialobs全相同，hash为 `640f942f856faafda62a59a4ed792e1543952f308adb1a6f78ebd16b002c9d52`，wall约168.06s。资源在同名logs/*_resources.json。初始化期出现系统等待（根因未确认），随后自行恢复，未杀其他任务。compute-apps不覆盖Habitat graphics显存，own_gpu_peak_mib=0不能称零显存；整卡前后读数包含共享负载。

控制器独立JSON核验：`results/b1_independent_protocol_validation.json`，入口 `tools/verify_b1_artifacts_independently.py`，复核22候选/15合格/seeded10、A60/B120、4×30精确并集和全部协议/evidencehash。

纯测试第一轮最终结果：`logs/task5_learner_final.log` 234passed/17skipped，wall146.73s/RSS1406588KiB；`logs/task5_habitat_final.log` 116passed/1skipped，wall12.49s/RSS378368KiB，显式含 memory_switches_v2。learner缺Torch/PyYAML用例由Habitat覆盖，Habitat唯一skip需显式GPU协议、此前已单独真实通过。后续实际worker发现并修复E2BIG，修复后验证结果另附。

沿用Task4 CPU/GPU采样：`results/menu_profile_cpu_smoke.json`、`menu_profile_actor_cpu_check.json`、`menu_profile_gpu_architecture.json`、`menu_profile_gpu_validation.json`。GPU源2383123，TITAN RTX，wall30.80s/RSS711508KiB，K8/16/32/64各10样本/3warmups；运行未训练SemanticSetPolicy units256/belief1024zero和fixture menu，不是完整agent时延。graphencoder/RSSM/fullpolicy保留null。

## 真实采集与封存入口

direct QA固定源码树 `028762fe4fac4001657dce213eec476d93120fcb`。实际worker验证通过的源码树 `1adac9da3ea3ca5e04a3abe5b7eba34970c99c0e` 修复：旧辅助函数提前清除schedule；完整spec超过Linux单参数限制E2BIG，改用已有private Pipe传spec、保留旧--spec。响应协议不变。失败记录 `logs/b1_worker_reset_check.log`；256KiB真实子进程回归RED→GREEN在 `logs/task5_{red,green}_large_spec.log`。旧树directcapture不等同于已核验新worker，二者capture/hash算法相同。

以下为生产入口，只用于新输出目录，不要重复启动已有采集。控制器使用 `tools/run_b1_physical_qa.py` 固定源码/GPU/资源日志。

```bash
"$H" graph_scorer/scripts/c3_benchmark_suites.py verify --protocol "$P"
"$H" graph_scorer/scripts/c3_benchmark_suites.py capture-resets --protocol "$P" --suite A --output "$W/results/b1_initial_A"
"$H" graph_scorer/scripts/c3_benchmark_suites.py capture-resets --protocol "$P" --suite B --output "$W/results/b1_initial_B"
"$H" graph_scorer/scripts/c3_benchmark_suites.py smoke --protocol "$P" --suite A --output "$W/results/b1_semantic_smoke3"
"$L" graph_scorer/scripts/c3_benchmark_suites.py check-worker-resets --protocol "$P" --reference "$W/results/b1_initial_B/resets.json" --worker-python "$H" --output "$W/results/b1_worker_reset_check_v2"
```

capture只取初始状态，记录actualseeds/noise/poses/C1hash，不是scoredrollout。必须完整A60/B120；B30pairs检查四条件实际poses。smoke是3条新semantic observed-priority真实episode，最多64segments，实际rewardledger保留，不是正式模型分数。prepare没有伪造初始hash。

全部完成后生成单独不可变envelope；原协议不修改：

```bash
"$H" graph_scorer/scripts/c3_benchmark_suites.py seal --protocol "$P" \
  --initial-a "$W/results/b1_initial_A" --initial-b "$W/results/b1_initial_B" \
  --smoke "$W/results/b1_semantic_smoke3" \
  --source-tree 028762fe4fac4001657dce213eec476d93120fcb \
  --evidence "$W/results/b1_shard_reset_check/summary.json" \
  --evidence "$W/results/b1_worker_reset_check_v2/summary.json" \
  --evidence "$W/results/b1_worker_reset_check_v2/records.json" \
  --evidence "$W/logs/b1_worker_reset_check_v2_resources.json" \
  --evidence "$W/results/b1_interaction_failure_qa/files.json" \
  --evidence "$W/logs/b1_initial_A_resources.json" \
  --evidence "$W/logs/b1_initial_B_resources.json" \
  --evidence "$W/logs/b1_semantic_smoke3_resources.json" \
  --output "$W/manifests/b1_physical_seal.json"
"$H" graph_scorer/scripts/c3_benchmark_suites.py verify-seal --seal "$W/manifests/b1_physical_seal.json"
```

source-tree指directcapture来源；worker树需在单独执行/资源记录绑定，再加--evidence。seal只表示前瞻物理协议，不产生正式独立性或模型分数。

## 正式运行（依赖任务可解性验收与团队新产物）

当前任务可解性尚未验收。独立资格记录 $W/manifests/b1_release_qualification.json
绑定原 protocol/seal 的身份及文件 hash，task_solvability=pending、formal_ready=false。
180 次实际 reset 和 3 条 smoke 不能替代全部任务的可解性验收。
用户已批准专用默认条件QA：A60+Bdefault30，QA-only读取TaskIR完成状态；
固定语义目标优先、覆盖后置的参考v2。全部90条仍须验证，不使用学习模型成绩筛选，
也不改变默认技能、reward、95% coverage 或64段条件。若验收不合格，应按预登记候选顺序生成新协议版本；
不得修改旧封套、删失败或缩分母。

v1 资格记录仅支持 pending，不支持改字段自动晋级 accepted。后续需要获批方法、
可复现原始验收证据及有证据约束的新版本资格合同。以下正式运行和正式汇总块均
先执行 check-release，失败即退出；当前预期拒绝，后续命令是待验收后使用的交接模板。

玥鑫负责新scratch训练/新teacher，瑞鸿负责正式forecastadapter/forecasting。RUN、TRAIN_SEED、TEACHER、TEACHER_SPEC必须是真实完成的新产物；多teacher重复两个选项，无teacher删去这两个选项。以下接口尚未执行，不能使用旧5k或占位数据通过审计。

A执行一次N=60，scope=scene_disjoint；B按四条件各30，scope=task_disjoint。B120共同协议保持120分母，四份不当独立场景。采集只执行一次，各模型共享COMMON；随后每模型创建独立VIEW，Task1仅修改VIEW/manifest.json。audit-view先验证dataset与协议A或B合法分片的spec hash、精确episode身份/配额及assignment，
再复制manifest和NPZ并写common_identity.json；状态仍为pending_per_run_finalize。
这项关联检查不构成独立性证明。

```bash
"$L" graph_scorer/scripts/c3_benchmark_suites.py check-release \
  --protocol "$P" --seal "$W/manifests/b1_physical_seal.json" \
  --qualification "$W/manifests/b1_release_qualification.json" || exit 1
for CONDITION in default miss delay interaction_failure; do
  NAME="B_$CONDITION"
  SPEC="$W/manifests/b1_condition_specs/$NAME.json"
  COMMON="$W/results/common_$NAME"
  VIEW="$W/results/$(basename "$RUN")_$NAME"
  "$L" graph_scorer/scripts/evaluate_c3_world_model.py collect \
    --worker-python "$H" --worker-spec "$SPEC" --output "$COMMON" \
    --episodes 30 --max-segments 64 --burnin 1 --seed 20261208
  "$L" graph_scorer/scripts/c3_benchmark_suites.py audit-view \
    --protocol "$P" --dataset "$COMMON" --output "$VIEW"
  "$L" graph_scorer/scripts/prepare_c3_independent_holdout.py \
    --dataset "$VIEW" --training-spec "$RUN/worker_spec.json" \
    --training-seed "$TRAIN_SEED" --training-replay "$RUN/replay" \
    --holdout-spec "$SPEC" --source-run "$RUN" \
    --teacher-dataset "$TEACHER" --teacher-spec "$TEACHER=$TEACHER_SPEC" --scope task_disjoint
  "$L" graph_scorer/scripts/evaluate_c3_policy.py --run "$RUN" \
    --dataset "$VIEW" --worker-spec "$SPEC" --worker-python "$H" \
    --upstream "$R/third_party/dreamerv3" --output "$W/results/$(basename "$RUN")_policy_$NAME" \
    --method actor --episodes 30 --max-segments 64 --independence-scope task_disjoint --require-independent
done
```

burnin=1使第一段即可选择observed-priority，初始观测仍取NPZ第0行；不得放宽到0。legacy forecast仍要求固定8-prefix，本semantic交接模板不宣称兼容任意legacy checkpoint。

A同流程，NAME=A、SPEC="$P/suite_A.json"、episodes60、scope scene_disjoint。第二个模型从已存在COMMON开始audit-view，不重复collect。common episode bytes/seed/protocol_episode_id不变；每run audit identity可变化。C1强制实际initialobs重放一致，失败不允许删除后缩分母。

forecast待瑞鸿接入semantic checkpoint后逐条件用 `evaluate_c3_world_model.py score --run "$RUN" --dataset "$VIEW" --output ... --batch-size 2 --platform cuda --independence-scope task_disjoint --require-independent`，A改scene_disjoint。保持prior-only、H20未来不posterior修正，完整root/horizon/count。

四条件closed-loop统一汇总（校验120唯一身份及单checkpoint，保留原metrics/condition/pair，所有失败留在分母）：

```bash
"$L" graph_scorer/scripts/c3_benchmark_suites.py check-release \
  --protocol "$P" --seal "$W/manifests/b1_physical_seal.json" \
  --qualification "$W/manifests/b1_release_qualification.json" || exit 1
export W P RUN
"$L" - <<'PY'
import hashlib,json,os
from pathlib import Path
w,p,run=map(Path,(os.environ['W'],os.environ['P'],os.environ['RUN']))
spec=json.loads((p/'suite_B.json').read_text())
expected={v['protocol_episode_id'] for s in spec['worker_scenes'] for v in s['task_variants']}
rows=[]; sources={}; checkpoints=set()
for condition in ('default','miss','delay','interaction_failure'):
    name='B_'+condition
    manifest=json.loads((w/'results'/('common_'+name)/'manifest.json').read_text())
    path=w/'results'/(run.name+'_policy_'+name)/'report.json'
    report=json.loads(path.read_text())
    assert len(manifest['episodes'])==report['episode_count']==len(report['episodes'])==30
    checkpoints.add((report['checkpoint_id'],report['checkpoint_agent_sha256']))
    for row in report['episodes']:
        ref=manifest['episodes'][row['index']]
        assert row['condition_id']==ref['condition_id']==condition
        assert row['episode_data_sha256']==ref['sha256']
        assert row['initial_observation_sha256']==ref['initial_observation_sha256']
        assert row['episode_seed']==ref['episode_seed']
        key=ref['protocol_episode_id']
        rows.append(dict(row,protocol_episode_id=key,pair_id=key.rsplit(':',1)[0]))
    sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
assert len(checkpoints)==1 and len(rows)==120
assert len({r['protocol_episode_id'] for r in rows})==120
assert {r['protocol_episode_id'] for r in rows}==expected
result=dict(protocol_sha256=json.loads((p/'protocol.json').read_text())['protocol_sha256'],
    denominator=120,condition_denominators={c:30 for c in ('default','miss','delay','interaction_failure')},
    mean_discounted_return=sum(r['discounted_return'] for r in rows)/120,
    completion_rate=sum(r['task_complete'] for r in rows)/120,
    source_reports=sources,episodes=rows)
out=w/'results'/(run.name+'_B120_aggregate.json')
assert not out.exists()
out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
PY
```

completion_rate沿用task_complete，不能改称更强的“严格全任务成功率”。失败/超时/未完成均留各30及总120；缺记录时汇总失败并报告原因。A保持60分母。

## 复验与评审

```bash
bash "$W/tools/run_learner_tests.sh"
bash "$W/tools/run_habitat_tests.sh" graph_scorer/tests/test_semantic_candidate_integration.py graph_scorer/tests/test_dreamerv3_environment.py graph_scorer/tests/test_world_model_observations.py graph_scorer/tests/test_memory_switches_v2.py graph_scorer/tests/test_benchmark_suites_v1.py
C3_BENCHMARK_PROTOCOL="$P" bash "$W/tools/run_habitat_tests.sh" graph_scorer/tests/test_benchmark_suites_v1.py -k real_provider
```

最后一项创建真实Habitat上下文，应调度GPU，不与同一wrapper并发。RED/GREEN、API、自审及后续实际结果在 `.superpowers/sdd/2026-12-07-yingqi-benchmark-implementation/task-5-report.md`（工作区Git忽略）。Task5独立review和最终Ponytail由控制器安排；本实现不自批整个分支。

运行日志保留 ReplicaCAD validateMap 对未选中 staging navmesh 配置引用缺失的既有 Error 信息；这些不是所选场景的实际 reset 失败结论。所选场景必须逐条通过实际reset证据；不声称日志无warning/error。

Pipe最后修复后全套复验已完成：logs/task5_learner_transport_final.log，235 passed/17 skipped，pytest142.11s、wall147.70s、RSS1408392KiB；logs/task5_habitat_transport_final.log，116 passed/2 skipped，pytest12.69s、wall13.66s、RSS378028KiB。Habitat新增skip为大spec测试所需elements缺失，该真实子进程测试在learner通过；另一skip为已单独通过的显式GPU用例。该全套覆盖当时首版Pipe实现；后续启动取消修复只有focused复验，最终全套待整分支审查后执行。

## 实际 worker 最终证据（补充）

frozen tree1adac9da3ea3ca5e04a3abe5b7eba34970c99c0e 的真实 learner父进程/Habitat子进程4reset全部匹配共同B120实际capture：fullB offset5/6与B30miss0/1，包括进程重建。actual initial observation hash、reset/semantic/failure seed、spawn anchor及三机poses均逐项相等，exit0。结果results/b1_worker_reset_check_v2/summary.json与records.json，records SHA256为5b79b79a8a9a935e7e556b9cedf57ab32ea4bff83cdd3137e08985ae24efc445。wall411.49s，maxRSS1352056KiB，输出1592439bytes；logs/b1_worker_reset_check_v2_resources.json绑定source/env/loghash。专属graphics VRAM缺可靠采样，不记零；保留共享GPU初始化等待及原始日志。该验证没有执行正式模型评分。第三个物理作业已退出；后续180/3smoke已完成，见物理验收节。

## 启动取消修复的运行边界

Task5 fix round2为新WorkerEnv创建独立session/进程组，PGID等于worker launcher PID。启动发送取消先对本端duplex Pipe的dup socket执行shutdown，再TERM/KILL并回收仅该worker组，覆盖fork后代持读端及忽略TERM。外层强制取消采集/训练时，不能假定只杀训练父PG会连带新worker PG；应跟踪自有worker PID/PGID或调用WorkerEnv.close。测试的outer deadline兜底已按准确PG清理。旧冻结树的directcapture/真实worker证据保留原来源，不声称已在此修复树重跑GPU。CPU正常小/大spec生命周期与4种启动失败反例均通过；详细RED/GREEN见task-5-report.md Fix round2。

## 实际 reset 与 smoke 证据已完成，任务可解性待验收（2026-12-08 12:50）

A60/B120全部实际reset成功；B30组四条件物理姿态完全配对，每scene/task均3个不同实际三机起点。3条Suite-A新semantic observed-priority smoke是5/64/64段，任务完成1/3，后两条episode_horizon；覆盖95.017%/81.855%/91.379%，没有删失败或改变分母。三条并不覆盖全部场景/任务的可解性，更不是LIFT新模型分数。独立核验实际初始状态与A捕获一致，逐段weighted reward与gamma=.997折扣重算一致，raw时间/能耗/碰撞统计保留。

证据：results/b1_independent_physical_validation.json；封套manifests/b1_physical_seal.json，seal_sha256=e6b1e789ccfa3c2b61442c0f4b814be1a99afc6082c964f891b31b377388dcb5。results/b1_physical_artifact_inventory.json绑定1348文件/254265986bytes；results/b1_seal_independent_validation.json再次独立核对全部嵌套文件hash。common协议未改。sourcearchive在archive/b1_qa_sources_20261208；results/task5_source_roles.json区分direct028tree、actualworker1adac与CPU启动取消fix8976ae7，不混淆运行来源。

资源：A捕获1915.21s（runner1946.96s）、40493415bytes；B捕获2270.73s（runner2302.24s）、50069018bytes；3smoke执行691.08s（time包含启动699.45s，runner含监测713.56s）、138474720bytes、maxRSS2402908KiB。两次XML采样记录logs/b1_{gpu_graphics_samples,smoke_gpu_graphics_samples}.json，smoke采样最高1308MiB，不是连续峰值；compute-apps中的0不代表零VRAM。

预算仅粗略占位：若后续180回合与这3个Priority样例同分布、相同共享负载及串行监测方式，按runner等比例约11.9小时/180回合；15个checkpoint约7.4天。模型前向耗时未计，样本仅3条且有共享初始化等待，不能作为正式训练/模型评估承诺。无需重跑已完成capture；正式新模型仍须单独冻结权重与逐run审计。

Task5代码独立审查及2轮启动修复复审通过；最后fix8976ae7，learner9pass/1skip、Habitat11pass/8skip互补，原完整套件235pass/17skip与116pass/2skip在启动修复前，不能写成最新全套。最终整分支Ponytail与最终全套另列后续结论。

## 2026-12-08 14:20前暂停记录
用户要求电脑关闭前暂停保存。Task6专用可解性QA已实现并提交aced0e2，尚待独立spec/quality审查；真实两条preflight及全90未启动。下次按RESUME_20261207.md当前暂停点继续。QA_SOLVABILITY.md记录固定参考、原A60+Bdefault30身份、64段/95%、获准QA-only任务完成状态和CLI。所有旧protocol/seal保持不变。
454完整测试287+116通过；最终scoped复审仍发现N1 Replay alias reset覆盖回归，aced做最小canonical owner修复，待Task6审查确认；不能把454整分支审查称为通过。既有O1 fork source-latest依赖明确保留，正式fork须保持源latest/保存稳定，未提供“来源可任意继续训练”的保证。

## 2026-12-08 16:21恢复与参考v2预检
Task6独立spec/quality审查通过，N1实际Replay alias owner缺陷闭合；O1 fork源latest约束仍保留。Task6基线完整测试315 learner/145 Habitat通过，环境跳过分类见results/task6_full_verification.json。
用户批准新固定QA参考后，Task7提交6cfc9d0/treee854c5e；独立Ponytail任务复审spec compliant/quality Approved，无未决发现，定向47 Habitat/29 learner通过，17个learner依赖跳过由Habitat覆盖。Task6中断episode根symlink Minor闭合；这不是新的整分支广泛复审。
旧v1预检完整保留：A成功6段；B未解决44段/no_executable_plan，原因是原参考先覆盖、随后门路线不可用，不能据此判物理任务不可解。
新v2 source为tmp/task7-source-6cfc9d0，归档archive/task7_qa_sources/6cfc9d0.tar.gz；batch为results/task7_solvability_v2，SHAba53182f8115587363a3697763f96f519d1fee2febb05006b2644c21c7c16c7d。
v2预检两条均成功：A6段57.43s；B7段76.68s，真实铰接门joint由0变-1.7000000477再回0，巡检在关门前完成，最终每层覆盖最低95.2895%。独立验证results/task7_preflight_independent_validation.json核验54文件11076734字节，原始sealed reset/source/reference规则一致。
同一固定v2批次剩余88条已启动，logs/solvability_full_v2/state.json，runnerPID1154774；无旧v1成功结果复用。单进程串行保留全部失败，不按场景适配、不放宽门禁、不调整配额。全部90实际结束后运行summarize --require-full及v2独立验证；当前只有2/90成功证据，不是正式可解性验收。
