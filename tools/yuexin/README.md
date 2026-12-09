# 玥鑫个人服务器目录与实验入口

本目录把“代码搬运”和“实验运行”拆开。文档要求的是玥鑫使用
`feat/yuexin-baselines-eval`、统一基线、双卡排程、固定 seed/预算、输出落到
`/home/aslam/c3/outputs_ijcai2027/`；`/home/aslam/yuexin/IJCAI` 是为满足个人隔离
而采用的代码目录约定，并非项目文档指定的公共目录。

## 1. 本地生成只含已提交代码的 Git bundle

```bash
cd /Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
bash tools/yuexin/package_server_bundle.sh
```

脚本默认把 bundle 与 `.sha256` 放到同级 `server_upload/`。若存在未提交的
tracked 改动会拒绝打包，避免上传的代码和本地以为的代码不同。

## 2. 上传到个人服务器暂存目录

将下面的 `<bundle文件>` 与 `<user@server>` 替换成真实值：

```bash
bash tools/yuexin/upload_server_bundle.sh <bundle文件> <user@server>
```

脚本只创建并写入 `/home/aslam/yuexin/upload`，不会覆盖现有实验目录。

## 3. 在 NoMachine 的服务器终端创建个人代码目录

先在服务器核验上传文件。`<bundle文件名>` 必须替换为实际名称：

```bash
cd /home/aslam/yuexin/upload
sha256sum -c <bundle文件名>.sha256
git clone --branch feat/yuexin-baselines-eval \
  /home/aslam/yuexin/upload/<bundle文件名> \
  /home/aslam/yuexin/IJCAI
cd /home/aslam/yuexin/IJCAI
bash tools/yuexin/server_preflight.sh
```

如果 `/home/aslam/yuexin/IJCAI` 已存在，`git clone` 会失败；这是有意的保护，
不要用 `rm`、`git reset --hard` 或 `git clean` 处理。先人工确认旧目录归属。

## 4. 由本地代码生成第一轮 Dev 烟测命令

只查看计划，不启动训练：

```bash
cd /home/aslam/yuexin/IJCAI
/home/aslam/anaconda3/envs/c3-dreamer/bin/python \
  baselines/run_yuexin_experiment.py plan \
  --method dreamerv3_graph \
  --phase smoke \
  --suite dev \
  --seed 20261208 \
  --steps 2000
```

审核 JSON 中的 `git_sha`、`run_dir`、数据路径与完整 `shell_command` 后，才执行：

```bash
/home/aslam/anaconda3/envs/c3-dreamer/bin/python \
  baselines/run_yuexin_experiment.py run \
  --method dreamerv3_graph \
  --phase smoke \
  --suite dev \
  --seed 20261208 \
  --steps 2000
```

命名由代码固定为：

```text
yuexin_<phase>_<method>_<suite>_s<seed>_b<steps>_<git7>_<北京时间>
```

烟测产物写入
`/home/aslam/c3/outputs_ijcai2027/yuexin/smoke/<run_id>/`，同时更新
`/home/aslam/c3/outputs_ijcai2027/yuexin/run_registry.csv`。入口会检查双 GPU、
磁盘余量、代码洁净度、worker/spec/holdout，并拒绝复用已有输出目录。

### M1 配对短跑和 M2 数据验收

在服务器项目目录，先检查训练依赖和 Dev 保留集，再用同一设置顺序跑两组训练。

```bash
C3_LAUNCH=check bash baselines/run_yuexin_semanticset_smoke.sh
C3_SEED=20261208 bash baselines/run_yuexin_semanticset_smoke.sh
C3_SEED=20261208 C3_M1_VARIANT=slot_ablation bash baselines/run_yuexin_semanticset_smoke.sh
```

两组沿用相同的场景配置、worker seed、训练步数和超参。对照组只在 RSSM 动作输入附加
槽位 one-hot，仍使用同一 Set-Actor 和 `semantic_v2`。先对照 `result.json` 的
`new_updates`、`gnn_parameter_update_l2` 和 `checkpoint_status.json` 的最终保存记录，
再用同一份 `semantic_v2` Dev 评估集比较任务完成率和折扣回报。短跑用于确认链路
和初步差异，单 seed 的训练回报不足以支持性能结论。

Dev 启动器仍校验保留集哈希、回合文件和训练排除规则。旧 Dev 数据可用于训练排除
审计，闭环评分继续要求观测 ABI 一致。训练 manifest 会把这种用途记为
`exclusion_audit_only`。设置 `C3_LAUNCH=plan` 可以只看完整命令。

对两帧已生成的 M2 v2 条件 Replay 和各自的 JSON sidecar，运行以下只读检查。

```bash
PYTHONPATH=graph_scorer python3 graph_scorer/scripts/audit_c3_feasibility_replay.py \
  /path/to/step_before.npz /path/to/step_after.npz
```

输出分别统计 `0→1`、`1→0`、未知变已知和匹配实体数。当前 Dev 训练入口没有消费
M2 条件张量，M2 先验收标签和对齐质量。已有的候选回执 JSONL 需要经过证据适配才能
生成这里使用的 M2 Replay。

## 5. 当前方法边界

运行以下命令查看机器可读状态：

```bash
/home/aslam/anaconda3/envs/c3-dreamer/bin/python \
  baselines/run_yuexin_experiment.py list
```

- 当前可做 Dev 烟测：`ppo`、`mappo_legacy`、`modelfree_legacy`、
  `dreamerv3_graph`。
- `priority` 使用 `--stage eval --eval-spec` 评估，规则策略不加载 checkpoint。
- `ppo_bc_same_teacher` 仍是固定 64×64 的 pilot，必须显式提供 `--teacher`，
  不能作为正式主表结果。
- `mappo_bc`、`m2_blackbox`、`lift_nsr` 仍等待真实训练后端。

## 6. 冻结后生成正式计划

正式训练支持 `ppo`、`dreamerv3_graph`，正式闭环评估支持这两个方法和
`priority`。由评估负责人交付协议 JSON 及其独立 SHA-256，协议包含以下字段。

| 字段 | 含义 |
| --- | --- |
| `schema` | `yuexin_formal_protocol_v1` |
| `frozen_tag`、`frozen_commit` | Gate 1 标签 `v2.1-nsr-frozen` 和目标完整提交 |
| `candidate_abi` | `semantic_v2`，训练和评估 worker spec 都要显式声明 |
| `training_seeds`、`training_steps` | 3 个不同 seed 和每次实际环境决策预算。两个并行 worker 使用偶数步数 |
| `train_worker_spec_sha256`、`dev_manifest_sha256` | 同一训练配置以及 Dreamer 训练使用的 Dev manifest 字节哈希 |
| `evaluation_gamma` | 统一报告使用的每决策段折扣 |
| `suites` | `suite_a`、`suite_b` 各自绑定 `manifest_sha256`、`worker_spec_sha256`、`episodes`、`max_segments` |

生成正式训练计划时传 `--phase formal --stage train --suite suite_ab`、冻结标签、
协议路径及哈希、训练 spec、相应 seed 和步数。Dreamer 的 `--holdout` 指向协议绑定
的 Dev，训练计划不会打开 Suite-A/B 的回合文件。入口仅在训练结果与预算一致时写入
`training_receipt.json`，并记录确切 checkpoint 路径和 SHA-256。

正式评估改用 `--stage eval --suite suite_a` 或 `suite_b`，`--holdout` 指向对应套件，
另传其 `--eval-spec`。模型评估传入训练凭据里的 `--checkpoint` 和
`--checkpoint-sha256`，Dreamer 指向具体 `RUN/ckpt/ID/agent.pkl`。同一套件只评估
协议给定的全部回合，初始观测与冻结轨迹不符时拒绝出结果。Priority 无须模型文件。

