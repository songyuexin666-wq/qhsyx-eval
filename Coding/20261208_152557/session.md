# Coding 会话 20261208_152557

- 开始时间：2026-12-08 15:25:57 CST
- 工作说明：玥鑫服务器个人目录与实验入口实现
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：6de949566efaaa1ee7edd411cf84450236a083c1

## 结果

### 主要变更

- 新增 `baselines/policy_adapter.py`，统一登记 Priority、PPO、PPO+Same-Teacher BC、MAPPO+BC、DreamerV3-Graph、M2-BlackBox、LIFT-NSR 等方法的入口、就绪度、seed/预算和实验命名；当前未实现或未冻结的方法 fail-closed。
- 新增 `baselines/run_yuexin_experiment.py`，支持 `list`、`plan`、`run`：运行前检查 tracked 代码洁净度、双 GPU、磁盘余量、worker/spec/holdout，并写 `run_manifest.json`、`command.sh` 与 `run_registry.csv`。
- 将 `baselines/run_yuexin_semanticset_smoke.sh` 收敛为统一入口的兼容包装，避免两套参数与命名继续漂移。
- 新增 `tools/yuexin/`：本地 Git bundle 打包、显式服务器上传、服务器个人目录前置检查及完整操作说明。个人代码目录约定为 `/home/aslam/yuexin/IJCAI`，实验输出仍按项目纪律写入 `/home/aslam/c3/outputs_ijcai2027/yuexin`。
- 新增 `baselines/tests/test_policy_adapter.py`，覆盖 Semantic Set 参数、MAPPO 与 MAPPO+BC 边界、教师数据门禁、Suite 盲测门禁、正式实验冻结门禁和 manifest 哈希稳定性。

### 涉及文件

- `baselines/policy_adapter.py`
- `baselines/run_yuexin_experiment.py`
- `baselines/run_yuexin_semanticset_smoke.sh`
- `baselines/tests/test_policy_adapter.py`
- `tools/yuexin/package_server_bundle.sh`
- `tools/yuexin/upload_server_bundle.sh`
- `tools/yuexin/server_preflight.sh`
- `tools/yuexin/README.md`

### 验证结果

- `python3 -m unittest baselines.tests.test_policy_adapter -v`：6 项通过。
- 使用 `/tmp/yuexin_pycache_20261208` 作为字节码缓存后，3 个新增 Python 文件 `compileall` 通过。
- 4 个 shell 入口 `bash -n` 通过；`git diff --check` 通过。
- `dreamerv3_graph` Dev 2k `plan` 成功生成，确认 `semantic_set + semantic_action_v2`、GPU0 learner/GPU1 workers、固定输出命名均来自本地代码。
- `lift_nsr` 在当前未冻结状态下按预期拒绝生成烟测命令；未连接服务器，未启动 Habitat 或训练。

### 产物

- 本轮只产生代码与测试，没有生成模型、数据集或大型二进制产物。

### 失败项

- 首次 `compileall` 因 macOS 默认字节码缓存目录无写权限失败；改为 `/tmp/yuexin_pycache_20261208` 后通过，代码本身无语法错误。
- 文档附件位于微信临时目录，完成解析后原路径被客户端回收；已使用解析出的文本完成职责与门禁对齐，未将附件复制进仓库。

### 仍待完成

- 用户在服务器端核验 bundle 后克隆到个人目录，运行 `server_preflight.sh`，再先 `plan`、后显式 `run` 第一轮 Dev 2k 烟测。
- Priority、MAPPO+BC、M2-BlackBox、LIFT-NSR 仍需对应负责人/冻结版本提供真实实现后才能解锁；Suite-A/B 在正式移交前不得开封。
