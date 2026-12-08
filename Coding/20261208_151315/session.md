# Coding 会话 20261208_151315

- 开始时间：2026-12-08 15:13:15 CST
- 工作说明：玥鑫：基于最新 main 建立独立基线与实验工作区
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：main
- 基线提交：39935f4f071026664ea2d1143b267c487d48662c

## 结果

- 从最新本地 `main@39935f4f0710` 建立独立工作区，并创建 `feat/yuexin-baselines-eval` 分支。
- 迁入旧玥鑫分支的 4 个基线入口，形成提交 `c4df12b`：PPO、MAPPO、model-free 和 GraphGRU PPO+BC Pilot。
- 新增 `baselines/run_yuexin_semanticset_smoke.sh`，只允许将第一轮训练烟测写入 `/home/aslam/c3/outputs_ijcai2027/yuexin/smoke/`，运行命名包含 owner、phase、method、suite、seed、Git SHA 和北京时间。
- 启动脚本使用最新 `semantic_set + semantic_action_v2` 合同，固定 GPU0 learner、GPU1 Habitat workers，执行双卡、150 GiB 磁盘、输入路径和输出目录复用门禁；使用旧冻结集仅作为 Dev，不接触 Suite-A/B。

## 验证

- 目标 M1/M2 契约、训练入口和 4 个基线脚本通过 `compileall` 语法检查。
- M2 契约模块可导入，当前 schema 为 `entity_skill_feasibility_v2`，通道为 `reachable/interactable/task_ready`。
- 启动脚本通过 `bash -n` 与 `git diff --check`。
- 本机系统 Python 未安装 JAX 和 pytest，无法在本机运行基线 `--help` 或项目回归；真实 JAX/Habitat 训练烟测必须在服务器指定环境执行。

## 产物

- `baselines/run_yuexin_semanticset_smoke.sh`
- 真实运行产物预定目录：`/home/aslam/c3/outputs_ijcai2027/yuexin/smoke/<run_id>/`

## 待完成

- 在服务器运行启动脚本，核验至少 20 次 learner 更新、无 NaN/Inf、checkpoint 可读、GPU 分配和磁盘红线。
- 烟测通过后再开始 Priority、PPO+Same-Teacher BC、MAPPO+BC 的单 seed 标定；Suite-A/B 保持封存。
