# Coding 会话 20260915_045940

- 开始时间：2026-09-15 04:59:40 CST
- 工作说明：核对并启动逐层电梯版本正式训练
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：c2b4ca5d7a6417fa7bb970bbe6d7f11978c96973

## 结果

已提交新版 70 维相对楼层动作 ABI 的阶段式正式训练任务链；任务按 `afterok` 串行依赖，前置环节失败时不会启动后续训练。训练目标先到 5,000 环境步，每 1,000 步保存检查点，不自动扩展到 100,000 步。

- 源码版本：`8ec28ed`，HPC 不可变 release `/data/user/leviccdong/c3_dreamer/releases/iclr_8ec28ed_relative_elevator`；短程 Habitat/JAX 参数更新验证见上一会话 `Coding/20260915_025626/session.md`。
- 新训练规范：`deploy/dreamer/iclr_8ec28ed_relative_train.json`，HPC 同名文件 SHA-256 `c81e0de07ff3c4ed923b128586f050e2c020c0affbd3fff4a519948c832ea3be`。45 个训练场景包含三层电梯和 0→1→2→1→0 变体；每集上限 96 段。
- 新冻结规范：`deploy/dreamer/iclr_8ec28ed_relative_frozen.json`，HPC 同名文件 SHA-256 `ed49ca81034eb9cb04f39987b789976bf29922bb7462bf324b0d0d2bb727d5c8`。两层电梯和另四个场景独立留出，10 集、两个电梯变体；冻结数据采集目录 `/data/user/leviccdong/c3_dreamer/evaluations/iclr_8ec28ed_relative_frozen`。
- 新 Slurm 脚本：`deploy/dreamer/iclr_8ec28ed_relative_train.slurm` 和 `deploy/dreamer/iclr_8ec28ed_relative_score.slurm`，已同步 HPC `/data/user/leviccdong/c3_dreamer/specs/`，SHA-256 分别为 `1adeb47e54d53e15a3c7ab00221fffc43736a6cf7fdf5ec799d2b92bc23c6097` 和 `0971718d258a516af79fc30f9147d463e02fb73a06e439d3e2db75647b948227`。
- 任务链：冻结采集 `623159` → 2,048 步资格训练 `623167` → 完整冻结开环评估 `623168` → 续训到 5,000 步 `623169` → 再评估 `623170`。训练为 3 GPU（JAX 1、Habitat 2），batch 8×32、想象 15 步、train_ratio 8、预填充 1,024 步、随机种子 20260915，使用经短训练验证的非确定性 GPU scatter；每一训练阶段至少要求新增 20 次更新且做参数更新、无效动作及轨迹多样性检查。
- 训练输出：`/data/user/leviccdong/c3_dreamer/runs/iclr_8ec28ed_relative_stage5k`。资格训练结果会复制为 `qualification_2048_result.json`；冻结评估输出分别为 `/data/user/leviccdong/c3_dreamer/evaluations/iclr_8ec28ed_relative_qual2048` 与 `..._stage5000`。
- 验证：两个 Slurm 脚本通过 `bash -n`；本地与 HPC 脚本 SHA-256 一致；`scontrol` 核对全部四个依赖、训练 3 GPU/12 CPU/2 天上限、评分 1 GPU/4 CPU/4 小时上限；冻结集样本采集中的图观测形状与新接口一致。阶段结果和训练效果仍待任务实际完成，不能据已提交的任务宣称收敛。
- 当前状态：冻结采集 `623159` 已完成，10 个数据文件与清单哈希校验通过，冻结清单 SHA-256 `78d53a1ccd494b25b6bc067814cf420acad672201e6f6a909d296c97ef1ca202`；两层电梯的 `all_floors_1`、`all_floors_1_0` 均在冻结集中。资格训练 `623167` 已开始运行，后续任务仍待依赖满足。
