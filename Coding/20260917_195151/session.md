# Coding 会话 20260917_195151

- 开始时间：2026-09-17 19:51:51 CST
- 工作说明：迁移环境搭建与数据下载、采集训练验证
- 仓库：/home/aslam/RSI-Dreamer
- 分支：main
- 基线提交：ba2763d（导入源码快照；GitHub 远端 GodYYDS0417/RSI-Dreamer 尚不存在，remote 已配置待 push）

## 进展

### 已完成

1. **代码获取**：`github.com/GodYYDS0417/RSI-Dreamer` 经匿名/Token/SSH 多种方式确认不存在（404/403），GitHub 全站搜索无同名仓库。改用用户提供的 `~/Downloads/RSI-Dreamer-main.zip`（C³-Explore iclr-2027 分支快照）解压到 `~/RSI-Dreamer`，git init 并配置 remote `git@github.com:GodYYDS0417/RSI-Dreamer.git`。
2. **数据包**：`hf-mirror.com` 下载 `sunjiajun1/C3-Explore-Data` 的 `c3-explore-data-v1.tar.zst`（1.1GB），sha256 校验通过，全量 `SHA256SUMS` 校验通过。`configure_paths.py` 已生成 `runtime/`（train_spec.json、evaluation_spec.json、frozen_evaluation 10 回合）。位置：`/home/aslam/c3/data/c3-explore-data-v1`。
3. **checkpoint 包**：`sunjiajun1/C3-Explore-Checkpoint` 的 `c3-explore-resume-6000-20260917.tar.zst`（560MB），sha256 校验通过，解压到 `/home/aslam/c3/outputs/c3-explore-resume-6000-20260917`（ckpt 20260917T065425F998214 + 174 个 replay 分块 + config.yaml + integration.json）。
4. **resume 数据根软链**：数据根下建 `training_scenes_50 -> runtime/full_scene_pool`、`ReplicaCAD_dataset -> runtime/ReplicaCAD_dataset`，满足 `relocate_c3_resume.py` 的路径检查。

### 进行中的事项

5. **conda 环境**：`deploy/dreamer/create_conda_environments.sh` 创建 `c3-dreamer`（Python 3.11.15 + JAX 0.4.33/CUDA 12.4）与 `c3-habitat`（Python 3.10.20 + torch 2.1.2 CPU + Habitat-Sim 固定提交 24dfda7a）。注意：本机 `mamba` 命令是同名非包管理工具，脚本须以 `C3_CONDA_COMMAND=conda` 运行；pypi.org 直连仅 ~67KB/s，pip 须走 tuna 镜像（`PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple`，实测 >6MB/s）。

### 待完成

- 冒烟训练 2k steps（README 验收配置，进行中）
- （可选）6k checkpoint 续训验证恢复链路
- session.md 收尾提交

## 本机适配记录（重要）

1. `mamba` 陷阱：本机 `~/anaconda3/bin/mamba` 是同名非包管理工具，`create_conda_environments.sh` 与 `habitat_python_conda.sh` 会优先选它。处理：运行脚本时设 `C3_CONDA_COMMAND=conda`。
2. pypi.org 直连仅 ~67KB/s：pip 走 `PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple`（实测 40-60MB/s）。
3. GitHub 连接偶发超时：habitat-sim 改用本地克隆（含 `--recursive` 子模块）后 `pip install /home/aslam/c3/habitat-sim-src`。
4. conda 环境激活失效：用户 shell 的 PATH 含字面量 `~/anaconda3/bin`（bashrc 未展开），导致 `conda activate`/`conda run` 仍用 base 的 python3.12。处理：运行前 `export PATH=$(echo "$PATH" | sed 's|~/|/home/aslam/|g')` 展开波浪号。
5. GLIBCXX_3.4.29 缺失：系统 gcc9 libstdc++ 太旧，ROS/CUDA 带入的 `LD_LIBRARY_PATH` 又遮蔽 conda 库。处理：worker/训练 shell 前置 `/home/aslam/anaconda3/envs/c3-habitat/lib`。
6. `conda run` 还会破坏 worker 的 pass_fds 管道（OSError EINVAL）：弃用 `deploy/dreamer/habitat_python_conda.sh`，改用直连 wrapper `/home/aslam/c3/bin/c3-habitat-python`（exec env python + 自带 LD_LIBRARY_PATH），作为 `--worker-python` 传入。

## 产物位置

- 代码：`/home/aslam/RSI-Dreamer`（git init，remote=git@github.com:GodYYDS0417/RSI-Dreamer.git，基线提交 ba2763d）
- 数据：`/home/aslam/c3/data/c3-explore-data-v1`（tar 包 + 解压 + runtime/；根下软链 training_scenes_50、ReplicaCAD_dataset 供 relocate 脚本检查）
- checkpoint 包：`/home/aslam/c3/outputs/c3-explore-resume-6000-20260917`
- 采集验证产物：`/home/aslam/c3/outputs/collect_verify`（2 回合 NPZ + receipts + manifest）
- 冒烟训练：`/home/aslam/c3/outputs/c3_smoke_2k`（进行中）
- habitat-sim 源码树：`/home/aslam/c3/habitat-sim-src`（commit 24dfda7a）

## 环境备注

- 机器：2× TITAN RTX 24GB（驱动 535.216.03，EGL 驱动齐全可 headless 渲染），125GB RAM，64 核，磁盘余量 ~247GB；glibc 2.31（Ubuntu 20.04）。
- GPU 0/1 各有用户自建的 Qwen3.5-9B 服务（PID 386028，端口 8011，已运行 19 天，各占 10-13GB）——未动，训练需避开其显存。
- huggingface.co 不可达，一律走 `hf-mirror.com`。
