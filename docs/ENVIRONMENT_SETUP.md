# C³-Explore 训练环境迁移

## 为什么是两个环境

正式 H100 训练使用两个独立解释器：DreamerV3/JAX learner 使用 Python 3.11，Habitat worker 使用 Python 3.10。两者通过进程管道交换固定张量，不共享 Python 包。这样保留已经验收的 JAX 0.4.33、CUDA 12.4、NumPy 1.26 和 Habitat-Sim 0.3.3 组合，也避免 Habitat 当前声明的 NumPy 2 依赖改写 70 维 Replay/checkpoint 运行时。

根目录的 `environment_dreamerv3.yaml` 是学习器环境；`environment_habitat.yaml` 是仿真worker环境。一键脚本会同时创建二者，并从固定提交构建headless、带Bullet的Habitat-Sim。

## 一键安装

要求：Linux x86-64、Conda/Mamba/Micromamba、Git、支持CUDA 12的NVIDIA驱动，以及足够的编译内存和磁盘。数据集、NavMesh、Replay和checkpoint不包含在环境文件中，需要单独复制并在worker spec中填写路径。

```bash
git clone -b iclr-2027 https://github.com/jiajuns/C--Explore.git
cd C--Explore
bash deploy/dreamer/create_conda_environments.sh
```

默认创建：

- `c3-dreamer`：Python 3.11.15、JAX/JAXLIB 0.4.33、CUDA 12.4运行库及Dreamer依赖；
- `c3-habitat`：Python 3.10.20、PyTorch 2.1.2、NumPy 1.26.4及固定Habitat-Sim提交；
- learner环境中的 `.pth` 文件会指向当前仓库的Graph Agent和vendored DreamerV3；
- Habitat worker会以editable方式安装当前仓库的`graph_scorer`。

已有同名环境时脚本会停止，避免静默覆盖。如果要自定义名称或Conda命令，可以设置：

```bash
C3_CONDA_COMMAND=/path/to/micromamba \
C3_LEARNER_ENV_NAME=my-c3-learner \
C3_HABITAT_ENV_NAME=my-c3-worker \
bash deploy/dreamer/create_conda_environments.sh
```

运行时必须保留相同的环境名变量。激活learner后可验证入口：

```bash
conda activate c3-dreamer
python graph_scorer/scripts/train_c3_dreamerv3_official.py --help
deploy/dreamer/habitat_python_conda.sh \
  graph_scorer/scripts/c3_dreamerv3_worker.py --help
```

训练命令中使用：

```text
--upstream third_party/dreamerv3
--worker-python deploy/dreamer/habitat_python_conda.sh
```

## 固定版本与边界

- DreamerV3源码由 `deploy/dreamer/upstream_source.lock.json` 校验，提交为 `e3f02248693a79dc8b0ebd62c93683888ddaccfe`；
- Habitat-Sim固定为 `24dfda7a746037f7b6b63730a02e3d05a688fff0`；
- JAX与CUDA Python包版本与7k H100训练环境一致；
- Habitat使用CPU版PyTorch，因为当前图构建只需要Torch张量，仿真渲染仍由Habitat EGL使用GPU；
- H100集群曾因系统glibc较旧使用显式动态加载器包装；普通Ubuntu 22.04及更新系统不需要该包装。如果系统glibc低于2.35，应升级系统或使用容器，而不应复制集群专用绝对路径。
