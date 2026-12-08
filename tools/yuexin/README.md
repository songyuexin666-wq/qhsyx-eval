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

## 5. 当前方法边界

运行以下命令查看机器可读状态：

```bash
/home/aslam/anaconda3/envs/c3-dreamer/bin/python \
  baselines/run_yuexin_experiment.py list
```

- 当前可做 Dev 烟测：`ppo`、`mappo_legacy`、`modelfree_legacy`、
  `dreamerv3_graph`。
- `ppo_bc_same_teacher` 仍是固定 64×64 的 pilot，必须显式提供 `--teacher`，
  不能作为正式主表结果。
- `priority`、`mappo_bc`、`m2_blackbox`、`lift_nsr` 当前 fail-closed。
- 所有 `formal` 请求在 Gate 1 冻结与 Suite-A/B 正式移交前均拒绝执行；不能用
  Dev 烟测结果替代 3-seed 正式实验。

