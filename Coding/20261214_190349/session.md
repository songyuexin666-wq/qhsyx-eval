# Coding 会话 20261214_190349

- 开始时间：2026-12-14 19:03:50 CST
- 工作说明：整合新版 main 与教师训练验证
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：1d3fe7ad7dc2c79d39c7838c56a4d793c0ea40e1

## 结果

- 旧 main、原始个人副本、早期 ZIP 与上传备份按要求移至废纸篓。个人分支以 b1acc83 合入本地 main 38d3af1，团队工作区未改动。
- baselines 的 policy_adapter、study、run_yuexin_experiment 与 run_c2_teacher_dev.sh 接通 M4a 六组 Dev 消融和教师最低样本门禁，补充 KB 字段与文件校验。STEP_C2.md 记录使用方式。
- c3_semantic_teacher.py 过滤低价值软目标，train_c3_dreamerv3_official.py 记录退火前实际教师贡献，profile_c3_replay_compression.py 兼容 macOS。新增 test_c2_dev 与 test_yuexin_c2 回归。
- 修复初测 /proc 不可用和候选维广播问题。最终本地 CPU 229 通过，1 跳过（缺指定 Task 5 rows.npz），日志 /private/tmp/c2_final190349.log。六组训练与评估 plan、Dreamer 锁校验通过。待服务器 Dev 预检、训练及 cups 配对评估，未推送、未访问服务器或封存集。
