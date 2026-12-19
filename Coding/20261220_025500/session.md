# Coding 会话 20261220_025500

- 开始时间：2026-12-20 02:55:00 CST
- 工作说明：统一 D1 冻结候选复评、重复计时、验收汇总与实验计划
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：61c620d5b8a6d8b0814a6a49b627cbe5f2ff891a

## 结果

- baselines/d1_candidate.py、d1_fixed.py、d1_final.py、inference_profiles.py、run_d1_dev.sh 和 evaluate_c3_policy.py 接入多轮复评，复用已验证的 D1 10k 权重。H3 搜索和打包对照、H0 打包及可选采样、原生 Graph 分列。增加初态、动作、改选、回执、技能顺序、训练及延迟核查，支持断点续跑。
- study.py、study_reports.py、policy_adapter.py、formal_protocol.py、run_yuexin_experiment.py、train_c3_dreamerv3_official.py 增加可选签收配置，区分无教师原生 Graph 和 no_feas。训练入口仅复用原有模型选项，未改模型、执行器和默认训练逻辑。
- STEP_D1.md、STEP_E_F.md 与现有两份测试更新。服务器预期产物在 D1_DIR/candidate，含 plan.json、study_draft.json、review.json、review.md。
- Shell 语法、命令行与差异检查通过。一次合并回归有 3 个 Git 子进程触发本机 OpenMP 共享内存错误，按进程隔离重跑 2+52+126 共 180 项通过。日志 /private/tmp/{final,d1-candidate-cli,study,d1-models}-025500.log。
- 本地模拟流程已验证中断、续跑和篡改拦截。待服务器完成 GPU 复评、核验历史 v1、三种子与 MAPPO 口径。未训练、未读取封存套件、未签发冻结标签。
