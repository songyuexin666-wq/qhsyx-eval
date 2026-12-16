# Coding 会话 20261215_021407

- 开始时间：2026-12-15 02:14:07 GMT
- 工作说明：C1 migration and release
- 仓库：C:/Users/sunruihong/.codex/worktrees/ruihong-c1-1215/IJCAI-main
- 分支：feat/ruihong-lift-nsr
- 基线提交：02883a3cb5d97865cc85bbafa0c0b4b51a630e95

## 结果

基线 02883a3，远端 main 38d3af1。仅发布 C1 选定配置。graph_scorer/scripts 内 c3_condition_effect、c3_condition_carry、c3_dreamerv3_graph_agent 实现状态转移、hold_move 任务保持、all_hold 空间保持，train_c3_dreamerv3_official 用 --nsr-policy-transition 启用，c3_nsr_evaluation 记录依赖。保留默认关闭。未纳入额外记忆、路线先验及普通导航实验。
前期同一冻结模型 24 回合 Dev 的 H5/H10/H15 可交互转真 AP 0.936/0.955/0.982。可达转真正例各 1，不能据此确认泛化。此为选型依据。
最终五文件在 aslam Coding/20261215_084259 临时目录 CPU 烟测 43 项通过，覆盖状态掩码与转移、损失、训练参数、条件预测头、评测契约、KB 和交付集成。git diff --cached --check 通过。早期全量迁移尝试有依赖、旧 Replay 压缩接口和缺少 schema 问题，最终范围未修改 Replay，未重跑全套、重训或在线长段评测。仅提交功能与本记录。
