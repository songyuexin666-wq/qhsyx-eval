# Coding 会话 20261215_105150

- 开始时间：2026-12-15 10:51:50 GMT
- 工作说明：C1 candidate release
- 仓库：C:/Users/sunruihong/.codex/worktrees/ruihong-c1-1215/IJCAI-main
- 分支：feat/ruihong-lift-nsr
- 基线提交：7e09ab64554db62e84320f57bff03c30f7b3f5eb

## 结果

- C1 候选发布基线为个人分支 7e09ab6。待上传功能树为 b17ba90a38ab3b0ace8d55fa361f6d98fd021348。
- 提交包含联合动作、未见目标表示、区域追踪、事件概率一致性、可达性与失败记忆校准，以及训练入口参数。已有底层改动与本地验证脚本保留在原处。
- 最终功能树版本烟测通过。aslam 从 Git 暂存树导出代码并执行 56 项 Dreamer CPU 回归，覆盖状态与事件概率、失败重试、联合动作、未见目标、校准及评测契约。Windows 7 项数值与联合动作测试通过。aslam 记录在 /home/aslam/sunrh/lift-v2/Coding/20261215_185348/session.md。
- 定向组 44 回合、3 种子，严格开环 H1/H5 三通道解锁 AP 与 Brier 均超过两条基线。未覆盖 main 双环境全量、GPU 端到端重跑及独立新场景泛化。正式验收待主干验证。
- 已核对 GitHub 13825776683/IJCAI 的 feat/ruihong-lift-nsr 为 7e09ab6，main 为 0ff574b。目标为个人分支。
