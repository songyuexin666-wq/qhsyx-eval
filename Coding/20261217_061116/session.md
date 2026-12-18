# Coding 会话 20261217_061116

- 开始时间：2026-12-17 06:11:16 GMT（北京时间 14:11 左右，手工沿用 start_session.sh 目录）
- 工作说明：R1-only smoke and personal branch upload
- 仓库：C:/huancun/RSI-Dreamer-main/IJCAI-r1-upload
- 分支：feat/ruihong-r1-only（推送目标 origin/feat/ruihong-lift-nsr）
- 基线提交：6540293（main）+ R1-only 0543c68

## 主要变更
- 以 main @ 6540293 为基线，仅包含 R1-only 环境修复提交 `0543c68`：
  - `graph_scorer/scripts/c3_dreamerv3_habitat_env.py`
  - `_MAX_INTERACTION_DETOURS` 4 -> 12；
  - 阻塞采样落入起始栅格时改为沿运动方向封锁前方 1 个交付栅格，避免堵死 A* 起点。
- 本提交仅追加本 session.md 记录；不包含 R2 `c3_discovery_head.py`。

## 验证结果（针对 0543c68 精确源码，服务器会话 Coding/20261217_141121）
- `test_dreamerv3_environment.py`：68 passed。
- `test_r1_detour.py`（本地回归脚本）：2 passed。
- `test_c3_collection_policy.py`：2 passed。
- 源码 md5 核对：`graph_scorer/scripts/c3_dreamerv3_habitat_env.py` = `2d72fcc97b3cfbaa5d2b24f96d4a1f72`，与已验证的服务器源码一致。
- 覆盖：环境净空/绕行回归、collection policy 导入与策略烟测。
- 未覆盖：本次上传烟测未重跑完整 Habitat 多场景闭环和 Suite-A/B（这些不在 R1-only 改动范围内；R1 独立门复采与 AP/Brier 已在其他会话记录）。

## 产物/推送
- 目标仓库：https://github.com/13825776683/IJCAI.git
- 个人分支：refs/heads/feat/ruihong-lift-nsr
- 推送前远端状态：main = 6540293，feat/ruihong-lift-nsr = 0032c72（0032c72 为 main 祖先，可快进）。
- 推送内容：main @ 6540293 + R1-only 0543c68 + 本 session.md 提交。
- 未推送 main、未修改其他同学分支、未推送 R2 分支提交。

## 失败项/待完成
- 等待玥鑫 D1 对比确认后再按团队流程合入 main（本地不自动修改 main）。
