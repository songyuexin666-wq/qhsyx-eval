# Coding 会话 20260917_031744

- 开始时间：2026-09-17 03:17:44 CST
- 工作说明：实现教师动作行为克隆损失、Replay来源标记和训练入口
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：2a0e3366fdf97dbfe52f6d2a49310dce33327e0f

## 结果

已完成教师动作 BC 的模型损失、Replay 来源迁移、训练审计、冻结开环兼容、便携短跑入口和文档；未启动新的正式训练。

### Actor 教师监督

- `c3_dreamerv3_graph_agent.py` 增加 `agent.teacher_bc_scale`，默认 0；仅在权重大于 0 时把标量布尔 `teacher_mask` 加入 Replay extra space，不进入环境观测、GraphEncoder 或 70 维 ABI。
- BC 目标取当前同一 Replay 行的 `plan[t]`，在真实后验特征上计算 masked cross entropy，并使用当前行 `candidatevalid[t]` 排除非法槽位；不把 Dreamer 内部已移位的 `prevact` 错当监督标签。
- 终止/填充行和非法教师标签不参与梯度；没有教师行时 BC loss 与梯度均为 0。后验特征已 `stop_gradient`，BC 项只训练现有 policy head，不引入新参数。
- 输出 `bc/loss`、`bc/teacher_count`、`bc/accuracy`、`bc/valid_teacher_fraction` 四项指标。

### Replay 来源迁移

- `prepare_c3_crossfloor_replay.py --teacher-bc-scale > 0` 创建隔离 fork，不修改源运行目录；源 Replay 行统一重写为 `teacher_mask=false`，经轨迹审计的教师 NPZ 行写为 `true`。
- 拒绝把已经混合且来源不可判定的 Replay 当作 BC 源；检查 chunk `stepid`、字段与形状、`obs_t/plan_t/candidatevalid_t` 对齐以及终止/填充行；训练启动时再次逐 chunk 验证教师动作确实可执行。
- `fork_origin.json` 升级为可审计 schema，记录普通/教师/终止行数量和 Replay、checkpoint 哈希；权重为 0 时保留原有非 BC 行为。

### 训练入口与验收集成

- `train_c3_dreamerv3_official.py` 增加显式 BC 权重、最低教师行/更新审计、Replay schema 启动审计、在线行 `teacher_mask=False`、逐更新指标与最终汇总；缺少来源标记、没有教师行、非法教师动作或累计采样不足时失败。
- 默认 BC 权重为 0，且不向旧 `config.yaml` 或 `integration.json` 写入新字段，旧训练续跑合同保持兼容；启用 BC 后配置变化由原有 resume 校验拒绝。
- `evaluate_c3_world_model.py` 为 BC checkpoint 的冻结开环 report 注入全 False 的训练侧 mask，不改变冻结观测。
- 新增硬件中立的 `deploy/dreamer/run_teacher_bc_short.sh`；它从 fork 配置恢复 batch、想象长度、Replay、train ratio、seed 与 worker 数，显卡放置可按机器覆盖。

### 验证

- 本地完整测试：`102 passed, 1 skipped`；跳过项是本机缺少 JAX learner 运行时。
- 完整 learner 环境数值检查：BC loss 为 `0.69314718`，教师梯度非零，无教师行时梯度为零。
- 用 7k 历史 checkpoint `20260916T132925F856932` 验证启用 BC 后可以原样恢复；优化器仍报告 42,325,665 个参数，证明没有新增可训练模块，`teacher_mask` 只存在于 extra space。
- Python 语法、Bash 语法与 `git diff --check` 均通过。
- 用伪 learner 执行短跑 launcher，确认九项保存配置均被准确传给训练入口。
- README 已补充 Replay 重建、单/双 GPU 便携短跑命令、BC 指标与验收说明，并明确当前尚无 BC 训练结果。

### 外部诊断产物

- 完整 learner 环境测试代码：`/data/user/leviccdong/c3_dreamer/diagnostics/teacher_bc_code_test_20260917/c3_dreamerv3_graph_agent.py`
