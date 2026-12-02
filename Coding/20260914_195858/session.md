# Coding 会话 20260914_195858

- 开始时间：2026-09-14 19:58:58 CST
- 工作说明：排查 20k checkpoint 策略效果与模型指标不一致原因并形成分析文档
- 仓库：/home/jj/C--Explore
- 分支：iclr-2027
- 基线提交：30aa679270271b124b485a6c7c7191205aee6655

## 结果

已完成 20k 效果与开环指标不一致的根因排查，分析文档为 `docs/CHECKPOINT_EFFECT_DIAGNOSIS_20260914.md`。正式训练继续维持暂停；未改动其不可变 release、checkpoint、Replay 或用户已有修改的 `docs/PROJECT_HANDOFF.md`。

- 读取冻结评分、同平台 CPU 贪心和优先基线的真实 `transitions.jsonl`、`skill_receipts.jsonl`、`segment_rewards.jsonl`，新增只读汇总脚本 `trace_effects.py`。15k/20k 电梯轨迹均呼梯成功但未选层；20k 公寓任务通过轮式 `ASSIGN_STATIC` 完成，15k 两版缺此动作。基线在声明 0→1→2 的任务中实际 0→2→1 仍被判成功，代码中规划桥固定 `precedence_ready=True`，环境完成判定未检查顺序。
- 对 20k 电梯回合在隔离目录增加已交付候选的审计并重放。新增 `graph_scorer/scripts/evaluate_c3_policy.py` 的 `candidate_audit` 只记录观察到的合法 PRESS/CALL/SELECT plan slot，不改变选策或训练。Slurm `622093` 于 ACD1-63 完成，退出码 0，3 分 19 秒；64 个动作与之前20k CPU 贪心回合逐一相同，首帧观测哈希相同。呼梯后 SELECT 在第 13、15、16、23、30、31、41、44、51、52、54 段合法出现共11次，Actor贪心一次未选，仍只覆盖首层并于64段超时。输出 `/data/user/leviccdong/c3_dreamer/diagnostics/checkpoint_effect_20260914/20k_elevator_cpu_greedy/`，`actions.jsonl` SHA256 `a479058aa2fca1570184917d25ddb205a22174d844ee68cfe8e27183182b6d47`；重放脚本 `audit_20k_elevator.slurm` 已留存。
- 合计正式最初运行和14k→20k续训日志共19,573个高层技能段，只有11次真实电梯跨层且全部来自同一两层资产；三层留出资产被训练 spec 排除。20k h20图掩码F1为0.744、合法候选F1为0.942，但有效设施节点5个全错、奖励MAE为1.675；额外256次离线更新更不能从结构F1推断闭环有效。记录了目标楼层未直接编码到候选动作、想象时用预测合法性、抓放端点失败等机制及其尚未证明的因果界限。

验证：本地冻结 episode 的候选分类与基线 SELECT 回执一致；真实 Slurm 重放完成并校验输入检查点/冻结集/Agent源码哈希；汇总脚本对四份完整闭环输出正常；`python3 -m py_compile`、`bash -n` 和 `git diff --check` 通过。未执行新训练或修改正式输出。
