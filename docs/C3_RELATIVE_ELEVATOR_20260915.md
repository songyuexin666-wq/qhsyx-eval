# 电梯逐层动作设计与验证（2026-09-15）

用户指定的语义是：一次 `PRESS` 只使电梯移动一层。三层场景完整往返必须是 `0→1→2→1→0`，不能用一次 SELECT 从 0 跳到 2，也不能从 2 跳到 0。楼层 0、1、2 分别对应一、二、三楼。

## 执行约束

- SELECT 目标配置只接受 `floor_step: +1`（上行）或 `floor_step: -1`（下行），拒绝旧的绝对 `destination_floor` 配置。
- 按键执行时从设施**当前楼层**计算 `arrival_floor = current_floor + floor_step`，检查新楼层在范围内；设施、乘客以及 Habitat 中三台机器人均只转移这一层。
- 上行按钮到顶层、下行按钮到底层时不可执行。原有开门、同层、登梯人数、覆盖率和任务前驱约束继续生效。
- `destination_floor` 仍是电梯设施的**已选状态**，在尚未按键时为 -1；它不再表示按钮动作。按钮的公开动作语义是 `select_floor_step`。

## 任务与观测

三层场景保留 `0→1→2` 的上行任务，往返任务改为 `0→1→2→1→0`。每次上行/下行有独立的 TaskIR 任务和前驱边；返程到已经巡检过的楼层无需重复完成同一个定位任务。呼叫和方向按钮标签包含出发楼层及方向，让同一任务说明中的每个语义查询有唯一文本出处。

图节点从 69 维变成 70 维：最后两位分别是 `上行`、`下行` 的 one-hot 标志。非 SELECT 目标两位均为 0。候选动作语义由图节点构建，因此策略可以区分同一楼层的上行与下行。JAX 编码器、图解码损失和开环方向准确率指标同步使用 70 维 ABI。旧 69 维 checkpoint 和 replay 不可直接续训；应以新版本重新建模、采集和训练，并保留旧结果作为历史对照。

## 验证

- 本地 `graph_scorer/tests`：88 项通过，含四次按键的 `0→1→2→1→0`、旧绝对目的层配置拒绝、方向节点和候选语义区分、三层 TaskIR 查询编译及前驱链。
- 真实 Habitat 回放（Slurm `622975`）：观察驱动优先策略在 62 段内完成 `0→1→2→1→0`，四条跨层回执均相差一层，`task_complete=true`、`task_order_valid=true`。产物：`/data/user/leviccdong/c3_dreamer/diagnostics/relative_elevator_20260915/real_probe_2/relative_elevator.json`。
- 独立物理转移检查（Slurm `622984`）：在 Habitat 中直接设置导航宏端点后，四次 CALL/SELECT 均使三台机器人落在相邻楼层，最终回到 0 层。此项跳过了导航，不能单独证明闭环策略成功；产物为同一诊断目录的 `physics_probe/physics.json`。
- JAX CPU 编码器检查：70 维方向位产生非零输出变化和输入梯度；69 维旧观测在编码器入口被拒绝。产物为同一诊断目录的 `jax_direction_gradient.json`。
- H100 短训：独立只读 release `/data/user/leviccdong/c3_dreamer/releases/iclr_8ec28ed_relative_elevator` 从新 ABI 初始化 42,325,665 参数。16 段截断回合的首 40 段只有 1 次训练调用且图编码器参数未变，资格门禁正确拒绝；从该检查点续到 80 段后新增 5 次更新，`gnn_parameter_update_l2=0.0020725`、`max_imag_invalid_action_rate=0`，Slurm `623056` 成功结束。正式任务回合上限仍为 64；16 段仅用于触发短训 replay。训练产物：`/data/user/leviccdong/c3_dreamer/runs/iclr_8ec28ed_relative_qual40_h16/result.json`。

62 段回放验证了这一条场景和固定优先策略；80 段短训只验证参数能更新，均不代表新模型已经收敛或在多随机种子下达到相同完成率。
