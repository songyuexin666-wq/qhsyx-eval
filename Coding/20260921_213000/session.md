# Coding 会话 20260921_213000

- 修改时间：2026-09-21 21:30:00 Asia/Shanghai
- 说明：本机（aslam@TITAN RTX）三项修复/新增向官方 main（4196f48）的整合提交；另见 `Coding/CODE_UPDATE_20260921.md` 与 `Coding/20260920_174831/session.md`。

## 变更

- `graph_scorer/scripts/train_c3_dreamerv3_official.py`：修复 BC 关闭（λ=0）+ 含 `teacher_mask` 的混合 schema Replay 时训练更新键集断言崩溃。`update()` 中将采样批次过滤到 `agent.spaces ∪ {seed}`；BC 开启路径零行为差异。该崩溃会命中"Teacher Replay Only / No Teacher"消融条件，属于必修项。
- `graph_scorer/scripts/c3_dreamerv3_habitat_env.py`：新增 `interaction_clearance_m`（默认 `None` = 原行为 `radius−0.01`，零差异），交互接近路径两处净空检查改用该阈值；修复台面/柜体目标在"烘焙 navmesh 侵蚀 + 二次净空"下不可达导致的 PLACE/PICK 大量失败（训练采样 PLACE 成功率 4–7%）。spawn 处净空检查不在本改动范围。
- `graph_scorer/graph_scorer/c3/world_model/raw_graph.py` + `c3_dreamerv3_habitat_env.py`（make_env 透传）：新增 `memory_ablation` 消融开关（默认 `False` 且与基线逐字节一致）；开启时 history 节点与 traversed-topology（BFS）段特征/mask 置零、相关边剔除，形状/dtype/容量不变，可直接加载既有 checkpoint。
- 文档：`Coding/CODE_UPDATE_20260921.md`、本会话与 `Coding/20260920_174831`、`Coding/20260921_135934`（含验证脚本）、`本机迁移与使用说明.md`。

## 验证

- `py_compile` 三个改动文件：通过。
- 本机六条训练分支在改动前版本上运行的实测：BC-off 修复后 λ=0 臂 updates 正常递增；`interaction_clearance_m=0.05` 规则教师采集 12 回合 PICK 6/6 + PLACE 6/6 全成功（原语义 PICK 4/42）；`memory_ablation` 开关关闭零差异（9 键逐字节）、开启语义正确、18 项现有测试通过。
- 整合方式：worktree 于 4196f48 之上重放三项改动，未触碰主工作区（在跑训练不受影响）。
