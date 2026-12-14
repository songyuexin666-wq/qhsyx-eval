# Coding 会话 20261214_162150

- 开始时间：2026-12-14 16:21:50 CST
- 工作说明：Step B 修复同层同坐标正负零节点的观测排序，覆盖后继选择
- 仓库：/home/aslam/workspaces/yingqi-ijcai2027-20261207/step-b-topology-zero
- 分支：feat/yingqi-nsr-infra
- 基线提交：b8e51280668fd53ca43132a7bdb34d870f38522f

## 结果

- 仅调整 graph_scorer/graph_scorer/c3/world_state/traversed_topology.py 的 bfs_subgraph 节点排序键。楼层和 XYZ 数值相同时先比较坐标符号，让负零排在正零前，最后才比较节点 ID。保留拓扑与哈希计算。
- graph_scorer/tests/test_traversed_topology.py 新增两个 UUID 的有符号零分叉回归，检查顺序和 4 节点截断后的后继选择。基线 1 项失败、12 项通过，原先应选左侧的位置选择了右侧。
- CPU 验证通过 40 项（拓扑、世界模型观测、记忆开关及普通分叉字节比对），另有 3 项有符号零观测比对通过，节点预算 3、4、5 下各 8 个 UUID 的 5 个图数组逐字节一致。git diff --check 通过。
- 日志位于 /home/aslam/workspaces/yingqi-ijcai2027-20261207/results/step-b-20261214/ 的 topology_zero_red.log、topology_zero_green.log、topology_zero_obs_bytes.log。只使用独立副本，未采集、未推送，真实采集复核由主流程负责。
