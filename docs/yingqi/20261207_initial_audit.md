# 前期现场核对

- 工作区：/home/aslam/workspaces/yingqi-ijcai2027-20261207
- 分支：codex/yingqi-infra-audit；origin为用户提供的IJCAI仓库。
- c6001e2不含C123语义实现；经用户明确选择后导入28个实质变化文件，忽略171个纯换行差异，逐文件来源哈希见工作区archive/c123_source_manifest.json。
- 旧仓未reset/clean；原始未提交补丁及6个独有文件均复制到工作区archive。
- 磁盘现场可用328GiB，须保持150GiB红线。GPU0/1分别约1681/3885MiB占用，有split_clip任务，不删除文件、不终止其进程。
- c3-dreamer缺少pytest；现有核心测试原生使用unittest，直接运行28个测试，61.512秒，全部通过。日志：工作区logs/c123_core_baseline_unittest.log。最初pytest启动失败日志单列保留，未安装依赖、未修改共享环境。
- 正式Suite尚未生成、未封存。没有新架构正式训练或正式对比成绩。
- 科学协议与已核实代码缺陷见docs/superpowers/specs/2026-12-07-yingqi-benchmark-design.md。
