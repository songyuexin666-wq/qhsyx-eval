# Coding 会话 20261214_151504

- 开始时间：2026-12-14 15:15:04 CST
- 工作说明：Step A Task3 全量保留行字节校验、真实前缀与串行回归
- 仓库：/home/aslam/workspaces/yingqi-ijcai2027-20261207/nsr-repo
- 分支：feat/yingqi-nsr-infra
- 基线提交：8cf7e3799de7849b0a5b4858d5f8398aa731cf40

## 结果

- graph_scorer/scripts/profile_c3_replay_compression.py 记录源文件哈希、逐字段清单及每次核对计数。按 add 返回的 stepid、物理位置与原始插入序号逐块核对，保存前和重载后均检查所有保留行的 dtype、形状、原始字节及两个边界。另查采样边界改写、worker 顺序、单行写回并恢复。满载运行额外插入 128 行触发整块淘汰，容量维持 100000。
- graph_scorer/tests/test_replay_compression_profile.py 覆盖小容量双 worker 淘汰、尾行损坏、相同字节但形状或 dtype 改变。原实现漏检，首轮 7 失败。自审发现进度文件未记录最后一批新增行，补测复现并修正。常规和 Python 优化模式各 9 通过，优化模式有 pytest 断言禁用提示。验证器用显式异常判失败。
- 工作树前缀结果在工作区 results/step-a-task3/apt5-prefix2，非不可变提交的容量结论。apt_5 Dev NSR+KB size1m B1/T4 的 11 行真实数据重复，源 SHA-256 a2c8d7350bef2c3d26b11e98694ba55077f74c7b72c5ffaba3355b5d4472dffb。128 起点、190 保留行，72 字段，每轮核对 234950580 字节，B8/T32 两批，峰值 RSS 789626880 字节，脚本内部计时 3.98 秒。
- 尚待串行全套回归及独立审查。控制端另行记录不可变提交满载测试。数据重复不证明所有分布或完整训练均可容纳。
