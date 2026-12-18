# Coding 会话 20261218_131219

- 开始时间：2026-12-18 13:12:19 CST
- 工作说明：优化 D1 电梯受阻恢复、交互排序和推演效率
- 仓库：/Users/songyuexin/Documents/RSI-Dreamer-main/IJCAI-yuexin-experiments
- 分支：feat/yuexin-baselines-eval
- 基线提交：e0fe616af4272ea03ede42ff238fa02c9e6d1d7f

## 结果

- 在个人分支的 D1 2000 步 Dev 配置调整登梯与导航。Habitat 执行器沿已交付路线进入各自接近范围并按真实位置验收，跨转向监控无效前进，保留准入、覆盖门槛、接触及能耗记账。D1 记录逐乘员受阻、登梯、接触与能耗。
- 语义 Actor 增加零初始化共享评分层，成功交互加组内外排序约束，混合菜单的局部监督须保留已验证交互。H3 共享单次决策内模板编码与静态投影，批量处理候选恢复。更新训练清单、D1 说明与 test_d1_coordination.py。
- 临时环境补装缺失的 Torch。相关 pytest 346 项通过，隔离子进程在沙箱内 SIGABRT，沙箱外单独通过。最后调整路线末段后重跑对应测试通过。详见 /private/tmp/d1-final131219.log。
- CPU 合成 64 槽训练 30 次、29 组指标，非法想象率 0，BC 退至 0。保存再加载后教师目标成为原始 Actor 首选，H3 另选合法动作。详见 /private/tmp/d1-finalscore131219.log。同权重小模型 CPU 重排微基准 80 次 P95 38.20→14.10 ms，三项有效分数一致。暂未验证服务器 GPU 性能。
- 待服务器以 coordination3 重新短训，复核真实 H0/H3、登梯及返程、开门抓放、每决策碰撞、能耗和完整策略 P95。未改正式长训配置，未推送。
