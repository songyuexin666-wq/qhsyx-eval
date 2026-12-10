# Coding 会话 20261210_140755

- 仓库：/home/aslam/sunrh/lift-v2
- 任务：精简正确性修复上传个人分支
- 基线：97b378fad77c7ecc788b0878c67bbe7345bb516f
- 实验工作区未修改；最终候选独立测试树：Coding/20261210_140755/upload_check

## 最终待上传版本与验证
- 候选版本：minimal-correctness-20261210-140755；基线97b378f；功能源码集合SHA256：5c79c89be0fcc8c82fe2beef9c19609bd215c45add7f29f1b3fd283ccf9bd937。
- 最终9个功能文件与服务器隔离测试树逐文件SHA256相同；未用实验树的旧测试替代本版验证。
- GPU条件核心13项、GPU头部形状/梯度3项、真实证据入口3项、持久操作查询8项，共27项通过。
- GPU真实Replay烟测3次完整模型更新，backend=gpu（逻辑cuda:0、物理卡1）；主损失与delta损失有限且非零。此烟测不证明收敛或任务性能。
- 日志及机器可读结果：/home/aslam/sunrh/lift-v2/Coding/20261210_140755/{core_tests.log,evidence_tests.log,gpu_smoke/report.json,upload_validation.json,tested_source_manifest.json}。大型权重和数据不上传。
- 未覆盖：本精简组合的独立预测性能、新场景、多seed、Layer3/4和与其他成员分支合并后的兼容性。历史540/540仅作M1架构证据，不替代这版最终烟测。
- 旧多步报告曾使用未来动态动作上下文，不能当作严格开环验收；严格评估辅助及报告按用户要求仅保留工作区，未加入本次提交。
- 本次仅上传正确性/接口修复与联合MLP，不声称条件演化性能已验收；物理查询/v4、BCE/prior/relock/一致性实验全部排除，原服务器实验工作区未重置。
- 提交只针对13825776683/IJCAI的feat/ruihong-lift-nsr；不合并或修改其他成员分支。

- 准备测试树时确认仓库已完整内置third_party/dreamerv3，使用隔离树自带依赖；早期环境搭建中断未产生模型更新，修正后所有最终验证通过。
