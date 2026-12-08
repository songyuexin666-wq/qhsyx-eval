# 仓库协作约定

- 始终使用简体中文与用户沟通。
- 在执行开发、测试、采集、训练或运维命令前，先运行 `coding/start_session.sh` 创建北京时间命名的会话目录。
- 工作期间只需更新对应会话的 `session.md`，简要写明主要变更、涉及文件、验证结果、产物、失败项和仍待完成事项，并将其随代码一起提交。
- 为节省仓库空间，不记录完整命令输出、逐条命令和退出码；大型运行日志保留在数据输出目录，只在 `session.md` 中记录路径。
- 不得在日志中写入密码、令牌、私钥或其他敏感信息；大型数据和二进制产物仅记录路径、大小及校验值。

- aslam workspace: /home/aslam/sunrh/lift-v2. All new development, outputs, configurable caches and temporary files stay here. Old directories and existing datasets are read-only sources.
- GitHub target: 13825776683/IJCAI; personal branch feat/ruihong-lift-nsr. Smoke-test final code before every push; keep new validation scripts local.
