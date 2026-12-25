# 单机 1P1D 实验复现

在实验宿主机将本目录 pd 放在 source 与 start-container.sh 旁边。源码包和配套运行包都要解压。原始镜像 aa3c8b28c555、原权重、驱动和 /etc/hccl_rootinfo.json 需可用。每次在容器中使用独立的空 /bench 目录。launch.sh 先检查端口，再从未启动的原镜像提取完整基线并准备实验副本。请预留物理卡 0 到 3，检查网络监听和内存容量，避免其他工作占用同卡或向实例发送请求。

宿主机运行以下命令。当前实验节点已具备主容器时，第一条会检查现有容器。服务只监听回环地址。
```bash
bash start-container.sh
cd pd
bash launch.sh
bash test.sh a 201 &
pa=$!
bash test.sh b 201 &
pb=$!
wait "$pa"
wait "$pb"
bash stop.sh
```
A 原版用卡 0 和 1，B 裁剪版用卡 2 和 3。每个版本只运行一组 TP1 的 P 与 D。Coordinator 使用 cpcd，A 监听 18110，B 监听 18220。两组都通过 MooncakeConnectorV2 传输，端点由 endpoints.py 从本机拓扑生成。服务日志在容器 /bench 下。测试结果在宿主机 results-版本-种子 目录。为冷前缀重新测试时要换新种子或重启服务。压测会强制生成完整输出，随机 token 仅用于性能，不能用作准确率评估。

复现脚本由本次实际执行的启动和测试命令整理而来。整套自动化封装仅做语法检查。serve.sh、bench.py、measure.py 运行参数与本次一致。每次 128K 计时前单独发送 117965 输入、2 输出的预热请求。统计时只使用 k 等于 1024 的记录。结果记录含原始 Prometheus 差值、客户端计时和输出摘要。测试完毕后 stop.sh 只向其 PID 文件和命令行均匹配的服务发出退出信号。
