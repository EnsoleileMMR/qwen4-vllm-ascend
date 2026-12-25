# vLLM Ascend · Qwen4-35B-A3B 专用版

基于镜像 `aa3c8b28c555` 内的 vllm-ascend，原提交 `b5af8db03326c36e5d6997da1d0dc495a4ba757c`。配套 vLLM 0.35.0+empty 保持原样。

## 入口与范围

平台初始化时调用 `vllm_ascend/models/target.py`，校验架构及 40 层、隐藏维度 2048、16 个注意力头、256 专家、每 token 8 专家、专家中间维度 512。按配置识别，不校验权重内容。注册表保留 Qwen4 的三个架构别名。MTP 和 DFlash2 只作辅助。模型目录中的 qwen3_5_vl 和 qwen3_dflash2 分别用于共享视觉预处理和辅助推测解码。

保留 Qwen4 的文本、视觉、MoE、QSA、GDN、PLE、量化、并行、推测解码及相应缓存和算子路径。部分共用的注意力、量化和通信实现还含跨模型条件。镜像自带的 CANN 算子包与 libengram_hixl.so 直接复用。build-extension.sh 只重建 vllm_ascend_C。

## 在原宿主机复测

进入包含 start-container.sh 和 source 的目录。若从归档恢复，在空目录内解开源码包及配套运行依赖包。需要原镜像、宿主机驱动、通信配置和原权重目录 /home/weight/Qwen4-35B-A3B-FP8。启动脚本只映射 0 到 3 卡。先确认这些卡已可用，再运行推理。

```bash
./start-container.sh
docker exec -it -w /vllm-workspace/vllm-ascend qwen4-35b-a3b-only bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p pytest_mock -o addopts= -q tests/ut
./verify.sh
```

verify.sh 使用 TP4、FP8、eager、2048 上下文、MTP 1 步、单图输入。依次检查 Paris 与红色图像回答，结束后关闭引擎。FP8 权重的 PLE 主机存储路径遇到 float8_e4m3fn 类型不兼容，验证时关闭 CPU offload 和 DP 共享内存，保留相关源码。CPU 绑核也已在此脚本中关闭。未完整验证视频、图模式、长上下文、其他量化格式、DFlash2 或多机配置。镜像缺少可选视频依赖 torchcodec。

如需重编译，在容器内停止使用扩展的进程后执行 ./build-extension.sh。脚本针对本机 ascend950dt_9582 及镜像的 Python 3.12 环境。

## 追加核查和 PD 分离

本轮按镜像中 Git 追踪的普通文件核对。路径含 Qwen4 的 104 个文件全部保留，其中 103 个字节级一致，ple_embedding.py 仅替换共享存储导入路径。原版中引用 Qwen4 的 64 个 Python 模块均有对应文件。该检查不证明所有可选路径行为相同。

保留 Qwen3Next 共享注意力、Qwen3.5 视觉处理、DFlash2 的 MLA 及 Qwen4 C8 依赖的硬件能力项。删除其他模型的独立注册、专属算子、主模型代码、配置分支和无关用例。仍保留通用运行框架、通信、编译和算子依赖。上游 vLLM、镜像 CANN 库和权重不属于本源码包。

PD 使用 MooncakeConnectorV2 和 MindIE Motor Coordinator。不同于 verify.sh，压测为 TP1、eager、非推测、纯文本、BF16 SSM 状态。P 开启前缀缓存，D 关闭本地前缀缓存。详情见配套实验记录。
