# Qwen4-35B-A3B · vLLM Ascend

面向 Qwen4-35B-A3B FP8 的裁剪源码与单机 1P1D 对照实验。

**[实验结论与部署建议](SUMMARY.md)** · [NUMA 交叉验证](numa/results.md) · [384 条 KV 拉取记录及复核方法](numa/README.md)

核心源码从 **686,836 行降至 510,429 行**，减少 176,407 行（25.7%）。并发 1 下，P、D 吞吐均未见稳定提升。固定卡对和 CPU 核后，16K 和 128K 场景下裁剪版的 KV 拉取耗时降幅中位数仅为 0.17% 和 1.57%。

在这台服务器上，将 D 侧发起拉取的线程从 Socket 0 移至 NPU 亲和的 Socket 1，两版首次读取耗时均下降约 **15%～17%**。这是手动绑核的专项实测，尚未单独验证 `enable_cpu_binding=true` 的实际收益。

- [裁剪版源码和验证方法](source/README.md)
- [性能报告与验证边界](REPORT.md) · [逐请求结果](evidence/PD-results.csv) · [源码差异统计](evidence/features.txt)
- [Coordinator 与 PD 复现脚本](pd/README.md) · [测试记录](evidence/) · [原始指标差值](run/)

## 基线镜像

```text
swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend:nightly-ci-releases-v0.35.0rc-a5-cann9.3.0_20261203200000-20261221-r369
```

| 项目 | 实测值 |
|---|---|
| Docker Image ID | `sha256:aa3c8b28c5550ce401b585f9fb2d6f821821fcb9b31c69cf789ac14ef288b858` |
| RepoDigest | `swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend@sha256:aa3c8b28c5550ce401b585f9fb2d6f821821fcb9b31c69cf789ac14ef288b858` |
| 镜像内 vllm-ascend Git commit | `b5af8db03326c36e5d6997da1d0dc495a4ba757c` |
| 镜像内 vLLM Git commit | `4cc0dd4cb95e7cbe783e2532778520cfda95b914` |
| 架构与镜像创建时间 | arm64 · 2026-12-21T17:21:34Z |

镜像未设置 OCI revision 标签。表中两个提交分别对应镜像内两个源码仓库的 HEAD。镜像和权重需要另外获取。

## 实验结论

每组一个 P 和一个 D，TP1，通过 MindIE Motor Coordinator 和 MooncakeConnectorV2 连接。并发 1，每场景各测 3 次，以下是吞吐中位数，单位为 token/s。

| 输入 → 输出 | 实际前缀命中 | P 原版 → 裁剪版 | D 原版 → 裁剪版 |
|---|---:|---:|---:|
| 16K → 1K | 0% | 17263.16 → 17290.64 | 10.7966 → 10.8715 |
| 128K → 1K | 89.84375% | 13088.51 → 13091.99 | 10.8320 → 10.8889 |

纯 P、纯 D 中位数差距均低于 1%，同卡复测未显示稳定提速。短问答 8/8 文本一致，随机长输入 0/6 完整输出哈希一致。暂未证明数值完全等价。裁剪版 968 项测试及另行执行的 TP4 MTP 文本与图像检查通过。

## 复核

在仓库根目录运行 `python3 analyze.py` 和 `python3 check_result.py` 即可离线复核记录。启动推理另需原始镜像、权重、驱动及配套运行依赖。仓库包含展开的源码和脱敏记录，不包含权重、专用二进制包或整机日志。SHA256SUMS 记录实验时的归档和二进制校验值。上游许可见 [LICENSE](source/LICENSE)。
