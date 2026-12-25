# Qwen4 KV Transfer 交叉实验

## 数据与复核

在本目录运行 python3 stats.py，仅读取 kv.csv，无需加速卡。每行是一次同步读取。round 是重启轮次，pair 是物理卡对，前一张为 P，后一张为 D。original 与 trimmed 分别为原版和裁剪版。read_ms 是同步读取墙钟耗时，thread_ms 是调用线程自身消耗的 CPU 时间，两项不能相加。post_ms 为读后动作计时。core 和 end_core 记录计时前后的逻辑 CPU，不能排除中途迁移后又返回。node 和 socket 按本机 CPU 拓扑换算。

- first 表示提交线程在读之前未强制绑核。每轮新进程，2048 和两种长度预热后用 201 至 204 四个种子。203、204 首读之后增加重复读，绑核会影响后续调度，即使已恢复允许使用的核集合。可单独看 request 为 4、6、7、9 的样本。
- replay 表示保留当前请求的真实 KV 源和目的缓冲区，重复调用完全相同的同步读取函数。按两种顺序往返切换四个 CPU 核，每组各读两次。顺序根据地址段数量奇偶确定。两卡对并行运行，可能争用同一逻辑核。一个请求内的重复读相互关联，不能视为独立样本。
- fixed 表示第三、第四轮增加的串行测试。两组依次请求且交替先后，不插入重复读。读调用前固定当前线程到一个核，返回后恢复掩码。每个 NUMA 节点选两个核，共八个核，按 24、312、216、120、124、220、316、28 依次执行。128K 每版本预热一次，随后固定前缀、变化后缀。比较版本时按卡对、CPU 和输入长度匹配。
- length_hash、src_offset_hash、dst_offset_hash 是长度序列、相对于各自最小地址的偏移序列的 SHA-256 前 12 位。align_hash 对应地址模 2 MiB 的序列。未记录原始地址。

## 实验环境

基于 EnsoleileMMR/qwen4-vllm-ascend 提交 1c9604d364eda3eefabeb8b7ba59268b51cf8b67。原始镜像 aa3c8b28c555 和同一份 FP8 权重。每卡一进程，MooncakeConnectorV2 和 Coordinator，服务参数见 [pd/serve.sh](../pd/serve.sh)。CPU 0–95、96–191、192–287、288–383 分属 NUMA 0、1、2、3。前两组属于插槽 0，后两组属于插槽 1。npu-smi topo 显示物理卡 0 至 3 的 CPU 亲和范围均为 288–383。

正式测量请求输出 4 个 token，只分析 D 侧同步拉取。原始服务日志和内存地址不在本目录中。

[结果与局限](results.md) · [脱敏数据](kv.csv) · [统计输出](stats.txt) · [总报告](../SUMMARY.md)
