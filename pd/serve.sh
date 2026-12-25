#!/bin/bash
set -eu
cd /bench
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONDONTWRITEBYTECODE=1
case $1 in a) base=18110; i=0;; b) base=18220; i=2;; esac
src=$1; if [ "$1" = b ];then src=delivery;fi
export PYTHONPATH="/bench/$src:${PYTHONPATH:-}"
case $2 in
p) role=producer; port=$((base+1)); cache=--enable-prefix-caching;;
d) role=consumer; port=$((base+2)); cache=--no-enable-prefix-caching; i=$((i+1));;
c) export TMPDIR=/bench/tmp-$1 USER_CONFIG_PATH=/bench/coord-$1.json
mkdir -p "$TMPDIR"
echo '{"api_config":{"coordinator_api_mgmt_port":'$((base+3))',"coordinator_obs_port":'$((base+4))'},"inference_workers_config":{"worker_metaserver_base_port":'$((base+10))'}}' >"$USER_CONFIG_PATH"
exec python -m coord --host 127.0.0.1 --port $base --prefill 127.0.0.1:$((base+1)) --decode 127.0.0.1:$((base+2)) --dispatch-mode cpcd ;;
esac
export ASCEND_RT_VISIBLE_DEVICES=$i ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' VLLM_USE_V2_MODEL_RUNNER=1 VLLM_KV_CACHE_LAYOUT=BLHNC
export ASCEND_LOCAL_COMM_RES="$(cat /bench/ep/ub_endpoint_npu_$i.json)" MC_TRANSFER_TIMEOUT=100
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo HCCL_IF_IP=127.0.0.1 HCCL_SOCKET_IFNAME=lo OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH="$(python -c 'import mooncake; print(next(iter(mooncake.__path__)))'):$LD_LIBRARY_PATH"
kv='{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_'$role'","kv_port":'$((32000+i*100))',"kv_connector_extra_config":{"ascend_local_comm_res_path":"/bench/ep","prefill":{"dp_size":1,"tp_size":1,"pp_size":1},"decode":{"dp_size":1,"tp_size":1,"pp_size":1}}}'
exec vllm serve /model --host 127.0.0.1 --port $port --master-port $((29320+i)) --served-model-name qwen4 --tensor-parallel-size 1 --trust-remote-code --max-model-len 133120 --max-num-seqs 4 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.93 --enable-chunked-prefill --mamba-ssm-cache-dtype bfloat16 --enforce-eager --engram-config '{"cpu_offload":false,"dp_shared_memory":false}' --additional-config '{"enable_cpu_binding":false}' --limit-mm-per-prompt '{"image":0,"video":0}' --disable-log-requests $cache --kv-transfer-config "$kv"
