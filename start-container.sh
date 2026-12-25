#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
name=qwen4-35b-a3b-only
if docker container inspect "$name" >/dev/null 2>&1; then
    test "$(docker inspect -f '{{.Image}}' "$name")" = "$(docker image inspect -f '{{.Id}}' aa3c8b28c555)"
    test "$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/vllm-workspace/vllm-ascend"}}{{.Source}}{{end}}{{end}}' "$name")" = "$PWD/source"
    test "$(docker inspect -f '{{.HostConfig.Privileged}}' "$name")" = false
    test "$(docker inspect -f '{{range .HostConfig.Devices}}{{println .PathOnHost}}{{end}}' "$name" | grep -E '^/dev/davinci[0-9]+$' | sort | paste -sd,)" = /dev/davinci0,/dev/davinci1,/dev/davinci2,/dev/davinci3
    if [[ "$(docker inspect -f '{{.State.Running}}' "$name")" != true ]]; then docker start "$name"; fi
    docker inspect -f '{{.Name}} {{.State.Status}}' "$name"
    exit
fi
test -f source/vllm_ascend/models/target.py
test -d source/vllm_ascend/_cann_ops_custom
test -f source/vllm_ascend/libengram_hixl.so
test -f source/vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so
extra=()
for path in /usr/lib64/urma /etc/ascend_install.info /lib/route.conf /etc/hccl_rootinfo.json /etc/hixlep/ub_endpoint_npu_{0,1,2,3}.json; do
    test -e "$path"
    extra+=(-v "$path:$path:ro")
done
docker run -d --init "${extra[@]}" --name qwen4-35b-a3b-only --network host \
  -v /etc/hccn.conf:/etc/hccn.conf:ro --shm-size=64g --ulimit memlock=-1 --device=/dev/davinci{0,1,2,3} --device=/dev/davinci_manager --device=/dev/hisi_hdc --device=/dev/uburma --device=/dev/ubcore --device=/dev/ubmempfd --device=/dev/ubagg --device=/dev/ummu --device=/dev/unified_bus -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /home/weight/Qwen4-35B-A3B-FP8:/model:ro \
  -v "$PWD/source:/vllm-workspace/vllm-ascend" aa3c8b28c555 sleep infinity

