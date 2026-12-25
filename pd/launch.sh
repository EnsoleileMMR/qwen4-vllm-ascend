#!/bin/bash
# Run on the benchmark host after reserving NPU 0-3.
set -euo pipefail
cd "$(dirname "$0")"
engine=qwen4-35b-a3b-only
test "$(docker inspect -f '{{.Config.Image}}' "$engine")" = aa3c8b28c555
test "$(docker inspect -f '{{.HostConfig.Privileged}}' "$engine")" = false
for port in 18110 18111 18112 18113 18114 18120 18220 18221 18222 18223 18224 18230 29320 29321 29322 29323 32000 32100 32200 32300;do
 if ss -Hlnt "sport = :$port" | grep -q .; then echo "Port busy $port"; exit 1; fi
done
mkdir -p ep
python3 endpoints.py
docker exec "$engine" mkdir /bench
base=$(docker create aa3c8b28c555 sleep infinity)
trap 'docker rm "$base" >/dev/null' EXIT
docker exec "$engine" mkdir /bench/a
docker cp "$base:/vllm-workspace/vllm-ascend/." - | docker cp - "$engine:/bench/a/"
docker cp ../source "$engine:/bench/delivery"
for f in serve.sh waitcoord.sh ep; do docker cp "$f" "$engine:/bench/"; done
for v in a b;do
 for role in p d;do
  docker exec -d "$engine" bash -c "echo \$\$ >/bench/$v$role.pid; exec bash /bench/serve.sh $v $role >/bench/$v$role.log 2>&1"
 done
 docker exec -d "$engine" bash -c "echo \$\$ >/bench/${v}c.pid; exec bash /bench/waitcoord.sh $v >/bench/${v}c.log 2>&1"
done
