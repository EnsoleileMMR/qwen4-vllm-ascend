#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in
 a) port=18110;;
 b) port=18220;;
 *) exit 2;;
esac
for i in {1..300}; do
 if curl -fs --max-time 3 --noproxy '*' http://127.0.0.1:$port/v1/models >/dev/null; then break; fi
 sleep 2
done
v=$1
seed=${2:-201}
mkdir -p "results-$v-$seed"
{
python3 bench.py "$v" 2048 12 0 71
python3 bench.py "$v" 16384 16 0 85
python3 bench.py "$v" 117965 2 117964 86
python3 bench.py "$v" 131072 16 117964 86
} >"results-$v-$seed/warmup.jsonl"
python3 -u measure.py "$v" "$seed" "$((seed+1))" "$((seed+2))" | tee "results-$v-$seed/measure.jsonl"
