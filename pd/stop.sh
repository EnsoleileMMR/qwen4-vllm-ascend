#!/bin/bash
set -eu
docker exec -i -w /bench qwen4-35b-a3b-only bash <<'END'
set -eu
for v in ac bc ap ad bp bd; do
 test -f "$v.pid" || continue
 pid=$(cat "$v.pid")
 [[ "$pid" =~ ^[1-9][0-9]*$ ]] || exit 2
 case "$v" in
 ac) port=18110;; bc) port=18220;; ap) port=18111;; ad) port=18112;; bp) port=18221;; bd) port=18222;;
 esac
 if test -f "/proc/$pid/cmdline" && tr '\0' ' ' <"/proc/$pid/cmdline" | grep -Eq "(vllm serve /model|python -m coord) .*--port $port ";then
   kill -TERM "$pid"
 fi
done
END
