#!/bin/bash
set -e
cd /bench
case $1 in a) base=18110;; b) base=18220;; esac
for i in {1..210}; do
 if curl -fs --noproxy '*' --max-time 2 http://127.0.0.1:$((base+1))/health && curl -fs --noproxy '*' --max-time 2 http://127.0.0.1:$((base+2))/health; then
   exec bash serve.sh "$1" c
 fi
 sleep 2
done
exit 1
