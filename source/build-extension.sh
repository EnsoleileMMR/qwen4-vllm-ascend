#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
build=$(mktemp -d /tmp/qwen4-build.XXXXXXXX)
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
cmake -S . -B "$build" -DCMAKE_INSTALL_PREFIX="$build/dist" -DCMAKE_PREFIX_PATH="$(python -m pybind11 --cmakedir)" -DPYTHON_EXECUTABLE="$(which python)" -DPYTHON_INCLUDE_PATH="$(python -c 'import sysconfig;print(sysconfig.get_paths()["include"])')" -DASCEND_HOME_PATH=/usr/local/Ascend/cann -DSOC_VERSION=ascend950dt_9582 -DTORCH_NPU_PATH=/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$build" --target vllm_ascend_C -j 3
cp "$build"/vllm_ascend_C*.so vllm_ascend/

