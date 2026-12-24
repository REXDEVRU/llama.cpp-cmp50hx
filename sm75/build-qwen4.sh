#!/usr/bin/env bash
# Build only. No installation, model loading or service commands.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
export PATH="${CUDA_HOME:-/usr/local/cuda-13.3}/bin:$PATH"
build=build-sm75
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON \
    -DGGML_CUDA_SM75_Q8_0_FAST_HALF=ON -DGGML_CUDA_SM75_Q6_SIGNED_DOT=ON \
    -DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_CUDA_FORCE_MMQ=OFF \
    -DGGML_RPC=ON -DGGML_BLAS=OFF -DGGML_OPENMP=ON -DGGML_VULKAN=OFF \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN' \
    -DCMAKE_INSTALL_PREFIX="$PWD/../next-install"
nice -n 12 cmake --build "$build" --parallel "${JOBS:-10}" --target \
    llama-server test-backend-ops test-arg-parser test-alloc test-backend-sched test-quantize-fns
