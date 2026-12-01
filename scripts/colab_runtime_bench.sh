#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the native runtime with CUDA on a Colab or Kaggle GPU, then check it against
# PyTorch on a real checkpoint and time it.
#
#   bash scripts/colab_runtime_bench.sh build            # CPU-bound, can run in the background
#   bash scripts/colab_runtime_bench.sh test CKPT.pt     # needs the GPU to itself for fair timings
#
# CUDA_ARCH defaults to 75 (T4); building one architecture keeps the ggml CUDA compile short.
set -euo pipefail
cd "$(dirname "$0")/.."
EXE=build-cuda/bin/yeoubi

case "${1:-}" in
build)
    cmake -S runtime -B build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-75}" -DGGML_NATIVE=OFF > build-cuda.log 2>&1
    cmake --build build-cuda --config Release -j "$(nproc)" >> build-cuda.log 2>&1
    echo "built $EXE"
    ;;
test)
    CKPT=$2
    [ -x "$EXE" ] || { echo "no $EXE; run the build step first (log: build-cuda.log)"; exit 1; }
    python -m yeoubi.gguf_export "$CKPT" model.gguf
    # -L: hf_hub_download returns a symlink into the blob cache.
    echo "gguf: $(du -hL model.gguf | cut -f1) (checkpoint $(du -hL "$CKPT" | cut -f1))"
    "$EXE" --list-devices

    echo "== parity against PyTorch (cosine of logits; --act none must reach 0.9999)"
    for act in none a4 a8; do
        python scripts/check_runtime_parity.py --checkpoint "$CKPT" --gguf model.gguf --runtime "$EXE" --act "$act" 2>&1 | tail -3
    done
    echo "-- KV-cached block path"
    python scripts/check_runtime_parity.py --checkpoint "$CKPT" --gguf model.gguf --runtime "$EXE" --act a4 --block 8 2>&1 | tail -3

    echo "== speed, ms per denoising step (median of the last 6 of 8 steps)"
    med() { sort -n | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}'; }
    for dev in $("$EXE" --list-devices | awk '{print $1}'); do
        for n in 256 1024 4096; do
            # The CPU at 4096 bytes is minutes per run on Colab's two cores.
            if [ "$dev" = CPU ] && [ "$n" = 4096 ]; then continue; fi
            ms=$("$EXE" -m model.gguf -d "$dev" -t "$(nproc)" -n "$n" --steps 8 -v 2>&1 \
                | grep -oE 'forward=[0-9.]+' | tail -6 | cut -d= -f2 | med)
            echo "  $dev n=$n: $ms ms/step"
        done
    done

    echo "== sample on the GPU (same settings as bench_checkpoint.py)"
    dev=$("$EXE" --list-devices | awk '{print $1}' | grep -v CPU | head -1)
    time "$EXE" -m model.gguf -d "$dev" -p "The history of the Roman Empire" -n 192 --steps 64 \
        --remask confidence --temp 0.6 --seed 0
    ;;
*)
    echo "usage: $0 build | test CKPT.pt"; exit 2
    ;;
esac
