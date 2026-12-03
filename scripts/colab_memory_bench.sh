#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Measure real memory use on a Colab (or any Linux + NVIDIA) VM: Yeoubi's C runtime against
# small open models in llama.cpp, on the CPU and on the GPU through Vulkan.
#
#   bash scripts/colab_memory_bench.sh CKPT_REPO          # HF_TOKEN set for a private repo
#
# llama.cpp is the prebuilt Ubuntu Vulkan release (no build); the baselines are converted
# from Hugging Face and quantized to Q4_K_M with its tools. Yeoubi's runtime is built for
# CPU + Vulkan only (a CUDA build takes most of an hour on Colab's two cores).
# Settings match the dashboard's estimates: ~4,096 bytes of text, i.e. 1,024 tokens of
# context with a q4_0 KV cache for llama.cpp, and a 4,096-byte block-sampled output for Yeoubi.
# Writes $OUT/memory_measured.csv: model,engine,device,setting,rss_mb,gpu_mb,file_mb,speed
set -uo pipefail
CKPT_REPO=${1:?usage: $0 CKPT_REPO}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT=${OUT:-/content/membench}
mkdir -p "$OUT"
cd "$OUT"
CSV="$OUT/memory_measured.csv"
echo "model,engine,device,setting,rss_mb,gpu_mb,file_mb,speed" > "$CSV"

echo "== packages"
apt-get -qq update >/dev/null 2>&1
apt-get -qq install -y glslc libvulkan-dev vulkan-tools spirv-headers time >/dev/null 2>&1
# Headless NVIDIA containers (Colab, Modal) either lack a Vulkan ICD file or ship
# one naming libGLX_nvidia, which refuses to create instances without a display.
# The same driver answers through libEGL_nvidia, so point the loader there.
if ! vulkaninfo --summary 2>/dev/null | grep -qiE "nvidia|tesla"; then
    [ -d /usr/lib64-nvidia ] && export LD_LIBRARY_PATH="/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}"
    echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.3"}}' \
        > /tmp/nvidia_egl_icd.json
    export VK_DRIVER_FILES=/tmp/nvidia_egl_icd.json VK_ICD_FILENAMES=/tmp/nvidia_egl_icd.json
fi
if vulkaninfo --summary 2>/dev/null | grep -qiE "nvidia|tesla"; then GPU=1; else GPU=0; fi
export GPU
echo "vulkan on the NVIDIA GPU: $GPU (0: CPU measurements only)"

# Peak GPU memory of a running process tree, sampled every 0.2 s, minus the idle level.
idle=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
run() {   # run LABEL... -- CMD...; sets RSS_MB GPU_MB
    local peak=0 v
    /usr/bin/time -f "%M" -o "$OUT/rss.txt" "$@" > "$OUT/last.log" 2> "$OUT/last.err" &
    local pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
        [ -n "$v" ] && [ "$v" -gt "$peak" ] && peak=$v
        sleep 0.2
    done
    wait "$pid"
    RSS_MB=$(( $(tail -1 "$OUT/rss.txt" 2>/dev/null || echo 0) / 1024 ))
    GPU_MB=$(( peak > idle ? peak - idle : 0 ))
}

if [ "${SKIP_BASELINES:-0}" != 1 ]; then
echo "== llama.cpp (prebuilt)"
python - <<'EOF'
import json, urllib.request, zipfile, tarfile, io
# "latest" can be a versioned tag with no binaries; the bNNNN builds carry them.
want = "ubuntu-vulkan-x64" if __import__("os").environ.get("GPU") == "1" else "ubuntu-x64"
rels = json.load(urllib.request.urlopen("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"))
rel, asset = next((r, a) for r in rels for a in r["assets"]
                  if a["name"].startswith("llama-") and a["name"].endswith(f"bin-{want}.tar.gz")
                  or a["name"].endswith(f"bin-{want}.zip"))
data = urllib.request.urlopen(asset["browser_download_url"]).read()
if asset["name"].endswith(".zip"):
    zipfile.ZipFile(io.BytesIO(data)).extractall("llama")
else:
    tarfile.open(fileobj=io.BytesIO(data)).extractall("llama")
print("llama.cpp", rel["tag_name"], asset["name"])
EOF
BENCH=$(find "$OUT/llama" -name llama-bench -type f | head -1)
QUANT=$(find "$OUT/llama" -name llama-quantize -type f | head -1)
chmod +x "$BENCH" "$QUANT"
export LD_LIBRARY_PATH="$(dirname "$BENCH"):${LD_LIBRARY_PATH:-}"
[ -d llama-src ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp llama-src
export PYTHONPATH="$OUT/llama-src/gguf-py:${PYTHONPATH:-}"

for spec in "gpt2:openai-community/gpt2" "pythia-160m:EleutherAI/pythia-160m" \
            "smollm2-135m:HuggingFaceTB/SmolLM2-135M" "smollm2-360m:HuggingFaceTB/SmolLM2-360M" \
            "qwen2.5-0.5b:Qwen/Qwen2.5-0.5B" "qwen3-0.6b:Qwen/Qwen3-0.6B-Base"; do
    name=${spec%%:*}; repo=${spec#*:}
    echo "-- $name"
    if [ ! -f "$name.q4km.gguf" ]; then
        python -c "from huggingface_hub import snapshot_download as s; s('$repo', local_dir='hf-$name', allow_patterns=['*.json','*.safetensors','*.txt','*.model','tokenizer*'])" >/dev/null 2>&1
        # GPT-2 and Pythia checkpoints carry attention-mask and rotary buffers
        # (h.0.attn.bias, attention.masked_bias, rotary_emb.inv_freq) that current
        # convert_hf_to_gguf.py refuses to map; they are not weights, so drop them.
        python - "hf-$name" <<'PY'
import glob, re, sys
from safetensors.torch import load_file, save_file
for f in glob.glob(sys.argv[1] + "/*.safetensors"):
    t = load_file(f)
    keep = {k: v.contiguous() for k, v in t.items()
            if not re.search(r"\.(attn|attention)\.(bias|masked_bias)$|rotary_emb\.inv_freq$", k)}
    if len(keep) != len(t):
        save_file(keep, f, metadata={"format": "pt"})
PY
        python llama-src/convert_hf_to_gguf.py "hf-$name" --outtype f16 --outfile "$name.f16.gguf" >/dev/null 2>&1 \
            && "$QUANT" "$name.f16.gguf" "$name.q4km.gguf" Q4_K_M >/dev/null 2>&1
        rm -rf "hf-$name" "$name.f16.gguf"
    fi
    [ -f "$name.q4km.gguf" ] || { echo "   conversion failed"; continue; }
    file_mb=$(( $(stat -c %s "$name.q4km.gguf") / 1048576 ))
    for dev in cpu gpu; do
        [ "$dev" = gpu ] && [ "$GPU" = 0 ] && continue
        ngl=0; [ "$dev" = gpu ] && ngl=99
        # -pg 768,256: one 1,024-token context (768 prompt + 256 generated), which sets
        # the memory peak; -n 256 alone gives the plain generation speed.
        run "$BENCH" -m "$name.q4km.gguf" -p 0 -n 256 -pg 768,256 -ngl $ngl -fa 1 -ctk q4_0 -ctv q4_0 -r 1 -o json
        if ! grep -q avg_ts "$OUT/last.log"; then   # a backend without q4_0 KV: fall back to f16
            run "$BENCH" -m "$name.q4km.gguf" -p 0 -n 256 -pg 768,256 -ngl $ngl -r 1 -o json
        fi
        tg=$(python -c "
import json
rows = json.load(open('$OUT/last.log'))
print(round(next(r['avg_ts'] for r in rows if r['n_prompt'] == 0 and r['n_gen'] > 0), 1))" 2>/dev/null)
        echo "   $dev: rss ${RSS_MB} MB, gpu ${GPU_MB} MB, file ${file_mb} MB, gen ${tg:-?} tok/s"
        echo "$name,llama.cpp Q4_K_M,$dev,1024 tok ctx q4_0 KV,$RSS_MB,$GPU_MB,$file_mb,${tg:-} tok/s" >> "$CSV"
    done
done
fi   # SKIP_BASELINES

if [ "${SKIP_YEOUBI:-0}" = 1 ]; then echo "== results"; cat "$CSV"; exit 0; fi
echo "== Yeoubi runtime (CPU + Vulkan build)"
cd "$ROOT"
if [ ! -x build-mem/bin/yeoubi ]; then
    flags="-DGGML_NATIVE=OFF"; [ "$GPU" = 1 ] && flags="$flags -DGGML_VULKAN=ON"
    cmake -S runtime -B build-mem -DCMAKE_BUILD_TYPE=Release $flags > "$OUT/build.log" 2>&1
    cmake --build build-mem --config Release -j "$(nproc)" >> "$OUT/build.log" 2>&1 || { tail -20 "$OUT/build.log"; }
fi
EXE="$ROOT/build-mem/bin/yeoubi"
CKPT=$(python -c "
from huggingface_hub import HfApi, hf_hub_download
import re
n = max((f for f in HfApi().list_repo_files('$CKPT_REPO') if f.startswith('step_') and f.endswith('.pt')),
        key=lambda f: int(re.search(r'step_(\d+)', f).group(1)))
print(hf_hub_download('$CKPT_REPO', n))")
python -m yeoubi.gguf_export "$CKPT" "$OUT/yeoubi.gguf" >/dev/null
file_mb=$(( $(stat -c %s "$OUT/yeoubi.gguf") / 1048576 ))
"$EXE" --list-devices
echo "-- KV-cached path against PyTorch, per KV storage type (cosine of logits; higher is closer)"
for kvt in f32 q8 q4; do
    python scripts/check_runtime_parity.py --checkpoint "$CKPT" --gguf "$OUT/yeoubi.gguf" --runtime "$EXE" \
        --act a4 --block 8 --kv-type $kvt 2>&1 | grep -E '^\[|FAIL|OK' | sed "s/^/   kv $kvt: /"
done
vk=$("$EXE" --list-devices | awk '{print $1}' | grep -i vulkan | head -1)
for dev in CPU ${vk}; do
    tag=cpu; [ "$dev" != CPU ] && tag=gpu
    for wt in tq2 q4; do
        [ "$tag" = cpu ] && [ "$wt" = q4 ] && continue
        [ "$tag" = gpu ] && [ "$wt" = tq2 ] && continue
        for setting in "-n 256" "-n 4096 --block 256 --kv-type q4" "-n 4096 --block 256 --kv-type f32"; do
            start=$(date +%s.%N)
            run "$EXE" -m "$OUT/yeoubi.gguf" -d "$dev" -t "$(nproc)" --weight-type "$wt" $setting --steps 16 -p "The history of"
            secs=$(python -c "import time; print(round(time.time() - $start, 1))")
            echo "   $dev $wt $setting: rss ${RSS_MB} MB, gpu ${GPU_MB} MB, file ${file_mb} MB, ${secs}s"
            echo "yeoubi,yeoubi runtime $wt,$tag,${setting//,/ },$RSS_MB,$GPU_MB,$file_mb,${secs} s total" >> "$CSV"
        done
    done
done
echo "== results"
cat "$CSV"
