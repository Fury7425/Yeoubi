# SPDX-License-Identifier: Apache-2.0
"""Run scripts/colab_memory_bench.sh on a Modal GPU, where Vulkan may be available.

    modal run scripts/modal_memory.py --mode probe     # does the GPU expose Vulkan? (~$0.01)
    modal run scripts/modal_memory.py --mode run --ckpt-repo NAME/yeoubi-ckpt --out DIR

Colab's T4 driver ships the NVIDIA graphics libraries but rejects Vulkan instances,
so GPU memory for the Vulkan builds is measured here instead.
"""
import os
import subprocess

import modal

REPO = "https://github.com/Fury7425/Yeoubi.git"
# Request every driver capability: the default (compute, utility) leaves out the
# graphics libraries that the NVIDIA Vulkan driver lives in.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "cmake", "build-essential", "glslc", "libvulkan-dev", "vulkan-tools",
                 "spirv-headers", "time", "curl")
    .pip_install("torch>=2.2", "numpy", "safetensors", "huggingface_hub", "transformers",
                 "sentencepiece", "protobuf")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all"})
)
app = modal.App("yeoubi-memory", image=image)

def _icd(lib: str) -> str:
    return '{"file_format_version":"1.0.0","ICD":{"library_path":"%s","api_version":"1.3"}}' % lib


def _vulkan_setup() -> str:
    """Point the loader at the NVIDIA driver; headless installs expose Vulkan through
    libEGL_nvidia rather than libGLX_nvidia, so try EGL first and keep what works."""
    # The driver mount supplies a read-only /etc/vulkan/icd.d/nvidia_icd.json, so
    # candidate ICD files go to /tmp and are selected with VK_DRIVER_FILES.
    report = subprocess.run("ldconfig -p | grep -iE 'GLX_nvidia|EGL_nvidia|gpucomp|glvkspirv' | head; "
                            "cat /etc/vulkan/icd.d/nvidia_icd.json 2>&1",
                            shell=True, capture_output=True, text=True).stdout
    for lib in ("libEGL_nvidia.so.0", "libGLX_nvidia.so.0"):
        path = f"/tmp/icd_{lib.split('.')[0]}.json"
        open(path, "w").write(_icd(lib))
        env = dict(os.environ, VK_DRIVER_FILES=path, VK_ICD_FILENAMES=path)
        info = subprocess.run("vulkaninfo --summary 2>&1 | grep -E 'deviceName|driverName|ERROR' | head -4",
                              shell=True, capture_output=True, text=True, env=env).stdout
        report += f"-- ICD {lib}:\n{info}"
        if "NVIDIA" in info or "Tesla" in info:
            os.environ["VK_DRIVER_FILES"] = os.environ["VK_ICD_FILENAMES"] = path
            break
    return report


@app.function(gpu="T4", timeout=600)
def probe() -> str:
    return _vulkan_setup() + subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout


@app.function(gpu="T4", timeout=2400, secrets=[modal.Secret.from_name("huggingface-secret")])
def run(ckpt_repo: str) -> dict:
    print(_vulkan_setup(), flush=True)
    subprocess.run(["git", "clone", "-q", "--depth", "1", REPO, "/root/Yeoubi"], check=True)
    out = "/root/membench"
    env = dict(os.environ, OUT=out)
    subprocess.run(["bash", "/root/Yeoubi/scripts/colab_memory_bench.sh", ckpt_repo], env=env)
    return {f: open(os.path.join(out, f)).read() for f in ("memory_measured.csv",)
            if os.path.exists(os.path.join(out, f))}


@app.local_entrypoint()
def main(mode: str = "probe", ckpt_repo: str = "", out: str = "."):
    if mode == "probe":
        print(probe.remote())
        return
    files = run.remote(ckpt_repo)
    os.makedirs(out, exist_ok=True)
    for name, text in files.items():
        open(os.path.join(out, name), "w").write(text)
        print(text)
