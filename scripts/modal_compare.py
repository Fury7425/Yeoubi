# SPDX-License-Identifier: Apache-2.0
"""Run scripts/compare_small.py on Modal: Yeoubi and the baselines on the same GPU type.

Two containers run side by side, one for Yeoubi (the slow, byte-by-byte scorer) and one
for every baseline, so wall time is about the slower of the two. Results come back as
the per-model JSON files plus the report and a blind generation dump:

    modal run scripts/modal_compare.py --ckpt-repo NAME/yeoubi-ckpt --out compare_results

Timeouts cap the spend: two H100 containers at 25 minutes each is about $3.30 at most.
"""
import json
import os
import subprocess
import sys

import modal

REPO = "https://github.com/Fury7425/Yeoubi.git"
BASELINES = "gpt2,pythia-160m,smollm2-135m,smollm2-360m,qwen2.5-0.5b,qwen3-0.6b"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch>=2.2", "safetensors>=0.4.3", "datasets>=2.19", "huggingface_hub",
                 "transformers>=4.45")
)
app = modal.App("yeoubi-compare", image=image)


def _checkout() -> str:
    code = "/root/Yeoubi"
    if not os.path.isdir(code):
        subprocess.run(["git", "clone", "-q", "--depth", "1", REPO, code], check=True)
    return code


@app.function(gpu="H100", timeout=1500, secrets=[modal.Secret.from_name("huggingface-secret")])
def evaluate(models: str, ckpt_repo: str, limit: int) -> dict:
    code = _checkout()
    out = "/root/compare"
    cmd = [sys.executable, "scripts/compare_small.py", "--models", models, "--out", out]
    if ckpt_repo:
        cmd += ["--ckpt_repo", ckpt_repo]
    if limit:
        cmd += ["--limit", str(limit)]
    subprocess.run(cmd, cwd=code, check=False)
    return {f: open(os.path.join(out, f), encoding="utf-8").read()
            for f in os.listdir(out) if f.endswith(".json")} if os.path.isdir(out) else {}


@app.function(timeout=300)
def summarise(files: dict) -> str:
    code = _checkout()
    out = "/root/compare"
    os.makedirs(out, exist_ok=True)
    for name, text in files.items():
        open(os.path.join(out, name), "w", encoding="utf-8").write(text)
    report = subprocess.run([sys.executable, "scripts/compare_small.py", "--report", "--out", out],
                            cwd=code, capture_output=True, text=True).stdout
    blind = subprocess.run([sys.executable, "scripts/compare_small.py", "--dump_blind", "--out", out],
                           cwd=code, capture_output=True, text=True).stdout
    return json.dumps({"report": report, "blind": blind})


@app.local_entrypoint()
def main(ckpt_repo: str = "", out: str = "compare_results", limit: int = 0, baselines: str = BASELINES):
    # --baselines "" re-measures only Yeoubi (a new checkpoint) and leaves the baselines' results alone.
    jobs = [evaluate.spawn("yeoubi", ckpt_repo, limit)] + ([evaluate.spawn(baselines, "", limit)] if baselines else [])
    files = {}
    for job in jobs:
        files.update(job.get())
    os.makedirs(out, exist_ok=True)
    for name, text in files.items():
        open(os.path.join(out, name), "w", encoding="utf-8").write(text)
    summary = json.loads(summarise.remote(files))
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write(summary["report"])
    open(os.path.join(out, "blind.txt"), "w", encoding="utf-8").write(summary["blind"])
    print(summary["report"])
    print(f"wrote {len(files)} result files, report.md and blind.txt to {out}")
