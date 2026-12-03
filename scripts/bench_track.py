# SPDX-License-Identifier: Apache-2.0
"""One fixed benchmark per checkpoint, for tracking quality over training.

Same scoring as compare_small.py (exact byte log-likelihood, 64 masked bytes after each
answer) on a fixed subset, plus the low-noise likelihood measures, so points from
different checkpoints line up. About 25 minutes on a T4.

    python scripts/bench_track.py --ckpt_repo NAME/yeoubi-ckpt [--step 270000]

Prints one line "TRACK <json>" with the step and every metric (percent for tasks).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench_checkpoint import fetch, load_val, masked_byte_eval  # noqa: E402
from compare_small import HEADLINE, YeoubiModel, run_task, wikitext_passages  # noqa: E402

TASKS = ["lambada", "hellaswag", "arc_easy", "piqa", "sciq", "winogrande"]
LIMIT = 200   # first 200 items of each task, the same every time


def checkpoint_name(repo: str, step: int) -> str:
    from huggingface_hub import HfApi

    names = [n for n in HfApi().list_repo_files(repo) if n.startswith("step_") and n.endswith(".pt")]
    step_of = lambda n: int(re.search(r"step_(\d+)", n).group(1))  # noqa: E731
    if step:
        match = [n for n in names if step_of(n) == step]
        if not match:
            raise SystemExit(f"step {step} not in {repo}: {sorted(names)}")
        return match[0]
    return max(names, key=step_of)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt_repo", required=True)
    p.add_argument("--data_repo", default="")
    p.add_argument("--step", type=int, default=0, help="checkpoint step (default: newest)")
    args = p.parse_args()

    started = time.time()
    name = checkpoint_name(args.ckpt_repo, args.step)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = YeoubiModel(args.ckpt_repo, fetch(args.ckpt_repo, name), device, loops=3, tail=64)
    row = {"step": model.step, "checkpoint": name}
    for task in TASKS:
        m = run_task(model, task, LIMIT)
        row[task] = round(100 * m[HEADLINE[task]], 1)
        print(f"  {task:<11} {row[task]:5.1f}", flush=True)
    row["task_avg"] = round(sum(row[t] for t in TASKS) / len(TASKS), 2)
    wb = model.wikitext_bpb(wikitext_passages())
    row["wiki_bpb"], row["wiki_elbo"] = round(wb["chain_rule"], 4), round(wb["elbo"], 4)
    data_repo = args.data_repo or args.ckpt_repo.replace("-ckpt", "-data")
    docs = load_val(fetch(data_repo, "val.jsonl.gz", "dataset"), 32, 4096)
    for rate in (0.15, 0.5, 0.9):
        acc, bpb = masked_byte_eval(model.scorer, docs, rate, 3)
        row[f"mask{int(rate * 100)}_acc"], row[f"mask{int(rate * 100)}_bpb"] = round(100 * acc, 2), round(bpb, 4)
    row["minutes"] = round((time.time() - started) / 60, 1)
    print("TRACK " + json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
