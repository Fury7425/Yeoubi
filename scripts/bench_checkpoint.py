# SPDX-License-Identifier: Apache-2.0
"""Quick quality check of a Yeoubi checkpoint, for a Colab or Kaggle cell.

Three parts, each cheap enough for a free T4:

1. Masked-byte accuracy and bits per masked byte on held-out validation text, at three
   mask rates and several recurrence depths. Unlike the training val loss (an ELBO
   averaged over all mask rates), these read directly: "with half the bytes hidden, the
   model gets X% of them right".
2. A 20-question multiple-choice cloze set (4 options, 25% chance), each option scored by
   its exact byte log-likelihood, revealed left to right.
3. A few prompted generations with wall-clock timing.

    python scripts/bench_checkpoint.py --ckpt_repo you/yeoubi-ckpt --data_repo you/yeoubi-data

HF_TOKEN must be set for private repos. --checkpoint and --val_file take local paths instead.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from yeoubi.byte_codec import MASK_TOKEN_ID, PAD_TOKEN_ID, VOCAB_SIZE  # noqa: E402
from yeoubi.diffusion import CosineSchedule  # noqa: E402
from yeoubi.model import self_cond_vector  # noqa: E402
from yeoubi.sample import load_model_from_checkpoint  # noqa: E402

# (sentence with {} for the blank, correct option first, three distractors). Order is
# shuffled per item at scoring time only in the report, never in what the model sees.
CLOZE = [
    ("The capital of France is {}.", ["Paris", "London", "Berlin", "Madrid"]),
    ("Water freezes at {} degrees Celsius.", ["0", "50", "100", "20"]),
    ("The opposite of hot is {}.", ["cold", "tall", "blue", "fast"]),
    ("A week has {} days.", ["seven", "five", "ten", "three"]),
    ("The sun rises in the {}.", ["east", "west", "north", "south"]),
    ("Cats and dogs are {}, not reptiles.", ["mammals", "birds", "fish", "insects"]),
    ("The largest planet in our solar system is {}.", ["Jupiter", "Mars", "Venus", "Mercury"]),
    ("He was thirsty, so he drank a glass of {}.", ["water", "rocks", "paper", "iron"]),
    ("The first month of the year is {}.", ["January", "March", "July", "October"]),
    ("Two plus two equals {}.", ["four", "five", "three", "six"]),
    ("Tokyo is the capital city of {}.", ["Japan", "France", "Brazil", "Canada"]),
    ("On a clear day the sky is {}.", ["blue", "green", "red", "black"]),
    ("Birds can {} because they have wings.", ["fly", "read", "cook", "drive"]),
    ("The plural of mouse is {}.", ["mice", "mouses", "meese", "mousen"]),
    ("Ice is the solid form of {}.", ["water", "air", "salt", "sand"]),
    ("The chemical symbol for gold is {}.", ["Au", "Ag", "Fe", "Go"]),
    ("Monday is followed by {}.", ["Tuesday", "Sunday", "Friday", "Saturday"]),
    ("She put the milk back in the {} to keep it cold.", ["fridge", "oven", "garden", "car"]),
    ("A doctor works in a {}.", ["hospital", "bakery", "farm", "library"]),
    ("Light travels much faster than {}.", ["sound", "time", "darkness", "gravity"]),
]

PROMPTS = [
    "The history of the Roman Empire",
    "def fibonacci(n):\n",
    "Photosynthesis is the process by which",
    "Q: What is the capital of Japan?\nA:",
]


def fetch(repo: str, name: str, repo_type: str = "model") -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, name, repo_type=repo_type)


def newest_checkpoint(repo: str) -> str:
    from huggingface_hub import HfApi

    def step_of(name: str) -> int:
        match = re.search(r"step_(\d+)", name)
        return int(match.group(1)) if match else -1

    names = [n for n in HfApi().list_repo_files(repo)
             if n.startswith("step_") and n.endswith(".pt") and "pre_a4" not in n]
    if not names:
        raise SystemExit(f"no step_*.pt checkpoint in {repo}")
    return max(names, key=step_of)


class Scorer:
    def __init__(self, model, config, device, patch: int):
        self.model, self.config, self.device, self.patch = model, config, device, patch
        self.amp = device.type == "cuda"

    @torch.no_grad()
    def logprobs(self, ids: torch.Tensor, valid: torch.Tensor, t: torch.Tensor,
                 n_loops: int | None) -> torch.Tensor:
        """Log-probabilities over the 258 clean byte IDs, (B, T, 258)."""
        kwargs = {"attention_mask": valid}
        if n_loops is not None and hasattr(self.model, "rdt_config"):
            kwargs["n_loops"] = n_loops
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            self_cond = None
            if getattr(self.config, "use_self_cond", False):
                first, _ = self.model(ids, t, **kwargs)
                self_cond = self_cond_vector(first, self.model.embed.weight, self.config.vocab_size)
            logits, _ = self.model(ids, t, self_cond=self_cond, **kwargs)
        return torch.log_softmax(logits[..., :VOCAB_SIZE].float(), dim=-1)

    def pad(self, ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        # Byte patches group `patch` positions, so the canvas is padded to a multiple.
        length = math.ceil(len(ids) / self.patch) * self.patch
        canvas = torch.full((1, length), PAD_TOKEN_ID, dtype=torch.long)
        canvas[0, :len(ids)] = torch.tensor(ids)
        valid = torch.zeros((1, length), dtype=torch.bool)
        valid[0, :len(ids)] = True
        return canvas.to(self.device), valid.to(self.device)


def masked_byte_eval(scorer: Scorer, docs: list[list[int]], rate: float,
                     n_loops: int | None, seed: int = 0) -> tuple[float, float]:
    """Accuracy and bits per byte over a random `rate` share of bytes, hidden at once."""
    gen = torch.Generator().manual_seed(seed)
    correct = total = 0
    nats = 0.0
    t = CosineSchedule.inverse(torch.tensor([rate])).to(scorer.device)
    for doc in docs:
        ids, valid = scorer.pad(doc)
        hide = (torch.rand(ids.shape, generator=gen) < rate).to(scorer.device) & valid
        if not hide.any():
            continue
        lp = scorer.logprobs(ids.masked_fill(hide, MASK_TOKEN_ID), valid, t, n_loops)
        target = ids[hide]
        picked = lp[hide]
        nats -= picked.gather(-1, target[:, None]).sum().item()
        correct += (picked.argmax(-1) == target).sum().item()
        total += target.numel()
    return correct / total, nats / total / math.log(2)


def option_logprob(scorer: Scorer, sentence: str, option: str, n_loops: int | None) -> float:
    """log p(option bytes | rest of sentence), revealing the option one byte at a time."""
    head, tail = sentence.split("{}")
    head_b, opt_b, tail_b = head.encode(), option.encode(), tail.encode()
    ids, valid = scorer.pad(list(head_b + opt_b + tail_b))
    start = len(head_b)
    total = 0.0
    for i in range(len(opt_b)):
        canvas = ids.clone()
        canvas[0, start + i:start + len(opt_b)] = MASK_TOKEN_ID
        hidden = len(opt_b) - i
        t = CosineSchedule.inverse(torch.tensor([hidden / valid.sum().item()])).to(scorer.device)
        lp = scorer.logprobs(canvas, valid, t, n_loops)
        total += lp[0, start + i, opt_b[i]].item()
    return total


def cloze_eval(scorer: Scorer, n_loops: int | None) -> tuple[float, float, list[str]]:
    hits = hits_norm = 0
    misses = []
    for sentence, options in CLOZE:
        scores = [option_logprob(scorer, sentence, o, n_loops) for o in options]
        per_byte = [s / len(o.encode()) for s, o in zip(scores, options)]
        best = max(range(len(options)), key=scores.__getitem__)
        best_norm = max(range(len(options)), key=per_byte.__getitem__)
        hits += best == 0
        hits_norm += best_norm == 0
        if best != 0:
            misses.append(f"{sentence.format('___')}  picked {options[best]!r}, answer {options[0]!r}")
    return hits / len(CLOZE), hits_norm / len(CLOZE), misses


def load_val(path: str, count: int, length: int) -> list[list[int]]:
    opener = gzip.open if path.endswith(".gz") else open
    docs = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            ids = record.get("input_ids") or list(record.get("text", "").encode())
            ids = [i for i in ids if i < VOCAB_SIZE][:length]
            if len(ids) >= 64:
                docs.append(ids)
            if len(docs) >= count:
                break
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ckpt_repo", default="")
    parser.add_argument("--data_repo", default="")
    parser.add_argument("--checkpoint", default="", help="local checkpoint path")
    parser.add_argument("--val_file", default="", help="local val .jsonl or .jsonl.gz")
    parser.add_argument("--docs", type=int, default=0, help="val documents (default 32 GPU, 8 CPU)")
    parser.add_argument("--length", type=int, default=0, help="bytes per doc (default 4096 GPU, 1024 CPU)")
    parser.add_argument("--skip_generate", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = device.type == "cuda"
    # A CPU forward over 4096 bytes takes seconds, so CPU runs score less text.
    docs_n = args.docs or (32 if gpu else 8)
    length = args.length or (4096 if gpu else 1024)

    name = args.checkpoint
    if not name:
        name = newest_checkpoint(args.ckpt_repo)
        print(f"checkpoint: {args.ckpt_repo}/{name}", flush=True)
        path = fetch(args.ckpt_repo, name)
    else:
        path = name
    val_path = args.val_file or fetch(args.data_repo, "val.jsonl.gz", "dataset")

    ns = argparse.Namespace(checkpoint=path, trust_checkpoint=False, moe_layers_override=None)
    model, ckpt, config = load_model_from_checkpoint(ns, device)
    model.eval()
    rdt = getattr(model, "rdt_config", None)
    patch = config.byte_patch_size if getattr(config, "use_byte_patches", False) else 1
    scorer = Scorer(model, config, device, patch)
    step = ckpt.get("global_step", ckpt.get("step", "?"))
    print(f"step {step}, device {device}, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params",
          flush=True)

    loops = [None]
    if rdt is not None:
        top = rdt.max_loop_iters
        loops = sorted({1, max(1, top // 2), top, top + 1})
        print(f"recurrence: trained with {rdt.min_loop_iters}-{top} loops; "
              f"{top + 1} tests depth extrapolation", flush=True)

    docs = load_val(val_path, docs_n, length)
    print(f"\n1) masked-byte prediction on {len(docs)} held-out docs x {length} bytes", flush=True)
    print(f"{'loops':>6} {'mask':>5} {'acc':>7} {'bits/byte':>10}")
    started = time.time()
    for n in loops:
        for rate in (0.15, 0.5, 0.9):
            acc, bpb = masked_byte_eval(scorer, docs, rate, n)
            print(f"{str(n or 'ckpt'):>6} {rate:>5.2f} {acc:>7.1%} {bpb:>10.3f}", flush=True)
    print(f"({time.time() - started:.0f} s)")

    best_loops = loops[-2] if len(loops) > 1 else None
    print(f"\n2) multiple-choice cloze, {len(CLOZE)} items, 4 options (chance 25%), "
          f"loops={best_loops or 'ckpt'}", flush=True)
    acc, acc_norm, misses = cloze_eval(scorer, best_loops)
    print(f"accuracy {acc:.0%} (total log-prob), {acc_norm:.0%} (per-byte log-prob)")
    for miss in misses:
        print("  miss:", miss)

    if args.skip_generate:
        return
    print("\n3) generations (192 bytes, 64 steps, confidence remasking, temperature 0.6)", flush=True)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for prompt in PROMPTS:
        started = time.time()
        out = subprocess.run(
            [sys.executable, "sample.py", "--checkpoint", path, "--prompt", prompt,
             "--length", "192", "--steps", "64", "--temperature", "0.6",
             "--remask", "confidence", "--seed", "0"],
            cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        took = time.time() - started
        text = out.stdout.strip() or out.stderr.strip()[-600:]
        print(f"--- prompt {prompt!r} ({took:.1f} s incl. load)\n{text}\n", flush=True)


if __name__ == "__main__":
    main()
