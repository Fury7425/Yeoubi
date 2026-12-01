# SPDX-License-Identifier: Apache-2.0
"""Wider checkpoint benchmark: public zero-shot tasks, context use, samplers and speed.

Companion to bench_checkpoint.py (reuses its loader and scorer). Sections:

1. Zero-shot tasks with standard prompts, scored by exact byte log-likelihood revealed
   left to right (what an autoregressive model's score means, computed with the
   masked denoiser): LAMBADA (last word, greedy accuracy), HellaSwag, ARC-Easy
   (4-way, per-byte normalised) and WinoGrande (2-way, partial scoring).
   For scale, GPT-2 small (124M, AR, BPE) scores about LAMBADA 46%, HellaSwag 31%,
   ARC-Easy 44%, WinoGrande 52%.
2. Context use: bits per byte on the second half of held-out docs at 50% masking,
   with the real first half, another doc's first half, and the first half masked.
   The gap says how much the model reads distant context.
3. Sampler sweep: repetition (share of repeated word 3-grams) and distinct word
   bigrams over prompted generations, for steps x remasking x temperature.
4. PyTorch forward speed at several canvas lengths, to compare with the C runtime.

    python scripts/bench_tasks.py --ckpt_repo you/yeoubi-ckpt --data_repo you/yeoubi-data
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench_checkpoint import PROMPTS, Scorer, fetch, load_val, newest_checkpoint  # noqa: E402
from yeoubi.byte_codec import MASK_TOKEN_ID  # noqa: E402
from yeoubi.diffusion import CosineSchedule  # noqa: E402
from yeoubi.sample import denoise, load_model_from_checkpoint  # noqa: E402


TAIL = 0   # masked bytes appended after the scored text; set from --tail


def continuation(scorer: Scorer, context: str, cont: str, n_loops, max_ctx: int = 1024,
                 chunk: int = 48, tail: int | None = None) -> tuple[float, int, bool]:
    """(log p(cont | context), bytes in cont, greedy decode matches cont).

    Byte i of the continuation is scored with bytes < i visible and bytes >= i masked,
    so the sum is an exact chain-rule log-likelihood. Rows for several i run as one batch.
    `tail` masked bytes after the continuation stand for the unknown rest of the text:
    training chunks never end exactly where a task's answer does.
    """
    tail = TAIL if tail is None else tail
    ctx = context.encode()[-max_ctx:]
    tgt = cont.encode()
    ids, valid = scorer.pad(list(ctx + tgt) + [MASK_TOKEN_ID] * tail)
    start, n, length = len(ctx), len(tgt), int(valid.sum())
    total, greedy = 0.0, True
    for c0 in range(0, n, chunk):
        rows = list(range(c0, min(n, c0 + chunk)))
        batch = ids.repeat(len(rows), 1)
        for k, i in enumerate(rows):
            batch[k, start + i:start + n] = MASK_TOKEN_ID
        t = CosineSchedule.inverse(torch.tensor([(n - i + tail) / length for i in rows])).to(scorer.device)
        lp = scorer.logprobs(batch, valid.expand(len(rows), -1), t, n_loops)
        r = torch.arange(len(rows), device=scorer.device)
        pos = torch.tensor([start + i for i in rows], device=scorer.device)
        want = torch.tensor([tgt[i] for i in rows], device=scorer.device)
        picked = lp[r, pos]
        total += picked.gather(-1, want[:, None]).sum().item()
        greedy &= bool((picked.argmax(-1) == want).all())
    return total, n, greedy


def choose(scorer, context: str, options: list[str], n_loops, norm: bool) -> int:
    scores = []
    for option in options:
        lp, n, _ = continuation(scorer, context, option, n_loops)
        scores.append(lp / n if norm else lp)
    return max(range(len(options)), key=scores.__getitem__)


def hellaswag_clean(text: str) -> str:
    # The same cleanup lm-evaluation-harness applies to HellaSwag's WikiHow text.
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def run_tasks(scorer, n_loops, limit: dict) -> None:
    from datasets import load_dataset

    def task(name, fn):
        started = time.time()
        try:
            acc, n, note = fn()
            print(f"{name:<11} {acc:>6.1%}  n={n:<4} {note}  ({time.time() - started:.0f} s)", flush=True)
        except Exception as error:   # one dataset failing to load must not end the run
            print(f"{name:<11} skipped: {type(error).__name__}: {str(error)[:160]}", flush=True)

    def lambada():
        ds = load_dataset("EleutherAI/lambada_openai", "default", split="test")
        ds = ds.select(range(min(limit["lambada"], len(ds))))
        hits, bits, nbytes = 0, 0.0, 0
        for row in ds:
            text = row["text"].rstrip()
            cut = text.rfind(" ")
            lp, n, greedy = continuation(scorer, text[:cut], text[cut:], n_loops)
            hits += greedy
            bits -= lp / 0.6931471805599453
            nbytes += n
        return hits / len(ds), len(ds), f"greedy last word; {bits / nbytes:.2f} bits/byte on it (chance ~0%)"

    def hellaswag():
        ds = load_dataset("Rowan/hellaswag", split="validation")
        ds = ds.select(range(min(limit["hellaswag"], len(ds))))
        hits = 0
        for row in ds:
            ctx = hellaswag_clean(row["activity_label"] + ": " + row["ctx_a"] + " " + row["ctx_b"].capitalize())
            ends = [" " + hellaswag_clean(e) for e in row["endings"]]
            hits += choose(scorer, ctx, ends, n_loops, norm=True) == int(row["label"])
        return hits / len(ds), len(ds), "acc_norm, 4-way (chance 25%)"

    def arc_easy():
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        ds = ds.select(range(min(limit["arc"], len(ds))))
        hits = 0
        for row in ds:
            ctx = f"Question: {row['question']}\nAnswer:"
            opts = [" " + o for o in row["choices"]["text"]]
            gold = row["choices"]["label"].index(row["answerKey"])
            hits += choose(scorer, ctx, opts, n_loops, norm=True) == gold
        return hits / len(ds), len(ds), "acc_norm, mostly 4-way (chance ~25%)"

    def winogrande():
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        ds = ds.select(range(min(limit["wino"], len(ds))))
        hits = 0
        for row in ds:
            cut = row["sentence"].index("_")
            suffix = row["sentence"][cut + 1:]
            # Partial scoring: the option goes into the context, only the shared rest is scored.
            scores = [continuation(scorer, row["sentence"][:cut] + o, suffix, n_loops)[0]
                      for o in (row["option1"], row["option2"])]
            hits += (scores[1] > scores[0]) == (row["answer"] == "2")
        return hits / len(ds), len(ds), "2-way, partial scoring (chance 50%)"

    print(f"{'task':<11} {'acc':>6}")
    task("LAMBADA", lambada)
    task("HellaSwag", hellaswag)
    task("ARC-Easy", arc_easy)
    task("WinoGrande", winogrande)


@torch.no_grad()
def context_use(scorer, docs, n_loops) -> None:
    gen = torch.Generator().manual_seed(0)
    sums = {"real first half": [0.0, 0], "other doc's first half": [0.0, 0], "first half masked": [0.0, 0]}
    docs = [d for d in docs if len(d) >= 2048]
    t = CosineSchedule.inverse(torch.tensor([0.5])).to(scorer.device)
    for k, doc in enumerate(docs):
        half = len(doc) // 2
        other = docs[(k + 1) % len(docs)][:half]
        ids, valid = scorer.pad(doc)
        hide = (torch.rand(ids.shape, generator=gen) < 0.5).to(scorer.device) & valid
        hide[:, :half] = False
        for name in sums:
            canvas = ids.masked_fill(hide, MASK_TOKEN_ID)
            if name.startswith("other"):
                canvas[0, :half] = torch.tensor(other, device=scorer.device)
            elif name.endswith("masked"):
                canvas[0, :half] = MASK_TOKEN_ID
            lp = scorer.logprobs(canvas, valid, t, n_loops)
            sums[name][0] -= lp[hide].gather(-1, ids[hide][:, None]).sum().item()
            sums[name][1] += int(hide.sum())
    for name, (nats, n) in sums.items():
        print(f"  {name:<24} {nats / n / 0.6931471805599453:.3f} bits/byte", flush=True)


@torch.no_grad()
def edge_probe(scorer, docs, n_loops) -> None:
    """Does ending the canvas right after the scored word hurt, and does a masked tail fix it?

    Scores one word near byte 1000 of each held-out doc, chain rule, with only left
    context visible, two ways: the canvas ends right after the word, or 64 masked bytes
    follow it (the shape of a training chunk, where text goes on past any position).
    """
    rows = {"ends after word": [0.0, 0, 0], "64 masked bytes after": [0.0, 0, 0]}
    for doc in docs:
        text = bytes(b for b in doc if b < 256).decode("utf-8", errors="ignore")
        cut = text.find(" ", 1000)
        end = text.find(" ", cut + 1)
        if cut < 0 or end < 0 or end - cut > 16:
            continue
        for name, tail in (("ends after word", 0), ("64 masked bytes after", 64)):
            lp, n, greedy = continuation(scorer, text[:cut], text[cut:end], n_loops, tail=tail)
            rows[name][0] -= lp
            rows[name][1] += n
            rows[name][2] += greedy
    for name, (nats, n, hits) in rows.items():
        words = max(len(docs), 1)
        print(f"  {name:<24} {nats / max(n, 1) / 0.6931471805599453:.3f} bits/byte, "
              f"greedy word {hits}/{words}", flush=True)


def repetition(text: str) -> tuple[float, float]:
    words = text.split()
    tri = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    bi = [tuple(words[i:i + 2]) for i in range(len(words) - 1)]
    repeated = 1 - len(set(tri)) / max(len(tri), 1)
    distinct = len(set(bi)) / max(len(bi), 1)
    return repeated, distinct


def sampler_sweep(model, device, n_loops) -> None:
    configs = [(steps, remask, temp) for steps in (64, 256) for remask in ("random", "confidence", "remdm")
               for temp in (0.6, 1.0)]
    print(f"{'steps':>5} {'remask':>10} {'temp':>4} {'rep3':>6} {'dist2':>6} {'s/sample':>8}")
    best = None
    for steps, remask, temp in configs:
        reps, dists, took = [], [], 0.0
        texts = []
        for k, prompt in enumerate(PROMPTS):
            started = time.time()
            out = denoise(model, prompt=prompt, gen_length=256, steps=steps, temperature=temp,
                          top_p=0.95, seed=k, device=device, n_loops=n_loops, remask=remask)[0]
            took += time.time() - started
            body = out[len(prompt):]
            r, d = repetition(body)
            reps.append(r)
            dists.append(d)
            texts.append(out)
        rep, dist = sum(reps) / len(reps), sum(dists) / len(dists)
        print(f"{steps:>5} {remask:>10} {temp:>4} {rep:>6.1%} {dist:>6.1%} {took / len(PROMPTS):>8.2f}", flush=True)
        if best is None or rep < best[0]:
            best = (rep, (steps, remask, temp), texts)
    print(f"\n  least repetitive: steps={best[1][0]} remask={best[1][1]} temp={best[1][2]}")
    for text in best[2]:
        print("  ---", repr(text[:260]))


@torch.no_grad()
def speed(scorer, n_loops) -> None:
    for length in (256, 1024, 4096):
        ids = torch.randint(0, 256, (1, length), device=scorer.device)
        valid = torch.ones_like(ids, dtype=torch.bool)
        t = torch.tensor([0.5], device=scorer.device)
        for _ in range(3):
            scorer.logprobs(ids, valid, t, n_loops)
        if scorer.device.type == "cuda":
            torch.cuda.synchronize()
        started = time.time()
        reps = 10
        for _ in range(reps):
            scorer.logprobs(ids, valid, t, n_loops)
        if scorer.device.type == "cuda":
            torch.cuda.synchronize()
        print(f"  n={length:<5} {1000 * (time.time() - started) / reps:7.1f} ms/forward "
              f"(fp16 autocast, ternary simulated in float)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ckpt_repo", default="")
    parser.add_argument("--data_repo", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--val_file", default="")
    parser.add_argument("--loops", type=int, default=3)
    parser.add_argument("--lambada", type=int, default=500)
    parser.add_argument("--hellaswag", type=int, default=300)
    parser.add_argument("--arc", type=int, default=300)
    parser.add_argument("--wino", type=int, default=500)
    parser.add_argument("--tail", type=int, default=0,
                        help="masked bytes after each scored answer (see edge_probe)")
    parser.add_argument("--only", default="tasks,context,sampler,speed",
                        help="comma list of tasks, edge, context, sampler, speed")
    args = parser.parse_args()
    only = set(args.only.split(","))
    global TAIL
    TAIL = args.tail

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = args.checkpoint
    if not path:
        name = newest_checkpoint(args.ckpt_repo)
        print(f"checkpoint: {args.ckpt_repo}/{name}", flush=True)
        path = fetch(args.ckpt_repo, name)
    ns = argparse.Namespace(checkpoint=path, trust_checkpoint=False, moe_layers_override=None)
    model, ckpt, config = load_model_from_checkpoint(ns, device)
    model.eval()
    patch = config.byte_patch_size if getattr(config, "use_byte_patches", False) else 1
    scorer = Scorer(model, config, device, patch)
    print(f"step {ckpt.get('step', '?')}, device {device}, loops {args.loops}", flush=True)

    if "tasks" in only:
        print("\n1) zero-shot tasks", flush=True)
        run_tasks(scorer, args.loops, {"lambada": args.lambada, "hellaswag": args.hellaswag,
                                       "arc": args.arc, "wino": args.wino})
    if "edge" in only:
        val_path = args.val_file or fetch(args.data_repo, "val.jsonl.gz", "dataset")
        print("\n1b) end-of-canvas probe: one word per held-out doc, left context only", flush=True)
        edge_probe(scorer, load_val(val_path, 100, 4096), args.loops)
    if "context" in only:
        val_path = args.val_file or fetch(args.data_repo, "val.jsonl.gz", "dataset")
        print("\n2) context use: bits/byte on the second half, 50% of it masked", flush=True)
        context_use(scorer, load_val(val_path, 32, 4096), args.loops)
    if "sampler" in only:
        print("\n3) sampler sweep, 4 prompts x 256 bytes (rep3 lower is better, dist2 higher is better)",
              flush=True)
        sampler_sweep(model, device, args.loops)
    if "speed" in only:
        print("\n4) PyTorch forward speed, batch 1", flush=True)
        speed(scorer, args.loops)


if __name__ == "__main__":
    main()
