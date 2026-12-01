# SPDX-License-Identifier: Apache-2.0
"""Compare a Yeoubi checkpoint with small open models (<1B) on one harness.

Every model is scored the same way, so the numbers are comparable across tokenizers
and across autoregressive vs masked-diffusion models:

- Zero-shot tasks (LAMBADA, HellaSwag, ARC-Easy, ARC-Challenge, PIQA, OpenBookQA, SciQ,
  WinoGrande) with lm-evaluation-harness style prompts. An answer's score is its exact
  log-likelihood given the context; "acc_norm" divides it by the answer's UTF-8 bytes.
  Autoregressive models score tokens left to right; Yeoubi scores bytes left to right
  with the rest of the answer masked and 64 masked bytes after it (see bench_tasks.py,
  edge_probe, for why).
- Bits per byte on WikiText-2 test passages: total NLL / total bytes, tokenizer-free.
  For Yeoubi both the left-to-right chain rule (comparable to AR models) and the
  MDLM ELBO (its training objective, an upper bound) are reported.
- Generation: two samples per prompt, scored by a judge LM (bits per byte of the
  continuation under the judge; lower reads as more fluent) plus word 3-gram
  repetition. Low judge bpb with high repetition means degenerate loops.

Each model writes <out>/<name>.json, so a dropped Colab session loses one model at most:

    python scripts/compare_small.py --models yeoubi,gpt2,smollm2-135m --ckpt_repo you/yeoubi-ckpt
    python scripts/compare_small.py --judge          # score every saved generation
    python scripts/compare_small.py --report         # print the comparison table
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LN2 = math.log(2)

# name -> (HF repo, params, pretraining tokens as published). Yeoubi's token figure is
# its bytes / ~4.2 bytes per English BPE token, for scale only.
BASELINES = {
    "gpt2": ("openai-community/gpt2", "124M", "~10B (WebText, multiple epochs)"),
    "pythia-160m": ("EleutherAI/pythia-160m", "162M", "300B"),
    "smollm2-135m": ("HuggingFaceTB/SmolLM2-135M", "135M", "2T"),
    "smollm2-360m": ("HuggingFaceTB/SmolLM2-360M", "362M", "4T"),
    "qwen2.5-0.5b": ("Qwen/Qwen2.5-0.5B", "494M", "18T"),
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B-Base", "596M", "36T"),
}
JUDGE = "Qwen/Qwen2.5-1.5B"

PROMPTS = [
    "The history of the Roman Empire",
    "Photosynthesis is the process by which",
    "In the morning, she walked to the market and",
    "The best way to learn a new language is",
    "Scientists have recently discovered that",
    "The city council voted on Tuesday to",
    "Once upon a time, in a small village,",
    "The main difference between a virus and a bacterium is",
]

LIMITS = {"lambada": 500, "hellaswag": 500, "arc_easy": 500, "arc_challenge": 300,
          "piqa": 500, "openbookqa": 500, "sciq": 500, "winogrande": 500}
# lm-evaluation-harness's headline metric for each task.
HEADLINE = {"lambada": "acc", "hellaswag": "acc_norm", "arc_easy": "acc_norm",
            "arc_challenge": "acc_norm", "piqa": "acc_norm", "openbookqa": "acc_norm",
            "sciq": "acc", "winogrande": "acc"}
CHANCE = {"lambada": 0.0, "hellaswag": 0.25, "arc_easy": 0.25, "arc_challenge": 0.25,
          "piqa": 0.5, "openbookqa": 0.25, "sciq": 0.25, "winogrande": 0.5}


# --------------------------------------------------------------------------- tasks

def _clean_hellaswag(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def load_task(name: str, limit: int) -> list[dict]:
    """Items: {kind, ctx, options, gold}; for winogrande ctx is per option and options
    holds the shared suffix. Taken in dataset order, so every model sees the same items."""
    from datasets import load_dataset

    def take(ds):
        return ds.select(range(min(limit, len(ds))))

    items = []
    if name == "lambada":
        for row in take(load_dataset("EleutherAI/lambada_openai", "default", split="test")):
            text = row["text"].rstrip()
            cut = text.rfind(" ")
            items.append({"kind": "lambada", "ctx": text[:cut], "options": [text[cut:]], "gold": 0})
    elif name == "hellaswag":
        for row in take(load_dataset("Rowan/hellaswag", split="validation")):
            ctx = _clean_hellaswag(row["activity_label"] + ": " + row["ctx_a"] + " " + row["ctx_b"].capitalize())
            items.append({"kind": "mc", "ctx": ctx, "options": [" " + _clean_hellaswag(e) for e in row["endings"]],
                          "gold": int(row["label"])})
    elif name in ("arc_easy", "arc_challenge"):
        config = "ARC-Easy" if name == "arc_easy" else "ARC-Challenge"
        for row in take(load_dataset("allenai/ai2_arc", config, split="test")):
            labels = row["choices"]["label"]
            if row["answerKey"] not in labels:
                continue
            items.append({"kind": "mc", "ctx": f"Question: {row['question']}\nAnswer:",
                          "options": [" " + o for o in row["choices"]["text"]],
                          "gold": labels.index(row["answerKey"])})
    elif name == "piqa":
        ds = None
        for repo in ("baber/piqa", "ybisk/piqa"):
            try:
                ds = load_dataset(repo, split="validation")
                break
            except Exception:   # the original repo needs a loading script newer datasets refuse
                continue
        if ds is None:
            raise RuntimeError("no loadable PIQA copy")
        for row in take(ds):
            items.append({"kind": "mc", "ctx": f"Question: {row['goal']}\nAnswer:",
                          "options": [" " + row["sol1"], " " + row["sol2"]], "gold": int(row["label"])})
    elif name == "openbookqa":
        for row in take(load_dataset("allenai/openbookqa", "main", split="test")):
            items.append({"kind": "mc", "ctx": row["question_stem"],
                          "options": [" " + o for o in row["choices"]["text"]],
                          "gold": row["choices"]["label"].index(row["answerKey"])})
    elif name == "sciq":
        for row in take(load_dataset("allenai/sciq", split="test")):
            ctx = f"{row['support'].strip()}\nQuestion: {row['question']}\nAnswer:".lstrip()
            opts = [row["correct_answer"], row["distractor1"], row["distractor2"], row["distractor3"]]
            items.append({"kind": "mc", "ctx": ctx, "options": [" " + o for o in opts], "gold": 0})
    elif name == "winogrande":
        for row in take(load_dataset("allenai/winogrande", "winogrande_xl", split="validation")):
            cut = row["sentence"].index("_")
            pre = row["sentence"][:cut]
            items.append({"kind": "wino", "ctx": [pre + row["option1"], pre + row["option2"]],
                          "options": [row["sentence"][cut + 1:]], "gold": 0 if row["answer"] == "1" else 1})
    else:
        raise ValueError(name)
    return items


def run_task(model, name: str, limit: int) -> dict:
    items = load_task(name, limit)
    hits = hits_norm = 0
    bits = nbytes = 0
    for item in items:
        if item["kind"] == "wino":
            pairs = [(c, item["options"][0]) for c in item["ctx"]]
        else:
            pairs = [(item["ctx"], o) for o in item["options"]]
        scores = model.score_many(pairs)
        if item["kind"] == "lambada":
            lp, n, greedy = scores[0]
            hits += greedy
            hits_norm += greedy
            bits -= lp / LN2
            nbytes += n
            continue
        total = [s[0] for s in scores]
        norm = [s[0] / max(s[1], 1) for s in scores]
        hits += max(range(len(total)), key=total.__getitem__) == item["gold"]
        hits_norm += max(range(len(norm)), key=norm.__getitem__) == item["gold"]
    n = len(items)
    out = {"n": n, "acc": hits / n, "acc_norm": hits_norm / n}
    if nbytes:
        out["answer_bits_per_byte"] = bits / nbytes
    return out


def wikitext_passages(count: int = 24, size: int = 512) -> list[str]:
    from datasets import load_dataset

    text = "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    data = text.encode()
    step = len(data) // (count + 1)
    passages = []
    for k in range(1, count + 1):
        start = data.find(b" ", k * step) + 1     # begin on a word boundary
        chunk = data[start:start + size].decode("utf-8", errors="ignore")
        passages.append(chunk[:chunk.rfind(" ")])
    return passages


# --------------------------------------------------------------------------- models

class HFModel:
    def __init__(self, repo: str, device: torch.device):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(repo)
        # fp32: these are small, and the T4 has no bf16 while Qwen overflows in fp16.
        self.model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float32).to(device).eval()
        self.device = device
        self.start = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        self.max_len = getattr(self.model.config, "max_position_embeddings", 2048)

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    @torch.no_grad()
    def score_many(self, pairs, max_ctx: int = 1024):
        out = []
        for ctx, cont in pairs:
            ctx = ctx.encode()[-max_ctx:].decode("utf-8", errors="ignore")
            c_ids = self.encode(ctx) if ctx else []
            x_ids = self.encode(cont)
            ids = [self.start] + c_ids + x_ids
            ids = ids[-self.max_len:]
            inp = torch.tensor([ids], device=self.device)
            logp = torch.log_softmax(self.model(inp).logits[0].float(), -1)
            k = len(x_ids)
            pred = logp[-k - 1:-1]
            want = torch.tensor(x_ids, device=self.device)
            lp = pred.gather(-1, want[:, None]).sum().item()
            out.append((lp, len(cont.encode()), bool((pred.argmax(-1) == want).all())))
        return out

    def wikitext_bpb(self, passages) -> dict:
        nats = 0.0
        nbytes = 0
        for p in passages:
            lp, n, _ = self.score_many([("", p)])[0]
            nats -= lp
            nbytes += n
        return {"chain_rule": nats / nbytes / LN2}

    @torch.no_grad()
    def generate(self, prompt: str, seed: int) -> str:
        torch.manual_seed(seed)
        ids = torch.tensor([[self.start] + self.encode(prompt)], device=self.device)
        out = self.model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=0.8,
                                  top_p=0.95, max_new_tokens=96, pad_token_id=self.tok.eos_token_id)
        text = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        return text.encode()[:256].decode("utf-8", errors="ignore")


class YeoubiModel:
    def __init__(self, ckpt_repo: str, checkpoint: str, device: torch.device, loops: int, tail: int):
        from bench_checkpoint import Scorer, fetch, newest_checkpoint
        from yeoubi.sample import load_model_from_checkpoint

        path = checkpoint or fetch(ckpt_repo, newest_checkpoint(ckpt_repo))
        ns = argparse.Namespace(checkpoint=path, trust_checkpoint=False, moe_layers_override=None)
        self.model, ckpt, config = load_model_from_checkpoint(ns, device)
        self.model.eval()
        self.step = ckpt.get("step")
        self.patch = config.byte_patch_size if getattr(config, "use_byte_patches", False) else 1
        self.scorer = Scorer(self.model, config, device, self.patch)
        self.device, self.loops, self.tail = device, loops, tail

    @torch.no_grad()
    def score_many(self, pairs, max_ctx: int = 1024, max_rows: int = 96):
        """Exact left-to-right byte log-likelihood of each continuation, all rows of all
        pairs batched together (byte i of an answer: bytes < i visible, >= i masked)."""
        from yeoubi.byte_codec import MASK_TOKEN_ID, PAD_TOKEN_ID
        from yeoubi.diffusion import CosineSchedule

        rows = []   # (pair, canvas, position, target, mask fraction)
        for k, (ctx, cont) in enumerate(pairs):
            ctx_b, tgt = ctx.encode()[-max_ctx:], cont.encode()
            base = list(ctx_b + tgt) + [MASK_TOKEN_ID] * self.tail
            start, n = len(ctx_b), len(tgt)
            for i in range(n):
                canvas = base[:start + i] + [MASK_TOKEN_ID] * (n - i) + base[start + n:]
                rows.append((k, canvas, start + i, tgt[i], (n - i + self.tail) / len(base)))
        lp = [0.0] * len(pairs)
        greedy = [True] * len(pairs)
        rows.sort(key=lambda r: len(r[1]))
        for c0 in range(0, len(rows), max_rows):
            chunk = rows[c0:c0 + max_rows]
            width = math.ceil(max(len(r[1]) for r in chunk) / self.patch) * self.patch
            ids = torch.full((len(chunk), width), PAD_TOKEN_ID, dtype=torch.long)
            valid = torch.zeros((len(chunk), width), dtype=torch.bool)
            for j, r in enumerate(chunk):
                ids[j, :len(r[1])] = torch.tensor(r[1])
                valid[j, :len(r[1])] = True
            t = CosineSchedule.inverse(torch.tensor([r[4] for r in chunk]))
            logp = self.scorer.logprobs(ids.to(self.device), valid.to(self.device), t.to(self.device), self.loops)
            pos = torch.tensor([r[2] for r in chunk], device=self.device)
            want = torch.tensor([r[3] for r in chunk], device=self.device)
            picked = logp[torch.arange(len(chunk), device=self.device), pos]
            got = picked.gather(-1, want[:, None])[:, 0].tolist()
            hit = (picked.argmax(-1) == want).tolist()
            for r, g, h in zip(chunk, got, hit):
                lp[r[0]] += g
                greedy[r[0]] &= h
        return [(lp[k], len(c.encode()), greedy[k]) for k, (_, c) in enumerate(pairs)]

    @torch.no_grad()
    def wikitext_bpb(self, passages, t_samples: int = 32) -> dict:
        from yeoubi.byte_codec import MASK_TOKEN_ID

        chain = self.score_many([("", p) for p in passages])
        chain_bpb = -sum(s[0] for s in chain) / sum(s[1] for s in chain) / LN2
        # MDLM NELBO for the cosine schedule: E_t[w(t) * sum masked CE] / length,
        # w(t) = (pi/2) cot(pi t / 4), estimated on a stratified grid of t.
        gen = torch.Generator().manual_seed(0)
        nats = 0.0
        nbytes = 0
        for p in passages:
            ids, valid = self.scorer.pad(list(p.encode()))
            length = int(valid.sum())
            total = 0.0
            for j in range(t_samples):
                t = (j + 0.5) / t_samples
                prob = 1 - math.cos(math.pi * t / 2)
                hide = (torch.rand(ids.shape, generator=gen) < prob).to(self.device) & valid
                if not hide.any():
                    continue
                logp = self.scorer.logprobs(ids.masked_fill(hide, MASK_TOKEN_ID), valid,
                                            torch.tensor([t], device=self.device), self.loops)
                ce = -logp[hide].gather(-1, ids[hide][:, None]).sum().item()
                total += (math.pi / 2) / math.tan(math.pi * t / 4) * ce
            nats += total / t_samples
            nbytes += length
        return {"chain_rule": chain_bpb, "elbo": nats / nbytes / LN2}

    def generate(self, prompt: str, seed: int) -> str:
        from yeoubi.sample import denoise

        # remdm at 0.6 had no repeated 3-grams in bench_tasks.py's sweep; confidence looped.
        out = denoise(self.model, prompt=prompt, gen_length=len(prompt.encode()) + 256, steps=64,
                      temperature=0.6, top_p=0.95, seed=seed, device=self.device,
                      n_loops=self.loops, remask="remdm")[0]
        return out[len(prompt):]


# --------------------------------------------------------------------------- stages

def repetition(text: str) -> float:
    words = text.split()
    tri = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return 1 - len(set(tri)) / max(len(tri), 1)


def evaluate(name: str, model, args) -> dict:
    result = {"model": name, "tasks": {}}
    for task in args.tasks.split(","):
        started = time.time()
        try:
            result["tasks"][task] = run_task(model, task, LIMITS[task] if args.limit == 0 else args.limit)
            m = result["tasks"][task]
            print(f"  {task:<14} acc {m['acc']:.3f}  acc_norm {m['acc_norm']:.3f}  n={m['n']}  "
                  f"({time.time() - started:.0f} s)", flush=True)
        except Exception as error:   # one dataset failing to load must not end the run
            print(f"  {task:<14} skipped: {type(error).__name__}: {str(error)[:160]}", flush=True)
    started = time.time()
    result["wikitext_bpb"] = model.wikitext_bpb(wikitext_passages())
    print(f"  wikitext bpb   {result['wikitext_bpb']}  ({time.time() - started:.0f} s)", flush=True)
    gens = []
    started = time.time()
    for k, prompt in enumerate(PROMPTS):
        for seed in (0, 1):
            gens.append({"prompt": prompt, "seed": seed, "text": model.generate(prompt, seed)})
    result["generations"] = gens
    result["gen_seconds"] = time.time() - started
    print(f"  generations    {len(gens)} in {result['gen_seconds']:.0f} s; e.g. {gens[0]['text'][:120]!r}",
          flush=True)
    return result


def judge(out_dir: str, device) -> None:
    files = [f for f in sorted(os.listdir(out_dir)) if f.endswith(".json")]
    j = HFModel(JUDGE, device)
    for f in files:
        path = os.path.join(out_dir, f)
        result = json.load(open(path, encoding="utf-8"))
        nats = 0.0
        nbytes = 0
        reps = []
        for g in result.get("generations", []):
            if not g["text"].strip():
                continue
            lp, n, _ = j.score_many([(g["prompt"], g["text"])], max_ctx=4096)[0]
            nats -= lp
            nbytes += n
            reps.append(repetition(g["text"]))
        result["judge"] = {"model": JUDGE, "bits_per_byte": nats / max(nbytes, 1) / LN2,
                           "rep3": sum(reps) / max(len(reps), 1)}
        json.dump(result, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"  {result['model']:<14} judge bpb {result['judge']['bits_per_byte']:.3f}  "
              f"rep3 {result['judge']['rep3']:.1%}", flush=True)


def dump_blind(out_dir: str, seed: int = 0) -> None:
    """Print every generation under a random code, for an outside judge; the code-to-model
    key goes to <out>/blind_key.json and is printed last."""
    import random

    samples = []
    for f in sorted(os.listdir(out_dir)):
        if f.endswith(".json") and f != "blind_key.json":
            r = json.load(open(os.path.join(out_dir, f), encoding="utf-8"))
            samples += [(r["model"], g) for g in r.get("generations", [])]
    random.Random(seed).shuffle(samples)
    key = {}
    for k, (model, g) in enumerate(samples):
        code = f"S{k:03d}"
        key[code] = model
        print(f"### {code}\nPROMPT: {g['prompt']}\nCONTINUATION: {g['text'][:256]!r}\n")
    json.dump(key, open(os.path.join(out_dir, "blind_key.json"), "w"), indent=0)
    print("KEY " + json.dumps(key))


def report(out_dir: str) -> None:
    results = [json.load(open(os.path.join(out_dir, f), encoding="utf-8"))
               for f in sorted(os.listdir(out_dir)) if f.endswith(".json") and f != "blind_key.json"]
    tasks = list(LIMITS)
    head = ["model", "params", "train tokens"] + tasks + ["avg", "wiki bpb", "judge bpb", "rep3", "gen bytes/s"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in results:
        meta = BASELINES.get(r["model"], (None, "109M (ternary)", r.get("train_tokens", "?")))
        cells = [r["model"], meta[1], meta[2]]
        vals = []
        for t in tasks:
            m = r["tasks"].get(t)
            if m is None:
                cells.append("-")
                continue
            v = m[HEADLINE[t]]
            vals.append(v)
            cells.append(f"{100 * v:.1f}")
        cells.append(f"{100 * sum(vals) / len(vals):.1f}" if vals else "-")
        wb = r.get("wikitext_bpb", {})
        cells.append(f"{wb.get('chain_rule', float('nan')):.3f}"
                     + (f" (ELBO {wb['elbo']:.3f})" if "elbo" in wb else ""))
        jd = r.get("judge", {})
        cells.append(f"{jd['bits_per_byte']:.3f}" if jd else "-")
        cells.append(f"{100 * jd['rep3']:.0f}%" if jd else "-")
        gen_bytes = sum(len(g["text"].encode()) for g in r.get("generations", []))
        cells.append(f"{gen_bytes / r['gen_seconds']:.0f}" if r.get("gen_seconds") else "-")
        print("| " + " | ".join(cells) + " |")
    print("\nchance: " + ", ".join(f"{t} {100 * CHANCE[t]:.0f}%" for t in tasks)
          + "; n per task: " + ", ".join(f"{t} {LIMITS[t]}" for t in tasks))
    # Same GPU, batch 1, PyTorch eager for every model: HF generate (fp32, KV cache) for the
    # AR models, sample.denoise (64 steps per 256 bytes, no cache) for Yeoubi. Divide by
    # ~4.2 for English BPE tokens/s. Engine choice dominates these numbers; time Yeoubi's
    # deployment speed with the C runtime (scripts/colab_runtime_bench.sh).
    print("gen bytes/s: bytes generated / wall time over 16 samples of ~256 bytes, PyTorch eager, batch 1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", default="yeoubi," + ",".join(BASELINES))
    parser.add_argument("--tasks", default=",".join(LIMITS))
    parser.add_argument("--limit", type=int, default=0, help="items per task (0 = the LIMITS table)")
    parser.add_argument("--ckpt_repo", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--loops", type=int, default=3)
    parser.add_argument("--tail", type=int, default=64)
    parser.add_argument("--out", default="compare_results")
    parser.add_argument("--redo", action="store_true", help="re-run models that already have results")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--dump_blind", action="store_true", help="print generations under random codes")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.report:
        return report(args.out)
    if args.dump_blind:
        return dump_blind(args.out)
    if args.judge:
        return judge(args.out, device)
    for name in args.models.split(","):
        path = os.path.join(args.out, f"{name}.json")
        if os.path.exists(path) and not args.redo:
            print(f"{name}: already done ({path})")
            continue
        print(f"== {name}", flush=True)
        if name == "yeoubi":
            model = YeoubiModel(args.ckpt_repo, args.checkpoint, device, args.loops, args.tail)
        else:
            model = HFModel(BASELINES[name][0], device)
        result = evaluate(name, model, args)
        if name == "yeoubi":
            result["train_tokens"] = (f"~{model.step * 65536 / 1e9:.1f}B bytes (~{model.step * 65536 / 4.2e9:.1f}B "
                                      f"token-equiv), step {model.step}")
            result["loops"] = args.loops
        json.dump(result, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
