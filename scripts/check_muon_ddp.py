# SPDX-License-Identifier: Apache-2.0
"""Check the Muon changes on the GPUs that train the model (Kaggle T4 x2).

    torchrun --standalone --nproc_per_node 2 scripts/check_muon_ddp.py

1. Accuracy: Newton-Schulz in bf16 and fp16 against fp32, on the model's matrix shapes.
2. Speed: one Muon step over the real model's matrices, old way (bf16, every rank does
   everything) against new (the device's NS dtype, work split across ranks).
3. Agreement: after the split step every rank holds bit-identical weights, equal to a
   local unsplit step with the same dtype.
"""
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yeoubi.muon as M  # noqa: E402
from yeoubi.muon import Muon, _newton_schulz5, split_params_for_muon  # noqa: E402
from yeoubi.rdt import BitRDTTransformer, RDTConfig  # noqa: E402


def timed(fn, reps=5):
    fn()
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.time() - start) / reps


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    say = print if rank == 0 else (lambda *a, **k: None)
    say(f"{torch.cuda.get_device_name(0)} x{world}, capability {torch.cuda.get_device_capability(0)}, "
        f"NS dtype now {M._ns_dtype('cuda', 0)}")

    model = BitRDTTransformer(RDTConfig(hidden_dim=768, n_heads=12, ffn_dim=2048)).to(dev)
    for t in model.state_dict().values():   # DDP starts every rank from rank 0's weights
        dist.broadcast(t, 0)
    muon_params, _ = split_params_for_muon(model)
    say(f"{len(muon_params)} Muon matrices, {sum(p.numel() for p in muon_params) / 1e6:.1f}M weights")

    # 1. accuracy against fp32
    g = torch.Generator(device=dev).manual_seed(0)
    for shape in sorted({tuple(p.shape) for p in muon_params}, key=lambda s: -s[0] * s[1])[:3]:
        G = torch.randn(shape, generator=g, device=dev)
        orig = M._ns_dtype
        M._ns_dtype = lambda *a: torch.float64   # reference: the same iteration in double
        ref = _newton_schulz5(G).float()
        for dtype in (torch.bfloat16, torch.float16):
            M._ns_dtype = lambda *a, d=dtype: d
            out = _newton_schulz5(G)
            cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
            say(f"  {shape} {str(dtype)[6:]:>8}: cosine to double {cos:.6f}, max abs diff "
                f"{(out - ref).abs().max().item():.4f}")
        M._ns_dtype = orig

    # 2. speed of one optimizer step over the real matrices
    for p in muon_params:
        p.grad = torch.randn(p.shape, generator=g, device=dev) * 1e-3
    for q in muon_params:   # same gradients on every rank, as after DDP's all-reduce
        dist.broadcast(q.grad, 0)
    opt = Muon(muon_params, lr=0.0, weight_decay=0.0)   # lr 0: time it without moving weights

    def old_step():   # bf16, unsplit: what training did before
        orig, init = M._ns_dtype, M.dist.is_initialized
        M._ns_dtype, M.dist.is_initialized = (lambda *a: torch.bfloat16), (lambda: False)
        try:
            opt.step()
        finally:
            M._ns_dtype, M.dist.is_initialized = orig, init

    t_old = timed(old_step)
    t_new = timed(opt.step)
    say(f"  Muon step: old {t_old * 1000:.0f} ms, new {t_new * 1000:.0f} ms "
        f"(saves {(t_old - t_new) * 1000:.0f} ms per optimizer step)")

    # 3. agreement: split step == local step, identical on every rank
    opt = Muon(muon_params, lr=0.02, weight_decay=0.005)
    before = [p.detach().clone() for p in muon_params]
    opt.step()
    split = [p.detach().clone() for p in muon_params]
    for p, b in zip(muon_params, before):
        p.data.copy_(b)
    opt = Muon(muon_params, lr=0.02, weight_decay=0.005)
    init = M.dist.is_initialized
    M.dist.is_initialized = lambda: False
    opt.step()
    M.dist.is_initialized = init
    local_equal = all(torch.equal(a, p) for a, p in zip(split, muon_params))
    say(f"  largest split-vs-local difference: "
        f"{max((a - p).abs().max().item() for a, p in zip(split, muon_params)):.3g}")
    flat = torch.cat([s.flatten() for s in split])
    gathered = [torch.empty_like(flat) for _ in range(world)]
    dist.all_gather(gathered, flat)
    ranks_equal = all(torch.equal(gathered[0], x) for x in gathered[1:])
    say(f"  split step equals local step: {local_equal}; all ranks identical: {ranks_equal}")
    ok = torch.tensor(int(local_equal and ranks_equal), device=dev)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    say("MUON CHECK " + ("PASSED" if ok.item() else "FAILED"))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
