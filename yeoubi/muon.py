# SPDX-License-Identifier: BigCode-OpenRAIL-M-1.0
# Model weights derived from this code are subject to the BigCode OpenRAIL-M license.
# Source code is licensed under Apache 2.0. See LICENSE for details.
"""
Muon optimizer for Yeoubi.

Muon (MomentUm Orthogonalized by Newton-schulz) approximately orthogonalizes
the SGD-momentum update of every weight matrix before applying it. This was
the optimizer used by DeepSeek V4 (alongside mHC) for training stability and
faster convergence, and was popularized by Keller Jordan's modded-nanogpt.

Muon is intended only for *2D weight matrices in the transformer body*.
1D parameters (RMSNorm gains, biases), embeddings, the unembedding head,
and any parameter that doesn't behave like a hidden-layer matrix should be
optimized with AdamW instead.

References:
- Keller Jordan, "Muon: An optimizer for hidden layers in neural networks",
  https://kellerjordan.github.io/posts/muon/
- DeepSeek V4 technical report (2026): Muon used jointly with manifold-
  constrained hyper-connections for 1.6T-parameter stability.

Under DDP every rank holds the same all-reduced gradients, so the Newton-Schulz
work is split: each rank orthogonalizes its share of the matrices and broadcasts
the results. Momentum buffers stay full and identical on every rank, so
checkpoints are the same as in a single-device run.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable, List

import torch
import torch.distributed as dist


@lru_cache(maxsize=None)
def _ns_dtype(device_type: str, index: int) -> torch.dtype:
    """Matmul dtype for Newton-Schulz on this device.

    bf16 on GPUs with bf16 tensor cores (compute capability 8.0+). Older GPUs such as
    the T4 (7.5) have fp16 tensor cores only and run bf16 matmuls on a slow path, so
    they use fp16: it has more mantissa than bf16, and the iteration's values stay
    far inside its range (the input is scaled to Frobenius norm 1, so every entry of
    X, X X^T and the quintic polynomial is bounded by a small constant).
    """
    if device_type == "cuda":
        return torch.bfloat16 if torch.cuda.get_device_capability(index)[0] >= 8 else torch.float16
    return torch.bfloat16 if device_type == "xpu" else torch.float32


# ---------------------------------------------------------------------------
# Newton-Schulz orthogonalization
# ---------------------------------------------------------------------------

@torch.no_grad()
def _newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7,
                    keep_dtype: bool = False) -> torch.Tensor:
    """Quintic Newton-Schulz iteration to compute the matrix sign / approximate
    orthogonalization of ``G``.

    Returns ``U @ V^T`` where ``G = U S V^T`` is the SVD of ``G``, i.e. the
    orthogonal factor of ``G``. Works in bfloat16 for speed and remains stable
    because the iteration is contractive towards the orthogonal manifold.

    The quintic coefficients (3.4445, -4.7750, 2.0315) are tuned for fast
    convergence with bounded singular values; see Keller Jordan's writeup.

    Args:
        G: 2D tensor (out_features, in_features) — typically the momentum buffer.
        steps: Newton-Schulz iterations (5 is enough in practice).
        eps: Numerical floor for the spectral-norm normalization.
        keep_dtype: Return the result in the working dtype instead of ``G``'s
            (lossless, and half the bytes to broadcast between ranks).

    Returns:
        Orthogonalized tensor with the same shape as ``G``.
    """
    if G.ndim != 2:
        raise ValueError(f"Newton-Schulz expects a 2D matrix, got shape {tuple(G.shape)}")
    a, b, c = (3.4445, -4.7750, 2.0315)

    # Half precision on accelerators (see _ns_dtype); on CPU bf16 matmuls are
    # emulated in fp32 and slower than running fp32 directly.
    X = G.to(_ns_dtype(G.device.type, G.device.index or 0))
    # Operate on the smaller dimension to keep the matmul cost down.
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T

    # Frobenius norm — an upper bound on the spectral norm, so every singular
    # value starts in [0, 1] and the quintic iteration stays contractive.
    X = X / (X.norm() + eps)

    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.T
    return X if keep_dtype else X.to(G.dtype)


# ---------------------------------------------------------------------------
# Muon optimizer
# ---------------------------------------------------------------------------

class Muon(torch.optim.Optimizer):
    """Muon optimizer for 2D weight matrices.

    The update for each parameter ``p`` with gradient ``g`` is:

        buf      = momentum * buf + g                       # heavy-ball
        update_g = (1 - momentum) * g + momentum * buf      # Nesterov (optional)
        ortho    = newton_schulz5(update_g, ns_steps)       # orthogonalize
        p       <- p * (1 - lr * weight_decay) - lr * scale * ortho

    where ``scale = sqrt(max(1, out / in))`` rescales tall matrices so the
    step size does not grow with the output dimension (the modded-nanogpt
    prescription; wide matrices are left unscaled).

    Args:
        params: Iterable of parameters (must be 2D weight matrices).
        lr: Peak learning rate. Typical values: 0.02 for transformer hidden
            layers (much higher than AdamW because the orthogonal update is
            unit-norm in singular values).
        momentum: SGD momentum coefficient (default 0.95).
        nesterov: Use Nesterov-style momentum lookahead (default True).
        ns_steps: Number of Newton-Schulz iterations (default 5).
        weight_decay: Decoupled weight decay (default 0.0; applied
            multiplicatively to ``p`` like AdamW's decoupled WD).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if ns_steps < 1:
            raise ValueError(f"Invalid ns_steps: {ns_steps}")
        defaults = dict(
            lr=lr, momentum=momentum, nesterov=nesterov,
            ns_steps=ns_steps, weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(
                        f"Muon only supports 2D parameters; got shape {tuple(p.shape)}. "
                        "Route 1D / embedding / head parameters through AdamW instead."
                    )

    @torch.no_grad()
    def step(self, closure=None):
        """Perform a single Muon update.

        Args:
            closure: Optional closure that re-evaluates the model and returns
                the loss (kept for ``torch.optim.Optimizer`` API compatibility).

        Returns:
            Loss returned by the closure if provided, else ``None``.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Every rank sees the same all-reduced gradients and so skips the same
        # parameters; rank r orthogonalizes items r, r + world, ... and broadcasts.
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        rank = dist.get_rank() if world > 1 else 0
        items, orthos = [], []   # (param, group), orthogonalized update in the NS dtype
        for group in self.param_groups:
            momentum = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.dtype != torch.float32:
                    g = g.to(torch.float32)

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                buf = state["momentum_buffer"]

                buf.mul_(momentum).add_(g)
                if len(items) % world == rank:
                    update = g.add(buf, alpha=momentum) if group["nesterov"] else buf
                    orthos.append(_newton_schulz5(update, steps=group["ns_steps"], keep_dtype=True))
                else:   # filled by the owning rank's broadcast below
                    orthos.append(torch.empty(p.shape, dtype=_ns_dtype(p.device.type, p.device.index or 0),
                                              device=p.device))
                items.append((p, group))
        if world > 1:
            # ponytail: one broadcast per matrix (~120 small collectives); bucket them
            # into one flat all-gather if this ever shows up in a profile.
            works = [dist.broadcast(o, src=i % world, async_op=True) for i, o in enumerate(orthos)]
            for work in works:
                work.wait()

        for (p, group), ortho in zip(items, orthos):
            lr, wd = group["lr"], group["weight_decay"]
            # Aspect-ratio scaling so the step size is shape-invariant.
            out_dim, in_dim = p.shape
            scale = max(1.0, out_dim / in_dim) ** 0.5

            if wd != 0.0:
                p.mul_(1.0 - lr * wd)
            p.add_(ortho.to(p.dtype), alpha=-lr * scale)

        return loss


# ---------------------------------------------------------------------------
# Parameter routing: who goes to Muon vs AdamW
# ---------------------------------------------------------------------------

def split_params_for_muon(model: torch.nn.Module) -> tuple[List[torch.nn.Parameter], List[torch.nn.Parameter]]:
    """Partition model parameters into (muon_params, adamw_params).

    Routing rules:
    - 2D weight matrices in the transformer body go to Muon. This includes
      ``BitLinear.latent_weight`` (Q/K/V/O projections, FFN up/gate/down,
      RDT injection / LoRA matrices) and ``Int8Linear.weight`` (MoE router).
    - The token embedding, the unembedding (LM) head, every 1D parameter
      (RMSNorm gains, biases) and the noise-embedding MLP go to AdamW.
      Following standard Muon practice (modded-nanogpt), embedding and head
      tensors stay with AdamW even though they are 2D.

    Args:
        model: The model whose parameters should be routed.

    Returns:
        ``(muon_params, adamw_params)`` lists, suitable for passing as the
        ``params`` argument of each optimizer.
    """
    muon_params: List[torch.nn.Parameter] = []
    adamw_params: List[torch.nn.Parameter] = []

    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in seen:
            continue
        seen.add(id(p))

        is_embedding = name.endswith("embed.weight") or ".embed." in name
        is_unembed = name.endswith("unembed.weight") or name.startswith("unembed.")
        is_noise_embed = ".noise_embed." in name or name.startswith("noise_embed.")
        # byte_codec.subposition is a (patch_size, hidden_dim) position table;
        # 2D by shape only. Orthogonalizing it is meaningless.
        is_position_table = name.endswith("subposition")

        if p.ndim == 2 and not (
            is_embedding or is_unembed or is_noise_embed or is_position_table
        ):
            muon_params.append(p)
        else:
            adamw_params.append(p)

    return muon_params, adamw_params
