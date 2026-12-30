"""Sparse attention over tokens that are alike, instead of tokens that are neighbours.

A sparse kernel reads whole blocks of keys for whole blocks of queries. That works best when the 64 queries of a block
want the same keys. So the queries of every head are first put in an order in which similar ones are together; Comfy
Kitchen's kernel does the same for the keys, reads the most important key blocks exactly and the rest as one summary
per block. Sound and text are exact, as keys and as queries. The idea of sorting both sides comes from Mamad-Attn by
mamad8c; the code here is our own."""

from __future__ import annotations

import torch
from torch import Tensor

BLOCK = 64
DIMS, BITS = 6, 5  # directions that make up the sorting code, and the steps in each


def similar_order(x: Tensor, metric: Tensor | None = None) -> Tensor:
    """``x`` [H, N, D] -> places [H, N] in which similar rows are neighbours: the rows are sorted along a Morton curve
    through their main directions. ``metric`` [H, D, D]: compare ``x @ metric``."""
    heads, rows, _ = x.shape
    some = x[:, torch.linspace(0, rows - 1, min(rows, 4096), device=x.device).long()].float()
    if metric is not None:
        some = some @ metric
    size = some.norm(dim=2, keepdim=True).clamp_min(1e-20)
    unit = some / size
    mean = unit.mean(1, keepdim=True)
    unit = unit - mean
    main = torch.linalg.eigh(unit.transpose(1, 2) @ unit)[1].flip(2)[:, :, :DIMS]
    spread = (unit @ main).std(1, keepdim=True).clamp_min(1e-20)
    code = torch.zeros((heads, rows), dtype=torch.int64, device=x.device)
    for h in range(heads):
        y = x[h].float()
        if metric is not None:
            y = y @ metric[h]
        y = ((y / y.norm(dim=1, keepdim=True).clamp_min(1e-20) - mean[h]) @ main[h]) / spread[h]
        steps = (torch.special.ndtr(y) * (1 << BITS)).long().clamp_(0, (1 << BITS) - 1)
        for bit in range(BITS - 1, -1, -1):
            for d in range(DIMS):
                code[h] = code[h] * 2 + ((steps[:, d] >> bit) & 1)
    return code.argsort(1)


def key_metric(k: Tensor) -> Tensor:
    """A matrix L for each key head [H, N, D]: the distance of ``q @ L`` is how differently queries see these keys."""
    some = k[:, torch.linspace(0, k.shape[1] - 1, min(k.shape[1], 8192), device=k.device).long()].float()
    m = some.transpose(1, 2) @ some
    m = m / m.diagonal(dim1=1, dim2=2).mean(1)[:, None, None]
    return torch.linalg.cholesky(m + 1e-4 * torch.eye(m.shape[1], device=k.device))


def attention(x: Tensor, keys: Tensor, values: Tensor, first: int, keep: float) -> Tensor:
    """``x``, ``keys``, ``values`` [8, N, D], the ``first`` rows exact (a multiple of 64) -> [8, N, D].
    ``keep``: the part of the key blocks that a query block reads exactly."""
    import comfy_kitchen as ck

    order = similar_order(x[:, first:], key_metric(keys[:1, first:]).expand(len(x), -1, -1)) + first
    head = torch.arange(first, device=x.device).expand(len(x), -1)
    order = torch.cat([head, order], 1)[..., None].expand(-1, -1, x.shape[2])
    blocks = [0, first // BLOCK]
    y = ck.sol_attn(x.gather(1, order).transpose(0, 1)[None].contiguous(), keys.transpose(0, 1)[None].contiguous(),
                    values.transpose(0, 1)[None].contiguous(), topk_ratio=keep, sink_blocks=blocks, sink_q=blocks,
                    key_order_from=first)
    return torch.empty_like(x).scatter_(1, order, y[0].transpose(0, 1))
