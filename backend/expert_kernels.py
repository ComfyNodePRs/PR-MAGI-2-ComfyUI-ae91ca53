"""Triton kernels for the experts: input matrix with SwiGLU in one step, in BF16 or INT8, and the weighted sum of every
token's experts.

The rows are sorted by expert. A tile is up to ``BM`` rows of one expert: (first row, end row, expert)."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None


if triton is not None:
    @triton.jit
    def _swiglu(gate, up):
        gate = tl.minimum(gate, 7.0)
        return (gate * tl.sigmoid(1.702 * gate) * (tl.clamp(up, -7.0, 7.0) + 1.0)).to(tl.bfloat16)

    @triton.jit
    def _gate_up_kernel(X, W, Y, Tiles, F: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """Y[row] = swiglu(X[row] @ W[expert].T); W has F gate rows, then F up rows."""
        pid = tl.program_id(0)
        blocks = F // BN
        tile, col = pid // blocks, (pid % blocks) * BN + tl.arange(0, BN)
        end, expert = tl.load(Tiles + tile * 3 + 1), tl.load(Tiles + tile * 3 + 2).to(tl.int64)
        row, kk = tl.load(Tiles + tile * 3) + tl.arange(0, BM), tl.arange(0, BK)
        ok = row < end
        w = W + expert * (2 * F * K)
        gate, up = tl.zeros((BM, BN), tl.float32), tl.zeros((BM, BN), tl.float32)
        for t in range(0, K // BK):
            at = kk[None, :] + t * BK
            a = tl.load(X + row[:, None] * K + at, mask=ok[:, None], other=0.0)
            gate = tl.dot(a, tl.trans(tl.load(w + col[:, None] * K + at)), gate)
            up = tl.dot(a, tl.trans(tl.load(w + (col[:, None] + F) * K + at)), up)
        tl.store(Y + row[:, None] * F + col[None, :], _swiglu(gate, up), mask=ok[:, None])

    @triton.jit
    def _gate_up_int8_kernel(X, SX, W, SW, Y, Tiles, F: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """The same with INT8 rows and weights; SX and SW hold one scale per row."""
        pid = tl.program_id(0)
        blocks = F // BN
        tile, col = pid // blocks, (pid % blocks) * BN + tl.arange(0, BN)
        end, expert = tl.load(Tiles + tile * 3 + 1), tl.load(Tiles + tile * 3 + 2).to(tl.int64)
        row, kk = tl.load(Tiles + tile * 3) + tl.arange(0, BM), tl.arange(0, BK)
        ok = row < end
        w, sw = W + expert * (2 * F * K), SW + expert * (2 * F)
        gate, up = tl.zeros((BM, BN), tl.int32), tl.zeros((BM, BN), tl.int32)
        for t in range(0, K // BK):
            at = kk[None, :] + t * BK
            a = tl.load(X + row[:, None] * K + at, mask=ok[:, None], other=0)
            gate = tl.dot(a, tl.trans(tl.load(w + col[:, None] * K + at)), gate, out_dtype=tl.int32)
            up = tl.dot(a, tl.trans(tl.load(w + (col[:, None] + F) * K + at)), up, out_dtype=tl.int32)
        sx = tl.load(SX + row, mask=ok, other=0.0)[:, None]
        out = _swiglu(gate.to(tl.float32) * (sx * tl.load(sw + col)[None, :]), up.to(tl.float32) * (sx * tl.load(sw + F + col)[None, :]))
        tl.store(Y + row[:, None] * F + col[None, :], out, mask=ok[:, None])

    @triton.jit
    def _to_int8_kernel(X, Q, Scale, rows, K: tl.constexpr, BM: tl.constexpr):
        r, c = tl.program_id(0) * BM + tl.arange(0, BM), tl.arange(0, K)
        ok = r < rows
        x = tl.load(X + r[:, None].to(tl.int64) * K + c[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12) / 127.0
        v = x / scale[:, None]
        v = (v + tl.where(v >= 0, 0.5, -0.5)).to(tl.int32).to(tl.int8)
        tl.store(Q + r[:, None].to(tl.int64) * K + c[None, :], v, mask=ok[:, None])
        tl.store(Scale + r, scale, mask=ok)

    @triton.jit
    def _sum_kernel(Y, Place, Weight, Out, stride, D: tl.constexpr, TOP: tl.constexpr, BD: tl.constexpr):
        """Out[token] = sum of its TOP rows of Y, weighted."""
        token = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BD + tl.arange(0, BD)
        total = tl.zeros((BD,), tl.float32)
        for j in range(TOP):
            row = tl.load(Place + token * TOP + j)
            total += tl.load(Y + row * D + col).to(tl.float32) * tl.load(Weight + token * TOP + j)
        tl.store(Out + token * stride + col, total.to(tl.bfloat16))


def tiles(counts: list[int], rows: int, device: torch.device) -> Tensor:
    """The tiles for ``counts[e]`` rows of each expert."""
    n = np.asarray(counts, dtype=np.int64)
    first = np.concatenate(([0], np.cumsum(n)[:-1]))
    each = -(-n // rows)
    expert = np.repeat(np.arange(len(n)), each)
    index = np.arange(len(expert)) - np.repeat(np.cumsum(each) - each, each)
    start = first[expert] + index * rows
    table = np.stack([start, np.minimum(start + rows, (first + n)[expert]), expert], axis=1).astype(np.int32)
    out = torch.from_numpy(table)
    return (out.pin_memory() if device.type == "cuda" else out).to(device, non_blocking=True)


def gate_up(x: Tensor, w: Tensor, counts: list[int]) -> Tensor:
    """``swiglu(x @ w[expert].T)`` for BF16 rows sorted by expert; ``w`` is [experts, 2 F, K]."""
    rows, k = x.shape
    f = w.shape[1] // 2
    bm = 32 if rows <= len(counts) * 32 else 64
    table, out = tiles(counts, bm, x.device), x.new_empty(rows, f)
    _gate_up_kernel[(table.shape[0] * (f // 64),)](x, w, out, table, F=f, K=k, BM=bm, BN=64, BK=64, num_warps=4, num_stages=3)
    return out


def to_int8(x: Tensor) -> tuple[Tensor, Tensor]:
    """INT8 rows with one scale each."""
    flat = x.reshape(-1, x.shape[-1])
    q, scale = torch.empty_like(flat, dtype=torch.int8), torch.empty(flat.shape[0], dtype=torch.float32, device=x.device)
    _to_int8_kernel[(triton.cdiv(flat.shape[0], 16),)](flat, q, scale, flat.shape[0], K=flat.shape[1], BM=16)
    return q.view(x.shape), scale


def gate_up_int8(q: Tensor, scale: Tensor, w: Tensor, w_scale: Tensor, counts: list[int]) -> Tensor:
    rows, k = q.shape
    f = w.shape[1] // 2
    bm = 32 if rows <= len(counts) * 32 else (64 if rows <= len(counts) * 256 else 128)
    table, out = tiles(counts, bm, q.device), torch.empty(rows, f, dtype=torch.bfloat16, device=q.device)
    _gate_up_int8_kernel[(table.shape[0] * (f // 64),)](
        q, scale, w, w_scale, out, table, F=f, K=k, BM=bm, BN=64, BK=64, num_warps=4, num_stages=3)
    return out


def weighted_sum(y: Tensor, order: Tensor, probs: Tensor, out: Tensor) -> None:
    """``out[token]`` [tokens, D] (rows may be apart) = the sum of the token's experts. ``order`` sorted the flat
    [tokens, top_k] list of experts, ``y`` [tokens * top_k, D] has their results in that order."""
    tokens, top = probs.shape
    place = torch.empty_like(order)
    place[order] = torch.arange(order.shape[0], device=order.device)
    d = y.shape[1]
    bd = 256 if d % 256 == 0 else 64
    _sum_kernel[(tokens, d // bd)](y, place, probs.contiguous().float(), out, out.stride(0), D=d, TOP=top, BD=bd, num_warps=4)
