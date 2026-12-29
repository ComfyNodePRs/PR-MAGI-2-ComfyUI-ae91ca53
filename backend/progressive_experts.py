"""LatentFlow Progressive 1/2/4-bit (``lf_prog_124``) MoE expert loader & pure-register Triton kernels.

Reads 100% self-produced LatentFlow sharded expert planes via ``PreadSafetensors`` (zero ``mmap`` OOM,
Linux ``O_DIRECT`` / Windows ``FILE_FLAG_NO_BUFFERING`` compatible):

- ``lf_experts_1bit_sharded/`` (~60 GiB): ultra-fast resident 1-bit plane (fits in 64–128 GB RAM!)
- ``lf_experts_2bit_sharded/`` (~114 GiB, optional): 2-bit plane
- ``lf_experts_2bit_to_4bit_sharded/`` (~114 GiB, optional): +2-bit residual plane (4-bit with 2-bit!)

All planes share MAGI-2's exact ``ConvRot-256`` basis (``rotate_groups(x, 256)``) and optimal Gaussian
Lloyd-Max constants encoded directly in Triton registers (ZERO lookup-table memory loads!).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor

from .pread_safetensors import AlignedPinnedBuffer, PreadSafetensors

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None
    tl = None

PROGRESSIVE_BPW_PRESETS: dict[str, float | None] = {
    "Off": None,
    "1.60 bpw (Ternary 94GB, Fast)": 1.60,
    "1.80 bpw (Ternary+2+4, Balanced)": 1.80,
    "2.0 bpw (2-bit Pure, 118GB)": 2.0,
    "2.25 bpw (2+4-bit Max Quality)": 2.25,
}

# Optimal unit-variance Gaussian Lloyd-Max levels (pure register constants).
L1_POS = 0.7978845608028654  # sqrt(2 / pi)
L_TERN = 1.2240  # {-1.2240, 0.0, +1.2240} (5 weights/byte = 1.60 bpw)
L2_0 = -1.5104176
L2_1 = -0.4527800
L2_2 = 0.4527800
L2_3 = 1.5104176

GU_N, GU_K = 4096, 512
DN_N, DN_K = 512, 2048
GS_DEFAULT = 64


def allocate_expert_bits(
    mass: Tensor,
    active_ids: Sequence[int],
    target_bpw: float,
    has_2bit: bool,
    has_4bit: bool,
    base_bpw: float = 1.0,
) -> dict[int, int]:
    """Assign each active expert ``e`` a bit tier in ``{1 (base), 2, 4}`` by router probability mass."""
    n = len(active_ids)
    if n == 0:
        return {}
    if not has_2bit or target_bpw <= base_bpw + 0.01:
        return {int(e): 1 for e in active_ids}

    m_cpu = mass.detach().float().cpu().tolist()
    ordered = sorted((int(e) for e in active_ids), key=lambda e: m_cpu[e], reverse=True)
    if target_bpw >= 1.99 and has_2bit:
        bits = {e: 2 for e in ordered}
        if has_4bit and target_bpw > 2.01:
            n4 = min(n, max(0, int(round(((target_bpw - 2.0) / 2.0) * n))))
            for e in ordered[:n4]:
                bits[e] = 4
        return bits

    budget = target_bpw * n
    cur_sum = float(base_bpw) * n
    bits = {e: 1 for e in ordered}
    step2 = max(0.05, 2.0 - float(base_bpw))
    step4 = max(0.05, 4.0 - float(base_bpw))

    if not has_4bit:
        for e in ordered:
            if cur_sum + step2 > budget + 0.5 * step2:
                break
            bits[e] = 2
            cur_sum += step2
        return bits

    if base_bpw >= 1.50:
        # Ternary base (1.60 bpw): allocate ~25% of extra budget to 4-bit, rest to 2-bit
        extra = max(0.0, target_bpw - float(base_bpw))
        n4 = min(n, max(0, int(round((extra * 0.25 / step4) * n))))
    elif target_bpw <= 1.50:
        n4 = min(n, int(round(max(0.0, (target_bpw - 1.0) * 0.22) * n)))
    elif target_bpw <= 1.85:
        n4 = min(n, int(round(max(0.0, (target_bpw - 1.0) * 0.28) * n)))
    else:
        n4 = min(n, int(round(min(0.75, max(0.0, (target_bpw - 1.0) * 0.36)) * n)))

    for e in ordered[:n4]:
        if cur_sum + step4 > budget + 0.5 * step4:
            break
        bits[e] = 4
        cur_sum += step4
    for e in ordered:
        if bits[e] != 1:
            continue
        if cur_sum + step2 > budget + 0.5 * step2:
            break
        bits[e] = 2
        cur_sum += step2
    return bits


def _unpack_lf_ternary_ref(pk: Tensor, sr_f8: Tensor, sc_f32: Tensor, k_orig: int, gs: int = GS_DEFAULT) -> Tensor:
    divs = torch.tensor([1, 3, 9, 27, 81], device=pk.device, dtype=torch.int32)
    codes = ((pk.to(torch.int32).unsqueeze(-1) // divs) % 3).reshape(*pk.shape[:-1], pk.shape[-1] * 5)[..., :k_orig].long()
    lv = torch.tensor([-L_TERN, 0.0, L_TERN], device=pk.device, dtype=torch.float32)
    sc = sc_f32.to(torch.float32).unsqueeze(-1) * sr_f8.to(torch.float32).repeat_interleave(gs, dim=-1)
    return (lv[codes] * sc).to(torch.bfloat16)


def _unpack_lf_1bit_ref(pk: Tensor, sr_f8: Tensor, sc_f32: Tensor, gs: int = GS_DEFAULT) -> Tensor:
    shifts = torch.arange(8, device=pk.device, dtype=torch.uint8)
    bits = ((pk.unsqueeze(-1) >> shifts) & 1).reshape(*pk.shape[:-1], pk.shape[-1] * 8)
    vals = torch.where(bits != 0, L1_POS, -L1_POS).to(torch.float32)
    sc = sc_f32.to(torch.float32).unsqueeze(-1) * sr_f8.to(torch.float32).repeat_interleave(gs, dim=-1)
    return (vals * sc).to(torch.bfloat16)


def _unpack_lf_2bit_ref(pk: Tensor, sr_f8: Tensor, sc_f32: Tensor, gs: int = GS_DEFAULT) -> Tensor:
    shifts = torch.tensor([0, 2, 4, 6], device=pk.device, dtype=torch.uint8)
    codes = ((pk.unsqueeze(-1) >> shifts) & 3).reshape(*pk.shape[:-1], pk.shape[-1] * 4).long()
    lv = torch.tensor([L2_0, L2_1, L2_2, L2_3], device=pk.device, dtype=torch.float32)
    sc = sc_f32.to(torch.float32).unsqueeze(-1) * sr_f8.to(torch.float32).repeat_interleave(gs, dim=-1)
    return (lv[codes] * sc).to(torch.bfloat16)


def _unpack_lf_4bit_ref(
    pk2: Tensor, sr2: Tensor, sc2: Tensor,
    pkr: Tensor, srr: Tensor, scr: Tensor,
    gs: int = GS_DEFAULT,
) -> Tensor:
    shifts = torch.tensor([0, 2, 4, 6], device=pk2.device, dtype=torch.uint8)
    lv = torch.tensor([L2_0, L2_1, L2_2, L2_3], device=pk2.device, dtype=torch.float32)
    c2 = ((pk2.unsqueeze(-1) >> shifts) & 3).reshape(*pk2.shape[:-1], pk2.shape[-1] * 4).long()
    cr = ((pkr.unsqueeze(-1) >> shifts) & 3).reshape(*pkr.shape[:-1], pkr.shape[-1] * 4).long()
    s2 = sc2.to(torch.float32).unsqueeze(-1) * sr2.to(torch.float32).repeat_interleave(gs, dim=-1)
    sr = scr.to(torch.float32).unsqueeze(-1) * srr.to(torch.float32).repeat_interleave(gs, dim=-1)
    return (lv[c2] * s2 + lv[cr] * sr).to(torch.bfloat16)


if triton is not None:

    @triton.jit
    def _unpack_lf_ternary_batch_kernel(
        PK_ptr,     # uint8 [B, N, ceil(K/5)]
        SR_ptr,     # fp8_e4m3fn [B, N, K//GS]
        SC_ptr,     # float32 [B, N]
        OUT_ptr,    # bfloat16 [B, N, K]
        N_ROWS,
        K_FIVE: tl.constexpr,
        K_ORIG: tl.constexpr,
        GS: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        row = tl.program_id(0)
        bb = tl.program_id(1)
        if row >= N_ROWS:
            return
        j = bb * BLOCK_B + tl.arange(0, BLOCK_B)
        mask_b = j < K_FIVE
        r64 = row.to(tl.int64)
        byte = tl.load(PK_ptr + r64 * K_FIVE + j, mask=mask_b, other=0).to(tl.int32)
        ng = K_ORIG // GS
        sc = tl.load(SC_ptr + r64).to(tl.float32) * 1.2240
        out_base = OUT_ptr + r64 * K_ORIG
        cur = byte
        for lane in tl.static_range(5):
            col = j * 5 + lane
            mask_c = mask_b & (col < K_ORIG)
            d = cur % 3
            cur = cur // 3
            gid = tl.minimum(col // GS, ng - 1)
            sr = tl.load(SR_ptr + r64 * ng + gid, mask=mask_c, other=0.0).to(tl.float32)
            lv = tl.where(d == 1, 0.0, tl.where(d == 0, -1.0, 1.0))
            tl.store(out_base + col, (lv * sr * sc).to(tl.bfloat16), mask=mask_c)

    @triton.jit
    def _unpack_lf_1bit_batch_kernel(
        PK_ptr,     # uint8 [B, N, K//8]
        SR_ptr,     # fp8_e4m3fn [B, N, K//GS]
        SC_ptr,     # float32 [B, N]
        OUT_ptr,    # bfloat16 [B, N, K]
        N_ROWS,
        K_EIGHT: tl.constexpr,
        GS: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        row = tl.program_id(0)
        bb = tl.program_id(1)
        if row >= N_ROWS:
            return
        j = bb * BLOCK_B + tl.arange(0, BLOCK_B)
        mask = j < K_EIGHT
        byte = tl.load(PK_ptr + row.to(tl.int64) * K_EIGHT + j, mask=mask, other=0).to(tl.int32)
        ng = (K_EIGHT * 8) // GS
        gid = (j * 8) // GS
        sr = tl.load(SR_ptr + row.to(tl.int64) * ng + gid, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(SC_ptr + row.to(tl.int64)).to(tl.float32)
        scale = sr * sc * 0.7978845608028654
        out_base = OUT_ptr + row.to(tl.int64) * (K_EIGHT * 8) + j * 8
        for lane in tl.static_range(8):
            pos = ((byte >> lane) & 1) != 0
            val = tl.where(pos, scale, -scale)
            tl.store(out_base + lane, val.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _unpack_lf_2bit_batch_kernel(
        PK_ptr,     # uint8 [B, N, K//4]
        SR_ptr,     # fp8_e4m3fn [B, N, K//GS]
        SC_ptr,     # float32 [B, N]
        OUT_ptr,    # bfloat16 [B, N, K]
        N_ROWS,
        K_QUARTER: tl.constexpr,
        GS: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        row = tl.program_id(0)
        bb = tl.program_id(1)
        if row >= N_ROWS:
            return
        j = bb * BLOCK_B + tl.arange(0, BLOCK_B)
        mask = j < K_QUARTER
        byte = tl.load(PK_ptr + row.to(tl.int64) * K_QUARTER + j, mask=mask, other=0).to(tl.int32)
        ng = (K_QUARTER * 4) // GS
        gid = (j * 4) // GS
        sr = tl.load(SR_ptr + row.to(tl.int64) * ng + gid, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(SC_ptr + row.to(tl.int64)).to(tl.float32)
        scale = sr * sc
        out_base = OUT_ptr + row.to(tl.int64) * (K_QUARTER * 4) + j * 4
        for lane in tl.static_range(4):
            c = (byte >> (2 * lane)) & 3
            lv = tl.where(c < 2, tl.where(c == 0, -1.5104176, -0.4527800), tl.where(c == 2, 0.4527800, 1.5104176))
            tl.store(out_base + lane, (lv * scale).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _unpack_lf_4bit_batch_kernel(
        PK2_ptr, SR2_ptr, SC2_ptr,
        PKR_ptr, SRR_ptr, SCR_ptr,
        OUT_ptr,
        N_ROWS,
        K_QUARTER: tl.constexpr,
        GS: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        row = tl.program_id(0)
        bb = tl.program_id(1)
        if row >= N_ROWS:
            return
        j = bb * BLOCK_B + tl.arange(0, BLOCK_B)
        mask = j < K_QUARTER
        r64 = row.to(tl.int64)
        b2 = tl.load(PK2_ptr + r64 * K_QUARTER + j, mask=mask, other=0).to(tl.int32)
        br = tl.load(PKR_ptr + r64 * K_QUARTER + j, mask=mask, other=0).to(tl.int32)
        ng = (K_QUARTER * 4) // GS
        gid = (j * 4) // GS
        s2 = tl.load(SR2_ptr + r64 * ng + gid, mask=mask, other=0.0).to(tl.float32) * tl.load(SC2_ptr + r64).to(tl.float32)
        sr = tl.load(SRR_ptr + r64 * ng + gid, mask=mask, other=0.0).to(tl.float32) * tl.load(SCR_ptr + r64).to(tl.float32)
        out_base = OUT_ptr + r64 * (K_QUARTER * 4) + j * 4
        for lane in tl.static_range(4):
            c2 = (b2 >> (2 * lane)) & 3
            cr = (br >> (2 * lane)) & 3
            v2 = tl.where(c2 < 2, tl.where(c2 == 0, -1.5104176, -0.4527800), tl.where(c2 == 2, 0.4527800, 1.5104176))
            vr = tl.where(cr < 2, tl.where(cr == 0, -1.5104176, -0.4527800), tl.where(cr == 2, 0.4527800, 1.5104176))
            val = v2 * s2 + vr * sr
            tl.store(out_base + lane, val.to(tl.bfloat16), mask=mask)


def unpack_lf_ternary(pk: Tensor, sr_f8: Tensor, sc_f32: Tensor, k_orig: int, gs: int = GS_DEFAULT) -> Tensor:
    if triton is None or not pk.is_cuda:
        return _unpack_lf_ternary_ref(pk, sr_f8, sc_f32, k_orig, gs)
    k_five = int(pk.shape[-1])
    n_rows = int(pk.numel() // k_five)
    out = torch.empty((*pk.shape[:-1], k_orig), device=pk.device, dtype=torch.bfloat16)
    block_b = 64 if k_five >= 64 else 32
    _unpack_lf_ternary_batch_kernel[(n_rows, triton.cdiv(k_five, block_b))](
        pk, sr_f8, sc_f32, out, n_rows, K_FIVE=k_five, K_ORIG=k_orig, GS=gs, BLOCK_B=block_b, num_warps=4,
    )
    return out


def unpack_lf_1bit(pk: Tensor, sr_f8: Tensor, sc_f32: Tensor, gs: int = GS_DEFAULT) -> Tensor:
    if triton is None or not pk.is_cuda:
        return _unpack_lf_1bit_ref(pk, sr_f8, sc_f32, gs)
    k_eight = int(pk.shape[-1])
    k = k_eight * 8
    n_rows = int(pk.numel() // k_eight)
    out = torch.empty((*pk.shape[:-1], k), device=pk.device, dtype=torch.bfloat16)
    block_b = 64 if k_eight >= 64 else 32
    _unpack_lf_1bit_batch_kernel[(n_rows, triton.cdiv(k_eight, block_b))](
        pk, sr_f8, sc_f32, out, n_rows, K_EIGHT=k_eight, GS=gs, BLOCK_B=block_b, num_warps=4,
    )
    return out


def unpack_lf_2bit(pk: Tensor, sr_f8: Tensor, sc_f32: Tensor, gs: int = GS_DEFAULT) -> Tensor:
    if triton is None or not pk.is_cuda:
        return _unpack_lf_2bit_ref(pk, sr_f8, sc_f32, gs)
    k_q = int(pk.shape[-1])
    k = k_q * 4
    n_rows = int(pk.numel() // k_q)
    out = torch.empty((*pk.shape[:-1], k), device=pk.device, dtype=torch.bfloat16)
    block_b = 64 if k_q >= 64 else 32
    _unpack_lf_2bit_batch_kernel[(n_rows, triton.cdiv(k_q, block_b))](
        pk, sr_f8, sc_f32, out, n_rows, K_QUARTER=k_q, GS=gs, BLOCK_B=block_b, num_warps=4,
    )
    return out


def unpack_lf_4bit(
    pk2: Tensor, sr2: Tensor, sc2: Tensor,
    pkr: Tensor, srr: Tensor, scr: Tensor,
    gs: int = GS_DEFAULT,
) -> Tensor:
    if triton is None or not pk2.is_cuda:
        return _unpack_lf_4bit_ref(pk2, sr2, sc2, pkr, srr, scr, gs)
    k_q = int(pk2.shape[-1])
    k = k_q * 4
    n_rows = int(pk2.numel() // k_q)
    out = torch.empty((*pk2.shape[:-1], k), device=pk2.device, dtype=torch.bfloat16)
    block_b = 64 if k_q >= 64 else 32
    _unpack_lf_4bit_batch_kernel[(n_rows, triton.cdiv(k_q, block_b))](
        pk2, sr2, sc2, pkr, srr, scr, out, n_rows, K_QUARTER=k_q, GS=gs, BLOCK_B=block_b, num_warps=4,
    )
    return out


def _build_tile_table_indexed(pairs: list[tuple[int, int]], device: torch.device) -> tuple[Tensor, int]:
    """Build ``(start, end, expert_local_idx)`` int32 tile table for ``_grouped_mm_triton``."""
    total_rows = sum(cnt for _, cnt in pairs)
    bm = 32 if total_rows <= max(1, len(pairs)) * 32 else 64
    tiles: list[tuple[int, int, int]] = []
    offset = 0
    for ep_i, cnt in pairs:
        if cnt > 0:
            end = offset + cnt
            for start in range(offset, end, bm):
                tiles.append((start, end, ep_i))
            offset = end
    tab = torch.tensor(tiles, dtype=torch.int32, device="cpu", pin_memory=device.type == "cuda")
    return tab.to(device, non_blocking=device.type == "cuda"), bm


class ProgressiveExpertsReader:
    """Streams & caches LatentFlow ``lf_prog_124`` planes with per-head chunked Triton grouped GEMM."""

    def __init__(
        self,
        experts_dir: str | Path,
        device: torch.device,
        target_bpw: float = 1.58,
        ram_cache_gb: float = 0.0,
        direct_io: bool = True,
        experts_per_batch: int = 128,
        token_chunk: int = 1024,
        fast_grouped_mm: bool = True,
        vram_cache_gb: float = 0.0,
    ) -> None:
        self.dir = Path(experts_dir).expanduser().resolve()
        self.device = device
        self.target_bpw = float(target_bpw)
        self.ram_cache_bytes = int(max(0.0, ram_cache_gb) * (1024**3))
        self.experts_per_batch = max(16, int(experts_per_batch))
        self.token_chunk = max(256, int(token_chunk))
        self.fast_grouped_mm = bool(fast_grouped_mm)

        pt = self.dir / "lf_experts_ternary_sharded"
        p1 = self.dir / "lf_experts_1bit_sharded"
        p2 = self.dir / "lf_experts_2bit_sharded"
        p4 = self.dir / "lf_experts_2bit_to_4bit_sharded"
        self.base_sfx = "ternary" if (pt / "model.safetensors.index.json").is_file() else "1bit"
        self.base_bpw = 1.60 if self.base_sfx == "ternary" else 1.0
        base_dir = pt if self.base_sfx == "ternary" else p1
        if target_bpw >= 1.99:
            if not (p2 / "model.safetensors.index.json").is_file():
                raise FileNotFoundError(f"Missing LatentFlow 2-bit index: {p2 / 'model.safetensors.index.json'}")
            self.r1 = None
            self.r2 = PreadSafetensors(p2, direct_io=direct_io)
            self.r4 = PreadSafetensors(p4, direct_io=direct_io) if ((p4 / "model.safetensors.index.json").is_file() and target_bpw > 2.01) else None
        else:
            if not (base_dir / "model.safetensors.index.json").is_file():
                raise FileNotFoundError(f"Missing LatentFlow base index: {base_dir / 'model.safetensors.index.json'}")
            self.r1 = PreadSafetensors(base_dir, direct_io=direct_io)
            self.r2 = PreadSafetensors(p2, direct_io=direct_io) if (p2 / "model.safetensors.index.json").is_file() and target_bpw > self.base_bpw + 0.01 else None
            self.r4 = PreadSafetensors(p4, direct_io=direct_io) if (self.r2 is not None and (p4 / "model.safetensors.index.json").is_file() and target_bpw > self.base_bpw + 0.01) else None
        self.has_2bit = self.r2 is not None
        self.has_4bit = self.r4 is not None

        self._cache_1: dict[int, dict[str, Tensor]] = {}
        self._cache_2: dict[int, dict[str, Tensor]] = {}
        self._cache_4: dict[int, dict[str, Tensor]] = {}
        self._abufs: dict[str, list[AlignedPinnedBuffer]] = {}
        self._cache_used = 0
        self._gpu_budget = int(max(vram_cache_gb, 0) * 2**30) if device.type == "cuda" else 0
        self._gpu_used = 0
        self._fetch_pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))

        print(
            f"[MAGI2-LF-PROG] Opened {self.dir} | target_bpw={self.target_bpw:.2f} | "
            f"base={self.base_sfx if self.r1 is not None else 'OFF'}, 2b={'OK' if self.has_2bit else 'OFF'}, +2b(4b)={'OK' if self.has_4bit else 'OFF'} | "
            f"vram_budget={self._gpu_budget / (1024**3):.1f} GiB ram_budget={self.ram_cache_bytes / (1024**3):.1f} GiB | "
            f"epb={self.experts_per_batch} grouped_mm={'on' if self.fast_grouped_mm else 'off'}",
            flush=True,
        )

    def close(self) -> None:
        self._fetch_pool.shutdown(wait=True)
        for bufs in self._abufs.values():
            for ab in bufs:
                ab.release()
        self._abufs.clear()
        if self.r1 is not None:
            self.r1.close()
        if self.r2 is not None:
            self.r2.close()
        if self.r4 is not None:
            self.r4.close()
        self._cache_1.clear()
        self._cache_2.clear()
        self._cache_4.clear()

    def _plane_keys(self, li: int, sfx: str) -> tuple[str, ...]:
        b = f"block.layers.{li}.mlp.moe_mlp"
        return (
            f"{b}.W_gate_up.codes_{sfx}", f"{b}.W_gate_up.s_rel_{sfx}", f"{b}.W_gate_up.s_channel_{sfx}",
            f"{b}.W_down.codes_{sfx}", f"{b}.W_down.s_rel_{sfx}", f"{b}.W_down.s_channel_{sfx}",
        )

    def _load_plane_cached(self, reader: PreadSafetensors, cache: dict[int, dict[str, Tensor]], li: int, sfx: str) -> dict[str, Tensor] | None:
        if li in cache:
            return cache[li]
        # Cache the complete base first. Residual experts change with routing.
        if sfx == "res2bit" and self.target_bpw >= 1.99:
            return None
        ks = self._plane_keys(li, sfx)
        offsets = [reader.tensor_info(k)["data_offsets"] for k in ks]
        size = sum(end - start for start, end in offsets)
        if self._gpu_used + size <= self._gpu_budget:
            cache[li] = {k: reader.read_tensor(k, self.device) for k in ks}
            self._gpu_used += size
            return cache[li]
        if self._cache_used + size <= self.ram_cache_bytes:
            cache[li] = {k: reader.read_tensor(k, "cpu") for k in ks}
            self._cache_used += size
            return cache[li]
        return None

    def _read_head_slice(
        self,
        reader: PreadSafetensors,
        cached: dict[str, Tensor] | None,
        li: int,
        sfx: str,
        g_base: int,
        num_experts: int,
    ) -> dict[str, Tensor]:
        ks = self._plane_keys(li, sfx)
        g_end = g_base + num_experts
        if cached is not None:
            return {k: cached[k][g_base:g_end] for k in ks}
        if reader.has_direct_io:
            bufs = self._abufs.get(sfx)
            if bufs is None:
                bufs = [AlignedPinnedBuffer(pin_memory=self.device.type == "cuda") for _ in range(len(ks))]
                self._abufs[sfx] = bufs
            reqs = [(k, g_base, g_end, bufs[i]) for i, k in enumerate(ks)]
            tensors = reader.read_slice0_batch_direct(reqs)
            return dict(zip(ks, tensors))
        return {k: reader.read_slice0_range(k, g_base, g_end, "cpu") for k in ks}

    def _read_residual(self, li, base, selected):
        """Batch contiguous runs into one I/O submission, preserving expert order."""
        keys = self._plane_keys(li, "res2bit")
        runs = []
        for e in selected:
            if runs and e == runs[-1][1]:
                runs[-1] = (runs[-1][0], e + 1)
            else:
                runs.append((e, e + 1))
        # Fixed row slots avoid a high-water allocation per variable-size run.
        buffers = self._abufs.setdefault("sparse4", [])
        while len(buffers) < len(selected) * len(keys):
            buffers.append(AlignedPinnedBuffer(pin_memory=False))
        reqs = [(k, base + i, base + j, buffers[r * len(keys) + t])
                for r, (i, j) in enumerate(runs) for t, k in enumerate(keys)]
        parts = self.r4.read_slice0_batch_direct(reqs)
        return {k: torch.cat(parts[t::len(keys)], dim=0) for t, k in enumerate(keys)}

    def _slice_head_pack(self, h_pack: dict[str, Tensor], li: int, sfx: str, local_ids: list[int]) -> tuple[Tensor, ...]:
        if not local_ids:
            return tuple()
        ks = self._plane_keys(li, sfx)
        if local_ids[-1] - local_ids[0] + 1 == len(local_ids):
            # Sorted IDs. Blocking transfer protects reusable direct I/O buffers.
            return tuple(h_pack[k][local_ids[0]:local_ids[-1]+1].to(self.device) for k in ks)
        idx_t = torch.tensor(local_ids, dtype=torch.long, device=h_pack[ks[0]].device)
        return tuple(h_pack[k].index_select(0, idx_t).to(self.device) for k in ks)

    def run_layer_experts(
        self,
        li: int,
        x_rot_by_head: list[Tensor],
        probs: Tensor,
        ids: Tensor,
        active_heads: list[int],
        head_start: int,
        num_experts: int,
        top_k: int,
        swiglu_fn,
    ) -> Tensor:
        S, d = x_rot_by_head[0].shape
        lH = probs.shape[0]
        dev = self.device
        out = torch.zeros(S, lH, d, dtype=torch.float32, device=dev)

        if self.target_bpw >= 1.99:
            c1 = None
            c2 = self._load_plane_cached(self.r2, self._cache_2, li, "2bit") if self.r2 is not None else None
            c4 = self._load_plane_cached(self.r4, self._cache_4, li, "res2bit") if self.r4 is not None else None
        else:
            c1 = self._load_plane_cached(self.r1, self._cache_1, li, self.base_sfx) if self.r1 is not None else None
            c2 = self._load_plane_cached(self.r2, self._cache_2, li, "2bit") if self.r2 is not None else None
            c4 = self._load_plane_cached(self.r4, self._cache_4, li, "res2bit") if self.r4 is not None else None

        from .w4a8_ops import _grouped_mm_triton, rotate_groups

        use_triton = bool(self.fast_grouped_mm and triton is not None and dev.type == "cuda")
        hot_limit = max(4096, self.token_chunk * 8)

        for idx_h, h in enumerate(active_heads):
            g_base = (head_start + h) * num_experts
            hx_rot = x_rot_by_head[idx_h]
            fi = ids[h].flatten()
            fp = probs[h].flatten()
            order = torch.argsort(fi, stable=True)
            toks = order // top_k
            ws = fp[order]
            counts = torch.bincount(fi, minlength=num_experts).tolist()
            starts = [0] * num_experts
            run = 0
            for e_i, c_i in enumerate(counts):
                starts[e_i] = run
                run += c_i
            mass = torch.zeros(num_experts, dtype=torch.float32, device=dev)
            mass.scatter_add_(0, fi.long(), fp.float())
            active_e = [e for e, c in enumerate(counts) if c > 0]
            if not active_e:
                continue
            bmap = allocate_expert_bits(mass, active_e, self.target_bpw, self.has_2bit, self.has_4bit, base_bpw=self.base_bpw)

            need_1 = self.r1 is not None and any(b == 1 for b in bmap.values())
            need_2 = self.r2 is not None and any(b >= 2 for b in bmap.values())
            need_4 = self.r4 is not None and any(b == 4 for b in bmap.values())
            h1 = self._read_head_slice(self.r1, c1, li, self.base_sfx, g_base, num_experts) if need_1 else None
            h2 = self._read_head_slice(self.r2, c2, li, "2bit", g_base, num_experts) if need_2 else None
            compact = need_4 and c4 is None and self.target_bpw >= 1.99
            if compact:
                selected = [e for e in active_e if bmap[e] == 4]
                row4 = {e: i for i, e in enumerate(selected)}
                h4 = self._read_residual(li, g_base, selected)
            else:
                h4 = self._read_head_slice(self.r4, c4, li, "res2bit", g_base, num_experts) if need_4 else None
            # Move the common plane once. Gather mixed subsets on device.
            if h2 is not None and self.target_bpw >= 1.99 and dev.type == "cuda":
                h2 = {k: t.to(dev) for k, t in h2.items()}

            h_out = torch.zeros(S, d, dtype=torch.float32, device=dev)
            for c0 in range(0, len(active_e), self.experts_per_batch):
                chunk = active_e[c0 : c0 + self.experts_per_batch]
                n_chunk = len(chunk)
                t1_pos: list[int] = []
                t1_loc: list[int] = []
                t2_pos: list[int] = []
                t2_loc: list[int] = []
                t4_pos: list[int] = []
                t4_loc: list[int] = []
                for loc_i, e in enumerate(chunk):
                    b = bmap[e]
                    if b == 1:
                        t1_pos.append(loc_i)
                        t1_loc.append(e)
                    elif b == 2:
                        t2_pos.append(loc_i)
                        t2_loc.append(e)
                    else:
                        t4_pos.append(loc_i)
                        t4_loc.append(e)

                p1 = self._slice_head_pack(h1, li, self.base_sfx, t1_loc) if (h1 is not None and t1_loc) else ()
                p2 = self._slice_head_pack(h2, li, "2bit", t2_loc) if (h2 is not None and t2_loc) else ()
                p2_for4 = self._slice_head_pack(h2, li, "2bit", t4_loc) if (h2 is not None and t4_loc) else ()
                p4 = self._slice_head_pack(h4, li, "res2bit", [row4[e] for e in t4_loc] if compact else t4_loc) if (h4 is not None and t4_loc) else ()

                def _unpack_base(pack_b: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
                    if self.base_sfx == "ternary":
                        k_gu = int(pack_b[1].shape[-1]) * GS_DEFAULT
                        k_dn = int(pack_b[4].shape[-1]) * GS_DEFAULT
                        return unpack_lf_ternary(pack_b[0], pack_b[1], pack_b[2], k_gu), unpack_lf_ternary(pack_b[3], pack_b[4], pack_b[5], k_dn)
                    return unpack_lf_1bit(pack_b[0], pack_b[1], pack_b[2]), unpack_lf_1bit(pack_b[3], pack_b[4], pack_b[5])

                # Zero-copy fast path when the entire chunk uses ONE tier (e.g. pure 2.0 bpw or pure ternary 1.60 bpw!)
                if p1 and not p2 and not p4:
                    w_gu, w_dn = _unpack_base(p1)
                    del p1
                elif p2 and not p1 and not p4:
                    w_gu = unpack_lf_2bit(p2[0], p2[1], p2[2])
                    w_dn = unpack_lf_2bit(p2[3], p2[4], p2[5])
                    del p2
                elif p2_for4 and p4 and not p1 and not p2:
                    w_gu = unpack_lf_4bit(p2_for4[0], p2_for4[1], p2_for4[2], p4[0], p4[1], p4[2])
                    w_dn = unpack_lf_4bit(p2_for4[3], p2_for4[4], p2_for4[5], p4[3], p4[4], p4[5])
                    del p2_for4, p4
                else:
                    if p1:
                        gu_n, gu_k = int(p1[0].shape[1]), int(p1[1].shape[-1]) * GS_DEFAULT
                        dn_n, dn_k = int(p1[3].shape[1]), int(p1[4].shape[-1]) * GS_DEFAULT
                    elif p2:
                        gu_n, gu_k = int(p2[0].shape[1]), int(p2[0].shape[2]) * 4
                        dn_n, dn_k = int(p2[3].shape[1]), int(p2[3].shape[2]) * 4
                    else:
                        gu_n, gu_k = int(p2_for4[0].shape[1]), int(p2_for4[0].shape[2]) * 4
                        dn_n, dn_k = int(p2_for4[3].shape[1]), int(p2_for4[3].shape[2]) * 4

                    w_gu = torch.empty((n_chunk, gu_n, gu_k), device=dev, dtype=torch.bfloat16)
                    w_dn = torch.empty((n_chunk, dn_n, dn_k), device=dev, dtype=torch.bfloat16)

                    if p1:
                        pos1_t = torch.tensor(t1_pos, device=dev, dtype=torch.long)
                        u1_gu, u1_dn = _unpack_base(p1)
                        w_gu.index_copy_(0, pos1_t, u1_gu)
                        w_dn.index_copy_(0, pos1_t, u1_dn)
                        del u1_gu, u1_dn, p1, pos1_t
                    if p2:
                        pos2_t = torch.tensor(t2_pos, device=dev, dtype=torch.long)
                        u2_gu = unpack_lf_2bit(p2[0], p2[1], p2[2])
                        u2_dn = unpack_lf_2bit(p2[3], p2[4], p2[5])
                        w_gu.index_copy_(0, pos2_t, u2_gu)
                        w_dn.index_copy_(0, pos2_t, u2_dn)
                        del u2_gu, u2_dn, p2, pos2_t
                    if p2_for4 and p4:
                        pos4_t = torch.tensor(t4_pos, device=dev, dtype=torch.long)
                        u4_gu = unpack_lf_4bit(p2_for4[0], p2_for4[1], p2_for4[2], p4[0], p4[1], p4[2])
                        u4_dn = unpack_lf_4bit(p2_for4[3], p2_for4[4], p2_for4[5], p4[3], p4[4], p4[5])
                        w_gu.index_copy_(0, pos4_t, u4_gu)
                        w_dn.index_copy_(0, pos4_t, u4_dn)
                        del u4_gu, u4_dn, p2_for4, p4, pos4_t

                tok_lo = starts[chunk[0]]
                tok_hi = starts[chunk[-1]] + counts[chunk[-1]]
                n_tok = tok_hi - tok_lo
                c_counts = [counts[e] for e in chunk]

                def _run_pytorch_fallback() -> None:
                    off_c = tok_lo
                    for loc_i, cnt in enumerate(c_counts):
                        t_e = toks[off_c : off_c + cnt]
                        w_e = ws[off_c : off_c + cnt].float().unsqueeze(-1)
                        off_c += cnt
                        xe = hx_rot.index_select(0, t_e)
                        gu = torch.mm(xe, w_gu[loc_i].T)
                        mid_rot = rotate_groups(swiglu_fn(gu).to(xe.dtype), 256)
                        y = torch.mm(mid_rot, w_dn[loc_i].T)
                        h_out.index_add_(0, t_e, y.float() * w_e)

                if use_triton:
                    try:
                        for s_off in range(0, n_tok, hot_limit):
                            s_end = min(s_off + hot_limit, n_tok)
                            s_pairs: list[tuple[int, int]] = []
                            cur = 0
                            for loc_i, cnt in enumerate(c_counts):
                                ov = min(cur + cnt, s_end) - max(cur, s_off)
                                if ov > 0:
                                    s_pairs.append((loc_i, ov))
                                cur += cnt
                            tile_table, bm = _build_tile_table_indexed(s_pairs, dev)
                            sl_toks = toks[tok_lo + s_off : tok_lo + s_end]
                            sl_ws = ws[tok_lo + s_off : tok_lo + s_end].float().unsqueeze(-1)
                            rr = hx_rot.index_select(0, sl_toks).contiguous()
                            hh = swiglu_fn(_grouped_mm_triton(rr, w_gu, tile_table, bm)).to(rr.dtype)
                            yy = _grouped_mm_triton(rotate_groups(hh, 256).contiguous(), w_dn, tile_table, bm)
                            h_out.index_add_(0, sl_toks, yy.float() * sl_ws)
                            del rr, hh, yy, tile_table
                    except Exception as exc:
                        # Never add partially computed rows twice on fallback.
                        if s_off:
                            raise
                        print(
                            f"[MAGI2-LF-PROG] Triton grouped GEMM failed ({type(exc).__name__}: {exc}); falling back to PyTorch.",
                            flush=True,
                        )
                        self.fast_grouped_mm = False
                        use_triton = False
                        _run_pytorch_fallback()
                else:
                    _run_pytorch_fallback()

                del w_gu, w_dn

            out[:, h] = h_out

        return out.to(x_rot_by_head[0].dtype)
