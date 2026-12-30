"""EntroPack (E8 lattice + tile-rANS, Apache-2.0) streaming backend for MAGI-2.

Reads ``magi2_entropack_v1`` sharded safetensors produced by
``convert_multi_entropack.py`` where each MoE layer stores contiguous ``uint8``
slabs (``chunk_experts`` experts per slab, default 64) under
``block.layers.{L}.mlp.moe_mlp.W_{gate_up,down}.ep_slab_{c:03d}``.

Key performance properties (measured on RTX A6000, 64 experts x 64 tok/E):
- 1 contiguous H2D copy + 1 CUDA decode launch per slab (5.07 ms @ 2.3 bpw).
- Optional pinned-RAM slab cache for zero SSD reads after step 1.
- Automatically skips slabs with zero routed tokens.
- Zero forced dependency: ``entropack`` is imported lazily on first use.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import Tensor


def is_entropack_dir(path: str | Path) -> bool:
    """Return True if ``path`` holds a ``magi2_entropack_v1`` sharded index."""
    p = Path(path)
    idx = p / "model.safetensors.index.json"
    if not idx.is_file():
        return False
    try:
        meta = json.loads(idx.read_text()).get("metadata", {})
        return meta.get("format") == "magi2_entropack_v1"
    except Exception:
        return False


def _import_entropack():
    try:
        import entropack as ep  # type: ignore

        return ep
    except ImportError as exc:
        raise ImportError(
            "This model uses the EntroPack E8+tile-rANS format. Install it with: "
            "pip install entropack cupy-cuda12x  (or cupy-cuda13x for CUDA 13 PyTorch)."
        ) from exc


class EntroPackSlabReader:
    """Low-overhead streaming reader & GPU decoder for ``magi2_entropack_v1``."""

    def __init__(
        self,
        model_dir: str | Path,
        device: torch.device | str = "cuda",
        ram_cache_bytes: int = 0,
        pin_memory: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.ram_cache_bytes = max(0, int(ram_cache_bytes))
        self.pin_memory = bool(pin_memory) and self.device.type == "cuda"

        idx_path = self.model_dir / "model.safetensors.index.json"
        idx_obj = json.loads(idx_path.read_text())
        self.meta: dict[str, Any] = idx_obj.get("metadata", {})
        if self.meta.get("format") != "magi2_entropack_v1":
            raise ValueError(f"Not a magi2_entropack_v1 index: {idx_path}")

        self.weight_map: dict[str, str] = idx_obj["weight_map"]
        self.chunk_experts: int = int(self.meta.get("chunk_experts", 64))
        self.target_bpp: float = float(self.meta.get("target_bpp", 2.3))
        self.non_moe_bpp: float = float(self.meta.get("non_moe_bpp", 6.0))

        self._ep = _import_entropack()
        self._moe_cfg = self._ep.EntroPackLossyConfig(target_bpp=self.target_bpp)
        self._non_moe_cfg = self._ep.EntroPackLossyConfig(target_bpp=self.non_moe_bpp)

        self._handles: dict[str, Any] = {}
        self._shard_meta: dict[str, dict[str, Any]] = {}
        self._ram_cache: OrderedDict[str, Tensor] = OrderedDict()
        self._ram_used: int = 0

        # Reusable single-slab GPU staging buffers keyed by (role, byte_len)
        self._gpu_slab: dict[str, Tensor] = {}
        self._ct_cache: dict[tuple[str, int], Any] = {}

    def close(self) -> None:
        self._handles.clear()
        self._ram_cache.clear()
        self._ram_used = 0
        self._gpu_slab.clear()
        self._ct_cache.clear()

    def _open_shard(self, shard_name: str):
        h = self._handles.get(shard_name)
        if h is None:
            path = self.model_dir / shard_name
            h = safe_open(str(path), framework="pt", device="cpu")
            self._handles[shard_name] = h
            raw_meta = h.metadata() or {}
            self._shard_meta[shard_name] = json.loads(raw_meta.get("entropack_meta", "{}"))
        return h, self._shard_meta[shard_name]

    def _read_slab_cpu(self, key: str) -> Tensor:
        cached = self._ram_cache.get(key)
        if cached is not None:
            self._ram_cache.move_to_end(key)
            return cached
        shard_name = self.weight_map[key]
        h, _ = self._open_shard(shard_name)
        blob = h.get_tensor(key)
        if self.pin_memory and not blob.is_pinned():
            try:
                blob = blob.pin_memory()
            except RuntimeError:
                pass
        nbytes = blob.numel() * blob.element_size()
        if self.ram_cache_bytes > 0 and nbytes <= self.ram_cache_bytes:
            while self._ram_used + nbytes > self.ram_cache_bytes and self._ram_cache:
                _, old = self._ram_cache.popitem(last=False)
                self._ram_used -= old.numel() * old.element_size()
            self._ram_cache[key] = blob
            self._ram_used += nbytes
        return blob

    def decode_slab_gpu(self, key: str, role: str, is_non_moe: bool = False) -> Tensor:
        """Transfer one contiguous uint8 slab via H2D and decode straight to BF16 on GPU."""
        blob_cpu = self._read_slab_cpu(key)
        nbytes = int(blob_cpu.numel())
        cur = self._gpu_slab.get(role)
        if cur is None or cur.numel() != nbytes:
            cur = torch.empty(nbytes, dtype=torch.uint8, device=self.device)
            self._gpu_slab[role] = cur
            self._ct_cache.pop((role, cur.numel()), None)
        cur.copy_(blob_cpu, non_blocking=True)
        ck = (role, nbytes)
        cached_ct = self._ct_cache.get(ck)
        if cached_ct is None or cached_ct[0] != cur.data_ptr():
            ct = self._ep.CompressedTensor.from_state_dict({"entropack_quant_state": cur})
            self._ct_cache[ck] = (cur.data_ptr(), ct)
        else:
            ct = cached_ct[1]
        cfg = self._non_moe_cfg if is_non_moe else self._moe_cfg
        return self._ep.decompress(ct, cfg)

    def load_param(self, logical_key: str, device: torch.device | None = None) -> Tensor:
        """Load a raw or ``linear_entropack`` non-MoE parameter into ``device``."""
        dev = device or self.device
        if logical_key in self.weight_map:
            h, _ = self._open_shard(self.weight_map[logical_key])
            return h.get_tensor(logical_key).to(dev)
        slab_key = f"{logical_key}.ep_slab_000"
        if slab_key in self.weight_map:
            w = self.decode_slab_gpu(slab_key, role="non_moe", is_non_moe=True)
            return w.to(dev)
        raise KeyError(f"Parameter not found in EntroPack index: {logical_key}")

    def run_layer_experts(
        self,
        li: int,
        x_heads: list[Tensor],
        probs: Tensor,
        ids: Tensor,
        active_heads: list[int],
        head_start: int,
        num_experts: int,
        top_k: int,
        swiglu_fn,
        d_expert: int = 2048,
    ) -> Tensor:
        """Execute all active routed MoE experts for layer ``li`` using contiguous slab streaming.

        Skips any slab that receives zero routed tokens in the current forward pass.
        """
        S = x_heads[0].shape[0]
        lH = probs.shape[0]
        D = x_heads[0].shape[1]
        out = torch.zeros(S, lH, D, dtype=torch.float32, device=self.device)
        gu_prefix = f"block.layers.{li}.mlp.moe_mlp.W_gate_up"
        dn_prefix = f"block.layers.{li}.mlp.moe_mlp.W_down"
        cs = self.chunk_experts
        slabs_per_head = num_experts // cs

        for pos, h in enumerate(active_heads):
            xh = x_heads[pos]
            global_h = head_start + h
            flat_ids = ids[h].flatten()
            flat_wts = probs[h].flatten().float()
            order = torch.argsort(flat_ids, stable=True)
            sorted_ids = flat_ids[order]
            sorted_toks = order // top_k
            sorted_wts = flat_wts[order]
            counts = torch.bincount(flat_ids, minlength=num_experts).tolist()

            cur_tok = 0
            for local_s in range(slabs_per_head):
                e0 = local_s * cs
                e1 = e0 + cs
                slab_counts = counts[e0:e1]
                slab_tok_total = sum(slab_counts)
                if slab_tok_total == 0:
                    continue

                global_slab_idx = global_h * slabs_per_head + local_s
                gu_key = f"{gu_prefix}.ep_slab_{global_slab_idx:03d}"
                dn_key = f"{dn_prefix}.ep_slab_{global_slab_idx:03d}"
                w_gu = self.decode_slab_gpu(gu_key, role="gu").reshape(cs, 2 * d_expert, D)
                w_dn = self.decode_slab_gpu(dn_key, role="dn").reshape(cs, D, d_expert)

                slab_toks = sorted_toks[cur_tok : cur_tok + slab_tok_total]
                slab_wts = sorted_wts[cur_tok : cur_tok + slab_tok_total]
                slab_in = xh.index_select(0, slab_toks)
                slab_out = torch.empty(slab_tok_total, D, dtype=xh.dtype, device=self.device)

                off = 0
                for le, n in enumerate(slab_counts):
                    if n:
                        rows = slab_in[off : off + n]
                        gu = rows @ w_gu[le].t()
                        hid = swiglu_fn(gu).to(xh.dtype)
                        slab_out[off : off + n] = hid @ w_dn[le].t()
                        off += n
                out[:, h].index_add_(0, slab_toks, slab_out.float() * slab_wts[:, None])
                cur_tok += slab_tok_total
                del w_gu, w_dn, slab_in, slab_out

        return out
