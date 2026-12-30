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


def _patch_entropack_device_caps() -> None:
    """Compat shim for PyTorch < 2.10 where _CudaDeviceProperties lacks max_threads_per_block."""
    try:
        from entropack.backends.cuda import device as ep_dev  # type: ignore
    except Exception:
        return
    if getattr(ep_dev.caps, "_magi2_patched", False):
        return
    _orig_caps = ep_dev.caps

    def _safe_caps(device=None):
        index = ep_dev.device_index(device)
        cached = ep_dev._caps_cache.get(index)
        if cached is not None:
            return cached
        props = torch.cuda.get_device_properties(index)
        if hasattr(props, "max_threads_per_block"):
            return _orig_caps(device)
        max_tpb = 1024
        try:
            import cupy  # type: ignore

            max_tpb = int(cupy.cuda.Device(index).attributes.get("MaxThreadsPerBlock", 1024))
        except Exception:
            pass
        queried = ep_dev.DeviceCaps(
            index=index,
            name=props.name,
            compute_capability=(props.major, props.minor),
            sm_count=props.multi_processor_count,
            warp_size=getattr(props, "warp_size", 0) or ep_dev._FALLBACK_WARP_SIZE,
            max_threads_per_block=max_tpb,
            threads_per_sm=props.max_threads_per_multi_processor,
            regs_per_sm=props.regs_per_multiprocessor,
            shared_per_block=props.shared_memory_per_block,
            shared_optin=ep_dev._shared_optin(index, props),
            shared_per_sm=props.shared_memory_per_multiprocessor,
            l2_bytes=getattr(props, "L2_cache_size", 0),
        )
        ep_dev._caps_cache[index] = queried
        return queried

    _safe_caps._magi2_patched = True  # type: ignore[attr-defined]
    ep_dev.caps = _safe_caps


def _import_entropack():
    try:
        import entropack as ep  # type: ignore

        _patch_entropack_device_caps()
        return ep
    except ImportError as exc:
        raise ImportError(
            "This model uses the EntroPack E8+tile-rANS format. Install it with: "
            'pip install --no-deps entropack "cupy-cuda12x<14" "dahuffman>=0.4"  '
            "(pin cupy-cuda12x<14 if cuda-bindings>=13 is installed; never downgrade torch)."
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

        # Reusable single-slab GPU high-water-mark buffers (zero malloc/free churn!)
        self._gpu_slab: dict[str, Tensor] = {}
        self._ct_cache: dict[tuple[str, int, int], Any] = {}
        self._max_open_handles: int = 8
        self._handle_order: list[str] = []

    def close(self) -> None:
        self._handles.clear()
        self._handle_order.clear()
        self._ram_cache.clear()
        self._ram_used = 0
        self._gpu_slab.clear()
        self._ct_cache.clear()

    def _open_shard(self, shard_name: str):
        h = self._handles.get(shard_name)
        if h is None:
            while len(self._handle_order) >= self._max_open_handles:
                old = self._handle_order.pop(0)
                self._handles.pop(old, None)
            path = self.model_dir / shard_name
            h = safe_open(str(path), framework="pt", device="cpu")
            self._handles[shard_name] = h
            self._handle_order.append(shard_name)
            if shard_name not in self._shard_meta:
                raw_meta = h.metadata() or {}
                self._shard_meta[shard_name] = json.loads(raw_meta.get("entropack_meta", "{}"))
        elif shard_name in self._handle_order:
            self._handle_order.remove(shard_name)
            self._handle_order.append(shard_name)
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
        cap = self._gpu_slab.get(role)
        if cap is None or cap.numel() < nbytes:
            # Allocate with small headroom so slight slab-size variations never trigger reallocs
            alloc_n = max(nbytes, int(nbytes * 1.05))
            cap = torch.empty(alloc_n, dtype=torch.uint8, device=self.device)
            self._gpu_slab[role] = cap
            self._ct_cache = {k: v for k, v in self._ct_cache.items() if k[0] != role}
        cur = cap[:nbytes]
        cur.copy_(blob_cpu, non_blocking=True)
        ck = (role, nbytes, int(cap.data_ptr()))
        ct = self._ct_cache.get(ck)
        if ct is None:
            if len(self._ct_cache) > 16:
                self._ct_cache.clear()
            ct = self._ep.CompressedTensor.from_state_dict({"entropack_quant_state": cur})
            self._ct_cache[ck] = ct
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


class EntroPackMagi2Wrapper:
    """Drop-in ``StreamingMagi2Wrapper`` replacement for ``magi2_entropack_v1`` folders.

    Leaves ``w4a8_ops.py`` completely untouched so QTIP/W4A8/Ternary paths stay unchanged.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        model_dir: str | Path,
        device: torch.device,
        ram_cache_gb: float = 0.0,
        vram_cache_gb: float = 0.0,
        top_k_override: int | None = None,
        experts_per_batch: int = 64,
        token_chunk: int = 1024,
        interrupt_cb=None,
        layer_progress_cb=None,
        total_steps: int = 16,
        loras: list[dict] | None = None,
        **_ignored,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.ram_cache_bytes = int(max(0.0, ram_cache_gb) * (1024**3))
        self.vram_cache_bytes = int(max(0.0, vram_cache_gb) * (1024**3))
        self.top_k_override = top_k_override
        self.experts_per_batch = max(8, int(experts_per_batch))
        self.token_chunk = max(256, int(token_chunk))
        self.interrupt_cb = interrupt_cb
        self.layer_progress_cb = layer_progress_cb
        self.total_steps = max(1, int(total_steps))
        self._step_idx = 0
        self._ram_reserve_bytes = int(8.0 * (1024**3))

        self.reader = EntroPackSlabReader(
            model_dir=model_dir,
            device=self.device,
            ram_cache_bytes=self.ram_cache_bytes,
            pin_memory=(self.device.type == "cuda"),
        )
        print(
            f"[MAGI2-EntroPack] Loaded index: target_bpp={self.reader.target_bpp}, "
            f"non_moe_bpp={self.reader.non_moe_bpp}, chunk_experts={self.reader.chunk_experts}, "
            f"ram_cache={self.ram_cache_bytes / (1024**3):.1f} GiB",
            flush=True,
        )

        # Group logical keys per layer (strip `.ep_slab_XXX` suffixes)
        self._layer_logical: dict[int, list[str]] = {}
        seen_logical: set[str] = set()
        self._adapters: list[str] = []
        for raw_key in self.reader.weight_map:
            logical = raw_key.split(".ep_slab_", 1)[0]
            if logical in seen_logical:
                continue
            seen_logical.add(logical)
            if logical.startswith("block.layers."):
                li = int(logical.split(".")[2])
                self._layer_logical.setdefault(li, []).append(logical)
            elif logical.startswith(("pre_adapter.", "post_adapter.")):
                self._adapters.append(logical)

        self._lora_map: dict[str, list[tuple[Tensor, Tensor, float]]] = {}
        if loras:
            from .lora import load_lora_entries

            self._lora_map = load_lora_entries(loras)

        for key in self._adapters:
            self._set_param(self.model, key, self.reader.load_param(key, self.device))
        self.model.pre_adapter.rope.to_empty(device=self.device)
        self.model.reset_buffers()

        self._orig_linear_forwards: dict[tuple[int, str], Any] = {}
        self._install_wrappers()

    @staticmethod
    def _set_param(root: torch.nn.Module, dotted: str, tensor: Tensor) -> None:
        parts = dotted.split(".")
        mod = root
        for p in parts[:-1]:
            mod = getattr(mod, p)
        attr = parts[-1]
        if attr in mod._buffers:
            mod._buffers[attr] = tensor
        else:
            mod._parameters[attr] = torch.nn.Parameter(tensor, requires_grad=False)

    @staticmethod
    def _meta_param(root: torch.nn.Module, dotted: str) -> None:
        parts = dotted.split(".")
        mod = root
        for p in parts[:-1]:
            mod = getattr(mod, p)
        attr = parts[-1]
        cur = mod._buffers.get(attr) if attr in mod._buffers else mod._parameters.get(attr)
        if cur is None or cur.device.type == "meta":
            return
        empty = torch.empty(cur.shape, dtype=cur.dtype, device="meta")
        if attr in mod._buffers:
            mod._buffers[attr] = empty
        else:
            mod._parameters[attr] = torch.nn.Parameter(empty, requires_grad=False)

    def _load_layer(self, li: int) -> None:
        layer = self.model.block.layers[li]
        from .lora import apply_lora_delta
        from .native.transformer import swiglu7

        for logical in self._layer_logical.get(li, ()):
            if logical.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down")):
                continue
            local_key = logical.split(f"block.layers.{li}.", 1)[1]
            t = self.reader.load_param(logical, self.device)
            self._set_param(layer, local_key, t)

            if self._lora_map and logical.endswith(".weight"):
                prefix = logical.removesuffix(".weight")
                if prefix in self._lora_map:
                    lprefix = local_key.removesuffix(".weight")
                    mod = layer.get_submodule(lprefix)
                    fk = (li, lprefix)
                    if fk not in self._orig_linear_forwards:
                        self._orig_linear_forwards[fk] = mod.forward
                    base_fn = self._orig_linear_forwards[fk]
                    adps = [(a.to(self.device), b.to(self.device), sc) for a, b, sc in self._lora_map[prefix]]

                    def _make_lora(m, fn, ad):
                        def _fwd(x: Tensor, sizes: list[int] | None = None) -> Tensor:
                            out = fn(x, sizes) if m.num_modality > 1 else fn(x)
                            return apply_lora_delta(out, x, sizes, m.num_modality, ad)

                        return _fwd

                    mod.forward = _make_lora(mod, base_fn, adps)

        if hasattr(layer.mlp, "moe_mlp"):
            moe = layer.mlp.moe_mlp
            if self.top_k_override is not None:
                moe.top_k = max(1, min(int(self.top_k_override), moe.num_experts))
            reader = self.reader

            def _ep_experts(x: Tensor, probs: Tensor, ids: Tensor) -> Tensor:
                lH = x.shape[1]
                active_heads = [h for h in range(lH) if moe.head_start + h < moe.num_heads]
                if not active_heads:
                    return torch.zeros_like(x)
                x_heads = [x[:, h].contiguous() for h in active_heads]
                return reader.run_layer_experts(
                    li=li,
                    x_heads=x_heads,
                    probs=probs,
                    ids=ids,
                    active_heads=active_heads,
                    head_start=moe.head_start,
                    num_experts=moe.num_experts,
                    top_k=moe.top_k,
                    swiglu_fn=swiglu7,
                    d_expert=moe.d_expert,
                ).to(x.dtype)

            moe._experts = _ep_experts

    def _unload_layer(self, li: int) -> None:
        layer = self.model.block.layers[li]
        for logical in self._layer_logical.get(li, ()):
            if logical.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down")):
                continue
            local_key = logical.split(f"block.layers.{li}.", 1)[1]
            self._meta_param(layer, local_key)
        for (idx, lprefix), fn in list(self._orig_linear_forwards.items()):
            if idx == li:
                layer.get_submodule(lprefix).forward = fn
                del self._orig_linear_forwards[(idx, lprefix)]

    def _install_wrappers(self) -> None:
        total = len(self.model.block.layers)
        for i, layer in enumerate(self.model.block.layers):
            orig_fwd = layer.forward

            def _make(idx: int, fn):
                def _wrapped(*args, **kwargs):
                    if self.interrupt_cb is not None:
                        self.interrupt_cb()
                    self._load_layer(idx)
                    try:
                        res = fn(*args, **kwargs)
                    finally:
                        self._unload_layer(idx)
                    if self.layer_progress_cb is not None:
                        self.layer_progress_cb(idx + 1, total)
                    return res

                return _wrapped

            layer.forward = _make(i, orig_fwd)

    def set_vram_cache_gb(self, gb: float) -> None:
        self.vram_cache_bytes = int(max(0.0, gb) * (1024**3))

    def free_card(self) -> None:
        self.vram_cache_bytes = 0
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def keep_ram_free(self, extra_bytes: int) -> None:
        self._ram_reserve_bytes += int(extra_bytes)
        self.ram_cache_bytes = max(0, self.ram_cache_bytes - int(extra_bytes))
        self.reader.ram_cache_bytes = self.ram_cache_bytes

    def set_part_sizes(self, experts: int, tokens: int) -> None:
        self.experts_per_batch = max(8, int(experts))
        self.token_chunk = max(256, int(tokens))

    def close(self) -> None:
        self._lora_map.clear()
        self.reader.close()
