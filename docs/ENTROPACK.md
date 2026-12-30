# MAGI-2 EntroPack (`E8` Lattice + `tile-rANS`) — Experimental Guide

> **Status: Experimental (branch `entropack` on GitHub & Hugging Face)**
> Full-model shards are currently being converted and uploaded to the **`entropack`** branch of [`Alissonerdx/MAGI-2-ComfyUI`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/entropack). Side-by-side real video validation (face, anime, motion, audio) will run before promoting any tier to `main`.

---

## Why EntroPack Beats Traditional Quantization on MAGI-2

Our empirical measurements across Layers `2`, `10`, and `37` of `sand-ai/MAGI-2` (see [QUANTIZATION_STUDY.md](QUANTIZATION_STUDY.md)) showed that MAGI-2's `147,456` routed MoE experts (`96.2%` of the model, `927.7 GB` BF16) are **~99.8% orthogonal and full-rank**. That breaks clustering and shared-SVD tricks, making **high-dimensional lattice quantization + parallel GPU entropy coding** the optimal weight-space approach.

[`modelscope/entropack`](https://github.com/modelscope/entropack) (`Apache-2.0`, [arXiv:2609.34185](https://arxiv.org/abs/2609.34185)) solves this in a single CUDA pipeline:
1. **Row normalization** — tames outliers so weights behave smoothly without needing an extra Hadamard step at runtime.
2. **8D `E8` lattice quantization** — quantizes groups of 8 weights jointly using the densest sphere packing in 8 dimensions instead of 1D scalar rounding.
3. **Parallel GPU `tile-rANS` entropy coding** — packs frequent near-zero lattice codes with fewer bits and rare tails with more bits inside independent tiles decoded in parallel at **`303–337 GB/s`** (`~0.019 ms/expert` on RTX A6000) with built-in **L2 prefetch**.

---

## Planned Tiers (`magi2_entropack_v1`, Non-MoE @ `6.0b`)

All tiers keep non-MoE weights (attention, `split`/`merge`, `shared_expert`, `modality_specific`, and the 4 dense layers `0, 1, 38, 39`) at **`6.0b`** (`rel_l2 = 0.0187`, **`cos = 0.999824`** — near-lossless BF16). Routed MoE experts (`463.9B` params) are packed into contiguous **`64`-expert `uint8` slabs** inside standard `.safetensors` shards.

| Tier Folder (`@entropack`) | MoE Target | Est. Total Size | `L10 ht_l2` ↓ | `L10 cos` ↑ | `+LDLQ ht_l2 / cos` | E2E `H2D+dec+GEMM`* | Speedup vs BF16 / W4A8-lb |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`entropack_3.4b_sharded`** | `3.4 b` | **~212 GB** | `0.1154` | `0.99346` | **`0.1062 / 0.99447`** | **`8.39 ms`** | **`4.01× / 1.05×`** |
| **`entropack_3b_sharded`** | `3.0 b` | **~188 GB** | `0.1538` | `0.98849` | `0.1427 / 0.99010` | **`7.53 ms`** | **`4.47× / 1.17×`** |
| **`entropack_2.3b_sharded`** | `2.3 b` | **~148 GB** | `0.2593` | `0.96860` | `0.2475 / 0.97102` | **`6.07 ms`** | **`5.55× / 1.46×`** |
| **`entropack_2b_sharded`** | `2.0 b` | **~131 GB** | `0.3242` | `0.95204` | `0.3155 / 0.95342` | **`5.34 ms`** | **`6.30× / 1.65×`** |
| **`entropack_1.7b_sharded`** | `1.7 b` | **~113 GB** | *pending* | *pending* | *(~0.399 / 0.930 ref)* | *pending* | *pending* |
| *Bar: `TARGET_W4A8_gs64`* | `4.25 b` | *`255.5 GB`* | *`0.1134`* | *`0.99364`* | — | *`8.84 ms` (no dq!)* | *`3.81× / 1.00×`* |
| *Ref: `RTN_Lloyd2bit_gs64`* | `2.25 b` | *`139.6 GB`* | *`0.4151`* | *`0.92394`* | — | — | — |
| *Ref: `BF16`* | `16.0 b` | *`936.8 GB`* | *`0`* | *`1.00000`* | — | *`33.65 ms`* | *`1.00× / —`* |

*\*Measured on RTX A6000 (`64` real experts × `64` tokens/expert, pinned RAM → single-slab H2D → GPU decompress → BF16 GEMM). The `W4A8` baseline of `8.84 ms` excludes W4A8 dequantization overhead.*

### Highlights
- **`entropack_3.4b_sharded`** matches `W4A8` quality (and **beats** it with `LDLQ`), saves **`~44–48 GB`**, and still streams **faster** than W4A8 H2D alone!
- **`entropack_2.3b_sharded`** cuts error by **38%** vs uncalibrated 2-bit (`ht_l2: 0.415 → 0.259`, `cos: 0.924 → 0.969`) and runs **`1.46×` faster** than W4A8-lb (`5.55×` vs BF16).
- **`entropack_2b_sharded`** fits **128–160 GB RAM** machines with **`1.65×`** streaming speedup over W4A8-lb (`6.30×` vs BF16).

---

## Shard Format (`magi2_entropack_v1`)

Each `.safetensors` shard stores:
- **`<prefix>.ep_slab_{c:03d}`** (`torch.uint8`): one contiguous compressed blob holding `64` experts (MoE) or 1 full 2D matrix (non-MoE). Per-expert overhead vs full head is only **`+0.0028 bpp`**.
- **Raw unquantized tensors**: norms, biases, routers, sinks, `mhc_*`, `linear_g`, and small weights (`< 262,144` elements).
- **`__metadata__.entropack_meta`**: JSON mapping each logical weight name to its `kind` (`moe_entropack`, `linear_entropack`, or `raw`), `orig_shape`, and per-slab `actual_bpp` / byte sizes.
- **`model.safetensors.index.json`**: standard Hugging Face index with `metadata.format = "magi2_entropack_v1"`.

---

## Optional Dependency Install (Experimental Branch Only)

`EntroPack` is **lazy-imported** by [`backend/entropack_ops.py`](../backend/entropack_ops.py) — users who run QTIP/W4A8 do not need to install it. No PyTorch downgrades are required (works on `torch >= 2.10`).

```bash
# PyTorch built for CUDA 12.x (e.g. cu128):
pip install "numpy>=1.23" "dahuffman>=0.4" "cupy-cuda12x>=14"
pip install --no-deps entropack

# PyTorch built for CUDA 13.x:
pip install "numpy>=1.23" "dahuffman>=0.4" "cupy-cuda13x>=14"
pip install --no-deps entropack
```

> Using `--no-deps` on `entropack` prevents `pip` from accidentally upgrading `torch` past your host CUDA driver version.

---

## Backend & Kernel Optimization Roadmap

[`backend/entropack_ops.py`](../backend/entropack_ops.py) currently implements `EntroPackSlabReader` (single-slab H2D, pinned-RAM LRU cache, skips zero-token slabs). Planned speedups after real video validation:

1. **Direct `INT8` decode + `INT8` Tensor Cores** — `e8_store8` in `lattice_rans.cu` is already templated; prototype via `CompressedINT8Linear(use_convrot=True, convrot_groupsize=256)` to halve GPU decode write traffic/slab VRAM and unlock `sm_80+` `int8_gemm` (RTX 30/40/50/A6000).
2. **Grouped slab GEMM + fused `swiglu7`** — replace the per-expert Python loop inside each 64-expert slab with 2 grouped launches.
3. **Triple-buffered ping-pong streaming** — plug into `backend/head_stream.py` to overlap `H2D(slab s+1)` with `decode + GEMM(slab s)`.
4. **Active-expert tile skipping** — pass an `active_mask` / per-expert tile offset table into `e8_decode_vector_packed32` to skip empty experts (`-20%` to `-40%` decode work).
5. **Fused decode-to-shared-memory `mma.sync`** — eliminate global VRAM round-trips for decoded slabs (biggest win on 8–12 GB GPUs).
6. **Optional `REAP` pruning + `EntroPack` (`~85–120 GB`)** — prune functionally dead video experts (calibrated separately across video, audio, and text modalities!) while keeping active experts at `2.3b–3.0b`.
7. **Unified single-file releases & `LatentFlow` integration** — planned after real video tests pass.

---

## References
- **Study & raw benchmark tables:** [docs/QUANTIZATION_STUDY.md](QUANTIZATION_STUDY.md)
- **EntroPack:** https://github.com/modelscope/entropack (`Apache-2.0`, [arXiv:2609.34185](https://arxiv.org/abs/2609.34185))
- **Model weights (base):** `sand-ai/MAGI-2` (MAGI Model Community License Agreement v1.0)
