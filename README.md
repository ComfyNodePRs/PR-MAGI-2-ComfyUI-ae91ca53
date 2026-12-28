# MAGI-2-ComfyUI

Clean, low-VRAM ComfyUI custom nodes for running **Sand AI's 482B [MAGI-2](https://huggingface.co/sand-ai/MAGI-2)** audio-video diffusion transformer and **`Qwen3.5-27B`** text encoder quantized to **`W4A8 int` (`asym_w4a8_int8` + ConvRot 256)** with **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)** — built for **consumer PCs with ≤ 32 GB VRAM** (8–12 GB / 16 GB / 24 GB / 32 GB GPUs).

- **Weights (Hugging Face):** [`Alissonerdx/MAGI-2-ComfyUI`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI)
- **Quantization Engine:** **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)**
- **Upstream Code & Models:** [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) · [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2)

---

## Highlights

- **Lazy import:** importing the extension never opens checkpoints or initializes CUDA (`torch loaded on import: False`).
- **Auto GPU detection & low-VRAM presets:** queries ComfyUI's native `comfy.model_management.get_free_memory()` and tunes VRAM cache, expert batching, FFN token chunking, and tiled decoding automatically.
- **0.90 GiB VRAM W4A8 `Qwen3.5-27B` text encoder:** streams all 64 decoder layers via `comfy_kitchen.w4a8_int8_linear` and keeps the `int8_tensorwise` embedding table on CPU (down from `49.30 GiB` BF16; `cos = 0.9717`).
- **Triton grouped MoE (`18.72×` faster):** bit-exact W4A8 unpack (`max_diff = 0.000000`), pre-routed activation-side Hadamard rotation (`top_k=8×` less work), tile-mapped grouped matmul, fused `swiglu7`, and automatic `comfy_kitchen` CUDA fallback when Triton is unavailable.
- **Dual single-file + sharded reader:** streams either `magi2_w4a8_int.safetensors` (`256.09 GiB`, bypassing Linux `safe_open()` `ENOMEM`) or `w4a8_sharded/` on Linux & Windows.
- **Native ComfyUI integration:** `folder_paths` (`models/magi2`), `unload_all_models()` / `soft_empty_cache()` between stages, `ProgressBar` per layer (`steps × 40`), instant Cancel button, tiled `TurboVAED` with OOM auto-retry (`512 → 256 → 128`), and frame-accurate stereo audio trimming for `CreateVideo` + `SaveVideo`.

---

## Nodes

| Node | Category | Purpose |
| --- | --- | --- |
| **`MAGI-2 W4A8 · Memory & Swap`** | `MAGI-2/loading` | GPU preset (`Auto (Detect GPU)`, `8-12 GB`, `16 GB`, `24 GB`, `32 GB`, `Manual`), expert batching, token chunk, prefetch, RAM/VRAM cache |
| **`MAGI-2 W4A8 · Load Model`** | `MAGI-2/loading` | Auto-discovers single `.safetensors` or `w4a8_sharded/` under `models/magi2` or `models/diffusion_models` (optional external NVMe override) |
| **`MAGI-2 W4A8 · Text Encode`** | `MAGI-2` | Prompt encoding via W4A8 `Qwen3.5-27B` (`0.90 GiB` VRAM); cached by ComfyUI across seed changes |
| **`MAGI-2 W4A8 · Encode First Frame`** | `MAGI-2` | Image-to-Video opening frame encoder using `Wan2.2_VAE.pth` |
| **`MAGI-2 W4A8 · Sampler`** | `MAGI-2` | Joint video + stereo audio sampling with Triton grouped MoE, per-layer progress, and instant Cancel |
| **`MAGI-2 W4A8 · Decode Video & Audio`** | `MAGI-2` | Tiled OOM-safe `TurboVAED` + `EAR_VAE` outputting `(IMAGE, AUDIO, FLOAT fps)` straight into `CreateVideo` → `SaveVideo` |

---

## Workflows (`examples/`)

Drag and drop either UI workflow directly onto ComfyUI:
- **Text-to-Video (Low VRAM):** [`examples/t2v_low_vram.json`](examples/t2v_low_vram.json) · [API](examples/t2v_low_vram_api.json)
- **Image-to-Video (Low VRAM):** [`examples/i2v_low_vram.json`](examples/i2v_low_vram.json) · [API](examples/i2v_low_vram_api.json)

---

## Consumer VRAM Presets

| GPU VRAM | `vram_cache_gb` | `experts_per_batch` | `token_chunk` | `tile_size` | `ram_cache_gb` | Recommended |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **8–12 GB** | `0` | `16` | `512` | `256` | `RAM - 16` | `640×352` |
| **16 GB** | `0` | `64` | `512` | `512` | `RAM - 16` | `640×352` / `896×512` |
| **24 GB** | `12` | `64` | `1024` | `512` | `RAM - 16` | `640×352` / `896×512` |
| **32 GB** | `20` | `128` | `1024` | `0` | `RAM - 16` | `640×352` / `896×512` / `1280×720` |

---

## Install in ComfyUI

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/alisson-anjos/MAGI-2-ComfyUI.git
pip install -r MAGI-2-ComfyUI/requirements.txt
```

Recommended folder layout (also supports `models/diffusion_models`, `models/text_encoders`, `models/vae`, or custom NVMe overrides):

```text
ComfyUI/models/magi2/
├── magi2_w4a8_int.safetensors        # or w4a8_sharded/
├── qwen3.5_27b_w4a8_int.safetensors
├── audio_latent_stats.safetensors
├── text_encoder/                     # Qwen3.5-27B config.json + tokenizer files (no BF16 shards needed)
├── turbo_vae/                        # sand-ai/MAGI-2-TurboVAED
├── ear_vae/                          # earlab/EAR_VAE
└── Wan2.2_VAE.pth                    # Wan-AI/Wan2.2-TI2V-5B (for I2V)
```

Clone [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) next to `ComfyUI/` (or pass `magi2_code_dir` / set `MAGI2_CODE_DIR`).

---

## Repository Structure

```text
MAGI-2-ComfyUI/
├── __init__.py
├── nodes.py                    # 6 focused ComfyUI nodes (lazy imports, tooltips, VALIDATE_INPUTS)
├── cli_test.py                 # Standalone runner sharing backend/pipeline.py
├── requirements.txt
├── backend/
│   ├── paths.py                # Auto-discovery across models/magi2, diffusion_models, text_encoders, vae
│   ├── pipeline.py             # SwapConfig, auto VRAM preset, stage helpers, tiled OOM-safe decode
│   ├── pread_safetensors.py    # Unified single-file & sharded zero-copy reader (Linux & Windows)
│   ├── qwen_w4a8.py            # 0.90 GiB VRAM streaming W4A8 Qwen3.5-27B text encoder
│   └── w4a8_ops.py             # Triton grouped MoE (18.72x) + ck fallback + pinned prefetch + cgroup cap
└── examples/
    ├── t2v_low_vram.json       # Drag-and-drop ComfyUI UI workflow
    ├── t2v_low_vram_api.json
    ├── i2v_low_vram.json       # Drag-and-drop ComfyUI UI workflow
    └── i2v_low_vram_api.json
```

## Verified Benchmarks (`640×352 @ 12.5 fps`, `5.0s` → `65 frames / 5.20s`, `top_k=8`)

| Stage / Profile | Time | Peak VRAM | Notes |
| --- | ---: | ---: | --- |
| **`Qwen3.5-27B` W4A8 Text Encoder** | `4.1–20.4s` | **`0.90 GiB`** | Down from `49.30 GiB` BF16 (**54.7× less**), `cos = 0.9717` |
| **Transformer (zero-cache, all 40 layers)** | `200.8s` (cold 1-step) | **`7.86 GiB`** | `vram_cache=0G, ram_cache=0G, epb=64, chunk=512` (`0.54–2.11 GiB` between layers) |
| **Transformer (32 GB preset)** | `~96–105s`/step | **`28.32 GiB`** | `vram_cache=21G` (3 MoE layers resident on GPU) |
| **Tiled Decode (`tile_size=256`) + Audio** | `~10s` | **`1.44 GiB`** | Full-frame decode: `3.96 GiB`; frame-synced `44.1 kHz` stereo |
| **Full 16-Step I2V + Stereo Audio Render** | **`29.0 min`** (`1,741.3s`) | Fits **16–32 GB GPUs** | `H.264 1.72 Mbps` + `AAC stereo` (`mean -25.0 dB / max -8.0 dB`), `124 GiB` RAM pod (`~1.4 GiB/s` mmap NVMe) |

> GPU Triton grouped MoE compute is **`~52 ms/layer`** (**`18.72×`** faster than per-expert calls; bit-exact unpack `max_diff = 0.000000`). On pods/PCs with `≥ 124 GiB` RAM, runtime is dominated by NVMe read speed.

## License

Model weights are governed by the **MAGI Model Community License** (non-commercial use) — see [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2).
