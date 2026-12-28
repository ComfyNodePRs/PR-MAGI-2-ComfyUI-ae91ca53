# MAGI-2-ComfyUI

ComfyUI custom nodes for running **Sand AI's 482B [MAGI-2](https://huggingface.co/sand-ai/MAGI-2)** audio-video diffusion transformer and **`Qwen3.5-27B`** text encoder quantized to ComfyUI-compatible **`W4A8 int` (`asym_w4a8_int8` + ConvRot group 256)** with **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)** — built for **consumer GPUs with ≤ 32 GB VRAM** (16 GB / 24 GB / 32 GB).

- **Weights (Hugging Face):** [`Alissonerdx/MAGI-2-ComfyUI`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI)
  - `magi2_w4a8_int.safetensors` — unified single-file checkpoint (`256.09 GiB`)
  - `w4a8_sharded/` — 41-shard folder + `model.safetensors.index.json` (native `safetensors.safe_open()`)
  - `qwen3.5_27b_w4a8_int.safetensors` — quantized text encoder (`17.00 GiB`)
- **Quantization engine:** [LatentFlow](https://github.com/alisson-anjos/LatentFlow)
- **Upstream code & base weights:** [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) · [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2)

## Key Features

- **0.90 GiB VRAM W4A8 `Qwen3.5-27B` text encoder (`qwen_w4a8.py`):** streams all 64 decoder layers one layer at a time with `comfy_kitchen.w4a8_int8_linear` and keeps the `int8_tensorwise` embedding table on CPU (down from `49.30 GiB` BF16; cosine similarity `0.9717` vs BF16, `~4–19s` encode time).
- **Triton grouped MoE + activation-side Hadamard (`w4a8_ops.py`):** bit-exact W4A8 unpack kernel (`max_diff = 0.000000`), pre-routed Hadamard rotation (`top_k=8×` less rotation work), tile-mapped grouped matmul, and fused `swiglu7` (**`18.72×` faster** than per-expert calls: `0.82 ms` vs `15.34 ms` per 64-expert batch, `cos = 0.999936`). Falls back automatically to `comfy_kitchen.w4a8_int8_linear` when Triton is unavailable.
- **Dual single-file + sharded zero-copy reader (`pread_safetensors.py`):** reads either `magi2_w4a8_int.safetensors` (avoiding Linux `safe_open()` `ENOMEM` on files larger than RAM+swap) or `w4a8_sharded/` on both Linux (`mmap(PROT_READ)` / `os.preadv`) and Windows (locked `seek+read` fallback).
- **Consumer ≤ 32 GB VRAM safety:** chunked dense MLPs (`layers 0, 1, 38, 39`), chunked MoE shared/modality FFNs, bounded hot-expert SwiGLU slices, background pinned-RAM prefetch, and container-aware `cgroup` RAM cache auto-capping (retains `≥ 8 GiB` free host RAM).

## Consumer VRAM Presets

| GPU VRAM | `vram_cache_gb` | `experts_per_batch` | `token_chunk` | `ram_cache_gb` | Notes |
| --- | ---: | ---: | ---: | --- | --- |
| **16 GB** | `0` | `64` | `512` | up to `RAM - 16` | Zero VRAM cache; peak VRAM ~8–10 GiB (`352p`/`540p`) |
| **24 GB** | `12` | `64` | `1024` | up to `RAM - 16` | Caches ~1–2 MoE layers in VRAM |
| **32 GB** | `20` | `128` | `1024` | up to `RAM - 16` | Verified `28.32 GiB` peak VRAM at `640×352` (`5.0s`) |

Use **`qwen_w4a8_path`** pointing to `qwen3.5_27b_w4a8_int.safetensors` to keep text encoding at `0.90 GiB` VRAM instead of `49.30 GiB`.

## Nodes

1. **`MAGI-2 W4A8 Loader (NVMe Stream)`** — accepts either a single `.safetensors` file or a sharded directory (`w4a8_sharded/`), optional `qwen_w4a8_path`, `ram_cache_gb`, `vram_cache_gb`, `experts_per_batch`, `token_chunk`, `prefetch`, `fast_grouped_mm`.
2. **`MAGI-2 W4A8 Generate (Video + Audio)`** — supports presets `352p` (`640×352`), `540p` (`896×512`), `720p` (`1280×720`) plus `custom_width`/`custom_height` (multiples of 16), outputting native ComfyUI **`IMAGE`** (`[T, H, W, 3]`) and **`AUDIO`** (`{"waveform": [1, 2, S], "sample_rate": 44100}`).

## Install in ComfyUI

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/alisson-anjos/MAGI-2-ComfyUI.git
pip install -r MAGI-2-ComfyUI/requirements.txt
```

Clone [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) for model definitions and download the auxiliary components (`Qwen/Qwen3.5-27B` tokenizer/config JSONs, `sand-ai/MAGI-2-TurboVAED`, `Wan-AI/Wan2.2-TI2V-5B` `Wan2.2_VAE.pth`, `earlab/EAR_VAE` `ear_vae_44k.pyt`, and `audio_latent_stats.safetensors`).

## Standalone CLI Test

```bash
python MAGI-2-ComfyUI/cli_test.py \
  --unet /path/to/magi2_w4a8_int.safetensors \
  --qwen-w4a8 /path/to/qwen3.5_27b_w4a8_int.safetensors \
  --magi2-dir /path/to/MAGI-2 \
  --prompt-file /path/to/MAGI-2/assets/sample_000.txt \
  --image /path/to/MAGI-2/assets/sample_000.jpeg \
  --width 640 --height 352 --fps 12.5 --seconds 5.0 --steps 16 \
  --vram-cache-gb 20 --ram-cache-gb 48 --experts-per-batch 128 --token-chunk 1024 \
  --output out.mp4
```

*(Note: `--unet` also accepts the `w4a8_sharded/` directory.)*

## Files

- `__init__.py` — ComfyUI node registration
- `nodes.py` — `MAGI2W4A8Loader` and `MAGI2W4A8Generate`
- `w4a8_ops.py` — Triton grouped MoE kernels, `comfy_kitchen` fallback, SDPA attention sinks, pinned-RAM prefetch, chunked FFNs, cgroup RAM cap
- `qwen_w4a8.py` — `0.90 GiB` VRAM streaming W4A8 `Qwen3.5-27B` text encoder
- `pread_safetensors.py` — unified single-file & sharded zero-copy safetensors reader (Linux & Windows)
- `cli_test.py` — standalone runner exercising the exact ComfyUI nodes

## License

Code in this repository wraps [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2). Model weights remain governed by the **MAGI Model Community License** (non-commercial use) — see the official [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) license and notice.
