# MAGI-2-ComfyUI — Start Here: Quant Picker, Model Folders & RAM/VRAM Guide

New to MAGI-2-ComfyUI and overwhelmed by the options? Start with this single page.

---

## 1. Which Quant Should I Download?

Pick one of these three — ignore everything else:

| Quant | Disk Size | Best For | Recommended? |
| --- | ---: | --- | --- |
| **`QTIP 2-bit`** (`qtip_2bit_sharded/`) | **`~128 GiB`** | **Almost everyone** — 12–32 GB GPUs, 64–256 GB RAM. Best balance of speed, sharpness, and 4–6 step DMD2 LoRA quality. | **Yes (Default)** |
| **`QTIP-1.5-Mix`** *(coming soon)* | `~105 GiB` | Tighter disk/RAM budgets — new ternary-free Hessian TCQ quant currently in final validation (replaces legacy `lf-ternary`). | Coming soon |
| **`W4A8 int`** (`w4a8_sharded/`) | `~256 GiB` | Maximum fidelity, closest to the 900 GB BF16 model (best with fast NVMe and/or large RAM). | Optional |

> **Skip the older split format:** New users should **ignore** `lf_progressive/`, `magi2_lf_non_moe_w6a8`, and `lf_experts_*` folders. Those are legacy multi-folder layouts — **`qtip_2bit_sharded/`** is a single self-contained folder with zero extra expert-folder wiring.

---

## 2. Where Do the Models Go?

### Option A — One Command (Easiest, Recommended)
Run this inside `ComfyUI/custom_nodes/MAGI-2-ComfyUI/` and it downloads every file into the exact right folder:

```bash
python download_models.py --quant qtip2
```

### Option B — Manual Folder Layout
Place files **directly** inside ComfyUI's standard folders (**do not** nest an extra `magi-2/` subfolder under `diffusion_models/`):

```text
ComfyUI/models/
├── diffusion_models/
│   ├── qtip_2bit_sharded/                            # all shards + model.safetensors.index.json
│   └── audio_latent_stats.safetensors
├── text_encoders/
│   ├── qwen3.5_27b_w4a8_int.safetensors              # ~18 GB Qwen3.5-27B
│   └── Qwen3.5-27B/                                  # config.json + tokenizer files
├── vae/
│   ├── turbo_vae/                                    # video decoder
│   ├── ear_vae/                                      # 44.1 kHz stereo audio decoder
│   └── Wan2.2_VAE.pth                                # only needed for Image-to-Video (I2V)
└── loras/
    └── magi2_dmd2_v3_4-6step_WIP_g0042.safetensors   # optional (updated 109 MB clean build for 4–6 steps)
```

*(Dedicated `ComfyUI/models/magi2/` folders are also supported automatically by the loader if you already keep everything there.)*

---

## 3. Recommended Settings by GPU VRAM & System RAM

Set **`ram_gb`** in the clean V2 **`MAGI-2 · Load Model`** node *(or **`ram_cache_gb`** in the legacy **`Memory & Swap`** node)*. The default is `0` / `16`, which leaves most RAM unused — raising it eliminates SSD thrashing.

| Your Hardware | Model | `ram_gb` / `ram_cache_gb` | `vram_preset` | Notes |
| --- | --- | ---: | --- | --- |
| **12–16 GB VRAM + 32–64 GB RAM** | `qtip_2bit_sharded` | **`16–36`** | `Auto (Detect GPU)` | Keep `direct_io = True`, `prefetch = True` |
| **24 GB VRAM (RTX 3090 / 4090) + 64 GB RAM** | `qtip_2bit_sharded` | **`36–40`** | `Auto (Detect GPU)` | Leaves safe headroom out of 64 GB. For `1280×720`: `Flash H8`, `tile_size = 512`, `vram_cache_gb = 2–4` |
| **24–32 GB VRAM + 128 GB RAM** | `qtip_2bit_sharded` | **`96–105`** | `Auto (Detect GPU)` | Caches nearly the entire model in RAM |
| **24–32 GB VRAM + 256 GB RAM** *(0% SSD after step 1)* | `qtip_2bit_sharded` | **`160–180`** | `Auto (Detect GPU)` | Step 1 fills pinned RAM; **steps 2+ run 100% from RAM with zero SSD reads.** |

> **Why `qtip_2bit_sharded` (not `w4a8_sharded`) for zero SSD streaming on 256 GB RAM?**
> `w4a8_sharded` is `~256 GiB` on disk, so it cannot fit 100% inside 256 GB RAM once the OS, Qwen3.5, and denoising activations are accounted for. `qtip_2bit_sharded` (`~128 GiB`) fits completely in RAM with generous headroom.

---

## 4. Fast 6–8 Step Inference (DMD2 v3 LoRA) & `1280×720` Checklist

- **Use the updated `109 MB` LoRA:** [`magi2_dmd2_v3_4-6step_WIP_g0042.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors) *(dense edge layers `0, 1, 38, 39` stripped to fix `1280×720` colored stains while keeping full sharpness)*. If you downloaded the earlier `176 MB` copy, re-download it.
- **Recommended DMD2 v3 settings:** `strength = 1.0`, **`steps = 6–8`** *(`6` balanced, `8` sharpest / best for `1280×720`; **avoid `4 steps` at `1280×720` on `v3`** — causes motion ghosting halos; keep `4 steps` only for quick `640×352` drafts)*, `sampler_name = euler`, `scheduler = magi2_shifted`, `video_shift = 7.0`, `audio_shift = 3.0`.
- **For `1280×720` on 24–32 GB GPUs:** set `attention_backend = Flash H8`, `tile_size = 512`, and lower `vram_cache_gb` to **`2–4`**.
- **For `25 fps`:** run `git pull` and reload the latest workflow (or verify `Decode.fps` is linked to `CreateVideo.fps` so it doesn't stay at `12.5`).

---

## 5. Recommended Starter Workflows

Run `git pull` in `ComfyUI/custom_nodes/MAGI-2-ComfyUI/`, restart ComfyUI, and drag one of these onto the canvas:

- **Fast 4–6 steps (with DMD2 LoRA):** [`examples/t2v_dmd2_6step_clean.json`](examples/t2v_dmd2_6step_clean.json)
- **Full 16 steps (no LoRA):** [`examples/t2v_clean.json`](examples/t2v_clean.json)

*(All older `MAGI2W4A8*` workflows remain 100% compatible under `MAGI-2/legacy`.)*

See [`DISTILL_LORAS.md`](DISTILL_LORAS.md) for full DMD2 details and [`README.md`](README.md) for benchmarks, prompting tips, and CLI tools.
