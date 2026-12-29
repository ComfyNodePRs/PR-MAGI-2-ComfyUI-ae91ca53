# MAGI-2 Few-Step Distillation LoRAs (4–6 Steps) — LatentFlow True DMD2

> [!IMPORTANT]
> **Work in progress — recommended: `6 steps` (`4 steps` also works for speed) with `QTIP 2-bit` (`--quant qtip2`) or `W4A8`.**
> DMD2 distillation is actively training (**`v3`** heading toward `final_g0042`). Right now **`magi2_dmd2_v3_4-6step_WIP_g0030.safetensors`** is the recommended checkpoint to test alongside **`v1 g0065`** and **`v1 g0050`**. Controlled A/B testing isolated chromatic/rainbow banding on complex scenes specifically to **`lf-ternary` (`1.60 bpw`)** under low-step distillation, while **`QTIP 2-bit`** produces clean, artifact-free 6-step outputs. A new trellis-based sub-2-bit quantization for low-hardware setups is also in development.

Accelerate **MAGI-2 (482B MoE)** generation by **`2.7×–4×`** (`16 steps → 6 or 4 steps`) with **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)** **True DMD2** (Distribution Matching Distillation v2) — sharp hands, natural textures, synchronized stereo audio, and **zero blurry MSE Reflow artifacts**.

- **LoRA Weights (Hugging Face):** [`Alissonerdx/MAGI-2-ComfyUI/loras/`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/loras)
- **Compatible With:** Recommended with **`QTIP 2-bit`** and **`W4A8`** *(also works with `lf-2bit` / `lf-24bit`; avoid `lf-ternary 1.60 bpw` for 4–6 step distilled inference)* — T2V / I2V / R2V workflows
- **Training Engine:** **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)**

---

## Available Checkpoints (`loras/`) — Work in Progress

| File | Size | Rank / Alpha | Recommended Steps | Strength | Status |
| --- | ---: | :---: | :---: | :---: | --- |
| [`magi2_dmd2_v3_4-6step_WIP_g0030.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_dmd2_v3_4-6step_WIP_g0030.safetensors) | `176 MB` | `32 / 32` | **`6` *(recommended)*** · `4` *(fastest)* | `1.0` | **Recommended WIP** *(full multi-step rollout + 500 multi-shot prompts + AudioAnchor; `g0040` / `final_g0042` training now)* |
| [`magi2_dmd2_v1_4-6step_WIP_g0065.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_dmd2_v1_4-6step_WIP_g0065.safetensors) | `176 MB` | `32 / 32` | **`6` *(recommended)*** · `4` *(fastest)* | `1.0` | **v1 Final (WIP)** *(sharp motion/action; short-clip preview)* |
| [`magi2_dmd2_v1_4-6step_WIP_g0050.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_dmd2_v1_4-6step_WIP_g0050.safetensors) | `176 MB` | `32 / 32` | **`6` *(recommended)*** · `4` *(fastest)* | `1.0` | **v1 Early Preview (WIP)** *(legacy baseline)* |

*Note: There is no separate `v2` checkpoint — training moved directly from `v1` to `v3`.*

---

## Verified Side-by-Side Comparison (RTX 5090, `QTIP 2-bit`, `640×352`, `5.0s`, `seed=77`)

> Prompt: *Barista pouring steamed milk from a metal pitcher into a ceramic cup to create intricate rosetta latte art, warm morning light, gentle steam, crisp fingers, soft cafe ambience.*

| Run | Steps | Peak VRAM | Sharpness (Laplacian) | Audio (RMS / Peak) | Result |
| --- | :---: | ---: | ---: | ---: | --- |
| **Baseline (NO LoRA)** | `4` | `21.2 GiB` | `48.5` | `-49.8 / -30.4 dB` | [MP4](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/dmd2_barista_4s_nolora.mp4) |
| **DMD2 `g0050` (Preview)** | **`4`** | `21.2 GiB` | **`71.4` (`+47%`)** | `-46.7 / -27.4 dB` | [MP4](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/dmd2_barista_4s_dmd2.mp4) |
| **DMD2 `g0050` (Preview)** | **`6`** | `21.2 GiB` | **`104.1` (`+115%`)** | **`-46.5 / -25.4 dB`** | [MP4](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/dmd2_barista_6s_dmd2.mp4) |

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/compare_dmd2_g0050_barista.mp4"><img src="assets/samples/compare_dmd2_g0050_barista.jpg" width="95%" alt="MAGI-2 DMD2 g0050 Barista Comparison: 4 steps No LoRA vs 4 steps DMD2 vs 6 steps DMD2" /></a><br />
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/compare_dmd2_g0050_barista.mp4"><strong>Play 3-Way Comparison with Audio (HF)</strong></a>
</p>

*Note: On a 32 GB RTX 5090 with warm cache, each step takes ~28–32s at `640×352` — so **4 steps ≈ ~2 min** and **6 steps ≈ ~3 min** (vs ~9–10 min at 16 steps).*

---

## Quick Download & ComfyUI Setup

```bash
# Download the recommended WIP checkpoint straight into ComfyUI/models/loras/
hf download Alissonerdx/MAGI-2-ComfyUI loras/magi2_dmd2_v3_4-6step_WIP_g0030.safetensors \
  --local-dir ComfyUI/models/loras

# Or download all 3 available WIP checkpoints (v3 g0030, v1 g0065, v1 g0050)
# hf download Alissonerdx/MAGI-2-ComfyUI --include "loras/*.safetensors" --local-dir ComfyUI/models
```

*(Note: `hf download` keeps the `loras/` subfolder, so move the `.safetensors` into `ComfyUI/models/loras/` — or into `ComfyUI/models/magi2/loras/` — and restart ComfyUI.)*

**Wiring in ComfyUI:**
1. **`MAGI-2 · Load Model`** → connect `model` output into **`MAGI-2 · Load LoRA`** (use **`QTIP 2-bit`** or **`W4A8`**).
2. In **`MAGI-2 · Load LoRA`**, select `magi2_dmd2_v3_4-6step_WIP_g0030.safetensors` (or `v1_4-6step_WIP_g0065` / `v1_4-6step_WIP_g0050`) with **`strength = 1.0`** *(for multi-shot 10s clips on early v1 checkpoints, `strength = 0.8–0.85` helps reduce cut ghosting)*.
3. Connect its `model` output into **`MAGI-2 · Sampler`** with:
   - **`steps = 6`** *(strongly recommended for quality)* or **`steps = 4`** *(faster, softer)*
   - **`sampler_name = euler`**, **`scheduler = magi2_shifted`** (`video_shift = 7.0`, `audio_shift = 3.0`)

---

## Why True DMD2 (Not Reflow)?

- Earlier MSE Reflow distillation averaged multiple ODE trajectories and blurred fine textures (`sharpness 47.5 / 69.1` vs `106.4` at 16 steps, with floating-arm artifacts).
- **[LatentFlow](https://github.com/alisson-anjos/LatentFlow) True DMD2** matches the frozen MAGI-2 teacher score directly via a dynamic fake-score LoRA (`F_phi`), fresh Gaussian noise every step, Self-Forcing 1-step backward truncation, `rank=32` adapters on all attention & shared FFN projections (`160` modules), and **AudioAnchor** weighting on low-noise audio steps.
