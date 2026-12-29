# MAGI-2 Few-Step Distillation LoRAs (4–6 Steps) — LatentFlow True DMD2

> [!IMPORTANT]
> **Recommended: [`magi2_dmd2_v3_4-6step_WIP_g0042.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors) (`109 MB`) — `6–8 steps` (`6` balanced, `8` sharpest / best for `1280×720`), `strength = 1.0`, with `QTIP 2-bit` (`--quant qtip2`) or `W4A8`. Avoid `4 steps` at `1280×720` on `v3` (use `4 steps` only for quick `640×352` drafts).**
> **Updated clean build (re-download if you grabbed the earlier `176 MB` `g0042` file):** stripping the 4 dense edge layers (`layers 0, 1, 38, 39`, leaving `144` active modules across `layers 2..37`) eliminates the `1280×720` colored/rainbow stains while keeping full sharpness at `4–6 steps`. Work in progress continues on **`v4 HD`** (native `896×512` / `1280×720` training + modality-independent MLP adapters + multilingual multi-shot prompts) and **`QTIP-1.5-Mix`** (ternary-free trellis sub-2-bit quantization for low-hardware setups).

Accelerate **MAGI-2 (482B MoE)** generation by **`2.7×–4×`** (`16 steps → 6 or 4 steps`) with **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)** **True DMD2** (Distribution Matching Distillation v2) — sharp hands, natural textures, synchronized stereo audio, and **zero blurry MSE Reflow artifacts**.

- **LoRA Weights (Hugging Face):** [`Alissonerdx/MAGI-2-ComfyUI/loras/`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/loras)
- **Compatible With:** Recommended with **`QTIP 2-bit`** and **`W4A8`** *(also works with `lf-2bit` / `lf-24bit`; avoid `lf-ternary 1.60 bpw` for 4–6 step distilled inference)* — T2V / I2V / R2V workflows
- **Training Engine:** **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)**

---

## Available Checkpoints (`loras/`) — Work in Progress

| File | Size | Rank / Alpha | Recommended Steps | Strength | Status |
| --- | ---: | :---: | :---: | :---: | --- |
| [`magi2_dmd2_v3_4-6step_WIP_g0042.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors) | `109 MB` | `32 / 32` | **`6–8` *(recommended — `8` for sharpest `1280×720`)* · `4` *(fastest)*** | `1.0` | **Recommended (v3 Final Clean, `it=90/90`)** *(updated: dense edge layers `0, 1, 38, 39` stripped to remove 720p colored stains while keeping full sharpness; re-download if you have the earlier `176 MB` file)* |
| [`magi2_dmd2_v3_4-6step_WIP_g0040.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_dmd2_v3_4-6step_WIP_g0040.safetensors) | `176 MB` | `32 / 32` | `6` · `4` | `1.0` | Earlier WIP (`g0040`) *(not recommended for 720p)* |
| [`magi2_dmd2_v3_4-6step_WIP_g0030.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_dmd2_v3_4-6step_WIP_g0030.safetensors) | `176 MB` | `32 / 32` | `6` · `4` | `1.0` | Earlier WIP (`g0030`) *(not recommended for 720p)* |
| [`magi2_dmd2_v1_4-6step_WIP_g0065.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_dmd2_v1_4-6step_WIP_g0065.safetensors) | `176 MB` | `32 / 32` | `6` · `4` | `1.0` | Legacy WIP (v1 Final, short-clip preview; not recommended for 720p) |
| [`magi2_dmd2_v1_4-6step_WIP_g0050.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_dmd2_v1_4-6step_WIP_g0050.safetensors) | `176 MB` | `32 / 32` | `6` · `4` | `1.0` | Legacy WIP (v1 Early baseline; not recommended for 720p) |

*Note: There is no separate `v2` checkpoint — training moved directly from `v1` to `v3`.*

---

## Verified `1280×720` Comparison: `4 steps` vs `6 steps` (`QTIP 2-bit`, `v3 g0042` `109 MB` clean)

> **Do NOT use `4 steps` at `1280×720` on `v3`.** A 4-step Euler jump at 720p causes motion ghosting halos and prism smear around moving edges. Stepping up to **`6–8 steps`** (`2×–2.7×` faster than 16 steps) fixes it completely while keeping clean skies, sharp textures, and natural stereo audio. Keep `4 steps` strictly for quick `640×352` drafts.

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/granny_4_vs_6_steps_720p.mp4"><img src="assets/samples/granny_4_vs_6_steps_720p.jpg" width="95%" alt="MAGI-2 1280x720 DMD2 v3 Comparison: 4 steps (motion ghosting) vs 6 steps (clean cinema quality)" /></a><br />
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/granny_4_vs_6_steps_720p.mp4"><strong>Play 1280×720 4-Step vs 6-Step Comparison with Audio (HF)</strong></a>
</p>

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
# Download the recommended checkpoint (updated 109 MB clean build) straight into ComfyUI/models/loras/
hf download Alissonerdx/MAGI-2-ComfyUI loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors \
  --local-dir ComfyUI/models/loras

# Or download all available WIP checkpoints
# hf download Alissonerdx/MAGI-2-ComfyUI --include "loras/*.safetensors" --local-dir ComfyUI/models
```

*(Note: `hf download` keeps the `loras/` subfolder, so move the `.safetensors` into `ComfyUI/models/loras/` — or into `ComfyUI/models/magi2/loras/` — and restart ComfyUI.)*

**Ready-to-use Workflow:** load [`examples/t2v_dmd2_6step_lora.json`](examples/t2v_dmd2_6step_lora.json) *(or [`examples/t2v_dmd2_6step_lora_api.json`](examples/t2v_dmd2_6step_lora_api.json) for API)* — pre-wired with `QTIP 2-bit`, `MAGI-2 · Load LoRA`, `steps = 6`, and `magi2_shifted`!

**Wiring in ComfyUI:**
1. **`MAGI-2 · Load Model`** → connect `model` output into **`MAGI-2 · Load LoRA`** (use **`QTIP 2-bit`** or **`W4A8`**).
2. In **`MAGI-2 · Load LoRA`**, select `magi2_dmd2_v3_4-6step_WIP_g0042.safetensors` (or `g0040` / `g0030` / `v1 g0065` / `v1 g0050`) with **`strength = 1.0`** *(for multi-shot 10s clips on early v1 checkpoints, `strength = 0.8–0.85` helps reduce cut ghosting)*.
3. Connect its `model` output into **`MAGI-2 · Sampler`** with:
   - **`steps = 6–8`** *(strongly recommended for `v3`: `6` balanced, `8` sharpest detail/audio especially at `1280×720`)* or **`steps = 4`** *(fastest, softer)*
   - **`sampler_name = euler`**, **`scheduler = magi2_shifted`** (`video_shift = 7.0`, `audio_shift = 3.0`)

---

## Why True DMD2 (Not Reflow)?

- Earlier MSE Reflow distillation averaged multiple ODE trajectories and blurred fine textures (`sharpness 47.5 / 69.1` vs `106.4` at 16 steps, with floating-arm artifacts).
- **[LatentFlow](https://github.com/alisson-anjos/LatentFlow) True DMD2** matches the frozen MAGI-2 teacher score directly via a dynamic fake-score LoRA (`F_phi`), fresh Gaussian noise every step, Self-Forcing 1-step backward truncation, `rank=32` adapters on all attention & shared FFN projections (`144` active modules across `layers 2..37` in the recommended clean build, with dense edge `layers 0, 1, 38, 39` stripped to prevent dense-edge chroma amplification at 720p), and **AudioAnchor** weighting on low-noise audio steps.
