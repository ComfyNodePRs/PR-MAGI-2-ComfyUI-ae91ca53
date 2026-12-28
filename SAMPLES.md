# MAGI-2 W4A8 — 10-Video Batch Showcase (32 GB VRAM)

Ten synchronized audio-video clips (**seeds `100..109`**) generated in **one single layer-shared batch pass (`batch_size=10`)** using **MAGI-2 W4A8 ConvRot (`482B` MoE)** on a **32 GB VRAM** preset — reading the `256 GiB` checkpoint from SSD only **once per non-skipped step** (`0.00 GiB` extra VRAM per clip).

- **Watch all 10 videos inline with stereo audio on Hugging Face:** [`Alissonerdx/MAGI-2-ComfyUI/blob/main/SAMPLES.md`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/main/SAMPLES.md)
- **Download all 10 MP4s from GitHub Releases:** [`samples-batch10`](https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/tag/samples-batch10)

## Prompt (Exact)

> `A ferocious battle at night in a rain-drenched rocky canyon between a battle-scarred medieval warrior woman without a helmet wielding a glowing ember-forged greatsword and a colossal obsidian-scaled dragon-like beast with jagged horns and glowing molten veins. As the colossal creature lunges forward smashing wet boulders with sparks and rainwater exploding into the air, the warrior looks up in close-up and shouts defiantly in a fierce clear voice: 'Stand your ground! It ends tonight!' before leaping aside and slashing across the monster's flank in a shower of golden embers. Dynamic handheld 35mm cinema camera, lightning flashes illuminating rain streaks and steam. Clear realistic spoken English voice, thunderous guttural creature roars, clashing steel, shattering stone, and pouring rain in stereo audio. No background music.`

## Settings & Verified Metrics

| Metric | Value |
| --- | --- |
| **Resolution / Duration** | `640×352 @ 12.5 fps`, `5.0s` (`65 frames / 5.20s`, `44.1 kHz` stereo) |
| **Sampling** | `16 steps`, `euler` + `magi2_shifted` (`v_shift=7`, `a_shift=3`), `top_k=8`, `cache_mode="Turbo (1.9x)"` |
| **Batch / Seeds** | `batch_size=10` (seeds `100..109`) |
| **Preset** | **32 GB VRAM** (`vram_cache=21 GiB`, `ram_cache=70 GiB`, `experts_per_batch=128`, `token_chunk=1024`) |
| **Total End-to-End Time (10 videos)** | **`48.5 min` (`2,908.6s`)** → **`4.8 min / video`** |
| **Text Encode (`Qwen3.5-27B W4A8`)** | `4.7s` · Peak VRAM `0.31 GiB` · RAM `14.64 GiB` |
| **Denoising (`16 steps`, `10 clips`)** | Step 1: `267.0s` (`26.7s/clip`) · Full steps 2–16: `245.3–254.4s` (`24.5–25.4s/clip`) · 5 skipped steps (`5, 7, 9, 11, 13`): `19.4–20.2s` (`1.9–2.0s/clip`) |
| **Peak VRAM** | **`27.65 GiB`** (`3` MoE layers in VRAM + `8` in RAM) |
| **Host RAM (RSS / Peak)** | `88.77 GiB` / `106.93 GiB` |
| **Decode (`TurboVAED` + `EAR_VAE`)** | `3.48 GiB` peak VRAM |
| **Audio Health (all 10 clips)** | Synchronized spoken English voice + SFX (`-20.9` to `-22.4 dB` mean, `-4.7` to `-6.8 dB` peak) |

## Videos (Click any thumbnail to play with audio)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_00.mp4"><img src="assets/samples/batch10/t2v_battle10_00.jpg" width="100%" alt="Clip 01 (Seed 100)" /></a><br />
      <strong>Clip 01 (Seed 100)</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_00.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_00.mp4">Download (GitHub Release)</a>
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_01.mp4"><img src="assets/samples/batch10/t2v_battle10_01.jpg" width="100%" alt="Clip 02 (Seed 101)" /></a><br />
      <strong>Clip 02 (Seed 101)</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_01.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_01.mp4">Download (GitHub Release)</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_02.mp4"><img src="assets/samples/batch10/t2v_battle10_02.jpg" width="100%" alt="Clip 03 (Seed 102)" /></a><br />
      <strong>Clip 03 (Seed 102)</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_02.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_02.mp4">Download (GitHub Release)</a>
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_03.mp4"><img src="assets/samples/batch10/t2v_battle10_03.jpg" width="100%" alt="Clip 04 (Seed 103)" /></a><br />
      <strong>Clip 04 (Seed 103)</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_03.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_03.mp4">Download (GitHub Release)</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_04.mp4"><img src="assets/samples/batch10/t2v_battle10_04.jpg" width="100%" alt="Clip 05 (Seed 104)" /></a><br />
      <strong>Clip 05 (Seed 104)</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_04.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_04.mp4">Download (GitHub Release)</a>
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_05.mp4"><img src="assets/samples/batch10/t2v_battle10_05.jpg" width="100%" alt="Clip 06 (Seed 105)" /></a><br />
      <strong>Clip 06 (Seed 105)</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_05.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_05.mp4">Download (GitHub Release)</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_06.mp4"><img src="assets/samples/batch10/t2v_battle10_06.jpg" width="100%" alt="Clip 07 (Seed 106)" /></a><br />
      <strong>Clip 07 (Seed 106)</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_06.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_06.mp4">Download (GitHub Release)</a>
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_07.mp4"><img src="assets/samples/batch10/t2v_battle10_07.jpg" width="100%" alt="Clip 08 (Seed 107)" /></a><br />
      <strong>Clip 08 (Seed 107)</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_07.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_07.mp4">Download (GitHub Release)</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_08.mp4"><img src="assets/samples/batch10/t2v_battle10_08.jpg" width="100%" alt="Clip 09 (Seed 108)" /></a><br />
      <strong>Clip 09 (Seed 108)</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_08.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_08.mp4">Download (GitHub Release)</a>
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_09.mp4"><img src="assets/samples/batch10/t2v_battle10_09.jpg" width="100%" alt="Clip 10 (Seed 109)" /></a><br />
      <strong>Clip 10 (Seed 109)</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_09.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_09.mp4">Download (GitHub Release)</a>
    </td>
  </tr>
</table>
