# MAGI-2 for ComfyUI

Make video **with sound** with Sand.ai's 482B [MAGI-2](https://huggingface.co/sand-ai/MAGI-2) on a home PC. You need an NVIDIA card with 12 GB of VRAM or more, 32 GB of RAM or more, and an NVMe SSD with 150 GB free.

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/granny_720p_6_steps.mp4"><img src="assets/samples/granny_720p.jpg" width="85%" alt="An elderly woman in a yellow raincoat on a skateboard, with a small white dog" /></a><br />
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/granny_720p_6_steps.mp4"><strong>Play with sound</strong></a> · 1280×720, 6 steps, RTX 5090
</p>

## Start in 3 steps

**1. Install the nodes**

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/alisson-anjos/MAGI-2-ComfyUI.git
cd MAGI-2-ComfyUI
pip install -r requirements.txt
```

**2. Download the model** (150 GB, everything goes into the right folders)

```bash
python download_models.py
```

Rather have one single file than a folder with many parts? Use `python download_models.py --format single`. A smaller version for a low-end PC, or another SSD: see the [setup guide](SETUP_GUIDE.md).

**3. Make a video.** Restart ComfyUI, drag [`t2v_clean.json`](examples/t2v_clean.json) onto it, write your prompt and press Run.

Not sure about the settings? In *MAGI-2 · Hardware Advisor*, on the left of every workflow, press **Apply to MAGI-2 Nodes**. It fills in what fits your PC.

## Workflows

| I want to | Open |
| --- | --- |
| make a video from text | [`t2v_clean.json`](examples/t2v_clean.json) |
| make it faster, in 6 steps | [`t2v_dmd2_6step_clean.json`](examples/t2v_dmd2_6step_clean.json) and [the LoRA](DISTILL_LORAS.md) |
| start from my picture | [`i2v_low_vram.json`](examples/i2v_low_vram.json) |
| use people or things from my pictures | [`r2v_low_vram.json`](examples/r2v_low_vram.json) |
| make a video for my own voice or music | [`t2v_your_sound.json`](examples/t2v_your_sound.json) |
| make videos from several prompts at once | [`t2v_multi_prompt_batch.json`](examples/t2v_multi_prompt_batch.json) |

Files that end in `_api.json` are for scripts, not for the ComfyUI window.

## Which settings?

| | Size | Steps |
| --- | --- | --- |
| First tries | 640×352 | 16, or 6 with the LoRA |
| Good quality | 896×512 | 16, or 8 with the LoRA |
| Best detail, slowest | 1280×720 | 16, or 8 with the LoRA |

The panel in the sampler shows the time before you start, once you have made a first video, and a moving preview after every step, so you can stop a video that goes wrong. Updated from an older version? Run `python download_models.py --preview` once for a sharp preview (44 MB).

Leave the other settings as they are in the workflow. Do not use 4 steps: people and moving things leave ghosts.

## Something is wrong?

| Problem | Try |
| --- | --- |
| Red nodes or missing fields | `git pull` in `custom_nodes/MAGI-2-ComfyUI`, restart ComfyUI, open the workflow again |
| Out of VRAM | Smaller size or shorter video. At 1280×720, set `vram_cache_gb` to 2 |
| The PC gets very slow | Set `ram_gb` to a low number, such as 8 |
| Every step is slow | Close other programs to free RAM, and keep the model on an NVMe SSD |
| Coloured stains at 1280×720 with the LoRA | [Download the LoRA again](DISTILL_LORAS.md): the first file had this fault |

Still stuck? [Open an issue](https://github.com/alisson-anjos/MAGI-2-ComfyUI/issues) with your card, RAM and the error text.

## More

- [Setup guide](SETUP_GUIDE.md): other model versions, low-end PCs, folders, memory
- [How to write prompts](docs/PROMPTS.md)
- [Every node](docs/NODES.md) and [attention options](ATTENTION.md)
- [Samples](SAMPLES.md) and [benchmarks](docs/BENCHMARKS.md)
- [Model files on Hugging Face](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI)

## License

Non-commercial use only, under the MAGI Model Community License: [LICENSE](LICENSE), [NOTICE](NOTICE). The model was quantized with [LatentFlow](https://github.com/alisson-anjos/LatentFlow).
