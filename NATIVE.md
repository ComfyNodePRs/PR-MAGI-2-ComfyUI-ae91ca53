# MAGI-2 with ComfyUI's own samplers (experimental)

This branch adds three nodes that hand MAGI-2 to ComfyUI as a normal `MODEL`. The weights still stream from disk through the same code as the MAGI-2 Sampler, so memory settings, quantized experts and LoRAs work the same way.

| Node | What it does |
|---|---|
| **MAGI-2 · Native Model (ComfyUI)** | Turns the loaded MAGI-2 model into a `MODEL` |
| **MAGI-2 · Native Inputs (KSampler)** | Makes the conditioning and the video + audio latent. Optional first frame and references |
| **MAGI-2 · Native Latent to Samples** | Sends the KSampler result to the MAGI-2 Decode node |

Start from [`examples/native_ksampler_spark.json`](examples/native_ksampler_spark.json).

## Settings

- **KSampler:** CFG 1, `euler`, scheduler `simple`. With these, the steps match the official schedule.
- **Model Sparse Attention:** optional. Use `spark-attn` with `dense_blocks` set to `39`. The audio and text tokens stay exact. Leave it out for short clips: they gain nothing.
- **EasyCache:** optional. Keep `cache_mode` at `Off (Exact)` when you use it.

## State

RTX 5090, `lf-ternary`, `640x352`, 5 s at 12.5 fps:

- A step takes about 26 s through KSampler. This path is not meant to be faster by itself; it lets other ComfyUI nodes work with MAGI-2.
- Two runs with the same seed are not identical, on this path or on the MAGI-2 Sampler, because the GPU sums the expert outputs in a varying order. After 4 steps the MAGI-2 Sampler differed from itself by 22% (relative L2 of the video latent), and the native path differed from it by 24 to 25%.
- First frame input has only been tested with a stand-in model. References, LoRAs and batches have not been tested on this path.

## Tests

```bash
PYTHONPATH=/path/to/ComfyUI:. python tests/test_comfy_model.py
```
