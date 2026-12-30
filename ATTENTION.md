# MAGI-2 sampler attention

## Which one to choose

Select `attention_backend` in the MAGI-2 sampler. Default is right for most videos. The others make large or long ones faster.

| You want | Choose | Difference from exact attention | Time per layer at 1280×720, 5 s |
| --- | --- | ---: | ---: |
| The usual result | Default | 0.2% | 636 ms |
| More speed, nothing to compile | Sol Sparse | 0.6 to 1.4% | 339 ms |
| A little more speed, with one more package | SageAttention | 0.8 to 1.5% | 289 ms |
| The most speed, less accurate | Spark | 2 to 8% | 110 ms |
| To compare | Flash H8 | 0.2% | 639 ms |

All of them need about 2 GB for this step at that size. Default needed 8.5 GB before; it now works on a few heads at a time in large videos, with exactly the same result.

Measured on an RTX 5090 with QTIP-1.5-Mix, on real data of the model: layers 1, 8, 20, 32 and 39 at steps 1 and 3. Spark had up to 25% in the last layer, so the node uses SageAttention or Flash H8 there. At 640×352 with 5 s a layer takes only 13 to 42 ms, so the choice hardly changes the total time.

The Spark measurements here used 20% keep without denoising warmup. These numbers compare the attention only. We have not yet compared whole videos side by side in every mode.

SageAttention is not on PyPI in the version you need. Install it from [its repository](https://github.com/thu-ml/SageAttention). It is compiled on your computer.

## What each one does

Restart ComfyUI after you install a package. Default preserves the existing FlashAttention or PyTorch path. The alternatives process eight query heads at once. They apply to joint diffusion attention only.

- **Flash H8** uses PyTorch CUDA FlashAttention with per-head log-sum-exp correction. It has the accuracy of Default.
- **SageAttention** uses SageAttention 2 with native grouped queries and log-sum-exp correction.
- **Sol Sparse** uses Comfy Kitchen Sol with a conservative routing threshold of −4. Each head receives a zero-value key with the learned sink logit. Its block always participates in the exact branch.
- **Spark** (experimental) uses Comfy Kitchen's [Spark-Attn](https://github.com/zechengtang/Spark-H3) kernels, the ones behind ComfyUI's Model Sparse Attention node. It groups similar video tokens, reads `spark_keep_percent` of the blocks exactly (default 30%) and summarizes the rest. Audio and text rows stay exact. The last layer, where Spark's error is highest, runs SageAttention, or Flash H8 if that package is missing. It needs `comfy-kitchen` 0.2.44 or later.

For Spark, keep `spark_keep_percent` at **30%** (the default) for a balance of speed and accuracy. Choose **40%** for higher fidelity to full attention if you can afford a slower render.

For the first 20% of steps (rounded up, e.g. 4 of 16), `spark_warmup` runs **Flash H8** by default. You can also choose **Kitchen Attention** (Comfy Kitchen INT8 with the same zero key and value as Spark) or **SageAttention**. All three attend to every key during warmup.

The approximate modes may affect motion and audio. Missing GPU kernels raise an error. Switch back to Default if your installation lacks the requested kernel.

## RTX 5090 synthetic benchmark

PyTorch 2.14.0+cu130, SageAttention 2.2.0, Comfy Kitchen 0.2.44. Random BF16 inputs, 64 query heads, 8 KV heads, head dimension 128. Each time averages four calls after one warm-up. Memory measures incremental peak PyTorch allocation including output. Relative L2 compares the attention output to the node's PyTorch implementation.

| Backend | 32,768 tokens | 65,536 tokens | Peak MiB at 65,536 | Relative L2 at 65,536 |
|---|---:|---:|---:|---:|
| PyTorch baseline | 168.83 ms | 664.31 ms | 8224 | 0 |
| Flash H8 | 177.47 ms | 679.31 ms | 1796 | 0 |
| SageAttention | 64.58 ms | 252.36 ms | 1796 | 0.03940 |
| Sol Sparse | 77.42 ms | 293.18 ms | 1900 | 0.01571 |
| Spark | 57.00 ms | 113.19 ms | 2027 | see below |

Random tokens have nothing in common, so this input says nothing about Spark's accuracy. The next table does.

## Spark on real MAGI-2 attention

First denoising step of a 15 s `640×352` clip at 12.5 fps (43,122 tokens), `lf-ternary`, layers 1, 8, 20, 32 and 39, against exact attention:

| Backend | Time per layer | Video error | Audio and text error |
|---|---:|---:|---:|
| SageAttention | 103-108 ms | 0.007-0.020 | 0.011-0.028 |
| Sol Sparse | 123-132 ms | 0.007-0.012 | 0.007-0.014 |
| Spark | 75-84 ms | 0.048-0.155 | 0.007-0.014 |

These numbers put Spark on every layer. The last one had the highest error, up to 0.23 at the third step, so the node no longer uses Spark there. No full Spark render has been compared yet, so check your own scenes against SageAttention.

At this length Spark saves about 1 s per step over SageAttention, because most of a step goes to the experts. The gain grows with longer or larger videos. For 5 s at `640×352` keep SageAttention.

Full render time, total VRAM and perceptual quality require separate measurements with model weights. Sequence length, model cache, other GPU consumers and the decoder all affect the 32 GB budget.

Run in the ComfyUI environment from the node directory with the optional kernels installed.

```bash
PYTHONPATH=. python tests/test_attention.py
PYTHONPATH=. python tests/benchmark_attention.py
```
