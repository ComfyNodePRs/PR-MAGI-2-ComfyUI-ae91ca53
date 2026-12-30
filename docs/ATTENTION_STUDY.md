# MAGI-2 attention study

A log of what we tried to make attention faster in long videos, with what worked and what did not. Nothing here is a recommendation: to choose a mode, see [attention options](../ATTENTION.md). The sorted attention and the new kernel below are still in development and are not in the nodes yet.

## How it was measured

- RTX 5090, PyTorch 2.11 for CUDA 12.8, QTIP 2-bit experts. Queries, keys and values were saved from real generations and used again for every test.
- **Error:** relative L2 distance to exact attention, for the output of the layer. It is not the error of the video.
- **Time:** eight query heads unless a table says otherwise.
- Attention took about 24% of a step in two layers profiled at 79,000 tokens. A faster attention alone cannot halve the time of a video.

## Sorted attention

Sparse kernels read whole blocks of 64 keys for blocks of 64 queries. We sort queries and keys for every head, so that similar ones are neighbours. Each query block then reads its best key blocks exactly, and every other block as one summary. Sorting both sides is an idea of [Mamad-Attn by mamad8c](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad). The code is ours, on top of [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen).

All 64 heads of a layer, 78,992 tokens, one step of a 30 s video at 544×384 (the 75% stage of a 720×512 video):

| Layer | SageAttention | Sorted, reads 20% | Sorted, reads 40% | Mamad-Attn |
|---|---:|---:|---:|---:|
| 4 | 1.5% / 360 ms | 3.2% / 141 ms | 1.7% / 217 ms | 4.3% / 221 ms |
| 14 | 2.2% / 360 ms | 3.1% / 143 ms | 1.7% / 217 ms | 4.2% / 220 ms |
| 26 | 1.0% / 362 ms | 4.8% / 144 ms | 2.2% / 217 ms | 3.9% / 224 ms |
| 36 | 1.7% / 363 ms | 5.6% / 143 ms | 3.1% / 218 ms | 3.2% / 250 ms |

Mamad-Attn ran outside its own nodes, through a small adapter of ours, with the noise level set by hand and tokens from our generation. It chooses how much to read by itself (12 to 22% here). Take these numbers as a check of our work, not as a review of that project.

## What did not help

| Idea | Result |
|---|---|
| Single tokens on top of whole blocks, with the existing kernel | Worse: 5.2 to 7.0% instead of 3.5 to 5.8%. That mode summarizes the rest more coarsely |
| Single tokens together with a summary per row, in our kernel | 10% of the blocks + 2.5% single tokens: 5.9% in 15 ms. 20% of the blocks alone: 5.7% in 14 ms. Finding the tokens costs 4 to 5 ms |
| A different share of blocks for each head | Heads of a layer have similar errors, so there is little to gain |
| Smaller summaries (16 keys instead of 64) | Almost no change in the early layers |
| One correction matrix shared by a whole head | Worse in one of the three layers, no real change in the others |
| Choosing blocks better, in the early layers | No gain. Even a perfect choice leaves 7 to 9% when 10% is read: there the summaries are the limit |

## Better summaries

The kernel summarizes a block of keys as seen from the mean query of the **whole head**. Two changes make the summary closer to the truth:

1. **An anchor for each group of queries.** The mean key, mean value and mass of a block are taken as seen from the group. [GlanceAttn](https://arxiv.org/html/2612.08952) also summarizes per query group.
2. **A value that moves with the query.** Each key block keeps a few directions. The distance of a query from its anchor along them changes the block's mass (second order) and value (first order).

Simulation in PyTorch, three heads, one anchor for 1,024 queries:

| Layer, blocks read | Summary today | 4 directions | 8 directions | All directions (too slow) |
|---|---:|---:|---:|---:|
| Layer 3, 2.5% | 11.7% | 5.7% | 4.0% | 3.2% |
| Layer 12, 2.5% | 8.1% | 3.0% | 1.9% | 1.3% |
| Layer 33, 2.5% | 23.0% | 17.9% | 17.4% | 17.3% |

- One anchor for 1,024 queries is almost as good as one for 128, and much cheaper to prepare.
- Directions chosen for each key block are better than directions chosen for each group of queries: 4 of the first kind beat 8 of the second.
- The late layer gains little. Its loss comes from the choice of blocks.

## The new kernel, first measurement

An INT8 CUDA kernel with these summaries and 3 or 7 directions, plus a choice of blocks by estimated mass and value size. Eight heads, without the 1.1 to 1.8 ms of sorting:

| Layer, tokens | Today, reads 20% | 3 directions, reads 10% | 7 directions, reads 5% |
|---|---:|---:|---:|
| 3, 34,880 | 5.9% / 2.9 ms | 4.9% / 2.6 ms | 4.3% / 2.8 ms |
| 12, 34,880 | 3.7% / 3.0 ms | 5.1% / 2.6 ms | 8.0% / 2.8 ms |
| 3, 78,976 | 5.1% / 11.3 ms | 4.3% / 10.0 ms | 3.7% / 11.3 ms |
| 33, 78,976 | 5.8% / 11.5 ms | 6.5% / 10.0 ms | 11.6% / 11.2 ms |

**These times leave out the preparation of the summaries and the ranking of the blocks.** Both still run in PyTorch; the summaries alone take 16 to 89 ms, so today the new kernel is slower in practice. Even without them, the gain is real but small in the early layer, and there is none yet in the middle and late ones. The simulation was more optimistic because it used other heads: some heads are much harder than others.

A mistake worth knowing about: our first runs with the new ranking showed very low errors. The kernel was reading up to 65% of the blocks when we asked for 10%, because Comfy Kitchen compiles the use of outside scores only for older cards. We now count the blocks that are really read in every test.

## Next

- Prepare the summaries in CUDA, and see whether the whole is still faster.
- Find what makes some heads hard, and give them more blocks.
- Lower the fixed cost of the kernel, which is about 4 ms at 79,000 tokens before most blocks are read.
- Compare whole videos. A low error in one layer does not prove a good video.
