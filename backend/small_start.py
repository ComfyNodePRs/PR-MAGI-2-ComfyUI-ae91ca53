"""The first steps at a smaller size.

The first steps decide what is in the picture and where. In a large, long video there are so many tokens that few
steps leave several half-transparent versions of the scene on top of each other. At half the size the model settles on
one, in a quarter of the time. The estimate of the clean video is then enlarged, gets the noise of the next step in
full size, and the other steps add the details."""

from __future__ import annotations

import torch
from torch import Tensor


def small_grid(grid: tuple[int, int, int], scale: float) -> tuple[int, int, int]:
    return grid[0], max(1, round(grid[1] * scale)), max(1, round(grid[2] * scale))


def resize(latent: Tensor, height: int, width: int) -> Tensor:
    """[C, T, H, W] to another height and width, every latent frame on its own."""
    if latent.shape[-2:] == (height, width):
        return latent
    frames = latent.float().transpose(0, 1)
    smaller = height < latent.shape[-2]
    out = torch.nn.functional.interpolate(frames, (height, width), mode="bicubic", align_corners=False, antialias=smaller)
    return out.transpose(0, 1).to(latent.dtype)


def enlarge(clean: Tensor, noise: Tensor, t: float) -> Tensor:
    """The noisy full-size video at time ``t`` from the clean estimate of the small one."""
    return resize(clean, *noise.shape[-2:]) * (1.0 - t) + noise * t
