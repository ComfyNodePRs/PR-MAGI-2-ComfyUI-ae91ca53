"""A small moving picture of the clip after every step. It needs no video decoder and no video memory."""

from __future__ import annotations

import base64
import io

import torch
from PIL import Image

_WIDTH = 384


def _colours(x0: torch.Tensor) -> torch.Tensor:
    """Latents [C, T, H, W] -> rough colours [T, H, W, 3] in 0..1."""
    x = x0.detach().float().cpu()
    try:
        import comfy.latent_formats as lf  # type: ignore

        fmt = lf.Wan22()
        weight = torch.tensor(fmt.latent_rgb_factors, dtype=torch.float32)
        bias = torch.tensor(getattr(fmt, "latent_rgb_factors_bias", None) or [0.0, 0.0, 0.0], dtype=torch.float32)
        if weight.shape[0] != x.shape[0]:
            raise ValueError("other latent format")
        return ((torch.einsum("cthw,cr->thwr", x, weight) + bias) * 0.5 + 0.5).clamp(0, 1)
    except Exception:
        third = max(1, x.shape[0] // 3)
        rgb = torch.stack([x[i * third : (i + 1) * third].mean(0) for i in range(3)], dim=-1)
        lo, hi = rgb.amin(dim=(0, 1, 2)), rgb.amax(dim=(0, 1, 2))
        return (rgb - lo) / (hi - lo).clamp(min=1e-5)


def film(x0: torch.Tensor, fps: float) -> str:
    """The clip as an animated WebP, as a data URL."""
    frames = (_colours(x0) * 255).round().to(torch.uint8).numpy()
    t, h, w = frames.shape[:3]
    size = (_WIDTH, max(1, round(_WIDTH * h / w))) if w >= h else (max(1, round(_WIDTH * w / h)), _WIDTH)
    pictures = [Image.fromarray(f, "RGB").resize(size, Image.Resampling.BICUBIC) for f in frames]
    out = io.BytesIO()
    pictures[0].save(out, "WEBP", save_all=t > 1, append_images=pictures[1:], duration=max(20, round(4000 / float(fps))), loop=0, quality=70)
    return "data:image/webp;base64," + base64.b64encode(out.getvalue()).decode()
