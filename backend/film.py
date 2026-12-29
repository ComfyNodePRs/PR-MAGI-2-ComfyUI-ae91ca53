"""A small moving picture of the clip after every step.

Sharp with taew2_2 by madebyollin (https://github.com/madebyollin/taehv), which reads the same latents as MAGI-2.
Without that file: rough colours, computed directly from the latents."""

from __future__ import annotations

import base64
import io

import torch
from PIL import Image

from .paths import find_tiny_decoder

_WIDTH = 448
_MAX_FRAMES = 96
_CHUNK = 8
_WARM_UP = 3
_TINY = None


# Measured on real clips: 48 latent channels -> red, green, blue (0..1). The last row is the offset.
_RGB = (
    (-0.0022, -0.0083, -0.0099),
    (-0.0509, -0.0353, -0.0294),
    (-0.0043, 0.0004, 0.0008),
    (-0.0073, -0.0246, -0.0082),
    (-0.0037, -0.0008, 0.0001),
    (-0.0019, -0.0005, 0.0083),
    (-0.0001, -0.0003, 0.0026),
    (-0.0019, -0.0028, 0.0061),
    (0.0011, 0.0022, 0.0106),
    (-0.0349, -0.0214, -0.0224),
    (-0.0036, -0.0028, -0.0006),
    (-0.0242, 0.0263, 0.0282),
    (0.0119, 0.0015, 0.0067),
    (0.0012, 0.0098, 0.0075),
    (-0.0020, 0.0050, 0.0045),
    (-0.0082, -0.0019, 0.0030),
    (0.0201, 0.0119, 0.0049),
    (-0.0018, -0.0011, 0.0004),
    (-0.0015, -0.0191, -0.0230),
    (0.0148, -0.0013, -0.0023),
    (0.0076, 0.0004, 0.0026),
    (0.0290, 0.0275, 0.0839),
    (0.0139, 0.0082, -0.0091),
    (0.0010, 0.0008, 0.0001),
    (-0.0029, -0.0122, -0.0035),
    (-0.0224, -0.0101, 0.0017),
    (0.0118, 0.0089, -0.0008),
    (-0.0186, -0.0234, -0.0143),
    (0.0017, 0.0047, 0.0021),
    (-0.0071, -0.0002, -0.0015),
    (-0.0013, 0.0089, 0.0134),
    (0.0097, 0.0027, -0.0026),
    (0.0054, -0.0064, 0.0092),
    (-0.0062, -0.0095, 0.0000),
    (-0.0225, -0.0084, -0.0048),
    (0.0056, 0.0072, -0.0016),
    (-0.0207, -0.0118, -0.0055),
    (0.0468, 0.0581, 0.0661),
    (-0.0169, -0.0040, -0.0005),
    (-0.0626, -0.0537, -0.0059),
    (-0.0052, -0.0008, 0.0022),
    (0.0248, 0.0426, 0.0633),
    (0.0043, 0.0046, 0.0051),
    (-0.0106, -0.0034, -0.0195),
    (0.0127, 0.0127, 0.0080),
    (0.0022, 0.0008, 0.0028),
    (0.0064, -0.0153, -0.0098),
    (-0.0188, -0.0009, -0.0062),
    (0.4932, 0.4431, 0.4236),
)


def _colours(x0: torch.Tensor) -> torch.Tensor:
    """Latents [C, T, H, W] -> rough colours [T, H, W, 3] in 0..1."""
    x = x0.detach().float().cpu()
    table = torch.tensor(_RGB, dtype=torch.float32)
    return (torch.einsum("cthw,cr->thwr", x, table[:-1]) + table[-1]).clamp(0, 1)


def _tiny_decoder(device: torch.device):
    """ComfyUI's small decoder with the taew2_2 weights, or None when the file is not there."""
    global _TINY
    path = find_tiny_decoder()
    if path is None:
        return None
    if _TINY is None or _TINY[0] != path:
        from comfy.taesd.taehv import TAEHV  # type: ignore
        from safetensors.torch import load_file

        model = TAEHV(48)
        model.load_state_dict(load_file(str(path)))
        _TINY = (path, model.eval().requires_grad_(False))
    return _TINY[1].to(device, torch.float16 if device.type == "cuda" else torch.float32)


def _size(h: int, w: int) -> tuple[int, int]:
    """Height and width of the picture on screen."""
    return (max(1, round(_WIDTH * h / w)), _WIDTH) if w >= h else (_WIDTH, max(1, round(_WIDTH * w / h)))


@torch.inference_mode()
def _sharp(x0: torch.Tensor) -> torch.Tensor | None:
    """Latents -> small frames [T, H, W, 3] through the small decoder, a few latents at a time to save memory."""
    model = _tiny_decoder(x0.device)
    if model is None:
        return None
    try:
        x = x0.detach().to(next(model.parameters()).dtype)
        total, size, parts = x.shape[1], _size(*x.shape[2:]), []
        for start in range(0, total, _CHUNK):
            first = max(0, start - _WARM_UP)  # the decoder looks back in time
            out = model.decode(x[None, :, first : start + _CHUNK])[0].movedim(1, 0).float()
            out = out[0 if start == 0 else 4 * (start - first) - 3 :]
            parts.append(torch.nn.functional.interpolate(out, size=size, mode="area").clamp(0, 1).cpu())
        return torch.cat(parts).movedim(1, -1)
    finally:
        model.cpu()


def film(x0: torch.Tensor, fps: float) -> tuple[str, bool]:
    """The clip as an animated WebP (a data URL), and whether it is sharp."""
    try:
        frames = _sharp(x0)
    except Exception as exc:  # a preview must never stop the video
        print(f"[MAGI-2] Sharp preview not available, showing rough colours: {exc}")
        frames = None
    sharp = frames is not None
    if frames is None:
        rough = _colours(x0).movedim(-1, 1)
        frames = torch.nn.functional.interpolate(rough, size=_size(*rough.shape[2:]), mode="bicubic").clamp(0, 1).movedim(1, -1)
        fps = float(fps) / 4
    skip = -(-len(frames) // _MAX_FRAMES)
    frames = (frames[::skip] * 255).round().to(torch.uint8).numpy()
    pictures = [Image.fromarray(f) for f in frames]
    out = io.BytesIO()
    pictures[0].save(out, "WEBP", save_all=len(pictures) > 1, append_images=pictures[1:],
                     duration=max(20, round(1000 * skip / float(fps))), loop=0, quality=70, method=0)
    return "data:image/webp;base64," + base64.b64encode(out.getvalue()).decode(), sharp
