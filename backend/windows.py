"""One long video made of overlapping windows.

Every window is one clip of a batch, so each layer is loaded once and works on all of them. After every step the
windows are joined: where two overlap, the result goes gradually from one to the other, and both start the next step
from the same values. No window is larger than the card can take, and attention costs much less than over the whole."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .native.sampling import latent_lengths


@dataclass(frozen=True)
class Plan:
    """Latent frames of the whole video and of its windows; ``video`` and ``audio`` hold the first row of each."""

    frames: int
    audio_rows: int
    window_frames: int
    window_audio: int
    video: tuple[int, ...]
    audio: tuple[int, ...]
    starts: tuple[float, ...]  # seconds

    @property
    def count(self) -> int:
        return len(self.video)


def plan(seconds: float, window_seconds: float, overlap_seconds: float, fps: float, stride: int = 4) -> Plan | None:
    """The windows for a video of ``seconds``, or None when one window holds all of it."""
    frames, audio_rows = latent_lengths(seconds, fps, stride)
    size = min(frames, latent_lengths(window_seconds, fps, stride)[0])
    if size >= frames:
        return None
    if not 0 < overlap_seconds < window_seconds:
        raise ValueError("The overlap must be longer than 0 and shorter than the window.")
    overlap = min(size - 1, max(1, round(overlap_seconds * fps / stride)))
    count = 1 + math.ceil((frames - size) / (size - overlap))
    # equal distances: the last window ends with the video, and no pair overlaps less than was asked for
    video = tuple(round(i * (frames - size) / (count - 1)) for i in range(count))
    starts = tuple(0.0 if v == 0 else (1 + (v - 1) * stride) / fps for v in video)
    rows = audio_rows / ((1 + (frames - 1) * stride) / fps)  # audio rows in a second
    audio_size = min(audio_rows, math.ceil(size * stride / fps * rows))
    audio = tuple(min(audio_rows - audio_size, round(s * rows)) for s in starts)
    return Plan(frames, audio_rows, size, audio_size, video, audio, starts)


def split(whole: torch.Tensor, first: tuple[int, ...], size: int, dim: int) -> list[torch.Tensor]:
    return [whole.narrow(dim, f, size).clone() for f in first]


def join(parts: list[torch.Tensor], first: tuple[int, ...], total: int, dim: int) -> torch.Tensor:
    """The whole from its windows. In an overlap the weight moves evenly from the earlier window to the later one, and
    the outermost row of a window, which sees the least around it, counts almost nothing."""
    size = parts[0].shape[dim]
    shape = list(parts[0].shape)
    shape[dim] = total
    out = parts[0].new_zeros(shape, dtype=torch.float32)
    weights = torch.zeros(total, dtype=torch.float32, device=out.device)
    view = [1] * out.dim()
    view[dim] = size
    for i, (part, start) in enumerate(zip(parts, first)):
        weight = torch.ones(size, device=out.device)
        if i:
            n = first[i - 1] + size - start
            weight[:n] = torch.minimum(weight[:n], (torch.arange(n, device=out.device) + 0.5) / n)
        if i + 1 < len(parts):
            n = start + size - first[i + 1]
            weight[size - n :] = torch.minimum(weight[size - n :], ((torch.arange(n, device=out.device) + 0.5) / n).flip(0))
        out.narrow(dim, start, size).add_(part.float() * weight.view(view))
        weights[start : start + size] += weight
    view[dim] = total
    return (out / weights.view(view)).to(parts[0].dtype)


def positions(clock, layout: Plan, index: int, fps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions on the time axis for one window: the ones of the whole video, counted from the start of the window. A
    later window begins in the middle of the video, so none of its latents stands for a single first frame."""
    seconds = max(clock.video_seconds(layout.frames, fps), clock.audio_seconds(layout.audio_rows))
    video = clock.video_positions(layout.frames, fps, seconds)
    audio = clock.audio_positions(layout.audio_rows, 0.0, seconds)
    v, a = layout.video[index], layout.audio[index]
    chunk = (seconds - 1.0 / fps) / (layout.frames - 1)
    zero = 0.0 if v == 0 else (1.0 / fps + chunk * (v - 1)) * clock.cfg.time_pos_fps
    return video[v : v + layout.window_frames] - zero, audio[a : a + layout.window_audio] - zero
