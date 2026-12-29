"""One long video made of overlapping windows.

Every window is one clip of a batch, so each layer is loaded once and works on all of them. After every step the
windows are joined: where two overlap, the result goes gradually from one to the other, and both start the next step
from the same values. No window is larger than the card can take, and attention costs much less than over the whole.

Every later window also sees the first frames of the video (the anchor), at their own place in time. It keeps people,
clothes and places the same from the first window to the last. The anchor belongs to the first window: what the other
windows make of it is thrown away."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .native.sampling import latent_lengths


@dataclass(frozen=True)
class Plan:
    """Latent frames of the whole video and of its windows. ``video`` and ``audio`` hold the first row of each; in a
    later window ``anchor`` rows from the start of the video come before its own rows."""

    frames: int
    audio_rows: int
    window_frames: int
    window_audio: int
    video: tuple[int, ...]
    audio: tuple[int, ...]
    starts: tuple[float, ...]  # seconds
    anchor: int = 0

    @property
    def count(self) -> int:
        return len(self.video)

    def own(self, index: int) -> int:
        """Frames of a window that count for the result."""
        return self.window_frames - (self.anchor if index else 0)


def plan(seconds: float, window_seconds: float, overlap_seconds: float, fps: float, stride: int = 4,
         anchor_seconds: float = 0.0) -> Plan | None:
    """The windows for a video of ``seconds``, or None when one window holds all of it."""
    frames, audio_rows = latent_lengths(seconds, fps, stride)
    size = min(frames, latent_lengths(window_seconds, fps, stride)[0])
    anchor = round(anchor_seconds * fps / stride) if anchor_seconds > 0 else 0
    anchor = max(1, anchor) if anchor_seconds > 0 else 0
    if size + anchor >= frames:
        return None
    if not 0 < overlap_seconds < window_seconds:
        raise ValueError("The overlap must be longer than 0 and shorter than the window.")
    overlap = min(size - 1, max(1, round(overlap_seconds * fps / stride)))
    total = size + anchor  # the first window has these frames in one piece
    count = 1 + math.ceil((frames - total) / (size - overlap))
    # equal distances: the last window ends with the video, and no pair overlaps less than was asked for
    video = (0, *(anchor + round(i * (frames - total) / (count - 1)) for i in range(1, count)))

    def at(frame: int) -> float:
        return 0.0 if frame <= 0 else (1 + (frame - 1) * stride) / fps

    starts = tuple(at(v) for v in video)
    rows = audio_rows / ((1 + (frames - 1) * stride) / fps)  # audio rows in a second
    audio_size = min(audio_rows, math.ceil(total * stride / fps * rows))
    audio = tuple(min(audio_rows - audio_size, round(at(v - (anchor if i else 0)) * rows)) for i, v in enumerate(video))
    return Plan(frames, audio_rows, total, audio_size, video, audio, starts, anchor)


def split(whole: torch.Tensor, first: tuple[int, ...], size: int, dim: int, anchor: int = 0) -> list[torch.Tensor]:
    out = []
    for i, f in enumerate(first):
        if i and anchor:
            out.append(torch.cat([whole.narrow(dim, 0, anchor), whole.narrow(dim, f, size - anchor)], dim))
        else:
            out.append(whole.narrow(dim, f, size).clone())
    return out


def join(parts: list[torch.Tensor], first: tuple[int, ...], total: int, dim: int, anchor: int = 0) -> torch.Tensor:
    """The whole from its windows. In an overlap the weight moves evenly from the earlier window to the later one, and
    the outermost row of a window, which sees the least around it, counts almost nothing."""
    parts = [p.narrow(dim, anchor, p.shape[dim] - anchor) if i and anchor else p for i, p in enumerate(parts)]
    shape = list(parts[0].shape)
    shape[dim] = total
    out = parts[0].new_zeros(shape, dtype=torch.float32)
    weights = torch.zeros(total, dtype=torch.float32, device=out.device)
    view = [1] * out.dim()
    for i, (part, start) in enumerate(zip(parts, first)):
        size = part.shape[dim]
        weight = torch.ones(size, device=out.device)
        if i:
            n = first[i - 1] + parts[i - 1].shape[dim] - start
            weight[:n] = torch.minimum(weight[:n], (torch.arange(n, device=out.device) + 0.5) / n)
        if i + 1 < len(parts):
            n = start + size - first[i + 1]
            weight[size - n :] = torch.minimum(weight[size - n :], ((torch.arange(n, device=out.device) + 0.5) / n).flip(0))
        view[dim] = size
        out.narrow(dim, start, size).add_(part.float() * weight.view(view))
        weights[start : start + size] += weight
    view[dim] = total
    return (out / weights.view(view)).to(parts[0].dtype)


LONGEST = 30.0  # seconds: the model has not seen later positions


def positions(clock, layout: Plan, index: int, fps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions on the time axis for one window. Without an anchor they count from the start of the window; none of
    the latents of a later window stands for a single first frame, because it begins in the middle of the video. With
    an anchor they are the ones in the whole video, moved forward where they would pass ``LONGEST``."""
    seconds = max(clock.video_seconds(layout.frames, fps), clock.audio_seconds(layout.audio_rows))
    video = clock.video_positions(layout.frames, fps, seconds)
    audio = clock.audio_positions(layout.audio_rows, 0.0, seconds)
    v, a, own = layout.video[index], layout.audio[index], layout.own(index)
    if index and layout.anchor:
        late = max(0.0, video[v + own - 1].item() - LONGEST * clock.cfg.time_pos_fps)
        return (torch.cat([video[: layout.anchor], video[v : v + own] - late]),
                audio[a : a + layout.window_audio] - late)
    chunk = (seconds - 1.0 / fps) / (layout.frames - 1)
    zero = 0.0 if v == 0 else (1.0 / fps + chunk * (v - 1)) * clock.cfg.time_pos_fps
    return video[v : v + own] - zero, audio[a : a + layout.window_audio] - zero
