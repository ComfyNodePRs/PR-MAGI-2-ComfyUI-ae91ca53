"""Keeps the locked experts in RAM after a video, so the next one does not read and lock 100 GB again.

Only packs that the card can read by itself are worth keeping. They belong to one model: another one drops them."""

from __future__ import annotations

from torch import Tensor

KEEP = False
Pack = dict[str, "Tensor | None"]
_packs: dict[tuple[str, int], Pack] = {}


def _size(pack: Pack) -> int:
    return sum(t.numel() * t.element_size() for t in pack.values() if t is not None)


def held() -> int:
    """Bytes that would be free again after ``drop()``."""
    return sum(map(_size, _packs.values()))


def put(model: str, packs: dict[int, Pack]) -> None:
    """Call it before the file of the model is closed."""
    for layer, pack in packs.items():
        main = pack.get("gu_q")
        if KEEP and main is not None and main.is_pinned():
            # the small tensors are windows on the file, which closes after the video: reading them then would crash
            _packs[(model, layer)] = {k: t if t is None or t.is_pinned() else t.clone() for k, t in pack.items()}


def take(model: str, layer: int) -> Pack | None:
    return _packs.pop((model, layer), None)


def drop(all_but: str | None = None) -> None:
    for key in [k for k in _packs if k[0] != all_but]:
        del _packs[key]
