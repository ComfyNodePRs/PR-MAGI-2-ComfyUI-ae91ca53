"""Keeps the locked experts in RAM after a video, so the next one does not read and lock 100 GB again.

Only packs that the card can read by itself are worth keeping. They belong to one model: another one drops them."""

from __future__ import annotations

from torch import Tensor

KEEP = False
Pack = dict[str, "Tensor | None"]
_packs: dict[tuple[str, int | str], Pack] = {}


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


def put_tensors(model: str, tensors: dict[str, Tensor]) -> None:
    """The same for weights that are kept one by one (EntroPack)."""
    if KEEP:
        _packs.update({(model, name): {"gu_q": t} for name, t in tensors.items() if t.is_pinned()})


def take_tensors(model: str, limit: int) -> dict[str, Tensor]:
    """Everything kept for ``model``, up to ``limit`` bytes. The rest and other models are dropped."""
    out: dict[str, Tensor] = {}
    used = 0
    for key in [k for k in _packs if k[0] == model and isinstance(k[1], str)]:
        t = _packs.pop(key)["gu_q"]
        size = t.numel() * t.element_size()
        if used + size <= limit:
            out[key[1]] = t
            used += size
    drop()
    return out
