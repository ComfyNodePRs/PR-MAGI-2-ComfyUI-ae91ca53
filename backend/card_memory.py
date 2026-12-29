"""Keeps the free memory of the card in one piece, so that long and large videos fit."""

from __future__ import annotations

import torch


def tidy(device: torch.device, wanted_gb: float) -> None:
    """Give unused blocks back when less than ``wanted_gb`` is free. PyTorch and the allocator of ComfyUI both keep
    freed blocks, and after some layers they can be too small for the next one. Small videos never get here."""
    if device.type != "cuda":
        return
    free, _total = torch.cuda.mem_get_info(device)
    unused = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    if free < wanted_gb * 2**30 and unused > 2**30:
        torch.cuda.empty_cache()
