"""Zero-copy safetensors reader supporting single-file (> RAM) and sharded checkpoints.

Standard safetensors.safe_open() uses a copy-on-write mmap that fails with ENOMEM on Linux when
a single .safetensors file (e.g. 256 GiB) is larger than RAM + swap. PreadSafetensors opens each
file with read-only mmap(PROT_READ) (zero CPU copy, works on 256 GiB+ files on 32 GB RAM Linux)
and falls back automatically to zero-copy os.preadv (POSIX) or locked seek+read (Windows).

It also transparently reads sharded directories containing ``model.safetensors.index.json`` (or a
direct path to ``model.safetensors.index.json``), routing every key to its backing shard.
"""

from __future__ import annotations

import json
import math
import mmap
import os
import struct
import threading
import warnings
from pathlib import Path

import torch

_DTYPE_MAP: dict[str, tuple[torch.dtype, int]] = {
    "F32": (torch.float32, 4),
    "F16": (torch.float16, 2),
    "BF16": (torch.bfloat16, 2),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "F8_E4M3": (torch.float8_e4m3fn, 1),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
}


class _SingleSafetensors:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._fd = os.open(str(self.path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
        self._io_lock = threading.Lock()
        self._mm: mmap.mmap | None = None
        try:
            length_bytes = self._pread_bytes(0, 8)
            if len(length_bytes) != 8:
                raise RuntimeError(f"Invalid safetensors header in {self.path}")
            header_len = struct.unpack("<Q", length_bytes)[0]
            header_bytes = self._pread_bytes(8, header_len)
            raw_header = json.loads(header_bytes)
            try:
                if hasattr(mmap, "MAP_PRIVATE") and hasattr(mmap, "PROT_READ"):
                    self._mm = mmap.mmap(self._fd, 0, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ)
                else:
                    self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
            except OSError:
                self._mm = None
        except Exception:
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            os.close(self._fd)
            raise
        self.data_start = 8 + header_len
        self.metadata: dict[str, str] = raw_header.pop("__metadata__", {}) or {}
        self.header: dict[str, dict] = raw_header

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def _pread_bytes(self, offset: int, nbytes: int) -> bytes:
        if nbytes == 0:
            return b""
        chunks: list[bytes] = []
        remaining = nbytes
        pos = offset
        has_pread = hasattr(os, "pread")
        while remaining > 0:
            size = min(remaining, 64 << 20)
            if has_pread:
                chunk = os.pread(self._fd, size, pos)
            else:
                with self._io_lock:
                    os.lseek(self._fd, pos, os.SEEK_SET)
                    chunk = os.read(self._fd, size)
            if not chunk:
                raise RuntimeError(f"Unexpected EOF reading {self.path} at {pos}")
            chunks.append(chunk)
            pos += len(chunk)
            remaining -= len(chunk)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    def _read_into_cpu(self, offset: int, nbytes: int, dst_u8: torch.Tensor) -> None:
        mv = memoryview(dst_u8.numpy())
        done = 0
        has_preadv = hasattr(os, "preadv")
        has_pread = hasattr(os, "pread")
        while done < nbytes:
            end = min(done + (64 << 20), nbytes)
            if has_preadv:
                n = os.preadv(self._fd, [mv[done:end]], offset + done)
            elif has_pread:
                chunk = os.pread(self._fd, end - done, offset + done)
                n = len(chunk)
                if n > 0:
                    mv[done : done + n] = chunk
            else:
                with self._io_lock:
                    os.lseek(self._fd, offset + done, os.SEEK_SET)
                    chunk = os.read(self._fd, end - done)
                n = len(chunk)
                if n > 0:
                    mv[done : done + n] = chunk
            if n <= 0:
                raise RuntimeError(f"Unexpected EOF reading {self.path} at {offset + done}")
            done += n

    def _read_region(
        self,
        offset: int,
        nbytes: int,
        dtype: torch.dtype,
        elem_size: int,
        shape: list[int],
        device: torch.device | str,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if nbytes == 0:
            return out if out is not None else torch.empty(shape, dtype=dtype, device=device)

        is_cpu = str(device) == "cpu"
        if out is not None:
            if self._mm is not None:
                count = nbytes // elem_size
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    src = torch.frombuffer(self._mm, dtype=dtype, count=count, offset=offset).reshape(shape)
                out.copy_(src)
                return out
            out_u8 = out.view(-1).view(torch.uint8)[:nbytes]
            self._read_into_cpu(offset, nbytes, out_u8)
            return out

        if self._mm is not None:
            count = nbytes // elem_size
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                t = torch.frombuffer(self._mm, dtype=dtype, count=count, offset=offset).reshape(shape)
            return t if is_cpu else t.to(device)

        raw = torch.empty(nbytes, dtype=torch.uint8)
        self._read_into_cpu(offset, nbytes, raw)
        t = raw.view(dtype).reshape(shape)
        return t if is_cpu else t.to(device)

    def read_tensor(self, name: str, device: torch.device | str = "cpu") -> torch.Tensor:
        info = self.header[name]
        dtype, elem_size = _DTYPE_MAP[info["dtype"]]
        begin, end = info["data_offsets"]
        return self._read_region(
            self.data_start + begin, end - begin, dtype, elem_size, list(info["shape"]), device
        )

    def read_slice0_range(
        self,
        name: str,
        start: int,
        end: int,
        device: torch.device | str = "cpu",
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        info = self.header[name]
        dtype, elem_size = _DTYPE_MAP[info["dtype"]]
        shape = list(info["shape"])
        if start < 0 or end < start or end > shape[0]:
            raise IndexError(f"Range [{start}:{end}] out of bounds for {name} shape {shape}")
        row_elems = math.prod(shape[1:]) if len(shape) > 1 else 1
        row_bytes = row_elems * elem_size
        offset = self.data_start + info["data_offsets"][0] + start * row_bytes
        nbytes = (end - start) * row_bytes
        out_shape = [end - start, *shape[1:]]
        return self._read_region(offset, nbytes, dtype, elem_size, out_shape, device, out=out)

    def read_slice0(self, name: str, idx: int, device: torch.device | str = "cpu") -> torch.Tensor:
        t = self.read_slice0_range(name, idx, idx + 1, device=device)
        return t[0]


class PreadSafetensors:
    """Unified zero-copy reader for either a single ``.safetensors`` file or a sharded directory."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._shards: dict[str, _SingleSafetensors] = {}
        self._weight_map: dict[str, str] = {}
        self._keys: list[str] = []
        self._header_cache: dict[str, dict] = {}
        self._single: _SingleSafetensors | None = None
        self._is_sharded = False
        self.metadata: dict[str, str] = {}
        self._open_lock = threading.Lock()

        index_path: Path | None = None
        if self.path.is_dir():
            cand = self.path / "model.safetensors.index.json"
            if not cand.is_file():
                raise FileNotFoundError(f"No model.safetensors.index.json in directory: {self.path}")
            index_path = cand
        elif self.path.name.endswith(".index.json"):
            index_path = self.path

        if index_path is not None:
            self._is_sharded = True
            self._shard_dir = index_path.parent
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
            self.metadata = index_data.get("metadata", {}) or {}
            wmap = index_data.get("weight_map")
            if not isinstance(wmap, dict) or not wmap:
                raise RuntimeError(f"Invalid weight_map in {index_path}")
            self._weight_map = wmap
            self._keys = list(wmap.keys())
        else:
            self._single = _SingleSafetensors(self.path)
            self.metadata = self._single.metadata
            self._header_cache = self._single.header
            self._keys = list(self._single.header.keys())
            self.data_start = self._single.data_start
            self.header = self._single.header

    def _get_shard(self, name: str) -> _SingleSafetensors:
        if not self._is_sharded:
            assert self._single is not None
            return self._single
        fname = self._weight_map[name]
        shard = self._shards.get(fname)
        if shard is None:
            with self._open_lock:
                shard = self._shards.get(fname)
                if shard is None:
                    shard = _SingleSafetensors(self._shard_dir / fname)
                    self._shards[fname] = shard
        return shard

    def close(self) -> None:
        if self._single is not None:
            self._single.close()
            self._single = None
        with self._open_lock:
            for shard in self._shards.values():
                shard.close()
            self._shards.clear()

    def __enter__(self) -> "PreadSafetensors":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def keys(self) -> list[str]:
        return list(self._keys)

    def __contains__(self, key: str) -> bool:
        if self._is_sharded:
            return key in self._weight_map
        return key in self._header_cache

    def tensor_info(self, name: str) -> dict:
        if not self._is_sharded:
            return self._header_cache[name]
        return self._get_shard(name).header[name]

    def read_tensor(self, name: str, device: torch.device | str = "cpu") -> torch.Tensor:
        return self._get_shard(name).read_tensor(name, device)

    def read_slice0_range(
        self,
        name: str,
        start: int,
        end: int,
        device: torch.device | str = "cpu",
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Read contiguous dim-0 slice ``tensor[start:end]`` directly into optional ``out`` buffer."""
        return self._get_shard(name).read_slice0_range(name, start, end, device=device, out=out)

    def read_slice0(self, name: str, idx: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """Read ``tensor[idx]`` directly without loading the full dim-0 bank."""
        return self._get_shard(name).read_slice0(name, idx, device)

    def read_quant_marker(self, prefix: str) -> dict | None:
        key = f"{prefix}.comfy_quant"
        if key not in self:
            return None
        return json.loads(bytes(self.read_tensor(key, "cpu").tolist()))
