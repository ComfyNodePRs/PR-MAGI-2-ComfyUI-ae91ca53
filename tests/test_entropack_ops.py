"""Lightweight CPU tests for EntroPack discovery & lazy-import safety."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.entropack_ops import is_entropack_dir
from backend.paths import _is_lora_name, _is_magi_name


def test_is_entropack_dir(tmp_path: Path) -> None:
    assert not is_entropack_dir(tmp_path)
    idx = tmp_path / "model.safetensors.index.json"
    idx.write_text(json.dumps({"metadata": {"format": "qtip_tcq_2bit"}, "weight_map": {}}))
    assert not is_entropack_dir(tmp_path)
    idx.write_text(json.dumps({"metadata": {"format": "magi2_entropack_v1"}, "weight_map": {}}))
    assert is_entropack_dir(tmp_path)


def test_paths_recognize_entropack() -> None:
    assert _is_magi_name("entropack_2.3b_sharded")
    assert _is_magi_name("entropack_3.4b_sharded")
    assert not _is_lora_name("entropack_2.3b.safetensors")
    assert _is_lora_name("magi2_dmd2_v3.safetensors")


def test_pread_matches_safetensors_and_prefetch(tmp_path: Path) -> None:
    import types
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    import backend.entropack_ops as eo

    t1 = torch.arange(0, 4096, dtype=torch.uint8)
    t2 = torch.randn(32, 64, dtype=torch.bfloat16)
    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file({"k1": t1, "k2": t2}, str(shard), metadata={"entropack_meta": json.dumps({"ok": True})})
    idx = tmp_path / "model.safetensors.index.json"
    idx.write_text(
        json.dumps(
            {
                "metadata": {"format": "magi2_entropack_v1", "target_bpp": 2.3, "non_moe_bpp": 6.0},
                "weight_map": {"k1": shard.name, "k2": shard.name},
            }
        )
    )

    orig_imp = eo._import_entropack
    eo._import_entropack = lambda: types.SimpleNamespace(EntroPackLossyConfig=lambda **kw: kw)
    try:
        r = eo.EntroPackSlabReader(tmp_path, device="cpu", ram_cache_bytes=16 * 1024, pin_memory=False, io_threads=4)
        r.prefetch_slabs(["k1", "k2"])
        got1 = r._read_slab_cpu("k1")
        got2 = r._read_slab_cpu("k2")
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            assert torch.equal(got1, f.get_tensor("k1"))
            assert torch.equal(got2, f.get_tensor("k2"))
        r.close()
    finally:
        eo._import_entropack = orig_imp
