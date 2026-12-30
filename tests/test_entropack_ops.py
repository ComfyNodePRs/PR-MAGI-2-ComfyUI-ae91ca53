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


def test_hardware_profile_and_compressed_vram_cache(tmp_path: Path) -> None:
    import types
    import torch
    from safetensors.torch import save_file
    import backend.entropack_ops as eo

    prof = eo.detect_hardware_profile("cpu")
    assert prof.recommended_io_threads >= 4
    assert prof.cpu_threads >= 1

    t1 = torch.arange(0, 2048, dtype=torch.uint8)
    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file({"k1": t1}, str(shard), metadata={"entropack_meta": json.dumps({})})
    idx = tmp_path / "model.safetensors.index.json"
    idx.write_text(
        json.dumps(
            {
                "metadata": {"format": "magi2_entropack_v1", "target_bpp": 2.3, "non_moe_bpp": 6.0},
                "weight_map": {"k1": shard.name},
            }
        )
    )
    orig_imp = eo._import_entropack
    eo._import_entropack = lambda: types.SimpleNamespace(
        EntroPackLossyConfig=lambda **kw: kw,
        CompressedTensor=types.SimpleNamespace(from_state_dict=lambda sd: sd["entropack_quant_state"]),
        decompress=lambda ct, cfg: ct.float(),
    )
    try:
        r = eo.EntroPackSlabReader(tmp_path, device="cpu", ram_cache_bytes=0, vram_cache_bytes=4096, pin_memory=False)
        out1 = r.decode_slab_gpu("k1", role="gu")
        out2 = r.decode_slab_gpu("k1", role="gu")
        assert torch.equal(out1, out2)
        st = r.stats()
        assert st["ssd_reads"] == 1
        assert st["vram_hits"] == 1
        r.clear_vram_cache()
        assert r.stats()["vram_used_bytes"] == 0
        r.close()
    finally:
        eo._import_entropack = orig_imp


def test_telemetry_simulations_and_svg(tmp_path: Path) -> None:
    from backend.entropack_telemetry import EntroPackTelemetry

    tel = EntroPackTelemetry(
        enabled=True,
        target_bpp=3.4,
        total_steps=8,
        moe_total_bytes=200 * 1024**3,
        ram_available_bytes=70 * 1024**3,
        vram_free_bytes=30 * 1024**3,
        supports_int8_tc=True,
        ping_pong_enabled=False,
    )
    tel.begin_step(1)
    tel.add(ssd_ms=40000, h2d_ms=3800, decode_ms=3100, gemm_ms=2500, ssd_bytes=150 * 10**9)
    tel.end_step(52000)
    svg = tmp_path / "sim.svg"
    rep = tel.format_report(save_svg_path=svg)
    assert "Current (live)" in rep
    assert "INT8+ConvRot v2" in rep
    assert "REAP 50% prune" in rep
    assert svg.is_file() and "<polyline" in svg.read_text(encoding="utf-8")


def test_single_file_entropack_reader(tmp_path: Path) -> None:
    import types
    import torch
    from safetensors.torch import save_file
    import backend.entropack_ops as eo

    t1 = torch.arange(0, 1024, dtype=torch.uint8)
    sf = tmp_path / "magi2_entropack_2.3b.safetensors"
    save_file(
        {"k1": t1},
        str(sf),
        metadata={
            "entropack_format": "magi2_entropack_v1",
            "target_bpp": "2.3",
            "non_moe_bpp": "6.0",
            "chunk_experts": "64",
            "entropack_meta": json.dumps({}),
        },
    )
    assert eo.is_entropack_dir(sf)
    orig_imp = eo._import_entropack
    eo._import_entropack = lambda: types.SimpleNamespace(EntroPackLossyConfig=lambda **kw: kw)
    try:
        r = eo.EntroPackSlabReader(sf, device="cpu", ram_cache_bytes=0, pin_memory=False)
        assert r.is_single_file
        assert torch.equal(r._read_slab_cpu("k1"), t1)
        r.close()
    finally:
        eo._import_entropack = orig_imp
