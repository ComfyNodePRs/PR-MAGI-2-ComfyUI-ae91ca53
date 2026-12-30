"""Where the slabs of a model larger than the RAM live, and that they are read in time."""

import json
import types

import torch
from safetensors.torch import save_file

from backend import entropack_ops as eo
from backend import slab_plan


def names(layers=3, slabs=8):
    out = []
    for li in range(layers):
        out.append(f"block.layers.{li}.attention.linear_qkv.weight.ep_slab_000")
        for s in range(slabs):
            for part in ("W_gate_up", "W_down"):
                out.append(f"block.layers.{li}.mlp.moe_mlp.{part}.ep_slab_{s:03d}")
    return out


def test_order_is_the_order_of_a_step():
    keys = names(12, 11)
    assert slab_plan.reading_order(reversed(keys)) == keys


def test_plan_spreads_the_disk_reads_and_fits():
    keys = names(10, 64)
    size = {k: 2 if "W_down" in k else 4 for k in keys}
    assert slab_plan.make(keys, size, sum(size.values()), 100) is None
    ram, card = 2000, 400
    plan = slab_plan.make(keys, size, ram, card)
    assert sum(size[k] for k in plan.card) <= card and not plan.card & plan.disk
    in_ram = sum(size[k] for k in keys if k not in plan.card and k not in plan.disk)
    assert ram - 20 <= in_ram <= ram
    where = [i for i, k in enumerate(keys) if k in plan.disk]
    gaps = [b - a for a, b in zip(where, where[1:])]
    assert max(gaps) <= 6  # nowhere a long run without reading, nowhere everything at once
    assert not any(k in plan.disk for k in keys if "qkv" in k)


def test_reader_with_little_ram_reads_only_what_it_must(tmp_path, monkeypatch):
    keys = names()
    tensors = {k: torch.randint(0, 256, ((1 << 20) + 513 + i,), dtype=torch.uint8) for i, k in enumerate(keys)}
    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file(tensors, str(shard))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"format": "magi2_entropack_v1", "target_bpp": 2.0, "non_moe_bpp": 6.0, "chunk_experts": 64},
         "weight_map": {k: shard.name for k in keys}}))
    monkeypatch.setattr(eo, "_import_entropack", lambda: types.SimpleNamespace(EntroPackLossyConfig=lambda **kw: kw))
    r = eo.EntroPackSlabReader(tmp_path, device="cpu", ram_cache_bytes=26 << 20, vram_cache_bytes=8 << 20, pin_memory=False, prefetch_ahead=4)
    seen = []
    real = r._load_slab
    r._load_slab = lambda key: (seen.append(key), real(key))[1]
    for step in range(3):
        for k in keys:
            if "qkv" in k:
                assert r.begin_layer(int(k.split(".")[2]))
            if k not in r._vram_cache:
                got = r._read_slab_cpu(k)
                assert torch.equal(got, tensors[k])
                r._maybe_cache_vram_slab(k, got)
            r._queue_ahead(k)
        if step == 0:
            assert sorted(set(seen)) == sorted(keys) and len(seen) <= len(keys) + 4
            seen.clear()
    plan = r._plan
    assert set(r._vram_cache) == plan.card and not set(r._ram_cache) & (plan.card | plan.disk)
    assert set(seen) == plan.disk  # later steps read only the slabs that belong on the disk
    assert len(seen) <= 3 * len(plan.disk)
    assert r._ram_used <= 26 << 20
    r.close()
