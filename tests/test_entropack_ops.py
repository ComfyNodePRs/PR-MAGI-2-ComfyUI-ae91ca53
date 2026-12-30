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
