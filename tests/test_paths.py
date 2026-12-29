"""Model discovery: automatic text encoder choice and unreadable folders."""
import importlib.util
import os
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "magi2_paths", Path(__file__).resolve().parent.parent / "backend" / "paths.py"
)
paths = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(paths)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "_folder_roots", lambda categories: [tmp_path])
    return tmp_path


def _tokenizer_dir(path):
    path.mkdir()
    for name in ("config.json", "tokenizer.json"):
        (path / name).write_text("{}")
    return path


def test_auto_ignores_other_qwen_sizes(root):
    (root / "qwen3.5_9b_w4a8_gptq.safetensors").touch()
    want = root / "qwen3.5_27b_w4a8_int.safetensors"
    want.touch()
    assert paths.resolve_asset("text_encoder", "auto") == want


def test_auto_accepts_renamed_27b_file(root):
    (root / "qwen3.5_27b_other.safetensors").touch()
    want = root / "my_Qwen3.5-27B-W4A8.safetensors"
    want.touch()
    assert paths.resolve_asset("text_encoder", "auto") == want


def test_auto_needs_weights_not_only_tokenizer(root):
    (root / "qwen3.5_9b_w4a8_gptq.safetensors").touch()
    folder = _tokenizer_dir(root / "text_encoder")
    with pytest.raises(FileNotFoundError, match="27B"):
        paths.resolve_asset("text_encoder", "auto")
    (folder / "model-00001-of-00002.safetensors").touch()
    assert paths.resolve_asset("text_encoder", "auto") == folder


def test_other_sizes_can_still_be_selected_by_name(root):
    other = root / "qwen3.5_9b_w4a8_gptq.safetensors"
    other.touch()
    assert paths.resolve_asset("text_encoder", other.name) == other


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs a non-root POSIX user")
def test_unreadable_folder_is_skipped(root):
    locked = root / "lost+found"
    locked.mkdir()
    model = root / "w4a8_sharded"
    model.mkdir()
    (model / "model.safetensors.index.json").write_text("{}")
    locked.chmod(0)
    try:
        assert paths.discover_models("model") == {"w4a8_sharded": model}
        assert paths.discover_models("text_encoder") == {}
    finally:
        locked.chmod(0o700)


def test_lora_list_names_no_missing_file(root):
    assert not any(name.endswith(".safetensors") for name in paths.choices_for("lora"))
    (root / "mine.safetensors").touch()
    assert paths.choices_for("lora") == ["mine.safetensors"]


def test_refused_pinned_memory_uses_normal_ram(monkeypatch):
    import torch

    spec = importlib.util.spec_from_file_location("magi2_pread", Path(paths.__file__).with_name("pread_safetensors.py"))
    pread = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pread)
    real = torch.empty

    def limited(*args, pin_memory=False, **kwargs):
        if pin_memory:
            raise RuntimeError("CUDA error: out of memory")
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", limited)
    assert pread._empty_pinned((4, 2), torch.uint8, True).shape == (4, 2)
