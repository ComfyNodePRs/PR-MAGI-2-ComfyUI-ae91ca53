"""skip_layers, the sound to follow, the moving preview, the time estimate and automatic RAM. Runs without a GPU."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import advisor, film, lora, pipeline, samplers, times  # noqa: E402


def test_skip_layers() -> None:
    assert lora.parse_layers("0,1, 38-39") == {0, 1, 38, 39}
    for wrong in ("a", "40", "5-2"):
        try:
            lora.parse_layers(wrong)
        except ValueError:
            continue
        raise AssertionError(f"{wrong!r} was accepted")
    v3, v4 = ({"path": f"/x/magi2_dmd2_{v}.safetensors", "skip_layers": "auto"} for v in ("v3_g0042", "v4_g0040"))
    assert lora.layers_to_skip(v3, 1280, 720) == {0, 1, 38, 39}
    assert lora.layers_to_skip(v3, 640, 352) == set() == lora.layers_to_skip(v4, 1280, 720)
    assert lora.layers_to_skip({**v3, "skip_layers": "none"}, 1280, 720) == set()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "dmd2_v3.safetensors"
        save_file({f"block.layers.{i}.mlp.down_proj.lora_{k}": torch.ones(2, 2) for i in (0, 1, 2, 38, 39) for k in "AB"}, str(path))
        spec = {"path": path, "strength": 1.0, "skip_layers": "auto"}
        assert len(lora.load_lora_entries(lora.for_size([spec], 640, 352))) == 5
        assert list(lora.load_lora_entries(lora.for_size([spec], 1280, 720))) == ["block.layers.2.mlp.down_proj"]
        assert lora.load_lora_entries(lora.for_size([{**spec, "skip_layers": "0-39"}], 640, 352)) == {}


def test_sound_stays() -> None:
    video, audio = torch.randn(4, 3, 2, 2), torch.randn(9, 64)
    guide = torch.randn(5, 64)
    seen, films = [], []

    def velocity(v, _sv, a, _sa):
        seen.append(torch.equal(a[0][:5], guide))
        return [torch.ones_like(v[0])], [torch.ones_like(a[0])]

    for name in ("euler", "dpmpp_2m"):
        _, out = samplers.run_comfy_sampler(
            velocity, [video], [audio], torch.tensor([1.0, 0.8, 0.4, 0.0]), 7.0, 3.0, None, name, None, 0, torch.device("cpu"),
            guide_audio=guide, film_cb=lambda step, x0: films.append((step, tuple(x0.shape))),
        )
        assert torch.equal(out[0][:5], guide) and not torch.equal(out[0][5:], audio[5:])
    assert all(seen) and films[0] == (1, (4, 3, 2, 2))

    made = torch.zeros(2, 8000)
    sound = {"waveform": torch.ones(2, 5000), "sample_rate": 44100}
    mixed = pipeline._with_guide_audio(made, sound, 44100)
    assert mixed.shape == made.shape and bool((mixed[:, :3900] == 1).all()) and bool((mixed[:, 5000:] == 0).all())
    assert pipeline._with_guide_audio(made, None, 44100) is made


def test_film() -> None:
    import base64
    import io

    from PIL import Image

    url = film.film(torch.randn(48, 5, 22, 40), 12.5)
    picture = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert picture.n_frames == 5 and picture.size[0] == 384
    film.film(torch.randn(48, 1, 40, 22), 12.5)


def test_times() -> None:
    with tempfile.TemporaryDirectory() as d:
        times._file = lambda: Path(d) / "sub" / "t.json"
        assert times.estimate("m", "Exact", 1000, 1, 6) is None
        times.record("m", "Exact", 1000, 1, 10, 100.0)
        assert times.estimate("m", "Exact", 1000, 1, 6) == 60 and times.estimate("m", "Exact", 2000, 1, 6) == 120
        assert times.estimate("other", "Exact", 1000, 1, 6) is None
        times._file().write_text("broken")
        assert times.estimate("m", "Exact", 1000, 1, 6) is None
    assert times.tokens(640, 352, 5, 12.5) == 17 * 40 * 22 and times.tokens(640, 352, 0, 12.5) == 880


def test_automatic_ram() -> None:
    old = advisor._detect_ram
    try:
        for total, free, want in ((128, 120, 91), (64, 58, 38), (32, 25, 5), (16, 12, 0), (80, 25, 5)):
            advisor._detect_ram = lambda t=total, f=free: (t, f)
            assert advisor.automatic_ram_gb() == want, (total, free, advisor.automatic_ram_gb())
    finally:
        advisor._detect_ram = old


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
