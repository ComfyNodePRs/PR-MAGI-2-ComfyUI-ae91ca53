"""MAGI-2 as a ComfyUI MODEL, with a small stand-in for the streamed network (runs on the CPU)."""
import importlib
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
sys.argv = sys.argv[:1] + (["--cpu"] if not torch.cuda.is_available() else [])

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import comfy.sample  # noqa: E402

if "magi2_native_test" not in sys.modules:
    spec = importlib.util.spec_from_file_location("magi2_native_test", REPO / "__init__.py",
                                                  submodule_search_locations=[str(REPO)])
    sys.modules["magi2_native_test"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules["magi2_native_test"])
cm = importlib.import_module("magi2_native_test.backend.comfy_model")


class FakeSequence:
    """Velocities of a flow towards ``bend``-ed constants, recording the times it was asked for."""

    def __init__(self, bend):
        self.bend, self.calls, self.V, self.A = bend, [], 1, 1

    def forward(self, net, video, video_t, audio, audio_t):
        self.calls.append((video_t.tolist(), audio_t))
        if self.bend:
            return torch.tanh(video), torch.tanh(audio)
        return (video - 0.5) / float(video_t[-1]), (audio + 0.25) / audio_t


def sample(steps, bend=False, first_frame=None, patch=None):
    fake = FakeSequence(bend)
    model = cm.make_model({}, video_shift=7.0, audio_shift=3.0, top_k=8, cache_mode="Off (Exact)",
                          attention="Default", spark_keep_percent=20.0)
    diffusion = model.model.diffusion_model
    diffusion.open = lambda n: object.__setattr__(diffusion, "net", object())
    diffusion.close = lambda: object.__setattr__(diffusion, "net", None)
    diffusion._sequence = lambda text, *args: SimpleNamespace(
        V=1, A=1, valid=2 + len(text), forward=fake.forward)
    if patch:
        model = patch(model)
    positive, latent = cm.make_inputs({"text": torch.zeros(5, 5120)}, 64, 64, 1.0, 12.5, first_frame)
    noise = comfy.sample.prepare_noise(latent["samples"], 1)
    out = comfy.sample.sample(model, noise, steps, 1.0, "euler", "simple", positive, positive, latent["samples"],
                              noise_mask=latent.get("noise_mask"), disable_pbar=True, seed=1)
    assert diffusion.net is None, "the streaming must be closed after sampling"
    return noise.unbind(), out.unbind(), fake.calls


class ComfyModelTests(unittest.TestCase):
    def test_video_and_audio_reach_their_targets(self):
        _, (video, audio), calls = sample(8)
        self.assertLess(float((video - 0.5).abs().max()), 1e-3)
        self.assertLess(float((audio + 0.25).abs().max()), 1e-3)
        self.assertEqual(len(calls), 8)
        for times, audio_t in calls:  # each stream is asked at its own shift
            u = times[-1] / (7 - 6 * times[-1])
            self.assertAlmostEqual(audio_t, 3 * u / (1 + 2 * u), places=4)

    def test_audio_follows_its_own_schedule(self):
        (_, noise), (_, audio), _ = sample(400, bend=True)
        x, u = noise.float(), torch.linspace(1, 0, 2001)
        s = 3 * u / (1 + 2 * u)
        for a, b in zip(s[:-1], s[1:]):
            x = x + torch.tanh(x) * (b - a)
        self.assertLess(float((audio - x).norm() / x.norm()), 0.02)

    def test_first_frame_is_held(self):
        frame = torch.full((48, 1, 4, 4), 0.7)
        _, (video, _), calls = sample(4, first_frame=frame)
        self.assertLess(float((video[0, :, :1] - 0.7).abs().max()), 1e-4)
        self.assertTrue(all(times[0] == 0 and times[1] > 0 for times, _ in calls))

    def test_easycache_can_skip_steps(self):
        from comfy_extras.nodes_easycache import EasyCacheNode

        _, _, calls = sample(20, bend=True, patch=lambda m: EasyCacheNode.execute(m, 0.5, 0.15, 0.95, False).args[0])
        self.assertLess(len(calls), 20)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
