"""One long video made of overlapping windows. Needs no card and no model."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import windows  # noqa: E402
from backend.native.sampling import latent_lengths  # noqa: E402
from backend.native.sequence import _Clock  # noqa: E402


class Windows(unittest.TestCase):
    def test_plan_covers_everything(self):
        for seconds, size, overlap, fps in ((30, 10, 2.5, 12.5), (60, 10, 2.5, 12.5), (60, 10, 5, 25), (31, 7, 0.5, 12.5), (10.5, 10, 2.5, 12.5)):
            p = windows.plan(seconds, size, overlap, fps)
            self.assertEqual((p.frames, p.audio_rows), latent_lengths(seconds, fps, 4))
            for first, length, total in ((p.video, p.window_frames, p.frames), (p.audio, p.window_audio, p.audio_rows)):
                self.assertEqual((first[0], first[-1] + length), (0, total))
                self.assertTrue(all(b < a + length for a, b in zip(first, first[1:])), (seconds, first, length))
            asked = max(1, round(overlap * fps / 4))
            self.assertTrue(all(a + p.window_frames - b >= asked for a, b in zip(p.video, p.video[1:])))
        self.assertIsNone(windows.plan(10, 10, 2.5, 12.5))
        with self.assertRaises(ValueError):
            windows.plan(30, 5, 5, 12.5)

    def test_join_undoes_split(self):
        p = windows.plan(60, 10, 2.5, 12.5)
        whole = torch.randn(4, p.frames, 3, 5)
        again = windows.join(windows.split(whole, p.video, p.window_frames, 1), p.video, p.frames, 1)
        self.assertLess((again - whole).abs().max().item(), 1e-5)
        sound = torch.randn(p.audio_rows, 8)
        again = windows.join(windows.split(sound, p.audio, p.window_audio, 0), p.audio, p.audio_rows, 0)
        self.assertLess((again - sound).abs().max().item(), 1e-5)

    def test_anchor(self):
        for seconds, size, overlap, fps, anchor in ((30, 10, 2.5, 12.5, 1), (60, 10, 2.5, 12.5, 2), (45, 5, 1, 25, 0.1)):
            p = windows.plan(seconds, size, overlap, fps, 4, anchor)
            self.assertEqual(p.video[-1] + p.own(p.count - 1), p.frames)
            ends = [v + p.own(i) for i, v in enumerate(p.video)]
            self.assertTrue(all(end - later >= max(1, round(overlap * fps / 4)) for end, later in zip(ends, p.video[1:])))
            whole = torch.randn(3, p.frames, 2, 2)
            parts = windows.split(whole, p.video, p.window_frames, 1, p.anchor)
            self.assertTrue(all(torch.equal(q[:, : p.anchor], whole[:, : p.anchor]) for q in parts))
            for q in parts[1:]:
                q[:, : p.anchor] = 99.0  # must not matter
            self.assertLess((windows.join(parts, p.video, p.frames, 1, p.anchor) - whole).abs().max().item(), 1e-5)
            clock = _Clock(SimpleNamespace(time_pos_fps=4.0, audio_latent_fps=44100 / 1024), 4, "cpu")
            for i in range(p.count):
                video, audio = windows.positions(clock, p, i, fps)
                self.assertEqual((len(video), len(audio)), (p.window_frames, p.window_audio))
                self.assertTrue(torch.all(video[1:] > video[:-1]))
                self.assertLessEqual(video[-1].item(), 30.5 * 4)
                self.assertLess(abs(audio[-1].item() - video[-1].item()), 2.0)

    def test_join_changes_gradually(self):
        parts = [torch.zeros(1, 10), torch.ones(1, 10)]
        out = windows.join(parts, (0, 6), 16, 1)[0]
        self.assertTrue(torch.all(out[1:] >= out[:-1]))
        self.assertEqual((out[:6].sum().item(), out[10:].sum().item()), (0.0, 6.0))
        self.assertLess(out[6].item(), 0.2)

    def test_positions(self):
        clock = _Clock(SimpleNamespace(time_pos_fps=4.0, audio_latent_fps=44100 / 1024), 4, "cpu")
        p = windows.plan(30, 10, 2.5, 12.5)
        first, sound = windows.positions(clock, p, 0, 12.5)
        self.assertEqual(first[0].item(), 0.0)
        for i in range(1, p.count):
            video, audio = windows.positions(clock, p, i, 12.5)
            self.assertEqual((len(video), len(audio)), (p.window_frames, p.window_audio))
            self.assertGreater(video[0].item(), 0.0)  # not a single first frame
            self.assertLess(abs(audio[0].item()), 0.2)  # sound and picture start together
            self.assertLess(video[-1].item(), 10.5 * 4)


if __name__ == "__main__":
    unittest.main()
