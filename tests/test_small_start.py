"""The change from the small size to the full one keeps the picture and the amount of noise."""
import unittest

import torch

from backend import small_start


class SmallStartTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(small_start.small_grid((63, 45, 80), 0.5), (63, 22, 40))
        self.assertEqual(small_start.small_grid((1, 1, 1), 0.25), (1, 1, 1))

    def test_enlarge(self):
        torch.manual_seed(0)
        y, x = torch.meshgrid(torch.linspace(0, 1, 45), torch.linspace(0, 1, 80), indexing="ij")
        picture = torch.stack([y, x, y * x])[:, None].expand(3, 5, 45, 80)
        small = small_start.resize(picture, 22, 40)
        self.assertEqual(tuple(small.shape), (3, 5, 22, 40))
        noise = torch.randn(3, 5, 45, 80)
        self.assertLess((small_start.enlarge(small, noise, 0.0) - picture).abs().max().item(), 0.03)
        self.assertTrue(torch.equal(small_start.enlarge(small, noise, 1.0), noise))
        self.assertLess((small_start.enlarge(small, noise, 0.9) - 0.1 * picture - 0.9 * noise).abs().max().item(), 0.01)


if __name__ == "__main__":
    unittest.main()
