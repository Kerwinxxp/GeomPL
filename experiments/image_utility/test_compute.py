"""Numerical contract checks for native-resolution RGB utility."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute import measure_arrays, ssim_rgb_map


class UtilityTests(unittest.TestCase):
    def test_identity(self):
        image = np.random.default_rng(17).integers(0, 256, (25, 31, 3), dtype=np.uint8)
        mask = np.zeros((25, 31), bool)
        mask[7:18, 8:21] = True
        metrics = measure_arrays(image, image.copy(), mask)
        self.assertEqual(metrics['mse_full'], 0.0)
        self.assertEqual(metrics['mse_mask'], 0.0)
        self.assertEqual(metrics['ssim_full'], 1.0)
        self.assertEqual(metrics['ssim_mask'], 1.0)

    def test_known_mse_and_area_decomposition(self):
        original = np.zeros((30, 30, 3), np.uint8)
        protected = np.zeros((30, 30), bool)
        protected[10:20, 10:20] = True
        noisy = original.copy()
        noisy[protected, 0] = 255
        metrics = measure_arrays(original, noisy, protected)
        self.assertAlmostEqual(metrics['mse_mask'], 1 / 3, places=14)
        self.assertAlmostEqual(metrics['mse_full'], 1 / 27, places=14)
        self.assertAlmostEqual(metrics['mse_full'], metrics['mask_fraction'] * metrics['mse_mask'], places=14)

    def test_ssim_border_and_channel_contract(self):
        from skimage.metrics import structural_similarity
        original = np.random.default_rng(11).integers(0, 256, (30, 35, 3), dtype=np.uint8)
        mask = np.zeros((30, 35), bool)
        mask[:10, :12] = True
        noisy = original.copy()
        noisy[mask, 0] = 255 - noisy[mask, 0]
        metrics = measure_arrays(original, noisy, mask)
        # Only 5 x 7 mask pixels have full 11x11 windows within the image.
        self.assertEqual(metrics['ssim_valid_mask_pixels'], 35)
        x, y = original.astype(np.float64) / 255, noisy.astype(np.float64) / 255
        channels = []
        scores = []
        for channel in range(3):
            score, smap = structural_similarity(x[..., channel], y[..., channel],
                data_range=1.0, win_size=11, gaussian_weights=True,
                sigma=1.5, use_sample_covariance=False, full=True)
            channels.append(smap)
            scores.append(score)
        expected_map = np.mean(np.stack(channels, axis=-1), axis=-1)
        _, actual_map = ssim_rgb_map(x, y)
        np.testing.assert_allclose(actual_map, expected_map, atol=1e-14, rtol=0)
        self.assertAlmostEqual(metrics['ssim_full'], np.mean(scores), places=14)
        self.assertAlmostEqual(metrics['ssim_mask'], expected_map[5:10, 5:12].mean(), places=14)

    def test_outside_mask_modification_rejected(self):
        original = np.zeros((20, 20, 3), np.uint8)
        mask = np.zeros((20, 20), bool)
        mask[8:12, 8:12] = True
        noisy = original.copy()
        noisy[0, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'outside'):
            measure_arrays(original, noisy, mask)


if __name__ == '__main__':
    unittest.main()
