import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from g1_vla_lite import CLASSES, VOCAB, select
from realsense_detect import detect


class DetectionTests(unittest.TestCase):
    def test_selected_pixel_is_on_largest_object_even_with_a_hole(self):
        image = np.zeros((160, 220, 3), dtype=np.uint8)
        cv2.circle(image, (70, 80), 40, (0, 0, 255), -1)
        cv2.circle(image, (70, 80), 22, (0, 0, 0), -1)
        cv2.circle(image, (180, 80), 12, (0, 0, 255), -1)
        result, mask = detect(image, 'red', 100)
        x, y = result['pixel']
        self.assertNotEqual(mask[y, x], 0)
        self.assertEqual(mask[80, 180], 0)

    def test_no_object(self):
        result, _ = detect(np.zeros((40, 40, 3), dtype=np.uint8), 'red', 100)
        self.assertIsNone(result)


class SelectorTests(unittest.TestCase):
    def test_known_and_conflicting_instructions(self):
        self.assertEqual(select('pick up the red block')[0], 'block')
        with self.assertRaises(ValueError):
            select('move the red block and blue can')

    def test_rejects_prediction_for_different_named_object(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.npz'
            np.savez(path, weights=np.zeros((len(VOCAB), len(CLASSES))),
                     bias=np.array([0., 10., 0.]), vocab=VOCAB, classes=CLASSES)
            with self.assertRaisesRegex(ValueError, 'conflicts'):
                select('red block', path)

    def test_rejects_nonfinite_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.npz'
            np.savez(path, weights=np.full((len(VOCAB), len(CLASSES)), np.nan),
                     bias=np.zeros(len(CLASSES)), vocab=VOCAB, classes=CLASSES)
            with self.assertRaisesRegex(ValueError, 'invalid shape'):
                select('red block', path)


if __name__ == '__main__':
    unittest.main()
