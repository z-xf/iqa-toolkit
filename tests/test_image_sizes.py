import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from iqa_toolkit.evaluate_iqa import (
    MetricComputer,
    is_image_size_valid,
    pad_image_to_metric_minimum,
)


class RecordingMetricComputer(MetricComputer):
    def __init__(self) -> None:
        self.image_metrics = ("liqe",)
        self.received_shape: tuple[int, ...] | None = None

    def _compute_pyiqa(self, metric: str, rgb_uint8: np.ndarray) -> float:
        self.received_shape = rgb_uint8.shape
        return 3.5


class ImageSizeTests(unittest.TestCase):
    def test_known_minimum_sizes(self) -> None:
        cases = {
            "fade": ((7, 8), (8, 8)),
            "niqe": ((95, 96), (96, 96)),
            "liqe": ((223, 224), (224, 224)),
        }

        for metric, (invalid_size, valid_size) in cases.items():
            with self.subTest(metric=metric):
                invalid = np.zeros((*invalid_size, 3), dtype=np.uint8)
                valid = np.zeros((*valid_size, 3), dtype=np.uint8)
                self.assertFalse(is_image_size_valid(metric, invalid))
                self.assertTrue(is_image_size_valid(metric, valid))

    def test_unknown_metric_has_no_size_requirement(self) -> None:
        image = np.zeros((1, 1, 3), dtype=np.uint8)
        self.assertTrue(is_image_size_valid("entropy", image))
        self.assertIs(pad_image_to_metric_minimum("entropy", image), image)

    def test_valid_image_is_returned_without_copying(self) -> None:
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        self.assertIs(pad_image_to_metric_minimum("liqe", image), image)

    def test_padding_is_centered_and_preserves_original_pixels(self) -> None:
        image = np.arange(100 * 300 * 3, dtype=np.uint8).reshape(100, 300, 3)
        padded = pad_image_to_metric_minimum("liqe", image)

        self.assertEqual(padded.shape, (224, 300, 3))
        self.assertEqual(padded.dtype, image.dtype)
        np.testing.assert_array_equal(padded[62:162], image)

    def test_symmetric_padding_supports_single_pixel_images(self) -> None:
        image = np.array([[[10, 20, 30]]], dtype=np.uint8)
        padded = pad_image_to_metric_minimum("fade", image)

        self.assertEqual(padded.shape, (8, 8, 3))
        np.testing.assert_array_equal(padded, np.broadcast_to(image, (8, 8, 3)))

    def test_metric_computer_pads_without_modifying_source_file(self) -> None:
        source = np.full((50, 100, 3), 127, dtype=np.uint8)
        computer = RecordingMetricComputer()

        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "small.png"
            self.assertTrue(cv2.imwrite(str(image_path), source))

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                scores = computer.compute(image_path)

            unchanged = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

        self.assertEqual(scores, {"liqe": 3.5})
        self.assertEqual(computer.received_shape, (224, 224, 3))
        self.assertEqual(unchanged.shape, source.shape)
        self.assertIn("100x50 -> 224x224", output.getvalue())


if __name__ == "__main__":
    unittest.main()
