import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from iqa_toolkit.evaluate_iqa import (
    AlgorithmSet,
    append_csv,
    build_parser,
    evaluate_algorithms,
    write_csv,
)


FIELDS = ("algorithm", "image", "path", "entropy")


class FakeMetricComputer:
    matlab_metrics: tuple[str, ...] = ()
    image_metrics = ("entropy",)
    dataset_metrics: tuple[str, ...] = ()
    metrics = ("entropy",)

    def prepare(self, image_paths: list[Path], progress_every: int) -> None:
        return None

    def compute(self, image_path: Path) -> dict[str, float]:
        return {"entropy": float(image_path.stem)}


class CsvCheckpointTests(unittest.TestCase):
    def test_append_csv_does_not_repeat_header(self) -> None:
        rows = [
            {"algorithm": "method", "image": "1.png", "path": "1.png", "entropy": 1.0},
            {"algorithm": "method", "image": "2.png", "path": "2.png", "entropy": 2.0},
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "metrics.csv"
            write_csv(output_path, (), FIELDS)
            append_csv(output_path, rows[:1], FIELDS)
            append_csv(output_path, rows[1:], FIELDS)
            lines = output_path.read_text(encoding="utf-8").splitlines()

        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0].split(","), list(FIELDS))

    def test_evaluation_appends_each_row_exactly_once(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_dir = root / "images"
            image_dir.mkdir()
            for index in range(250):
                (image_dir / f"{index}.png").touch()

            output_path = root / "per_image_metrics.csv"
            with mock.patch(
                "iqa_toolkit.evaluate_iqa.append_csv", wraps=append_csv
            ) as append_mock:
                with contextlib.redirect_stdout(io.StringIO()):
                    rows, _ = evaluate_algorithms(
                        [AlgorithmSet("method", image_dir)],
                        FakeMetricComputer(),
                        recursive=False,
                        progress_every=0,
                        reference_dir=None,
                        fid_batch_size=1,
                        fid_num_workers=0,
                        checkpoint_path=output_path,
                        checkpoint_fields=FIELDS,
                        save_every=100,
                        retain_per_image_rows=False,
                    )

            with output_path.open(newline="", encoding="utf-8") as handle:
                saved_rows = list(csv.DictReader(handle))

        appended_row_count = sum(len(call.args[1]) for call in append_mock.call_args_list)
        self.assertEqual(rows, [])
        self.assertEqual(len(saved_rows), 250)
        self.assertEqual(appended_row_count, 250)
        self.assertEqual([len(call.args[1]) for call in append_mock.call_args_list], [100, 100, 50])

    def test_save_every_zero_writes_complete_file_once(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_dir = root / "images"
            image_dir.mkdir()
            for index in range(3):
                (image_dir / f"{index}.png").touch()

            output_path = root / "per_image_metrics.csv"
            with contextlib.redirect_stdout(io.StringIO()):
                evaluate_algorithms(
                    [AlgorithmSet("method", image_dir)],
                    FakeMetricComputer(),
                    recursive=False,
                    progress_every=0,
                    reference_dir=None,
                    fid_batch_size=1,
                    fid_num_workers=0,
                    checkpoint_path=output_path,
                    checkpoint_fields=FIELDS,
                    save_every=0,
                )

            with output_path.open(newline="", encoding="utf-8") as handle:
                saved_rows = list(csv.DictReader(handle))

        self.assertEqual(len(saved_rows), 3)

    def test_per_image_output_is_opt_in(self) -> None:
        parser = build_parser()

        default_args = parser.parse_args(["--algorithm", "method=images"])
        enabled_args = parser.parse_args(
            ["--algorithm", "method=images", "--save-per-image"]
        )

        self.assertFalse(default_args.save_per_image)
        self.assertTrue(enabled_args.save_per_image)

    def test_disabled_output_does_not_retain_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_dir = Path(temp_dir) / "images"
            image_dir.mkdir()
            for index in range(3):
                (image_dir / f"{index}.png").touch()

            with contextlib.redirect_stdout(io.StringIO()):
                rows, summaries = evaluate_algorithms(
                    [AlgorithmSet("method", image_dir)],
                    FakeMetricComputer(),
                    recursive=False,
                    progress_every=0,
                    reference_dir=None,
                    fid_batch_size=1,
                    fid_num_workers=0,
                    retain_per_image_rows=False,
                )

        self.assertEqual(rows, [])
        self.assertEqual(summaries[0]["count"], 3)

    def test_multiple_folders_flush_checkpoint_rows_at_each_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            algorithms = []
            for name in ("method_a", "method_b"):
                image_dir = root / name
                image_dir.mkdir()
                for index in range(3):
                    (image_dir / f"{index}.png").touch()
                algorithms.append(AlgorithmSet(name, image_dir))

            output_path = root / "per_image_metrics.csv"
            with mock.patch(
                "iqa_toolkit.evaluate_iqa.append_csv", wraps=append_csv
            ) as append_mock:
                with contextlib.redirect_stdout(io.StringIO()):
                    rows, summaries = evaluate_algorithms(
                        algorithms,
                        FakeMetricComputer(),
                        recursive=False,
                        progress_every=0,
                        reference_dir=None,
                        fid_batch_size=1,
                        fid_num_workers=0,
                        checkpoint_path=output_path,
                        checkpoint_fields=FIELDS,
                        save_every=100,
                        retain_per_image_rows=False,
                    )

            with output_path.open(newline="", encoding="utf-8") as handle:
                saved_rows = list(csv.DictReader(handle))

        self.assertEqual(rows, [])
        self.assertEqual([summary["count"] for summary in summaries], [3, 3])
        self.assertEqual(len(saved_rows), 6)
        self.assertEqual([len(call.args[1]) for call in append_mock.call_args_list], [3, 3])
