import contextlib
import csv
import io
import json
import os
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from iqa_toolkit.evaluate_iqa import (
    AlgorithmSet,
    MetricComputer,
    append_csv,
    build_parser,
    evaluate_algorithms,
    main,
    write_csv,
)


FIELDS = ("algorithm", "image", "path", "entropy")


class FakeMetricComputer:
    matlab_metrics: tuple[str, ...] = ()
    image_metrics = ("entropy",)
    dataset_metrics: tuple[str, ...] = ()
    metrics = ("entropy",)

    def compute(
        self, image_path: Path, metrics, *, metric_seconds, show_padding
    ) -> dict[str, float]:
        assert metrics == self.image_metrics
        return {"entropy": float(image_path.stem)}


class StagedEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.algorithms = []
        for name, pixels in (("a", (10, 20)), ("b", (30, 40))):
            folder = self.root / name
            folder.mkdir()
            for i, pixel in enumerate(pixels):
                image = np.full((30, 40, 3), pixel, dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(folder / f"{i}.png"), image))
            self.algorithms.append(AlgorithmSet(name, folder))

    def test_stage_order_and_output_across_folders(self) -> None:
        events = []
        models = []

        def matlab(paths, progress_every):
            events.append(("matlab", paths[0].parent.name))
            offset = 100 if paths[0].parent.name == "a" else 200
            return {str(p.resolve()): {"biqme": offset + float(p.stem)} for p in reversed(paths)}

        def fade(rgb):
            pixel = int(rgb[0, 0, 0])
            events.append(("fade", pixel))
            return pixel

        def create_metric(name):
            self.assertTrue(all(ref() is None for ref in models))
            events.append(("load", name))

            def model(tensor):
                pixel = round(tensor[0, 0, 0, 0].item() * 255)
                events.append((name, pixel))
                shape = (224, 224) if name == "liqe" else (30, 40)
                self.assertEqual(tuple(tensor.shape), (1, 3, *shape))
                return tensor.new_tensor(pixel + (1 if name == "liqe" else 2))

            models.append(weakref.ref(model))
            return model

        metrics = ["liqe", "fade", "biqme", "entropy", "musiq"]
        args = [
            "--metrics",
            *metrics,
            "--output-dir",
            str(self.root),
            "--device",
            "cpu",
            "--save-per-image",
            "--save-every",
            "1",
            "--progress-every",
            "2",
        ]
        for algorithm in self.algorithms:
            args.extend(["--algorithm", f"{algorithm.name}={algorithm.path}"])
        output = io.StringIO()
        with (
            mock.patch.dict(os.environ),
            mock.patch.object(MetricComputer, "_create_model", side_effect=create_metric),
            mock.patch.object(MetricComputer, "_load_callable", return_value=fade),
            mock.patch.object(MetricComputer, "_compute_matlab_batch", side_effect=matlab),
            mock.patch.object(cv2, "imread", wraps=cv2.imread) as read,
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(main(args), 0)

        self.assertEqual(read.call_count, 12)  # Four images, one CPU pass and two model passes.
        self.assertTrue(all(ref() is None for ref in models))
        pixels = (10, 20, 30, 40)
        expected = [("matlab", "a"), ("matlab", "b"), *(("fade", p) for p in pixels)]
        for name in ("liqe", "musiq"):
            expected.append(("load", name))
            expected.extend((name, p) for p in pixels)
        self.assertEqual(events, expected)
        self.assertIn("[a] LIQE 2/2", output.getvalue())
        self.assertIn("img/s | ETA", output.getvalue())
        self.assertIn("excluding shared image reads", output.getvalue())
        with (self.root / "per_image_metrics.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(list(rows[0]), ["algorithm", "image", "path", *metrics])
        for i, (row, pixel) in enumerate(zip(rows, pixels, strict=True)):
            self.assertEqual(row["algorithm"], "a" if i < 2 else "b")
            self.assertEqual(row["image"], f"{i % 2}.png")
            self.assertEqual(float(row["biqme"]), (100, 101, 200, 201)[i])
            self.assertEqual(float(row["fade"]), pixel)
            self.assertEqual(float(row["entropy"]), 0)
            self.assertEqual(float(row["liqe"]), pixel + 1)
            self.assertEqual(float(row["musiq"]), pixel + 2)
        summaries = json.loads((self.root / "summary_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual([s["biqme"] for s in summaries], [100.5, 200.5])
        self.assertEqual([s["liqe"] for s in summaries], [16, 36])

    def test_summary_only_full_metric_list(self) -> None:
        metrics = "fade musiq brisque entropy biqme niqe maniqa liqe".split()
        args = [
            "--metrics",
            *metrics,
            "--output-dir",
            str(self.root),
            "--device",
            "cpu",
            "--progress-every",
            "0",
            "--limit",
            "1",
        ]
        for algorithm in self.algorithms:
            args.extend(["--algorithm", f"{algorithm.name}={algorithm.path}"])

        def matlab(paths, progress_every):
            self.assertEqual(progress_every, 0)
            return {str(p.resolve()): {"biqme": 5.0} for p in paths}

        output = io.StringIO()
        with (
            mock.patch.dict(os.environ),
            mock.patch.object(MetricComputer, "_load_callable", return_value=lambda rgb: 1.0),
            mock.patch.object(MetricComputer, "_compute_matlab_batch", side_effect=matlab),
            mock.patch.object(
                MetricComputer, "_create_model", return_value=lambda x: x.mean()
            ) as load,
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(main(args), 0)

        self.assertEqual(
            [call.args[0] for call in load.call_args_list],
            ["musiq", "brisque", "niqe", "maniqa", "liqe"],
        )
        self.assertFalse((self.root / "per_image_metrics.csv").exists())
        self.assertNotIn("Padding", output.getvalue())
        self.assertNotIn("ETA", output.getvalue())
        with (self.root / "summary_metrics.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(list(rows[0]), ["algorithm", "count", *metrics])
        self.assertEqual([r["count"] for r in rows], ["1", "1"])
        for row, pixel in zip(rows, (10, 30), strict=True):
            self.assertEqual(float(row["biqme"]), 5.0)
            self.assertAlmostEqual(float(row["liqe"]), pixel / 255)

    def test_matlab_only_skips_python_image_reads(self) -> None:
        computer = MetricComputer(["biqme", "pm2.5"], "cpu", None, None, "matlab", self.root)

        def matlab(paths, progress_every):
            return {str(p.resolve()): {"biqme": float(p.stem), "pm25": 2.0} for p in paths}

        with (
            mock.patch.object(computer, "_compute_matlab_batch", side_effect=matlab),
            mock.patch.object(cv2, "imread", side_effect=AssertionError("unexpected read")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rows, summaries = evaluate_algorithms(self.algorithms, computer, False, 1, None, 8, 0)
        self.assertEqual([row["biqme"] for row in rows], [0, 1, 0, 1])
        self.assertEqual([s["pm25"] for s in summaries], [2, 2])
        self.assertEqual(computer.matlab_scores, {})

    def test_model_released_on_failure(self) -> None:
        computer = MetricComputer(["musiq", "liqe"], "cuda", None, None, "matlab", self.root)
        with (
            mock.patch.object(computer, "_create_model") as create,
            mock.patch("torch.cuda.empty_cache") as empty_cache,
            mock.patch.object(computer, "_compute_pyiqa", side_effect=RuntimeError("failed")),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "failed"),
        ):
            evaluate_algorithms(self.algorithms, computer, False, 0, None, 8, 0)
        create.assert_called_once_with("musiq")
        empty_cache.assert_called_once_with()
        self.assertIsNone(computer._model)

    def test_fid_only_skips_decoding_and_empty_folders(self) -> None:
        empty = self.root / "empty"
        empty.mkdir()
        self.algorithms.insert(1, AlgorithmSet("empty", empty))
        computer = MetricComputer(["fid"], "cpu", None, None, "matlab", self.root)
        model = mock.Mock(side_effect=[4.0, 5.0])
        with (
            mock.patch.object(computer, "_create_model", return_value=model) as create,
            mock.patch.object(cv2, "imread", side_effect=AssertionError("unexpected read")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rows, summaries = evaluate_algorithms(
                self.algorithms, computer, False, 0, self.root, 3, 0
            )
        create.assert_called_once_with("fid")
        self.assertEqual(model.call_count, 2)
        self.assertEqual(
            model.call_args.kwargs, {"batch_size": 3, "num_workers": 0, "verbose": False}
        )
        self.assertEqual([s.get("fid") for s in summaries], [4.0, None, 5.0])
        self.assertEqual([row["algorithm"] for row in rows], ["a", "a", "b", "b"])
        self.assertNotIn("fid", rows[0])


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
