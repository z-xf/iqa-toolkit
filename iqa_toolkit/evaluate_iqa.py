r"""Evaluate image quality metrics for one or more algorithm output folders.

Examples:
    python -m iqa_toolkit.evaluate_iqa --algorithm method=D:\results\method
    python -m iqa_toolkit.evaluate_iqa --results-root D:\results
"""

from __future__ import annotations

import argparse
import csv
import gc
import importlib
import inspect
import json
import math
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable, Iterable, Iterator, Sequence

import numpy as np


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
DEFAULT_METRICS = ("fade", "musiq", "brisque", "entropy")
SUPPORTED_METRICS = (*DEFAULT_METRICS, "biqme", "pm25", "niqe", "fid", "maniqa", "liqe")
PYIQA_IMAGE_METRICS = {"musiq", "brisque", "niqe", "maniqa", "liqe"}
MATLAB_METRICS = {"biqme", "pm25"}
DATASET_METRICS = {"fid"}
METRIC_ALIASES = {"pm2.5": "pm25", "pm2_5": "pm25"}
METRIC_MIN_IMAGE_SIZES = {
    "fade": (8, 8),
    "niqe": (96, 96),
    "liqe": (224, 224),
}
PACKAGE_DIR = Path(__file__).resolve().parent
MATLAB_RUNNER_DIR = PACKAGE_DIR / "matlab"
VENDOR_DIR = PACKAGE_DIR / "vendor"


@dataclass(frozen=True)
class AlgorithmSet:
    name: str
    path: Path


@dataclass
class _Folder:
    algorithm: AlgorithmSet
    paths: list[Path]
    means: dict[str, float] = field(default_factory=dict)
    # Earlier score columns are only needed when assembling per-image rows.
    columns: dict[str, list[float]] = field(default_factory=dict)

    def summary(self, metrics: Sequence[str]) -> dict[str, object]:
        row: dict[str, object] = {"algorithm": self.algorithm.name, "count": len(self.paths)}
        if self.paths:
            row.update({name: self.means[name] for name in metrics})
        return row


class MetricUnavailable(RuntimeError):
    """Raised when an optional IQA dependency or callable is unavailable."""


class MetricComputer:
    def __init__(
        self,
        metrics: Sequence[str],
        device: str,
        fade_callable: str | None,
        biqme_callable: str | None,
        matlab_command: str,
        matlab_temp_root: Path,
    ) -> None:
        self.metrics = tuple(dict.fromkeys(normalize_metric_name(metric) for metric in metrics))
        self.image_metrics = tuple(metric for metric in self.metrics if metric not in DATASET_METRICS)
        self.dataset_metrics = tuple(metric for metric in self.metrics if metric in DATASET_METRICS)
        self.device = self._resolve_device(device)
        self.matlab_command = matlab_command
        self.matlab_temp_root = matlab_temp_root
        self.fade_fn: Callable[[np.ndarray], float] | None = None
        self.biqme_fn: Callable[[np.ndarray], float] | None = None
        self.matlab_metrics: tuple[str, ...] = ()
        self.matlab_scores: dict[str, dict[str, float]] = {}
        self._model_name: str | None = None
        self._model: Callable | None = None

        if "fade" in self.metrics:
            self.fade_fn = self._load_callable(
                fade_callable,
                [
                    "pyfade:fade",
                    "fade:fade",
                    "FADE:fade",
                    "fade_metric:fade",
                    "fog_aware_density_evaluator:fade",
                ],
                "FADE",
                "fade(img_rgb_uint8)",
            )

        if "biqme" in self.metrics and biqme_callable:
            self.biqme_fn = self._load_callable(
                biqme_callable,
                [],
                "BIQME",
                "biqme(img_rgb_uint8)",
            )

        self.matlab_metrics = tuple(
            metric
            for metric in self.image_metrics
            if metric in MATLAB_METRICS and not (metric == "biqme" and self.biqme_fn is not None)
        )

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    @staticmethod
    def _load_callable(
        callable_path: str | None,
        default_candidates: Sequence[str],
        metric_name: str,
        signature_hint: str,
    ) -> Callable[[np.ndarray], float]:
        candidates = [callable_path] if callable_path else default_candidates
        errors: list[str] = []
        for candidate in candidates:
            if not candidate:
                continue
            module_name, _, attr_name = candidate.partition(":")
            if not module_name or not attr_name:
                errors.append(f"{candidate!r} should look like module:function")
                continue
            try:
                module = importlib.import_module(module_name)
                fn = getattr(module, attr_name)
                return fn
            except (ImportError, AttributeError) as exc:
                errors.append(f"{candidate}: {exc}")

        detail = "; ".join(errors)
        raise MetricUnavailable(
            f"{metric_name} was requested, but no {signature_hint} callable could be imported. "
            f"Install or place your {metric_name} implementation on PYTHONPATH, or pass "
            f"--{metric_name.lower()}-callable module:function. "
            f"Tried: {detail}"
        )

    def _create_model(self, name: str) -> Callable:
        try:
            import pyiqa
        except ImportError as exc:
            raise MetricUnavailable(
                f"{name.upper()} requires pyiqa. Install it with: pip install pyiqa"
            ) from exc

        try:
            return pyiqa.create_metric(name, device=self.device)
        except Exception as exc:
            raise MetricUnavailable(
                f"Could not initialize pyiqa metric {name!r} on {self.device}: {exc}"
            ) from exc

    def _get_model(self, name: str) -> Callable:
        if self._model_name != name or self._model is None:
            self._release_model()
            self._model = self._create_model(name)
            self._model_name = name
        return self._model

    def _release_model(self) -> None:
        if self._model is None:
            return
        self._model = None
        self._model_name = None
        # Collect cycles (e.g. module hooks) before returning unused CUDA memory.
        gc.collect()
        if self.device == "cuda":
            import torch

            torch.cuda.empty_cache()

    @contextmanager
    def pyiqa_stage(self, name: str, verbose: bool) -> Iterator[None]:
        if verbose:
            print(f"Loading {name.upper()} on {self.device}...", flush=True)
        started = perf_counter()
        try:
            self._get_model(name)
            if verbose:
                print(f"  {name.upper()} loaded in {perf_counter() - started:.2f}s", flush=True)
            yield
        finally:
            self._release_model()

    def prepare(self, image_paths: Sequence[Path], progress_every: int) -> None:
        self.matlab_scores = {}
        if self.matlab_metrics:
            self.matlab_scores = self._compute_matlab_batch(image_paths, progress_every)

    def _compute_matlab_batch(
        self,
        image_paths: Sequence[Path],
        progress_every: int,
    ) -> dict[str, dict[str, float]]:
        matlab_executable = resolve_executable(self.matlab_command)
        if matlab_executable is None:
            raise MetricUnavailable(
                f"MATLAB is required for {', '.join(self.matlab_metrics)} but "
                f"{self.matlab_command!r} was not found. Pass --matlab-command with matlab.exe."
            )

        asset_names = {
            "biqme": ("BIQME.p", "model", "range", "svm-scale.exe", "svm-predict.exe"),
            "pm25": ("PPPC.p", "ord.mat", "para.mat", "alph.mat", "pdf.m"),
        }
        self.matlab_temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="iqa_", dir=self.matlab_temp_root
        ) as temp_dir_name:
            temp_dir = Path(temp_dir_name)
            work_dir = temp_dir / "work"
            work_dir.mkdir()

            for metric in self.matlab_metrics:
                source_dir = VENDOR_DIR / ("pppc" if metric == "pm25" else metric)
                for asset_name in asset_names[metric]:
                    source = source_dir / asset_name
                    if not source.is_file():
                        raise MetricUnavailable(
                            f"Missing vendored {metric.upper()} asset: {source}"
                        )
                    shutil.copy2(source, work_dir / asset_name)

            manifest_path = temp_dir / "images.txt"
            output_path = temp_dir / "scores.tsv"
            resolved_paths = [str(path.resolve()) for path in image_paths]
            manifest_path.write_text("\n".join(resolved_paths), encoding="utf-8")

            expression = (
                f"addpath('{matlab_quote(MATLAB_RUNNER_DIR)}'); "
                f"run_iqa_batch('{matlab_quote(manifest_path)}', "
                f"'{matlab_quote(output_path)}', '{matlab_quote(work_dir)}', "
                f"'{','.join(self.matlab_metrics)}', {max(0, progress_every)});"
            )
            completed = subprocess.run(
                [matlab_executable, "-batch", expression],
                check=False,
            )
            if completed.returncode != 0:
                raise MetricUnavailable(
                    "MATLAB IQA batch failed. Review the MATLAB error above; the vendored "
                    "BIQME implementation also requires its bundled LIBSVM executables."
                )
            if not output_path.is_file():
                raise MetricUnavailable("MATLAB IQA batch completed without producing scores.tsv")

            scores: dict[str, dict[str, float]] = {}
            with output_path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                for row in reader:
                    path_key = row.pop("path")
                    scores[path_key] = {
                        metric: float(row[metric]) for metric in self.matlab_metrics
                    }

        missing = [path for path in resolved_paths if path not in scores]
        if missing:
            raise MetricUnavailable(
                f"MATLAB IQA returned {len(scores)} of {len(resolved_paths)} expected rows. "
                f"First missing image: {missing[0]}"
            )
        return scores

    def compute(
        self,
        image_path: Path,
        metrics: Sequence[str] | None = None,
        *,
        metric_seconds: dict[str, float] | None = None,
        show_padding: bool = True,
    ) -> dict[str, float]:
        metrics = self.image_metrics if metrics is None else metrics
        if not metrics:
            return {}
        try:
            import cv2
        except ImportError as exc:
            raise MetricUnavailable(
                "Image loading requires OpenCV. Install it with: pip install opencv-python"
            ) from exc

        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"OpenCV could not read image: {image_path}")
        rgb_uint8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        scores: dict[str, float] = {}
        for metric in metrics:
            if metric_seconds is not None:
                started = perf_counter()
            metric_image = pad_image_to_metric_minimum(metric, rgb_uint8)
            if show_padding and metric_image is not rgb_uint8:
                original_height, original_width = rgb_uint8.shape[:2]
                padded_height, padded_width = metric_image.shape[:2]
                print(
                    f"    Padding {image_path.name} for {metric.upper()}: "
                    f"{original_width}x{original_height} -> "
                    f"{padded_width}x{padded_height}"
                )

            if metric == "fade":
                assert self.fade_fn is not None
                scores[metric] = float(self.fade_fn(metric_image))
            elif metric == "biqme" and self.biqme_fn is not None:
                scores[metric] = float(self.biqme_fn(metric_image))
            elif metric in MATLAB_METRICS:
                path_key = str(image_path.resolve())
                scores[metric] = self.matlab_scores[path_key][metric]
            elif metric in PYIQA_IMAGE_METRICS:
                scores[metric] = self._compute_pyiqa(metric, metric_image)
            elif metric == "entropy":
                scores[metric] = compute_channel_entropy(metric_image)
            else:
                raise ValueError(f"Unsupported metric: {metric}")
            if metric_seconds is not None:
                metric_seconds[metric] += perf_counter() - started

        return scores

    def compute_dataset(
        self,
        metric: str,
        result_dir: Path,
        reference_dir: Path,
        batch_size: int,
        num_workers: int,
        verbose: bool = True,
    ) -> float:
        if metric != "fid":
            raise ValueError(f"Unsupported dataset metric: {metric}")
        try:
            from scipy import linalg
        except ImportError as exc:
            raise MetricUnavailable("FID requires SciPy") from exc

        original_sqrtm = linalg.sqrtm
        needs_sqrtm_compat = "disp" not in inspect.signature(original_sqrtm).parameters
        if needs_sqrtm_compat:
            def sqrtm_compat(matrix: np.ndarray, disp: bool = True, **kwargs: object):
                result = original_sqrtm(matrix, **kwargs)
                return result if disp else (result, 0.0)

            linalg.sqrtm = sqrtm_compat

        try:
            score = self._get_model(metric)(
                str(result_dir),
                str(reference_dir),
                batch_size=max(1, batch_size),
                num_workers=max(0, num_workers),
                verbose=verbose,
            )
        except Exception as exc:
            raise MetricUnavailable(f"FID calculation failed: {exc}") from exc
        finally:
            if needs_sqrtm_compat:
                linalg.sqrtm = original_sqrtm
        return float(score)

    def _compute_pyiqa(self, metric: str, rgb_uint8: np.ndarray) -> float:
        try:
            import torch
        except ImportError as exc:
            raise MetricUnavailable(
                f"{metric.upper()} requires PyTorch. Install torch before running this metric."
            ) from exc

        rgb_float = rgb_uint8.astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb_float).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.no_grad():
            score = self._get_model(metric)(tensor)
        return float(score.item())


def compute_channel_entropy(rgb_uint8: np.ndarray) -> float:
    try:
        from skimage.measure import shannon_entropy
    except ImportError as exc:
        raise MetricUnavailable(
            "Entropy requires scikit-image. Install it with: pip install scikit-image"
        ) from exc

    return float(np.mean([shannon_entropy(rgb_uint8[..., channel]) for channel in range(3)]))


def is_image_size_valid(metric: str, image: np.ndarray) -> bool:
    """Return whether an HWC image satisfies a metric's known minimum size."""
    if image.ndim < 2:
        raise ValueError(f"Expected an image with at least 2 dimensions, got {image.shape}")

    requirement = METRIC_MIN_IMAGE_SIZES.get(normalize_metric_name(metric))
    if requirement is None:
        return True

    minimum_height, minimum_width = requirement
    height, width = image.shape[:2]
    return height >= minimum_height and width >= minimum_width


def pad_image_to_metric_minimum(metric: str, image: np.ndarray) -> np.ndarray:
    """Symmetrically pad an HWC image to a metric's known minimum size."""
    if is_image_size_valid(metric, image):
        return image

    minimum_height, minimum_width = METRIC_MIN_IMAGE_SIZES[normalize_metric_name(metric)]
    height, width = image.shape[:2]
    height_padding = max(0, minimum_height - height)
    width_padding = max(0, minimum_width - width)
    top = height_padding // 2
    bottom = height_padding - top
    left = width_padding // 2
    right = width_padding - left

    padding = [(top, bottom), (left, right)]
    padding.extend((0, 0) for _ in range(image.ndim - 2))
    return np.pad(image, padding, mode="symmetric")


def normalize_metric_name(value: str) -> str:
    normalized = value.strip().lower()
    return METRIC_ALIASES.get(normalized, normalized)


def resolve_executable(command: str) -> str | None:
    candidate = Path(command)
    if candidate.is_file():
        return str(candidate.resolve())
    return shutil.which(command)


def matlab_quote(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def discover_algorithms(results_root: Path) -> list[AlgorithmSet]:
    if not results_root.exists():
        raise FileNotFoundError(f"Results root does not exist: {results_root}")

    subdirs = [path for path in sorted(results_root.iterdir()) if path.is_dir()]
    if subdirs:
        return [AlgorithmSet(path.name, path) for path in subdirs]

    return [AlgorithmSet(results_root.name, results_root)]


def parse_algorithm(value: str) -> AlgorithmSet:
    name, sep, path = value.partition("=")
    if not sep or not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("--algorithm must use the format name=path")
    return AlgorithmSet(name.strip(), Path(path.strip()))


def list_images(path: Path, recursive: bool) -> list[Path]:
    pattern_source: Iterable[Path] = path.rglob("*") if recursive else path.glob("*")
    return sorted(
        candidate
        for candidate in pattern_source
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS
    )


def mean_finite(values: Iterable[float]) -> float:
    finite_values = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite_values)) if finite_values else float("nan")


def _image_stages(computer: MetricComputer) -> list[tuple[str, ...]]:
    """Share each MATLAB and CPU read, then make one pass per PyIQA model."""
    cpu = tuple(
        name
        for name in computer.image_metrics
        if name not in computer.matlab_metrics and name not in PYIQA_IMAGE_METRICS
    )
    stages = [group for group in (computer.matlab_metrics, cpu) if group]
    stages.extend((name,) for name in computer.image_metrics if name in PYIQA_IMAGE_METRICS)
    return stages


def _run_image_stage(
    folder: _Folder,
    computer: MetricComputer,
    metrics: tuple[str, ...],
    progress_every: int,
    keep_columns: bool,
    record_row: Callable[[dict[str, object]], None] | None,
) -> None:
    total = len(folder.paths)
    matlab = bool(metrics) and metrics == computer.matlab_metrics
    label = f"[{folder.algorithm.name}] {' + '.join(metrics).upper()}"
    verbose = progress_every > 0 and bool(metrics)
    if verbose:
        print(f"{label}: {total} image(s)", flush=True)
    started = perf_counter()
    if matlab:
        computer.prepare(folder.paths, progress_every)

    values: dict[str, list[float]] = {name: [] for name in metrics}
    seconds = dict.fromkeys(metrics, 0.0) if verbose and len(metrics) > 1 and not matlab else None
    for index, path in enumerate(folder.paths, start=1):
        if matlab:
            scores = computer.matlab_scores[str(path.resolve())]
        else:
            scores = computer.compute(path, metrics, metric_seconds=seconds, show_padding=verbose)
        for name, score in scores.items():
            values[name].append(score)

        if record_row is not None:
            row: dict[str, object] = {
                "algorithm": folder.algorithm.name,
                "image": path.name,
                "path": str(path),
            }
            for name in computer.image_metrics:
                row[name] = scores[name] if name in scores else folder.columns[name][index - 1]
            record_row(row)

        if verbose and not matlab and (index == 1 or index == total or index % progress_every == 0):
            elapsed = max(perf_counter() - started, 1e-9)
            rate = index / elapsed
            print(
                f"  {label} {index}/{total} | elapsed {elapsed:.2f}s | "
                f"{rate:.2f} img/s | ETA {(total - index) / rate:.1f}s",
                flush=True,
            )

    if matlab:
        computer.matlab_scores.clear()
    for name, column in values.items():
        folder.means[name] = mean_finite(column)
    if keep_columns:
        folder.columns.update(values)
    if verbose:
        if matlab:
            print(
                f"  {label} including MATLAB startup: {perf_counter() - started:.2f}s", flush=True
            )
        if seconds is not None:
            split = ", ".join(f"{name.upper()} {t:.2f}s" for name, t in seconds.items())
            print(f"  {label} compute time excluding shared image reads: {split}", flush=True)


def evaluate_algorithms(
    algorithms: Sequence[AlgorithmSet],
    computer: MetricComputer,
    recursive: bool,
    progress_every: int,
    reference_dir: Path | None,
    fid_batch_size: int,
    fid_num_workers: int,
    limit: int | None = None,
    checkpoint_path: Path | None = None,
    checkpoint_fields: Sequence[str] | None = None,
    save_every: int = 100,
    retain_per_image_rows: bool = True,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    per_image_rows: list[dict[str, object]] = []
    checkpoint_rows: list[dict[str, object]] = []
    checkpoint_enabled = checkpoint_path is not None and checkpoint_fields is not None
    need_rows = checkpoint_enabled or retain_per_image_rows
    verbose = progress_every > 0

    def flush_checkpoint() -> None:
        if checkpoint_rows and save_every > 0:
            append_csv(checkpoint_path, tuple(checkpoint_rows), checkpoint_fields)
            checkpoint_rows.clear()

    def record_row(row: dict[str, object]) -> None:
        if retain_per_image_rows:
            per_image_rows.append(row)
        if checkpoint_enabled:
            checkpoint_rows.append(row)
            if save_every > 0 and len(checkpoint_rows) >= save_every:
                flush_checkpoint()

    folders: list[_Folder] = []
    for algorithm in algorithms:
        image_paths = list_images(algorithm.path, recursive)
        if limit is not None:
            image_paths = image_paths[:limit]
        folders.append(_Folder(algorithm, image_paths))
        if not image_paths:
            print(f"[WARN] No images found for {algorithm.name}: {algorithm.path}")
        else:
            print(f"[{algorithm.name}] {len(image_paths)} image(s) from {algorithm.path}")

    active = [folder for folder in folders if folder.paths]
    if checkpoint_enabled and (save_every > 0 or not active):
        write_csv(checkpoint_path, (), checkpoint_fields)
    if not active:
        return [], [folder.summary(computer.metrics) for folder in folders]

    stages = _image_stages(computer)
    if not stages and need_rows:
        stages.append(())  # FID-only output still includes image metadata.
    for position, metrics in enumerate(stages):
        final = position == len(stages) - 1
        model = metrics[0] if metrics and metrics[0] in PYIQA_IMAGE_METRICS else None
        with computer.pyiqa_stage(model, verbose) if model else nullcontext():
            for folder in active:
                _run_image_stage(
                    folder,
                    computer,
                    metrics,
                    progress_every,
                    keep_columns=need_rows and not final,
                    record_row=record_row if need_rows and final else None,
                )
                if final:
                    folder.columns.clear()
                    flush_checkpoint()

    for metric in computer.dataset_metrics:
        assert reference_dir is not None
        with computer.pyiqa_stage(metric, verbose):
            for folder in active:
                label = f"[{folder.algorithm.name}] {metric.upper()}"
                if verbose:
                    print(f"{label} against {reference_dir}", flush=True)
                started = perf_counter()
                folder.means[metric] = computer.compute_dataset(
                    metric,
                    folder.algorithm.path,
                    reference_dir,
                    fid_batch_size,
                    fid_num_workers,
                    verbose=verbose,
                )
                if verbose:
                    print(f"{label} elapsed {perf_counter() - started:.2f}s", flush=True)

    for folder in active:
        summary_text = ", ".join(
            f"{name.upper()}={folder.means[name]:.4f}"
            for name in computer.metrics
            if math.isfinite(folder.means[name])
        )
        print(f"[{folder.algorithm.name}] Average: {summary_text}")

    if checkpoint_enabled and save_every == 0:
        write_csv(checkpoint_path, checkpoint_rows, checkpoint_fields)

    return per_image_rows, [folder.summary(computer.metrics) for folder in folders]


def write_csv(path: Path, rows: Sequence[dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path: Path, rows: Sequence[dict[str, object]], fieldnames: Sequence[str]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute no-reference image metrics and dataset-level FID for algorithm output folders."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--results-root",
        type=Path,
        help="Root whose subfolders are algorithm result folders. If no subfolders exist, the root itself is evaluated.",
    )
    source.add_argument(
        "--algorithm",
        action="append",
        type=parse_algorithm,
        help="Algorithm folder as name=path. Repeat for multiple algorithms.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(DEFAULT_METRICS),
        type=normalize_metric_name,
        choices=SUPPORTED_METRICS,
        help=(
            "Metrics to compute. Default: fade musiq brisque entropy. Additional: "
            "biqme pm25 (or pm2.5) niqe fid maniqa liqe."
        ),
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Device for pyiqa metrics. Default: auto",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search algorithm folders recursively for images.",
    )
    parser.add_argument(
        "--fade-callable",
        help="Python callable for FADE in module:function format. It must accept RGB uint8 ndarray.",
    )
    parser.add_argument(
        "--biqme-callable",
        help=(
            "Optional Python BIQME override in module:function format. Without this option, "
            "the bundled MATLAB reference is used."
        ),
    )
    parser.add_argument(
        "--matlab-command",
        default="matlab",
        help="MATLAB executable used for BIQME/PM2.5. Default: matlab",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        help="Reference image folder required when FID is selected.",
    )
    parser.add_argument(
        "--fid-batch-size",
        type=int,
        default=8,
        help="FID feature extraction batch size. Default: 8",
    )
    parser.add_argument(
        "--fid-num-workers",
        type=int,
        default=4,
        help="FID image-loader worker count. Default: 4",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for CSV/JSON results. Default: outputs",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Report progress and ETA every N images per stage. Use 0 for summaries only. Default: 100",
    )
    parser.add_argument(
        "--save-per-image",
        action="store_true",
        help="Write per_image_metrics.csv. Disabled by default.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=100,
        help=(
            "With --save-per-image, append every N complete rows during the last image stage. "
            "Use 0 to save only at completion. Default: 100"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Evaluate at most N images per algorithm. Intended for smoke tests.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    os.environ.setdefault("TORCH_HOME", str((PACKAGE_DIR.parent / ".torch-cache").resolve()))

    algorithms = args.algorithm if args.algorithm else discover_algorithms(args.results_root)
    for algorithm in algorithms:
        if not algorithm.path.exists():
            parser.error(f"Algorithm path does not exist for {algorithm.name}: {algorithm.path}")
    if "fid" in args.metrics:
        if args.reference_dir is None:
            parser.error("--reference-dir is required when FID is selected")
        if not args.reference_dir.is_dir():
            parser.error(f"FID reference directory does not exist: {args.reference_dir}")
        if args.limit is not None:
            parser.error("--limit cannot be combined with FID because FID evaluates complete folders")

    try:
        computer = MetricComputer(
            args.metrics,
            args.device,
            args.fade_callable,
            args.biqme_callable,
            args.matlab_command,
            args.output_dir / ".matlab_tmp",
        )
        print(f"PyTorch device: {computer.device}")
        metric_fields = list(computer.metrics)
        per_image_fields = ["algorithm", "image", "path", *computer.image_metrics]
        _, summary_rows = evaluate_algorithms(
            algorithms,
            computer,
            args.recursive,
            max(0, args.progress_every),
            args.reference_dir,
            max(1, args.fid_batch_size),
            max(0, args.fid_num_workers),
            args.limit if args.limit is None else max(0, args.limit),
            args.output_dir / "per_image_metrics.csv" if args.save_per_image else None,
            per_image_fields if args.save_per_image else None,
            max(0, args.save_every),
            retain_per_image_rows=False,
        )
    except MetricUnavailable as exc:
        parser.exit(2, f"error: {exc}\n")

    write_csv(
        args.output_dir / "summary_metrics.csv",
        summary_rows,
        ["algorithm", "count", *metric_fields],
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "summary_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary_rows, handle, indent=2)

    result_kinds = "per-image and summary" if args.save_per_image else "summary"
    print(f"\nSaved {result_kinds} results to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
