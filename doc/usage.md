# Detailed Usage

## Environment

Reuse the project-root `.venv`. The current environment is verified with
Python 3.12.13, PyTorch 2.11.0+cu128, CUDA, and `pyiqa` 0.1.15.post2.

Only create `.venv` when it does not already exist:

```powershell
uv venv .venv --python 3.12.13
```

Install CUDA-enabled PyTorch first, then install the project dependencies into
the same environment:

```powershell
uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 torch torchvision
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Confirm that the CUDA build is active:pt

```powershell
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())"
```

The evaluator defaults `TORCH_HOME` to `<project>/.torch-cache`. Define
`TORCH_HOME` before starting the program only when a different shared cache is
desired. The exact expected model paths are listed in the root
[README](../README.md#model-cache).

## Algorithm Inputs

The primary interface is:

```text
--algorithm method=image_path
```

`method` becomes the algorithm label in output files, and `image_path` is a
folder containing that method's images. Repeat the argument for comparisons:

```powershell
.venv\Scripts\python.exe -m iqa_toolkit.evaluate_iqa `
  --algorithm method_a=C:\path\to\method_a_images `
  --algorithm method_b=C:\path\to\method_b_images `
  --metrics fade musiq brisque entropy biqme pm25 niqe maniqa liqe `
  --device cuda `
  --output-dir outputs\comparison
```

Supported image extensions are PNG, JPEG, BMP, TIFF, and WebP. Add
`--recursive` when images are nested below each algorithm folder.

Alternatively, `--results-root` discovers each immediate child folder as one
algorithm:

```powershell
.venv\Scripts\python.exe -m iqa_toolkit.evaluate_iqa `
  --results-root C:\path\to\algorithm_results `
  --metrics niqe maniqa liqe
```

## Execution and Progress

Each stage visits all nonempty folders in input order. Only selected metrics run:

1. MATLAB computes BIQME and PM2.5 together in one batch per folder.
2. FADE and Entropy share a single CPU pass. A Python BIQME override joins this pass.
3. Each PyIQA image metric runs separately in the order given to `--metrics`.
   The evaluator loads one model, processes every folder, then releases the model
   before loading the next one. This applies to both CUDA and CPU.
4. FID runs last, once per folder against the reference set.

The CLI keeps the requested column order even when the execution order differs.
Each PyIQA pass rereads the images rather than caching decoded pixels. This
limits model memory use but can cost more time on slow storage.

For example, a progress line might look like this:

```text
[method_a] LIQE 100/400 | elapsed 5.00s | 20.00 img/s | ETA 15.0s
```

Counters report completed images. Elapsed time, throughput, and ETA apply only
to the current folder and stage. Model loading is timed separately. Shared
passes also report individual metric times excluding shared image reads.
FID uses PyIQA's own batch progress. Use `--progress-every 0` to suppress
stage progress and padding notices.

## FID

FID is computed once per algorithm folder, not once per image. Every algorithm
in a comparison must use the same reference distribution:

```powershell
.venv\Scripts\python.exe -m iqa_toolkit.evaluate_iqa `
  --algorithm method_a=C:\path\to\method_a_images `
  --metrics fid `
  --reference-dir C:\path\to\reference_images `
  --device cuda `
  --fid-batch-size 8 `
  --output-dir outputs\fid_comparison
```

`--limit` cannot be combined with FID because evaluating only part of a folder
would change its distribution.

## MATLAB Metrics

BIQME and PM2.5 / PPPC invoke MATLAB with `matlab -batch`; the MATLAB Engine
for Python is not required. One MATLAB process evaluates both requested metrics
for all images in an algorithm folder. Temporary workspaces isolate BIQME's
fixed LIBSVM intermediate filenames from source images and generated outputs.

When MATLAB is not on `PATH`, pass the executable explicitly:

```powershell
--matlab-command C:\path\to\MATLAB\bin\matlab.exe
```

The bundled PPPC helper implements only the Extreme Value and Normal densities
used by the reference code, so Statistics and Machine Learning Toolbox is not
required. Use `--biqme-callable module:function` to replace the MATLAB BIQME
implementation with a Python callable that accepts an RGB `uint8` NumPy array.

## Small Images

The evaluator checks known minimum dimensions independently for each selected
metric. Images below a minimum are padded symmetrically before that metric is
computed; the source image and the input used by other metrics are unchanged.

| Metric | Minimum height and width |
| ------ | ------------------------ |
| FADE   | 8 x 8                    |
| NIQE   | 96 x 96                  |
| LIQE   | 224 x 224                |

Padding is split evenly across opposite edges, with an extra pixel placed on
the bottom or right when needed. Each adjustment is printed as
`original_width x original_height -> padded_width x padded_height`. MANIQA and
FID retain their upstream resizing behavior. Although padding prevents invalid
tensor shapes, it can influence an IQA score and should be reported with the
evaluation protocol.

## Options

| Option                               | Purpose                                                                                                          |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| `--metrics ...`                    | Select any of `fade musiq brisque entropy biqme pm25 niqe fid maniqa liqe`; `pm2.5` is an alias for `pm25`. |
| `--device DEVICE`                  | Run PyIQA on `auto` (default), `cpu`, or `cuda`. |
| `--recursive`                      | Search algorithm folders recursively.                                                                            |
| `--progress-every N`               | Report progress and ETA every N images per stage (default 100); use `0` for algorithm-level output only. |
| `--save-per-image`                 | Write `per_image_metrics.csv`; disabled by default.                                                             |
| `--save-every N`                   | With `--save-per-image`, checkpoint every N images; use `0` to save only at completion.                         |
| `--limit N`                        | Evaluate at most N images per algorithm for smoke tests; unavailable with FID.                                   |
| `--fade-callable module:function`  | Override the installed FADE callable.                                                                            |
| `--biqme-callable module:function` | Override the bundled MATLAB BIQME implementation.                                                                |
| `--output-dir PATH`                | Select the results folder; default is`outputs`.                                                                |

Run `iqa-eval --help` after installing the project, or use:

```powershell
.venv\Scripts\python.exe -m iqa_toolkit.evaluate_iqa --help
```

## Outputs

- `per_image_metrics.csv` is created only with `--save-per-image`; it contains one row per image and excludes FID.
- `summary_metrics.csv` contains averages and folder-level FID per algorithm.
- `summary_metrics.json` contains the same algorithm summaries as JSON.

With `--save-per-image`, the evaluator retains earlier score columns in memory
until the last image-metric pass. At that point it appends complete rows every
`--save-every` images and at folder boundaries. Until then, the CSV has only a
header. With `--save-every 0`, the entire file is written once at completion.
Summary-only runs discard each folder's score column after averaging it.
