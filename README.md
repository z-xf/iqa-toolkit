# Image Quality Evaluation Toolkit

A general-purpose command-line toolkit for comparing image folders produced by multiple algorithms. It computes no-reference metrics and dataset-level FID, then writes CSV and JSON summaries. Per-image CSV output is available as an opt-in.

Detailed installation, MATLAB setup, CLI options, and output descriptions are in [doc/usage.md](doc/usage.md).

## Quick Start

The core input form is `--algorithm method=image_path`. Repeat it to compare multiple methods:

```powershell
.venv\Scripts\python.exe -m iqa_toolkit.evaluate_iqa --algorithm methodA=D:\pathA\to\images --algorithm methodB=D:\pathB\to\images --metrics fade musiq brisque entropy niqe maniqa liqe
  --device cuda
```

Add `--save-per-image` when individual image scores are needed.

## Metrics And Citations

All citation records are collected in [doc/export-data.bib](doc/export-data.bib).

| Metric       | Scope               | Better              | Corresponding paper                                                                 | BibTeX key                    |
| ------------ | ------------------- | ------------------- | ----------------------------------------------------------------------------------- | ----------------------------- |
| FADE         | image               | lower               | Referenceless Prediction of Perceptual Fog Density and Perceptual Image Defogging   | `choi_referenceless_2015`   |
| MUSIQ        | image               | higher              | MUSIQ: Multi-scale Image Quality Transformer                                        | `ke_musiq_2021`             |
| BRISQUE      | image               | lower               | No-Reference Image Quality Assessment in the Spatial Domain                         | `mittal_no-reference_2012`  |
| Entropy      | image               | context-dependent   | A Mathematical Theory of Communication                                              | `shannon_mathematical_1948` |
| BIQME        | image               | higher              | Learning a No-Reference Quality Assessment Model of Enhanced Images With Big Data   | `gu_learning_2018`          |
| PM2.5 / PPPC | image               | lower concentration | Highly Efficient Picture-Based Prediction of PM2.5 Concentration                    | `gu_highly_2019`            |
| NIQE         | image               | lower               | Making a Completely Blind Image Quality Analyzer                                    | `mittal_making_2013`        |
| FID          | folder distribution | lower               | GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium   | `heusel_gans_2017`          |
| MANIQA       | image               | higher              | MANIQA: Multi-Dimension Attention Network for No-Reference Image Quality Assessment | `yang_maniqa_2022`          |
| LIQE         | image               | higher              | Blind Image Quality Assessment via Vision-Language Correspondence                   | `zhang_blind_2023`          |

PM2.5 is a haze/pollution indicator rather than a general perceptual-quality score. FID compares complete image distributions and requires `--reference-dir`.

## Model Cache

With the default `TORCH_HOME`, downloaded assets must reside at these paths:

| Metric  | Cache path relative to the project root                                                                                                     |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| MUSIQ   | `.torch-cache/hub/pyiqa/musiq_koniq_ckpt-e95806b9.pth`                                                                                    |
| BRISQUE | `.torch-cache/hub/pyiqa/brisque_matlab.mat` and `.torch-cache/hub/pyiqa/brisque_svm_weights.pth`                                        |
| NIQE    | `.torch-cache/hub/pyiqa/niqe_modelparameters.mat`                                                                                         |
| MANIQA  | `.torch-cache/hub/pyiqa/ckpt_koniq10k.pt`                                                                                                 |
| LIQE    | `.torch-cache/hub/pyiqa/liqe_koniq.pt`, `.torch-cache/hub/clip/ViT-B-32.pt`, and generated `.torch-cache/hub/pyiqa/liqe_text_feat.pt` |
| FID     | `.torch-cache/hub/pyiqa/pt_inception-2015-12-05-6726825d.pth`                                                                             |

`pyiqa` downloads missing checkpoints on first use. FADE and Entropy need no model files. BIQME and PM2.5 use assets already stored under `iqa_toolkit/vendor/`, so they require no runtime cache download.

## Open-Source References

This project reuses or adapts work from the following sources:

- [IQA-PyTorch / pyiqa](https://github.com/chaofengc/IQA-PyTorch)
- [PyFADE](https://github.com/cnyvfang/PyFADE)
- [Image_Metrics BIQME utilities](https://github.com/YaoGengqi/Image_Metrics)
- [crowd-powered BIQME assets](https://github.com/satoshi-kosugi/crowd-powered)
- [NIQE reference implementation](https://github.com/guptapraful/niqe)
- [MANIQA](https://github.com/IIGROUP/MANIQA)
- [LIQE](https://github.com/zwx8981/LIQE)
- [clean-fid](https://github.com/GaParmar/clean-fid)
- [LIBSVM](https://github.com/cjlin1/libsvm)
- [scikit-image](https://github.com/scikit-image/scikit-image)
- [Official PM2.5 / PPPC author code page](https://kegu.netlify.app/)

Vendored protected functions, models, and binaries remain subject to their upstream licenses and research-use terms.
