[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24862057.svg)](https://doi.org/10.5281/zenodo.24862057)

# CaliFuse-Endo

Temperature-calibrated weighted late fusion of **Swin-Tiny**, **ViT-B/16** and **ConvNeXt-Tiny** for eight-class
**Kvasir-V2** endoscopic image classification, with a full reliability analysis: calibration (ECE, NLL, Brier,
reliability diagrams), equivalence testing, selective prediction and conformal abstention, Grad-CAM++ of the fused
model, computational cost, 3-seed × 5-fold repeated training, and external validation on HyperKvasir and GastroVision.

## Main finding

Across 3 independent seeds, CaliFuse matches equal-weight fusion and the best single backbone in accuracy, and gives
better-calibrated probabilities than the best single backbone (ViT-B/16). Learned fusion weights give no measurable
benefit over a plain average; the reliability gain comes from calibrated ensembling.

### Results (Kvasir-V2 test set, 1,201 images, mean ± SD over seeds 42, 43, 44)

| Method | Accuracy | Macro-F1 | NLL | ECE | Brier |
|---|---|---|---|---|---|
| Swin-Tiny (TS) | 0.9381 ± 0.0038 | 0.9379 ± 0.0038 | 0.1761 ± 0.0036 | 0.0169 ± 0.0063 | 0.0934 ± 0.0015 |
| ViT-B/16 (TS) | 0.9414 ± 0.0055 | 0.9413 ± 0.0056 | 0.1902 ± 0.0099 | 0.0156 ± 0.0035 | 0.0893 ± 0.0067 |
| ConvNeXt-Tiny (TS) | 0.9381 ± 0.0029 | 0.9380 ± 0.0029 | 0.1880 ± 0.0056 | 0.0208 ± 0.0038 | 0.0943 ± 0.0041 |
| Equal-weight fusion (TS) | 0.9434 ± 0.0030 | 0.9432 ± 0.0030 | 0.1673 ± 0.0043 | 0.0140 ± 0.0026 | 0.0843 ± 0.0041 |
| **CaliFuse** | **0.9434 ± 0.0043** | **0.9432 ± 0.0044** | **0.1669 ± 0.0044** | 0.0157 ± 0.0012 | 0.0845 ± 0.0041 |

TS = per-backbone temperature scaling. Paired t-tests over seeds (n = 3): CaliFuse − equal weights, accuracy
+0.0000 ± 0.0017 (p = 1.00); CaliFuse − ViT-B/16, accuracy +0.0019 ± 0.0038 (p = 0.46), NLL −0.0233 ± 0.0057 (p = 0.019).
Full tables are in [`results/`](results/).

## Repository contents

| File | What it does | GPU |
|---|---|---|
| `split_kvasir_stratified.py` | Creates the stratified train/val/test split of Kvasir-V2 (seed 42). | No |
| `baselines/kvasir_swin_tiny_baseline.ipynb` | Fine-tunes Swin-Tiny (fusion branch). | Yes |
| `baselines/kvasir_vit_b16_baseline.ipynb` | Fine-tunes ViT-B/16 (fusion branch). | Yes |
| `baselines/kvasir_convnext_tiny_baseline.ipynb` | Fine-tunes ConvNeXt-Tiny (fusion branch). | Yes |
| `baselines/kvasir_efficientnetv2s_baseline.ipynb` | Fine-tunes EfficientNetV2-S (extra single-model baseline). | Yes |
| `baselines/kvasir_densenet121_baseline.ipynb` | Fine-tunes DenseNet121 (extra single-model baseline). | Yes |
| `califuse_reliability_analysis.ipynb` | Main notebook: CaliFuse fitting, calibration metrics and reliability diagrams, 2×2 ablation, MC-dropout baseline, McNemar/TOST equivalence, selective prediction and conformal sets, confusion matrix, fused Grad-CAM++, cost, multi-seed 5-fold training (Part 8), external validation (Part 9), LaTeX table export. | Yes |
| `califuse_multiseed_aggregate.ipynb` | Combines the per-seed outputs into mean ± SD and paired t-tests (executed copy with outputs). | No |
| `results/` | Result tables from the runs (`multiseed_*.csv` and the main notebook's tables). | — |

## How to reproduce

All notebooks were run on Kaggle (Tesla T4, PyTorch 2.11, timm 1.0.30).

1. **Split the data.** `python split_kvasir_stratified.py --source <kvasir-dataset-v2> --output kvasir_split`
   (or use the ready split, see *Data* below).
2. **Train the backbones.** Run the three fusion-branch notebooks in `baselines/` (the other two are only for the
   extra comparison). Each saves one checkpoint.
3. **Run the main notebook once per seed.** In `califuse_reliability_analysis.ipynb`, Part 8, set
   `SEEDS = [42]`, then `[43]`, then `[44]`, one Kaggle session each (≈5–8 GPU-hours per seed). Each run writes
   `multiseed/seed_<N>.npz` plus all other analysis tables and figures.
4. **Combine the seeds.** Add the three runs as inputs to `califuse_multiseed_aggregate.ipynb` (CPU only, < 1 min).
   It finds every `seed_*.npz` under `/kaggle/input` and writes `tables/multiseed_mean_sd.csv`,
   `multiseed_mean_sd_formatted.csv`, `multiseed_per_seed.csv` and `multiseed_paired_ttests.csv`.

Paths can be overridden with environment variables (`KVASIR_DATA_ROOT`, `CALIFUSE_MODEL_DIRS`, `HYPERKVASIR_ROOT`,
`GASTROVISION_ROOT`, `CALIFUSE_OUT`), so the notebooks also run outside Kaggle.

## Data and models

| Resource | Kaggle path |
|---|---|
| Kvasir-V2 split | `datasets/habibsalehinshamun/kvasir` |
| HyperKvasir | `datasets/kelkalot/the-hyper-kvasir-dataset` |
| GastroVision | `datasets/habibsalehinshamun/gastrovision` |
| Swin-Tiny checkpoint | `models/habibsalehinshamun/endoscopy-swint-tiny` |
| ViT-B/16 checkpoint | `models/habibsalehinshamun/endoscopy-vitb16` |
| ConvNeXt-Tiny checkpoint | `models/habibsalehinshamun/endoscopy-convnext-tiny` |

This repository (code and results) is archived on Zenodo: https://doi.org/10.5281/zenodo.24862057

Kvasir-V2, HyperKvasir and GastroVision are third-party datasets; please cite and follow their original licences.

## Environment

```
pip install -r requirements.txt
```

## Citation

If you use this code, please cite:

```bibtex
@software{califuse_endo_code_2026,
  author    = {<Author 1> and <Author 2>},
  title     = {CaliFuse-Endo: code and results},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1.0},
  doi       = {10.5281/zenodo.24862057},
  url       = {https://doi.org/10.5281/zenodo.24862057}
}
```

The accompanying paper is under review; this section will be updated with the paper citation on acceptance.

## License

Code is released under the MIT License (see `LICENSE`).
