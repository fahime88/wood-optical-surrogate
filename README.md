[![DOI](https://zenodo.org/badge/1199347498.svg)](https://doi.org/10.5281/zenodo.19388646)
# Physics-Guided Monte Carlo Surrogate for Optical Property Inference

> **"Physics-Guided Monte Carlo Surrogate Modeling for Optical Properties Inference and Spectral Prediction from Limited Experimental Data"** 
> Fahime Seyedheydari, Kevin Conley, Hui Chen, Simo Särkkä 
> [Link to paper — add when published]

---

## Overview

This repository provides a hybrid neural surrogate that jointly learns from:
- **Monte Carlo (MC) simulations** — where all optical properties (μ_a, μ_s, g) are known
- **Experimental measurements** — where only transmittance, reflectance, and sample thickness are available

For experimental data, the wavelength-dependent effective attenuation coefficient μ_eff(λ) is inferred through a learnable embedding network constrained by the photon diffusion law:
```
μ_eff = √(3 · μ_a · (μ_a + μ_s'))
−ln(T) ≈ μ_eff · d
```


Requires Python ≥ 3.8. A GPU is optional but recommended for large ensembles.

---

## Data Format

Organised data as folders named `Thickp_<value>mm` (e.g. `Thickp_2.0mm`), each containing:

| File | Required | Description |
|------|----------|-------------|
| `ABSspectrum.dat` | always | Columns: `[wavelength, T, R, A]` (wood-style) or `[wavelength, R_spec, R_diff, A, T]`. First row is header. |
| `optConst0.dat` | MC data only | Columns: `[wavelength, n, mu_a, mu_s, g]`. First row is header. |
| `nk_core.dat` | optional | Columns: `[wavelength, n, k]`. Placed in the root data folder or individual thickness folder. |

Wavelengths should be in the same units throughout (the code assumes μm from MC simulations and converts to nm for plots).

**Example directory structure:**
```
data/                      ← MC simulations
├── nk_core.dat
├── Thickp_0.2mm/
│   ├── ABSspectrum.dat
│   └── optConst0.dat
├── Thickp_0.4mm/
│   └── ...
└── Thickp_2.2mm/
    └── ...

data_B/                    ← Experimental measurements
├── Thickp_1.7mm/
│   └── ABSspectrum.dat
└── Thickp_2.7mm/
    └── ABSspectrum.dat

unseen_folder/             ← Held-out validation sample
└── Thickp_2.0mm/
    └── ABSspectrum.dat
```

---

## Usage

### Train an ensemble of 10 models (recommended)
```bash
python wood_surrogate.py train \
    --mc_data  ./data \
    --exp_data ./data_B \
    --unseen_folder ./unseen_folder/Thickp_2.0mm \
    --unseen_is_exp \
    --ensemble 10 \
    --epochs 2000 --batch 2048 \
    --lambda_bl 0.15 --hidden 256 --depth 3 \
    --w_T 6.0 --dropout 0.15 \
    --out_dir ./runs
```


### Single-model inference
```bash
python wood_surrogate.py infer \
    --ckpt ./runs_single/best_model.pth \
    --folder ./unseen_folder/Thickp_2.0mm \
    --out_dir ./results_single
```


## Outputs

After training/inference, the output directory will contain:

| File | Description |
|------|-------------|
| `best_model.pth` | Saved model checkpoint |
| `training_history.png` | Loss and validation MAE curves |
| `validation_RTA.png` | Predicted vs. true R, T, A |
| `learned_mu_eff.png` | Learned μ_eff vs. Beer-Lambert baseline |
| `learned_mu_eff.csv` | Wavelength vs. learned μ_eff |
| `val_predictions.csv` | Full prediction table |
| `ensemble_*_uncertainty.png/.eps` | Ensemble mean ± 95% CI plots (4 figures) |
| `ensemble_size_analysis.png` | MAE and uncertainty vs. ensemble size M |

