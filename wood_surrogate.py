#!/usr/bin/env python3
"""
Physics-Guided Monte Carlo Surrogate for Optical Property Inference
====================================================================

Companion code for:
  "Physics-Guided Monte Carlo Surrogate Modeling for Optical Properties
   Inference and Spectral Prediction from Limited Experimental Data"
  Seyedheydari et al., 2025

Description
-----------
Hybrid surrogate model that jointly trains on:
  - Monte Carlo (MC) simulations: full optical properties (mu_a, mu_s, g) known
  - Experimental data: only transmittance T and sample thickness available

For experimental data, the effective attenuation coefficient mu_eff(lambda)
is inferred via a learnable embedding network constrained by the photon
diffusion law:
    mu_eff = sqrt(3 * mu_a * (mu_a + mu_s'))
    -ln(T) ≈ mu_eff * d

Key Features
------------
- Learnable mu_eff(lambda) embedding for experimental data
- Physics loss based on Beer-Lambert / photon diffusion approximation
- Ensemble training with uncertainty quantification (95% CI)
- Material-type tokens to distinguish MC vs. experimental samples
- Energy conservation enforced via softmax output (R + T + A = 1)

Expected Data Directory Structure
----------------------------------
Each thickness folder must contain:
  - ABSspectrum.dat   : columns [wavelength, T, R, A] (or ITO-style)
  - optConst0.dat     : (MC only) columns [wavelength, n, mu_a, mu_s, g]
  - nk_core.dat       : (optional) refractive index [wavelength, n, k]

Folder names must follow the pattern: Thickp_<value>mm  (e.g. Thickp_2.0mm)

Usage Examples
--------------
  # Train a single model
  python wood_surrogate.py train \\
      --mc_data  ./data \\
      --exp_data ./data_B \\
      --unseen_folder ./unseen_folder/Thickp_2.0mm \\
      --unseen_is_exp \\
      --epochs 2000 --batch 2048 \\
      --lambda_bl 0.15 --hidden 256 --depth 3

  # Train an ensemble of 10 models (recommended)
  python wood_surrogate.py train \\
      --mc_data  ./data \\
      --exp_data ./data_B \\
      --unseen_folder ./unseen_folder/Thickp_2.0mm \\
      --unseen_is_exp \\
      --ensemble 10 \\
      --epochs 2000 --batch 2048 \\
      --lambda_bl 0.15 --hidden 256 --depth 3

  # Ensemble inference with uncertainty
  python wood_surrogate.py infer_ensemble \\
      --ensemble_dir ./runs \\
      --folder ./unseen_folder/Thickp_2.0mm \\
      --out_dir ./results

  # Single-model inference
  python wood_surrogate.py infer \\
      --ckpt runs/best_model.pth \\
      --folder ./unseen_folder/Thickp_2.0mm

  # Ensemble from separate seed directories
  python wood_surrogate.py infer_seeds \\
      --ckpt_dirs runs/seed_42 runs/seed_100 runs/seed_200 \\
      --folder ./unseen_folder/Thickp_2.0mm

  # Analyze effect of ensemble size on accuracy and uncertainty
  python wood_surrogate.py analyze_ensemble_size \\
      --ensemble_dir ./runs \\
      --folder ./unseen_folder/Thickp_2.0mm
"""

import os
import re
import argparse
import json
import csv
import random

import numpy as np
from glob import glob

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────────────────────
# I/O Utilities
# ─────────────────────────────────────────────────────────────────────────────

def parse_d_mm(folder):
    """Extract sample thickness (mm) from folder name, e.g. Thickp_2.0mm → 2.0."""
    m = re.search(r'Thickp[_\-]?([0-9]+(?:\.[0-9]+)?)mm', os.path.basename(folder))
    if not m:
        raise ValueError(f"Cannot parse thickness from folder name: {folder}\n"
                         f"  Expected format: Thickp_<value>mm  (e.g. Thickp_2.0mm)")
    return float(m.group(1))


def find_thick_dirs(root):
    """Return sorted list of Thickp_*mm subdirectories under root."""
    candidates = glob(os.path.join(root, "Thickp_*mm"))
    return sorted(candidates, key=lambda p: parse_d_mm(p))


def load_abs_spectrum(folder):
    """
    Load reflectance, transmittance, and absorbance from ABSspectrum.dat.

    Supported formats
    -----------------
    ITO-style  (>=5 columns): [wavelength, R_spec, R_diff, A, T_tot]
    Wood-style  (4 columns):  [wavelength, T, R, A]

    Returns
    -------
    lam   : wavelength array (float32)
    R_tot : total reflectance (float32)
    T_tot : total transmittance (float32)
    A     : absorbance (float32)
    """
    path = os.path.join(folder, "ABSspectrum.dat")
    if not os.path.exists(path):
        raise FileNotFoundError(f"ABSspectrum.dat not found in: {folder}")
    arr = np.loadtxt(path, skiprows=1)
    lam = arr[:, 0].astype(np.float32)
    if arr.shape[1] >= 5:           # ITO-style
        R_tot = (arr[:, 1] + arr[:, 2]).astype(np.float32)
        A     =  arr[:, 3].astype(np.float32)
        T_tot =  arr[:, 4].astype(np.float32)
    else:                            # Wood-style
        T_tot = arr[:, 1].astype(np.float32)
        R_tot = arr[:, 2].astype(np.float32)
        A     = arr[:, 3].astype(np.float32)
    return lam, R_tot, T_tot, A


def load_optical_properties(folder):
    """
    Load MC optical properties from optConst0.dat.

    Columns: [wavelength, n, mu_a (cm-1), mu_s (cm-1), g]

    Returns None if the file does not exist (experimental folders).
    """
    path = os.path.join(folder, "optConst0.dat")
    if not os.path.exists(path):
        return None
    arr = np.loadtxt(path, skiprows=1)
    lam  = arr[:, 0].astype(np.float32)
    n    = arr[:, 1].astype(np.float32) if arr.shape[1] > 1 else None
    mu_a = arr[:, 2].astype(np.float32) if arr.shape[1] > 2 else None
    mu_s = arr[:, 3].astype(np.float32) if arr.shape[1] > 3 else None
    g    = arr[:, 4].astype(np.float32) if arr.shape[1] > 4 else None
    return lam, n, mu_a, mu_s, g


def load_nk_core(folder_or_root):
    """
    Load complex refractive index from nk_core.dat (comma- or space-separated).

    Searches both in folder_or_root and its parent directory.
    Returns None if not found.
    Columns: [wavelength, n, k]  (k defaults to 0 if missing)
    """
    candidates = [
        os.path.join(folder_or_root, "nk_core.dat"),
        os.path.join(os.path.dirname(folder_or_root), "nk_core.dat"),
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                arr = np.loadtxt(path, delimiter=",")
            except Exception:
                arr = np.loadtxt(path)
            if arr.ndim == 1:
                arr = arr[None, :]
            lam = arr[:, 0].astype(np.float32)
            n   = arr[:, 1].astype(np.float32)
            k   = arr[:, 2].astype(np.float32) if arr.shape[1] >= 3 else np.zeros_like(n)
            idx = np.argsort(lam)
            return lam[idx], n[idx], k[idx]
    return None


def interp_on(lam_src, y_src, lam_tgt):
    """Interpolate y_src(lam_src) onto lam_tgt."""
    idx = np.argsort(lam_src)
    return np.interp(lam_tgt, lam_src[idx], y_src[idx]).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Builder
# ─────────────────────────────────────────────────────────────────────────────

def load_one_mc_folder(folder, nk_data=None, renorm=True):
    """Load one MC simulation folder (requires optConst0.dat)."""
    lam_abs, R_tot, T_tot, A = load_abs_spectrum(folder)
    opt_data = load_optical_properties(folder)
    if opt_data is None:
        raise FileNotFoundError(f"No optConst0.dat found in: {folder}")

    lam_opt, n_opt, mu_a, mu_s, g = opt_data
    d_mm = parse_d_mm(folder)

    if nk_data is not None:
        lam_nk, n_core, k_core = nk_data
        n = interp_on(lam_nk, n_core, lam_opt)
        k = interp_on(lam_nk, k_core, lam_opt)
    else:
        n = n_opt
        k = np.zeros_like(n)

    R        = interp_on(lam_abs, R_tot, lam_opt)
    T        = interp_on(lam_abs, T_tot, lam_opt)
    A_interp = interp_on(lam_abs, A,     lam_opt)

    if renorm:
        S = R + T + A_interp
        S = np.where(S > 1e-9, S, 1.0)
        R, T, A_interp = R / S, T / S, A_interp / S

    mu_s_prime = (mu_s * (1.0 - g)
                  if (mu_s is not None and g is not None)
                  else np.zeros_like(lam_opt))

    return {
        'lam': lam_opt, 'n': n, 'k': k,
        'mu_a': mu_a, 'mu_s': mu_s, 'g': g,
        'mu_s_prime': mu_s_prime,
        'd_mm': np.full_like(lam_opt, d_mm),
        'R': R, 'T': T, 'A': A_interp,
        'folder': folder, 'data_type': 'mc',
    }


def load_one_exp_folder(folder, nk_data=None, renorm=True):
    """Load one experimental folder (no optical properties required)."""
    lam_abs, R_tot, T_tot, A = load_abs_spectrum(folder)
    d_mm = parse_d_mm(folder)

    opt_data = load_optical_properties(folder)
    if opt_data is not None:
        lam_opt  = opt_data[0]
        R        = interp_on(lam_abs, R_tot, lam_opt)
        T        = interp_on(lam_abs, T_tot, lam_opt)
        A_interp = interp_on(lam_abs, A,     lam_opt)
    else:
        lam_opt  = lam_abs
        R, T, A_interp = R_tot, T_tot, A

    if nk_data is not None:
        lam_nk, n_core, k_core = nk_data
        n = interp_on(lam_nk, n_core, lam_opt)
        k = interp_on(lam_nk, k_core, lam_opt)
    else:
        n = np.ones_like(lam_opt) * 1.5
        k = np.zeros_like(lam_opt)

    if renorm:
        S = R + T + A_interp
        S = np.where(S > 1e-9, S, 1.0)
        R, T, A_interp = R / S, T / S, A_interp / S

    return {
        'lam': lam_opt, 'n': n, 'k': k,
        'mu_a': None, 'mu_s': None, 'g': None,
        'mu_s_prime': None,
        'd_mm': np.full_like(lam_opt, d_mm),
        'R': R, 'T': T, 'A': A_interp,
        'folder': folder, 'data_type': 'exp',
    }


def build_dataset(mc_data_dir, exp_data_dir, unseen_folder,
                  renorm=True, unseen_is_exp=False):
    """
    Assemble training and validation datasets from MC and experimental folders.

    The folder specified by ``unseen_folder`` is always treated as validation
    (held-out). All other thickness folders become training data.

    Parameters
    ----------
    mc_data_dir   : path to MC simulation root (contains Thickp_* subdirs)
    exp_data_dir  : path to experimental data root
    unseen_folder : path to the held-out validation thickness folder
    renorm        : normalise R+T+A to sum to 1 (recommended)
    unseen_is_exp : treat the unseen folder as experimental (no optConst0.dat)
    """
    rows_tr, rows_va = [], []
    unseen_abs = os.path.abspath(unseen_folder)

    if mc_data_dir and os.path.isdir(mc_data_dir):
        print(f"Loading MC data from: {mc_data_dir}")
        nk_mc = load_nk_core(mc_data_dir)
        for folder in find_thick_dirs(mc_data_dir):
            try:
                data = load_one_mc_folder(folder, nk_data=nk_mc, renorm=renorm)
                (rows_va if os.path.abspath(folder) == unseen_abs
                 else rows_tr).append(data)
                print(f"{os.path.basename(folder)}")
            except Exception as e:
                print(f"{os.path.basename(folder)}: {e}")

    if exp_data_dir and os.path.isdir(exp_data_dir):
        print(f"Loading Experimental data from: {exp_data_dir}")
        nk_exp = load_nk_core(exp_data_dir)
        for folder in find_thick_dirs(exp_data_dir):
            try:
                data = load_one_exp_folder(folder, nk_data=nk_exp, renorm=renorm)
                (rows_va if os.path.abspath(folder) == unseen_abs
                 else rows_tr).append(data)
                print(f"{os.path.basename(folder)} [EXP]")
            except Exception as e:
                print(f"{os.path.basename(folder)}: {e}")

    if not rows_tr:
        raise RuntimeError("No training data found! Check --mc_data and --exp_data paths.")

    if not rows_va and os.path.isdir(unseen_abs):
        print(f"Loading external validation folder: {unseen_folder}")
        nk_data  = load_nk_core(exp_data_dir if exp_data_dir else mc_data_dir)
        opt_path = os.path.join(unseen_abs, "optConst0.dat")

        if unseen_is_exp:
            print("(Treating as Experimental — --unseen_is_exp flag set)")
            try:
                data = load_one_exp_folder(unseen_abs, nk_data=nk_data, renorm=renorm)
                rows_va.append(data)
                print(f" {os.path.basename(unseen_abs)} [EXP]")
            except Exception as e:
                print(f"Failed: {e}")
        elif os.path.exists(opt_path):
            print(" (Detected as MC — has optConst0.dat)")
            try:
                data = load_one_mc_folder(unseen_abs, nk_data=nk_data, renorm=renorm)
                rows_va.append(data)
                print(f"{os.path.basename(unseen_abs)} [MC]")
            except Exception as e:
                print(f"Failed: {e}")
        else:
            print("  (Detected as Experimental — no optConst0.dat)")
            try:
                data = load_one_exp_folder(unseen_abs, nk_data=nk_data, renorm=renorm)
                rows_va.append(data)
                print(f"{os.path.basename(unseen_abs)} [EXP]")
            except Exception as e:
                print(f"Failed: {e}")

    if not rows_va:
        raise RuntimeError(f"Validation folder not found or failed to load: {unseen_folder}")

    print(f"Dataset: {len(rows_tr)} training, {len(rows_va)} validation folder(s)")

    def stack_rows(rows):
        lam  = np.concatenate([r['lam']  for r in rows])
        n    = np.concatenate([r['n']    for r in rows])
        k    = np.concatenate([r['k']    for r in rows])
        d_mm = np.concatenate([r['d_mm'] for r in rows])
        R    = np.concatenate([r['R']    for r in rows])
        T    = np.concatenate([r['T']    for r in rows])
        A    = np.concatenate([r['A']    for r in rows])

        mu_a_list, has_mu_a, mu_sp_list = [], [], []
        for r in rows:
            N = len(r['lam'])
            if r['mu_a'] is not None:
                mu_a_list.append(r['mu_a'])
                has_mu_a.append(np.ones(N,  dtype=np.float32))
            else:
                mu_a_list.append(np.zeros(N, dtype=np.float32))
                has_mu_a.append(np.zeros(N,  dtype=np.float32))
            mu_sp_list.append(r['mu_s_prime'] if r['mu_s_prime'] is not None
                               else np.zeros(N, dtype=np.float32))

        mu_a       = np.concatenate(mu_a_list)
        has_mu_a   = np.concatenate(has_mu_a)
        mu_s_prime = np.concatenate(mu_sp_list)
        data_type  = np.concatenate([
            np.zeros(len(r['lam'])) if r['data_type'] == 'mc'
            else np.ones(len(r['lam'])) for r in rows
        ])
        return lam, n, k, mu_a, mu_s_prime, d_mm, R, T, A, has_mu_a, data_type

    (lam_tr, n_tr, k_tr, mu_a_tr, mu_sp_tr,
     d_tr, R_tr, T_tr, A_tr, has_mu_tr, type_tr) = stack_rows(rows_tr)
    (lam_va, n_va, k_va, mu_a_va, mu_sp_va,
     d_va, R_va, T_va, A_va, has_mu_va, type_va) = stack_rows(rows_va)

    lam_min, lam_max = lam_tr.min(), lam_tr.max()
    d_min,   d_max   = d_tr.min(),  d_tr.max()

    lam_tr_n = (lam_tr - lam_min) / (lam_max - lam_min + 1e-12)
    d_tr_n   = (d_tr   - d_min)   / (d_max   - d_min   + 1e-12)
    lam_va_n = (lam_va - lam_min) / (lam_max - lam_min + 1e-12)
    d_va_n   = (d_va   - d_min)   / (d_max   - d_min   + 1e-12)

    return {
        'train': {
            'lam': lam_tr, 'lam_n': lam_tr_n,
            'n': n_tr, 'k': k_tr,
            'mu_a': mu_a_tr, 'mu_s_prime': mu_sp_tr,
            'd_mm': d_tr, 'd_n': d_tr_n,
            'R': R_tr, 'T': T_tr, 'A': A_tr,
            'has_mu_a': has_mu_tr, 'data_type': type_tr,
        },
        'val': {
            'lam': lam_va, 'lam_n': lam_va_n,
            'n': n_va, 'k': k_va,
            'mu_a': mu_a_va, 'mu_s_prime': mu_sp_va,
            'd_mm': d_va, 'd_n': d_va_n,
            'R': R_va, 'T': T_va, 'A': A_va,
            'has_mu_a': has_mu_va, 'data_type': type_va,
        },
        'scalers': {
            'lam_min': lam_min, 'lam_max': lam_max,
            'd_min': d_min,     'd_max': d_max,
        },
        'folders_tr': [r['folder'] for r in rows_tr],
        'folders_va': [r['folder'] for r in rows_va],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Model Architecture
# ─────────────────────────────────────────────────────────────────────────────

class LearnableDiffusionEmbedding(nn.Module):
    """
    Small MLP that learns mu_eff(lambda) for experimental samples.

    mu_eff is the photon-diffusion effective attenuation coefficient:
        mu_eff = sqrt(3 * mu_a * (mu_a + mu_s'))

    For experimental data where mu_a and mu_s' are unknown, this network
    infers mu_eff directly from normalised wavelength via a Softplus output
    to enforce the physical constraint mu_eff > 0.
    """
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, 1), nn.Softplus(),
        )

    def forward(self, lam_normalized: torch.Tensor) -> torch.Tensor:
        return self.net(lam_normalized)


class HybridSurrogateNet(nn.Module):
    """
    Hybrid surrogate network combining MC simulations with experimental data.

    Architecture
    ------------
    - LearnableDiffusionEmbedding: infers mu_eff(lambda) for experimental samples
    - Main MLP: maps [lambda, d, n, k, mu_a, mu_eff] → [R, T, A]
    - Softmax output enforces energy conservation: R + T + A = 1

    For MC samples, mu_eff is computed analytically from known mu_a and mu_s'.
    For experimental samples, mu_eff comes from the embedding network.
    The ``has_mu_a`` flag (0 or 1) selects the appropriate pathway.
    """
    def __init__(self, in_dim: int = 6, hidden: int = 192,
                 depth: int = 3, dropout: float = 0.1):
        super().__init__()
        self.diffusion_net = LearnableDiffusionEmbedding(hidden=64)

        layers = [nn.Linear(in_dim, hidden), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden, 3))
        self.net     = nn.Sequential(*layers)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, lam_n, d_n, n, k, mu_a, mu_s_prime, has_mu_a):
        mu_eff_learned = self.diffusion_net(lam_n.unsqueeze(-1)).squeeze(-1)
        mu_eff_mc      = torch.sqrt(3.0 * mu_a * (mu_a + mu_s_prime) + 1e-8)
        mu_eff_use     = has_mu_a * mu_eff_mc + (1 - has_mu_a) * mu_eff_learned

        X      = torch.stack([lam_n, d_n, n, k, mu_a, mu_eff_use], dim=-1)
        logits = self.net(X)
        return self.softmax(logits), mu_eff_learned

    def predict_with_diffusion_params(self, lam_n, d_n, n, k):
        """Inference for experimental-style data (mu_a unknown)."""
        mu_eff_learned = self.diffusion_net(lam_n.unsqueeze(-1)).squeeze(-1)
        zeros          = torch.zeros_like(mu_eff_learned)
        X      = torch.stack([lam_n, d_n, n, k, zeros, mu_eff_learned], dim=-1)
        logits = self.net(X)
        return self.softmax(logits), mu_eff_learned


# ─────────────────────────────────────────────────────────────────────────────
# Physics Loss
# ─────────────────────────────────────────────────────────────────────────────

def compute_diffusion_loss(T_pred: torch.Tensor,
                           mu_eff: torch.Tensor,
                           d_cm:   torch.Tensor,
                           epsilon: float = 1e-7) -> torch.Tensor:
    """
    Physics loss enforcing Beer-Lambert / photon diffusion law:
        -ln(T) ≈ mu_eff * d

    Applied only to experimental samples where mu_eff is being learned.
    """
    T_safe = torch.clamp(T_pred, epsilon, 1.0 - epsilon)
    return nn.functional.mse_loss(-torch.log(T_safe), mu_eff * d_cm)


def fit_beer_lambert_baseline(wavelengths: np.ndarray,
                               T_measurements: np.ndarray,
                               d_mm: float) -> np.ndarray:
    """
    Direct Beer-Lambert inversion (baseline reference):
        mu_eff = -ln(T) / d
    """
    d_cm = d_mm / 10.0
    return -np.log(np.clip(T_measurements, 1e-7, 1.0)) / d_cm


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 1337):
    """Set all random seeds for reproducibility."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def make_X(d: dict) -> torch.Tensor:
    """Stack normalised input features into a float tensor."""
    return torch.from_numpy(np.column_stack([
        d['lam_n'], d['d_n'], d['n'], d['k'],
        d['mu_a'],  d['mu_s_prime'],
    ])).float()


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_history(history: dict, out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].semilogy(history['train_loss'], label='Train Loss')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss (log scale)')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(history['val_mae'],   label='Val MAE (all)',    linewidth=2)
    axes[1].plot(history['val_mae_T'], label='Val MAE (T only)', linewidth=2)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('MAE')
    axes[1].set_title('Validation Metrics')
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'training_history.png'), dpi=150)
    plt.close()
    print("Saved training history plot")


def evaluate_and_plot(model, val_data: dict, scalers: dict,
                      out_dir: str, device: str):
    model.eval()
    lam      = val_data['lam'] * 1000          # nm
    lam_n    = torch.from_numpy(val_data['lam_n']).float().to(device)
    d_n      = torch.from_numpy(val_data['d_n']).float().to(device)
    n        = torch.from_numpy(val_data['n']).float().to(device)
    k        = torch.from_numpy(val_data['k']).float().to(device)
    mu_a_in  = torch.from_numpy(val_data['mu_a']).float().to(device)
    mu_sp_in = torch.from_numpy(val_data['mu_s_prime']).float().to(device)
    has_mu_a = torch.from_numpy(val_data['has_mu_a']).float().to(device)

    R_true = val_data['R']
    T_true = val_data['T']
    A_true = val_data['A']

    with torch.no_grad():
        RTA_pred, mu_eff_learned = model(
            lam_n, d_n, n, k, mu_a_in, mu_sp_in, has_mu_a)
        RTA_pred       = RTA_pred.cpu().numpy()
        mu_eff_learned = mu_eff_learned.cpu().numpy()

    R_pred, T_pred, A_pred = RTA_pred[:, 0], RTA_pred[:, 1], RTA_pred[:, 2]
    mae_R = np.mean(np.abs(R_pred - R_true))
    mae_T = np.mean(np.abs(T_pred - T_true))
    mae_A = np.mean(np.abs(A_pred - A_true))

    print(f"   Validation Metrics:")
    print(f"   MAE(R) = {mae_R:.5f}")
    print(f"   MAE(T) = {mae_T:.5f}")
    print(f"   MAE(A) = {mae_A:.5f}")

    np.savetxt(
        os.path.join(out_dir, 'val_predictions.csv'),
        np.column_stack([lam, R_true, T_true, A_true, R_pred, T_pred, A_pred]),
        delimiter=',',
        header='wavelength_nm,R_true,T_true,A_true,R_pred,T_pred,A_pred',
        comments='')

    # R, T, A plot
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    for ax, y_t, y_p, label, mae in zip(
            axes,
            [R_true, T_true, A_true],
            [R_pred, T_pred, A_pred],
            ['Reflectance', 'Transmittance', 'Absorbance'],
            [mae_R, mae_T, mae_A]):
        ax.plot(lam, y_t, 'o-', label='True',      markersize=2)
        ax.plot(lam, y_p, 's-', label='Predicted', markersize=2, alpha=0.7)
        ax.set_ylabel(label); ax.set_xlim(450, 800)
        ax.legend(); ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel('Wavelength (nm)')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'validation_RTA.png'), dpi=150)
    plt.close()

    # mu_eff plot for experimental data
    exp_mask = (val_data['has_mu_a'] == 0)
    if exp_mask.sum() > 0:
        lam_exp         = lam[exp_mask]
        mu_eff_exp      = mu_eff_learned[exp_mask]
        d_mm_exp        = val_data['d_mm'][exp_mask][0]
        mu_eff_baseline = fit_beer_lambert_baseline(
            lam_exp, T_true[exp_mask], d_mm_exp)

        np.savetxt(
            os.path.join(out_dir, 'learned_mu_eff.csv'),
            np.column_stack([lam_exp, mu_eff_exp]),
            delimiter=',',
            header='wavelength_nm,mu_eff_cm_inv',
            comments='')
        print("Saved learned_mu_eff.csv")

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(lam, mu_eff_baseline, 'o-', color='black', markersize=3,
                alpha=0.7, label='Beer-Lambert baseline')
        ax.plot(lam, mu_eff_exp,      's-', color='blue',  markersize=3,
                label='Diffusion NN (learned)')
        ax.set_xlabel('Wavelength (nm)'); ax.set_ylabel('mu_eff (cm⁻¹)')
        ax.set_xlim(450, 800); ax.legend(); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'learned_mu_eff.png'), dpi=150)
        plt.close()
        print("Saved learned_mu_eff.png")
        print(f"μ_eff Analysis:")
        print(f"   Learned μ_eff : {mu_eff_exp.min():.3f} – {mu_eff_exp.max():.3f} cm⁻¹")
        print(f"   BL baseline   : {mu_eff_baseline.min():.3f} – "
              f"{mu_eff_baseline.max():.3f} cm⁻¹")


def plot_ensemble_results(data: dict, predictions: dict, out_dir: str):
    """Save individual uncertainty plots for R, T, A, and mu_eff."""
    lam    = data['lam'] * 1000
    T_true = data['T']
    R_true = data['R']
    A_true = data['A']

    specs = [
        ('T', T_true, predictions['T_mean'], predictions['T_std'],
         predictions['T_ci_lower'], predictions['T_ci_upper'],
         'Transmittance', 'blue'),
        ('R', R_true, predictions['R_mean'], predictions['R_std'],
         predictions['R_ci_lower'], predictions['R_ci_upper'],
         'Reflectance', 'green'),
        ('A', A_true, predictions['A_mean'], predictions['A_std'],
         predictions['A_ci_lower'], predictions['A_ci_upper'],
         'Absorbance', 'magenta'),
    ]

    for key, y_true, y_mean, y_std, ci_lo, ci_hi, label, color in specs:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(lam, y_true, 'ko-', label='True',          markersize=4,
                linewidth=2, alpha=0.7)
        ax.plot(lam, y_mean, '-',   label='Ensemble Mean', linewidth=2, color=color)
        ax.fill_between(lam, ci_lo, ci_hi, alpha=0.3, color=color, label='95% CI')
        ax.set_ylabel(label, fontsize=24)
        ax.set_xlabel('Wavelength (nm)', fontsize=24)
        ax.set_xlim(450, 800)
        ax.legend(fontsize=18); ax.grid(True, alpha=0.3)
        plt.tick_params(axis='both', labelsize=20)
        plt.tight_layout()
        base = os.path.join(out_dir, f'ensemble_{key}_uncertainty')
        plt.savefig(f'{base}.png', dpi=600, bbox_inches='tight')
        plt.savefig(f'{base}.eps', format='eps', bbox_inches='tight')
        plt.close()

    # mu_eff
    mu_eff_mean = predictions['mu_eff_mean']
    mu_eff_bl   = fit_beer_lambert_baseline(lam, T_true, data['d_mm_scalar'])

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(lam, mu_eff_bl,   'o-', color='black', markersize=3, alpha=0.7,
            label='Beer-Lambert baseline')
    ax.plot(lam, mu_eff_mean, 's-', color='red',   markersize=3,
            label='Diffusion NN (ensemble mean)')
    ax.fill_between(lam,
                    predictions['mu_eff_ci_lower'],
                    predictions['mu_eff_ci_upper'],
                    color='blue', alpha=0.05, label='95% CI')
    ax.set_xlabel('Wavelength (nm)', fontsize=24)
    ax.set_ylabel('mu_eff (cm⁻¹)', fontsize=24)
    ax.set_xlim(450, 800)
    ax.legend(fontsize=18); ax.grid(True, alpha=0.3)
    plt.tick_params(axis='both', labelsize=20)
    plt.tight_layout()
    base = os.path.join(out_dir, 'ensemble_mu_eff_uncertainty')
    plt.savefig(f'{base}.png', dpi=600, bbox_inches='tight')
    plt.savefig(f'{base}.eps', format='eps', bbox_inches='tight')
    plt.close()

    print("Saved 4 uncertainty plots: T, R, A, mu_eff")


# ─────────────────────────────────────────────────────────────────────────────
# Ensemble Prediction Helper
# ─────────────────────────────────────────────────────────────────────────────

def ensemble_predict(model_paths: list, val_data: dict, device: str = 'cpu') -> dict:
    """
    Run all ensemble models and aggregate predictions.

    Returns a dict with mean, std, and 95% CI for R, T, A, and mu_eff.
    """
    all_RTA, all_mu_eff = [], []

    for i, ckpt_path in enumerate(model_paths):
        ckpt       = torch.load(ckpt_path, map_location=device)
        train_args = ckpt['args']
        model = HybridSurrogateNet(
            in_dim  = 6,
            hidden  = train_args['hidden'],
            depth   = train_args['depth'],
            dropout = train_args['dropout'],
        ).to(device)
        model.load_state_dict(ckpt['model_state'])
        model.eval()

        lam_n_t = torch.from_numpy(val_data['lam_n']).float().to(device)
        d_n_t   = torch.from_numpy(val_data['d_n']).float().to(device)
        n_t     = torch.from_numpy(val_data['n']).float().to(device)
        k_t     = torch.from_numpy(val_data['k']).float().to(device)

        with torch.no_grad():
            RTA_pred, mu_eff_pred = model.predict_with_diffusion_params(
                lam_n_t, d_n_t, n_t, k_t)
        all_RTA.append(RTA_pred.cpu().numpy())
        all_mu_eff.append(mu_eff_pred.cpu().numpy())
        mae_T = np.mean(np.abs(RTA_pred.cpu().numpy()[:, 1] - val_data['T']))
        print(f" model {i+1}/{len(model_paths)} | MAE(T)={mae_T:.5f}")

    all_RTA    = np.stack(all_RTA,    axis=0)   # [M, N, 3]
    all_mu_eff = np.stack(all_mu_eff, axis=0)   # [M, N]

    def ci(arr, axis=0):
        return (np.percentile(arr, 2.5,  axis=axis),
                np.percentile(arr, 97.5, axis=axis))

    R_ci_lo,  R_ci_hi  = ci(all_RTA[:, :, 0])
    T_ci_lo,  T_ci_hi  = ci(all_RTA[:, :, 1])
    A_ci_lo,  A_ci_hi  = ci(all_RTA[:, :, 2])
    mu_ci_lo, mu_ci_hi = ci(all_mu_eff)

    return {
        'R_mean': all_RTA[:, :, 0].mean(0), 'R_std': all_RTA[:, :, 0].std(0),
        'T_mean': all_RTA[:, :, 1].mean(0), 'T_std': all_RTA[:, :, 1].std(0),
        'A_mean': all_RTA[:, :, 2].mean(0), 'A_std': all_RTA[:, :, 2].std(0),
        'R_ci_lower': R_ci_lo, 'R_ci_upper': R_ci_hi,
        'T_ci_lower': T_ci_lo, 'T_ci_upper': T_ci_hi,
        'A_ci_lower': A_ci_lo, 'A_ci_upper': A_ci_hi,
        'mu_eff_mean': all_mu_eff.mean(0), 'mu_eff_std': all_mu_eff.std(0),
        'mu_eff_ci_lower': mu_ci_lo, 'mu_eff_ci_upper': mu_ci_hi,
        'n_models': len(model_paths),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def _train_one(args):
    """Core single-model training. Returns (model, val_data, scalers, history)."""
    set_seed(args.seed)

    dataset    = build_dataset(
        mc_data_dir   = args.mc_data,
        exp_data_dir  = args.exp_data,
        unseen_folder = args.unseen_folder,
        renorm        = not args.no_renorm,
        unseen_is_exp = args.unseen_is_exp,
    )
    train_data = dataset['train']
    val_data   = dataset['val']
    scalers    = dataset['scalers']

    X_tr = make_X(train_data)
    X_va = make_X(val_data)
    Y_tr = torch.from_numpy(np.column_stack(
        [train_data['R'], train_data['T'], train_data['A']])).float()
    Y_va = torch.from_numpy(np.column_stack(
        [val_data['R'],   val_data['T'],   val_data['A']])).float()
    has_mu_tr = torch.from_numpy(train_data['has_mu_a']).float()
    has_mu_va = torch.from_numpy(val_data['has_mu_a']).float()
    d_mm_tr   = torch.from_numpy(train_data['d_mm']).float()

    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    print(f"Using device: {device}")

    model = HybridSurrogateNet(
        in_dim=6, hidden=args.hidden, depth=args.depth, dropout=args.dropout
    ).to(device)
    print(f" Model: {sum(p.numel() for p in model.parameters())} parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    loader = DataLoader(
        TensorDataset(X_tr, Y_tr, has_mu_tr, d_mm_tr),
        batch_size=args.batch, shuffle=True, drop_last=True,
    )

    X_va_d      = X_va.to(device)
    Y_va_d      = Y_va.to(device)
    has_mu_va_d = has_mu_va.to(device)

    best_val_mae     = float('inf')
    best_epoch       = 0
    patience_counter = 0
    lambda_eff       = 0.0
    history = {
        'train_loss': [], 'val_mae': [],
        'val_mae_T': [], 'val_mae_R': [], 'val_mae_A': [],
    }

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Training up to {args.epochs} epochs | "
          f"λ_diff={args.lambda_bl} | patience={args.patience} | seed={args.seed}")

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = epoch_data = epoch_diff = 0.0

        for X_b, Y_b, has_mu_b, d_mm_b in loader:
            X_b      = X_b.to(device)
            Y_b      = Y_b.to(device)
            has_mu_b = has_mu_b.to(device)
            d_mm_b   = d_mm_b.to(device)

            optimizer.zero_grad()
            RTA_pred, mu_eff_learned = model(
                X_b[:, 0], X_b[:, 1], X_b[:, 2],
                X_b[:, 3], X_b[:, 4], X_b[:, 5],
                has_mu_b,
            )

            data_loss = (
                args.w_R * nn.functional.mse_loss(RTA_pred[:, 0], Y_b[:, 0]) +
                args.w_T * nn.functional.mse_loss(RTA_pred[:, 1], Y_b[:, 1]) +
                args.w_A * nn.functional.mse_loss(RTA_pred[:, 2], Y_b[:, 2])
            )

            exp_mask  = (has_mu_b == 0)
            diff_loss = compute_diffusion_loss(
                RTA_pred[exp_mask, 1],
                mu_eff_learned[exp_mask],
                d_mm_b[exp_mask] / 10.0,
            ) if exp_mask.sum() > 0 else torch.tensor(0.0, device=device)

            lambda_eff = args.lambda_bl * min(1.0, epoch / 300.0)
            loss       = data_loss + lambda_eff * diff_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_data += data_loss.item()
            epoch_diff += diff_loss.item()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            RTA_va, _ = model(
                X_va_d[:, 0], X_va_d[:, 1], X_va_d[:, 2],
                X_va_d[:, 3], X_va_d[:, 4], X_va_d[:, 5],
                has_mu_va_d,
            )
            val_mae   = torch.mean(torch.abs(RTA_va - Y_va_d)).item()
            val_mae_R = torch.mean(torch.abs(RTA_va[:, 0] - Y_va_d[:, 0])).item()
            val_mae_T = torch.mean(torch.abs(RTA_va[:, 1] - Y_va_d[:, 1])).item()
            val_mae_A = torch.mean(torch.abs(RTA_va[:, 2] - Y_va_d[:, 2])).item()

        history['train_loss'].append(epoch_loss / len(loader))
        history['val_mae'].append(val_mae)
        history['val_mae_R'].append(val_mae_R)
        history['val_mae_T'].append(val_mae_T)
        history['val_mae_A'].append(val_mae_A)

        if val_mae_T < best_val_mae - args.min_delta:
            best_val_mae     = val_mae_T
            best_epoch       = epoch
            patience_counter = 0
            torch.save({
                'epoch':          epoch,
                'model_state':    model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scalers':        scalers,
                'args':           vars(args),
                'best_val_mae_T': best_val_mae,
                'history':        history,
            }, os.path.join(args.out_dir, 'best_model.pth'))
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            print(f"\n  Early stopping at epoch {epoch} | "
                  f"Best MAE(T)={best_val_mae:.5f} at epoch {best_epoch}")
            break

        if epoch % 50 == 0 or epoch == args.epochs - 1:
            n_b = len(loader)
            print(f"Epoch {epoch:4d}/{args.epochs} | "
                  f"Loss: {epoch_loss/n_b:.6f} "
                  f"(Data: {epoch_data/n_b:.5f}, Diff: {epoch_diff/n_b:.5f}) | "
                  f"λ_eff: {lambda_eff:.4f} | "
                  f"Val MAE: {val_mae:.5f} (T: {val_mae_T:.5f}) | "
                  f"Best T: {best_val_mae:.5f} | "
                  f"Patience: {patience_counter}/{args.patience}")

    print(f"\n Best val MAE(T): {best_val_mae:.5f} at epoch {best_epoch}")
    print(f"   Saved → {args.out_dir}/best_model.pth")
    return model, val_data, scalers, history


def train(args):
    model, val_data, scalers, history = _train_one(args)
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    plot_training_history(history, args.out_dir)
    evaluate_and_plot(model, val_data, scalers, args.out_dir, device)


def train_ensemble(args):
    """Train M independent models with fixed seeds for uncertainty quantification."""
    seeds = [42, 100, 200, 300, 400, 500, 600, 700, 800, 900]
    n     = min(args.ensemble, len(seeds))

    ensemble_dir     = os.path.join(args.out_dir, 'ensemble')
    os.makedirs(ensemble_dir, exist_ok=True)
    original_out_dir = args.out_dir
    model_paths      = []

    for i in range(n):
        print(f"\n{'='*60}")
        print(f"  Training Ensemble Model {i+1}/{n}  (seed={seeds[i]})")
        print(f"{'='*60}")
        args.seed    = seeds[i]
        args.out_dir = os.path.join(ensemble_dir, f'model_{i}_seed{seeds[i]}')
        os.makedirs(args.out_dir, exist_ok=True)
        train(args)
        model_paths.append(os.path.join(args.out_dir, 'best_model.pth'))

    args.seed    = seeds[0]
    args.out_dir = original_out_dir

    info = {
        'n_models':    n,
        'model_paths': model_paths,
        'seeds_used':  seeds[:n],
    }
    with open(os.path.join(ensemble_dir, 'ensemble_info.json'), 'w') as f:
        json.dump(info, f, indent=2)

    print(f"\n Ensemble training complete ({n} models)")
    print(f"   Results in : {ensemble_dir}")
    print(f"   Seeds used : {seeds[:n]}")
    return model_paths


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def _load_folder_data(folder: str, scalers: dict) -> dict:
    """Load and normalise a data folder for inference."""
    lam_abs, R_tot, T_tot, A = load_abs_spectrum(folder)
    d_mm     = parse_d_mm(folder)
    opt_data = load_optical_properties(folder)

    if opt_data is not None:
        lam_opt  = opt_data[0]
        R        = interp_on(lam_abs, R_tot, lam_opt)
        T        = interp_on(lam_abs, T_tot, lam_opt)
        A_interp = interp_on(lam_abs, A,     lam_opt)
    else:
        lam_opt  = lam_abs
        R, T, A_interp = R_tot, T_tot, A

    nk_data = load_nk_core(folder)
    if nk_data is not None:
        lam_nk, n_core, k_core = nk_data
        n = interp_on(lam_nk, n_core, lam_opt)
        k = interp_on(lam_nk, k_core, lam_opt)
    else:
        n = np.ones_like(lam_opt) * 1.5
        k = np.zeros_like(lam_opt)

    S = R + T + A_interp
    S = np.where(S > 1e-9, S, 1.0)
    R, T, A_interp = R / S, T / S, A_interp / S

    lam_n = ((lam_opt - scalers['lam_min']) /
             (scalers['lam_max'] - scalers['lam_min'] + 1e-12))
    d_n   = ((d_mm - scalers['d_min']) /
             (scalers['d_max'] - scalers['d_min'] + 1e-12))

    if lam_n.min() < 0.0 or lam_n.max() > 1.0:
        print(f"  Wavelength extrapolation detected: "
              f"lam_n range [{lam_n.min():.3f}, {lam_n.max():.3f}]")
    lam_n = np.clip(lam_n, 0.0, 1.0)

    return {
        'lam': lam_opt, 'd_mm_scalar': d_mm,
        'lam_n': lam_n,
        'd_n':   np.full_like(lam_n, d_n),
        'n': n, 'k': k,
        'R': R, 'T': T, 'A': A_interp,
    }


def infer(args):
    set_seed(args.seed)
    ckpt       = torch.load(args.ckpt, map_location='cpu')
    scalers    = ckpt['scalers']
    train_args = ckpt['args']

    model = HybridSurrogateNet(
        in_dim=6, hidden=train_args['hidden'],
        depth=train_args['depth'], dropout=train_args['dropout'],
    )
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    print(f"\n Loading: {args.folder}")
    data = _load_folder_data(args.folder, scalers)

    with torch.no_grad():
        RTA_pred, mu_eff_pred = model.predict_with_diffusion_params(
            torch.from_numpy(data['lam_n']).float(),
            torch.from_numpy(data['d_n']).float(),
            torch.from_numpy(data['n']).float(),
            torch.from_numpy(data['k']).float(),
        )
        RTA_pred    = RTA_pred.numpy()
        mu_eff_pred = mu_eff_pred.numpy()

    R_pred, T_pred, A_pred = RTA_pred[:, 0], RTA_pred[:, 1], RTA_pred[:, 2]
    lam_nm = data['lam'] * 1000
    R, T, A_interp = data['R'], data['T'], data['A']
    d_mm   = data['d_mm_scalar']
    mae_T  = np.mean(np.abs(T_pred - T))
    print(f"   MAE(T) = {mae_T:.5f}")

    out_dir = args.out_dir or os.path.dirname(args.ckpt)
    os.makedirs(out_dir, exist_ok=True)

    out_csv = os.path.join(out_dir,
                           f'{os.path.basename(args.folder)}_predictions.csv')
    np.savetxt(
        out_csv,
        np.column_stack([lam_nm, R, T, A_interp,
                         R_pred, T_pred, A_pred, mu_eff_pred]),
        delimiter=',',
        header='wavelength_nm,R_true,T_true,A_true,'
               'R_pred,T_pred,A_pred,mu_eff_learned',
        comments='')
    print(f" Saved: {out_csv}")

    mu_eff_bl = fit_beer_lambert_baseline(lam_nm, T, d_mm)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(lam_nm, T,      'o-', label='True',      markersize=3)
    axes[0, 0].plot(lam_nm, T_pred, 's-', label='Predicted', markersize=3, alpha=0.7)
    axes[0, 0].set_title(f'Transmittance | MAE={mae_T:.5f}')
    axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(lam_nm, R,      'o-', label='True',      markersize=3)
    axes[0, 1].plot(lam_nm, R_pred, 's-', label='Predicted', markersize=3, alpha=0.7)
    axes[0, 1].set_title('Reflectance')
    axes[0, 1].legend(); axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(lam_nm, A_interp, 'o-', label='True',      markersize=3)
    axes[1, 0].plot(lam_nm, A_pred,   's-', label='Predicted', markersize=3, alpha=0.7)
    axes[1, 0].set_title('Absorbance')
    axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(lam_nm, mu_eff_bl,   'o-', color='orange',  markersize=3,
                    alpha=0.7, label='Beer-Lambert baseline')
    axes[1, 1].plot(lam_nm, mu_eff_pred, 's-', color='crimson', markersize=3,
                    label='Diffusion NN')
    axes[1, 1].set_title('mu_eff(λ)'); axes[1, 1].set_ylabel('cm⁻¹')
    axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.3)

    for ax in axes.flat:
        ax.set_xlabel('Wavelength (nm)'); ax.set_xlim(450, 800)
    plt.suptitle(f'{os.path.basename(args.folder)} | d = {d_mm:.2f} mm')
    plt.tight_layout()
    out_png = os.path.join(out_dir,
                           f'{os.path.basename(args.folder)}_plot.png')
    plt.savefig(out_png, dpi=150); plt.close()
    print(f" Saved: {out_png}")


def _run_ensemble_on_folder(model_paths, folder, scalers,
                             out_dir, device, n_models_label=None):
    """Shared logic for infer_ensemble and infer_seeds."""
    data = _load_folder_data(folder, scalers)
    n    = n_models_label or len(model_paths)

    print(f"\n Running ensemble inference with M={n} models")
    predictions = ensemble_predict(model_paths, data, device=device)

    mae_T = np.mean(np.abs(predictions['T_mean'] - data['T']))
    mae_R = np.mean(np.abs(predictions['R_mean'] - data['R']))
    mae_A = np.mean(np.abs(predictions['A_mean'] - data['A']))
    print(f"\n Ensemble Metrics (M={n}):")
    print(f"   MAE(R) = {mae_R:.5f}")
    print(f"   MAE(T) = {mae_T:.5f}")
    print(f"   MAE(A) = {mae_A:.5f}")
    print(f"   Mean σ(T)      = {predictions['T_std'].mean():.5f}")
    print(f"   Mean σ(μ_eff)  = {predictions['mu_eff_std'].mean():.5f}")
    print(f"   μ_eff range    : {predictions['mu_eff_mean'].min():.3f} – "
          f"{predictions['mu_eff_mean'].max():.3f} cm⁻¹")

    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(folder)

    np.savetxt(
        os.path.join(out_dir, f'{base}_ensemble_predictions.csv'),
        np.column_stack([
            data['lam'],
            data['R'], data['T'], data['A'],
            predictions['R_mean'], predictions['T_mean'], predictions['A_mean'],
            predictions['R_std'],  predictions['T_std'],  predictions['A_std'],
            predictions['mu_eff_mean'], predictions['mu_eff_std'],
        ]),
        delimiter=',',
        header=('wavelength_nm,R_true,T_true,A_true,'
                'R_mean,T_mean,A_mean,R_std,T_std,A_std,'
                'mu_eff_mean,mu_eff_std'),
        comments='')

    np.savetxt(
        os.path.join(out_dir, f'{base}_mu_eff_ensemble.csv'),
        np.column_stack([
            data['lam'],
            predictions['mu_eff_mean'], predictions['mu_eff_std'],
            predictions['mu_eff_ci_lower'], predictions['mu_eff_ci_upper'],
        ]),
        delimiter=',',
        header='wavelength_nm,mu_eff_mean,mu_eff_std,'
               'mu_eff_ci_lower,mu_eff_ci_upper',
        comments='')
    print("Saved ensemble CSVs")

    plot_ensemble_results(data, predictions, out_dir)


def infer_ensemble(args):
    """Ensemble inference using a model trained with --ensemble flag."""
    set_seed(args.seed)
    ensemble_dir = os.path.join(args.ensemble_dir, 'ensemble')
    info_path    = os.path.join(ensemble_dir, 'ensemble_info.json')
    if not os.path.exists(info_path):
        raise FileNotFoundError(
            f"ensemble_info.json not found in: {ensemble_dir}\n"
            f"  Run training with --ensemble N first.")

    with open(info_path) as f:
        info = json.load(f)

    model_paths = [p for p in info['model_paths'] if os.path.exists(p)]
    missing     = len(info['model_paths']) - len(model_paths)
    if missing:
        print(f" {missing} checkpoint(s) missing, using {len(model_paths)} models")
    if not model_paths:
        raise RuntimeError("No valid checkpoints found!")

    ckpt    = torch.load(model_paths[0], map_location='cpu')
    scalers = ckpt['scalers']
    device  = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    out_dir = args.out_dir or ensemble_dir

    _run_ensemble_on_folder(model_paths, args.folder, scalers, out_dir, device,
                            n_models_label=info['n_models'])


def infer_seeds(args):
    """Ensemble inference from separate seed directories."""
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'

    valid_paths = []
    for ckpt_dir in args.ckpt_dirs:
        p = os.path.join(ckpt_dir, 'best_model.pth')
        if os.path.exists(p):
            valid_paths.append(p)
        else:
            print(f" Skipping {ckpt_dir} — best_model.pth not found")
    if not valid_paths:
        raise RuntimeError("No valid checkpoints found!")
    print(f"   Using M={len(valid_paths)} models")

    ckpt    = torch.load(valid_paths[0], map_location='cpu')
    scalers = ckpt['scalers']
    out_dir = args.out_dir or './ensemble_results'

    _run_ensemble_on_folder(valid_paths, args.folder, scalers, out_dir, device)


def analyze_ensemble_size(args):
    """Analyze how prediction accuracy and uncertainty change with ensemble size M."""
    set_seed(args.seed)
    ensemble_dir = os.path.join(args.ensemble_dir, 'ensemble')
    with open(os.path.join(ensemble_dir, 'ensemble_info.json')) as f:
        info = json.load(f)

    all_paths = [p for p in info['model_paths'] if os.path.exists(p)]
    ckpt      = torch.load(all_paths[0], map_location='cpu')
    scalers   = ckpt['scalers']
    device    = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    out_dir   = args.out_dir or ensemble_dir
    os.makedirs(out_dir, exist_ok=True)

    data    = _load_folder_data(args.folder, scalers)
    results = []

    for M in range(1, len(all_paths) + 1):
        print(f"  M={M:2d}...", end='', flush=True)
        preds = ensemble_predict(all_paths[:M], data, device=device)
        mae_T = np.mean(np.abs(preds['T_mean'] - data['T']))
        mae_R = np.mean(np.abs(preds['R_mean'] - data['R']))
        mae_A = np.mean(np.abs(preds['A_mean'] - data['A']))
        results.append({
            'M':          M,
            'MAE_R':      mae_R,
            'MAE_T':      mae_T,
            'MAE_A':      mae_A,
            'std_R':      preds['R_std'].mean(),
            'std_T':      preds['T_std'].mean(),
            'std_A':      preds['A_std'].mean(),
            'std_mu_eff': preds['mu_eff_std'].mean(),
        })
        print(f" MAE(T)={mae_T:.5f}  σ(T)={preds['T_std'].mean():.5f}")

    with open(os.path.join(out_dir, 'ensemble_size_results.csv'), 'w',
              newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader(); writer.writerows(results)

    M_vals = [r['M']     for r in results]
    mae_Rs = [r['MAE_R'] for r in results]
    mae_Ts = [r['MAE_T'] for r in results]
    mae_As = [r['MAE_A'] for r in results]
    std_Rs = [r['std_R'] for r in results]
    std_Ts = [r['std_T'] for r in results]
    std_As = [r['std_A'] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(M_vals, mae_Rs, 's-', color='green',   linewidth=2,
                 markersize=8, label='MAE(R)')
    axes[0].plot(M_vals, mae_Ts, 'o-', color='blue',    linewidth=2,
                 markersize=8, label='MAE(T)')
    axes[0].plot(M_vals, mae_As, '^-', color='magenta', linewidth=2,
                 markersize=8, label='MAE(A)')
    axes[0].set_xlabel('Ensemble Size M', fontsize=24)
    axes[0].set_ylabel('Mean Absolute Error', fontsize=20)
    axes[0].set_xticks(range(1, len(M_vals) + 1))
    axes[0].tick_params(axis='both', labelsize=20)
    axes[0].legend(fontsize=18); axes[0].grid(True, alpha=0.3)

    axes[1].plot(M_vals, std_Rs, 's-', color='green',   linewidth=2,
                 markersize=8, label='σ(R)')
    axes[1].plot(M_vals, std_Ts, 'o-', color='blue',    linewidth=2,
                 markersize=8, label='σ(T)')
    axes[1].plot(M_vals, std_As, '^-', color='magenta', linewidth=2,
                 markersize=8, label='σ(A)')
    axes[1].set_xlabel('Ensemble Size M', fontsize=24)
    axes[1].set_ylabel('Mean Uncertainty', fontsize=20)
    axes[1].set_xticks(range(1, len(M_vals) + 1))
    axes[1].tick_params(axis='both', labelsize=20)
    axes[1].legend(fontsize=18); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    base = os.path.join(out_dir, 'ensemble_size_analysis')
    plt.savefig(f'{base}.png', dpi=600, bbox_inches='tight')
    plt.savefig(f'{base}.eps', format='eps', bbox_inches='tight')
    plt.close()
    print(f"Saved ensemble_size_analysis.png / .eps")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Physics-Guided MC Surrogate for Optical Property Inference',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest='command', required=True)

    # ── train ──────────────────────────────────────────────────────────────
    tp = sub.add_parser('train',
                        help='Train single or ensemble model',
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    tp.add_argument('--mc_data',       default=None,
                    help='Root dir of MC simulation data (contains Thickp_* subdirs)')
    tp.add_argument('--exp_data',      default=None,
                    help='Root dir of experimental data')
    tp.add_argument('--unseen_folder', required=True,
                    help='Held-out validation thickness folder')
    tp.add_argument('--unseen_is_exp', action='store_true',
                    help='Treat the unseen folder as experimental (no optConst0.dat)')
    tp.add_argument('--no_renorm',     action='store_true',
                    help='Disable R+T+A renormalisation')
    tp.add_argument('--hidden',   type=int,   default=192,
                    help='Hidden units per layer')
    tp.add_argument('--depth',    type=int,   default=3,
                    help='Number of hidden layers')
    tp.add_argument('--dropout',  type=float, default=0.1)
    tp.add_argument('--epochs',   type=int,   default=2000)
    tp.add_argument('--batch',    type=int,   default=2048)
    tp.add_argument('--lr',       type=float, default=1e-4)
    tp.add_argument('--wd',       type=float, default=1e-5,
                    help='AdamW weight decay')
    tp.add_argument('--patience', type=int,   default=200,
                    help='Early-stopping patience (epochs)')
    tp.add_argument('--min_delta',type=float, default=1e-5,
                    help='Minimum improvement to reset patience')
    tp.add_argument('--w_R',      type=float, default=2.0,
                    help='Loss weight for reflectance')
    tp.add_argument('--w_T',      type=float, default=2.0,
                    help='Loss weight for transmittance')
    tp.add_argument('--w_A',      type=float, default=2.0,
                    help='Loss weight for absorbance')
    tp.add_argument('--lambda_bl',type=float, default=0.15,
                    help='Photon diffusion physics loss weight')
    tp.add_argument('--ensemble', type=int,   default=0,
                    help='Number of ensemble models (0 = single model)')
    tp.add_argument('--seed',     type=int,   default=1337)
    tp.add_argument('--cpu',      action='store_true',
                    help='Force CPU even if GPU is available')
    tp.add_argument('--out_dir',  default='./runs',
                    help='Output directory for checkpoints and plots')

    # ── infer ──────────────────────────────────────────────────────────────
    ip = sub.add_parser('infer',
                        help='Single-model inference',
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ip.add_argument('--ckpt',    required=True,
                    help='Path to best_model.pth checkpoint')
    ip.add_argument('--folder',  required=True,
                    help='Data folder to run inference on')
    ip.add_argument('--seed',    type=int,  default=1337)
    ip.add_argument('--out_dir', default=None)
    ip.add_argument('--cpu',     action='store_true')

    # ── infer_ensemble ─────────────────────────────────────────────────────
    ep = sub.add_parser('infer_ensemble',
                        help='Ensemble inference (from --ensemble training)',
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ep.add_argument('--ensemble_dir', required=True,
                    help='Output dir used during training (contains ensemble/ subdir)')
    ep.add_argument('--folder',       required=True)
    ep.add_argument('--seed',    type=int,  default=1337)
    ep.add_argument('--out_dir', default=None)
    ep.add_argument('--cpu',     action='store_true')

    # ── infer_seeds ────────────────────────────────────────────────────────
    sp = sub.add_parser('infer_seeds',
                        help='Ensemble inference from separate seed directories',
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sp.add_argument('--ckpt_dirs', nargs='+', required=True,
                    help='List of run dirs each containing best_model.pth')
    sp.add_argument('--folder',    required=True)
    sp.add_argument('--seed',    type=int,  default=1337)
    sp.add_argument('--out_dir', default='./ensemble_results')
    sp.add_argument('--cpu',     action='store_true')

    # ── analyze_ensemble_size ──────────────────────────────────────────────
    ap = sub.add_parser('analyze_ensemble_size',
                        help='Analyze prediction accuracy vs. ensemble size M',
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--ensemble_dir', required=True)
    ap.add_argument('--folder',       required=True)
    ap.add_argument('--seed',    type=int,  default=1337)
    ap.add_argument('--out_dir', default=None)
    ap.add_argument('--cpu',     action='store_true')

    args = parser.parse_args()

    if args.command == 'train':
        if args.ensemble > 0:
            train_ensemble(args)
        else:
            train(args)
    elif args.command == 'infer':
        infer(args)
    elif args.command == 'infer_ensemble':
        infer_ensemble(args)
    elif args.command == 'infer_seeds':
        infer_seeds(args)
    elif args.command == 'analyze_ensemble_size':
        analyze_ensemble_size(args)


if __name__ == '__main__':
    main()

