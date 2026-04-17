"""Device + RNG utilities.

Small helpers shared across the project:
  - get_device(): MPS > CUDA > CPU, with a toggle to disable MPS.
  - eigh_safe(): route torch.linalg.eigh through CPU because MPS has gaps on
    small batched 3x3 symmetric matrices as of PyTorch 2.5. Detached because
    Frame Averaging doesn't backprop through the eigendecomp.
  - seed_everything(): pin all RNGs for reproducibility.
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def get_device(prefer_mps: bool = True) -> torch.device:
    """Return best available device. Order: MPS (if prefer_mps) > CUDA > CPU."""
    if prefer_mps and torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def eigh_safe(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric eigendecomposition that works on MPS.

    torch.linalg.eigh currently has unreliable coverage for small batched 3x3
    symmetric matrices on MPS. We route everything through CPU and detach
    because we do not backprop through the eigendecomposition (Frame Averaging
    treats the LRF construction as a non-differentiable preprocessing step;
    see Puny et al. 2022).

    Args:
        mat: (..., n, n) symmetric tensor.

    Returns:
        eigvals: (..., n) ascending.
        eigvecs: (..., n, n) columns are eigenvectors.
    """
    src_device = mat.device
    mat_cpu = mat.detach().to("cpu")
    eigvals, eigvecs = torch.linalg.eigh(mat_cpu)
    return eigvals.to(src_device), eigvecs.to(src_device)


def seed_everything(seed: int) -> None:
    """Seed python, numpy, and torch (CPU/CUDA/MPS)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
