"""Device + RNG utilities."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def get_device(prefer_mps: bool = True) -> torch.device:
    if prefer_mps and torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def eigh_safe(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric eigendecomposition routed through CPU (MPS is flaky on 3x3)."""
    src_device = mat.device
    mat_cpu = mat.detach().to("cpu")
    eigvals, eigvecs = torch.linalg.eigh(mat_cpu)
    return eigvals.to(src_device), eigvecs.to(src_device)


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
