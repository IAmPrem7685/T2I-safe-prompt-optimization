"""Random seed and device resolution utilities."""

from __future__ import annotations

import os
import random


def set_seed(seed: int) -> None:
    """Fix seeds across Python, NumPy, and PyTorch (when installed)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_device(preferred: str = "auto") -> str:
    """Select CUDA, MPS, or CPU cleanly."""
    if preferred != "auto":
        return preferred
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"
