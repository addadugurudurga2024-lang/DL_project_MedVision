"""
MedVision AI - Phase 3: Reproducibility & Deterministic Seed Utilities
Location: ml/utils/reproducibility.py

Enforces deterministic random number generation across Python, NumPy, and PyTorch.
"""

import os
import random
import numpy as np
import torch

def set_seed(seed: int = 42, deterministic_algorithms: bool = False) -> dict:
    """
    Sets random seeds across Python, NumPy, and PyTorch CPU generators.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # In PyTorch on CPU, some operations do not have deterministic CPU implementations.
    # We enable it only if explicitly requested, otherwise warn and fall back.
    if deterministic_algorithms:
        try:
            torch.use_deterministic_algorithms(True)
            det_status = "enforced"
        except Exception as e:
            det_status = f"partial (fallback: {e})"
    else:
        det_status = "standard_seeded"

    return {
        "random_seed": seed,
        "deterministic_algorithms": det_status,
        "python_hash_seed": os.environ.get("PYTHONHASHSEED")
    }

def seed_worker(worker_id: int):
    """
    DataLoader worker initialization function to guarantee deterministic worker data loading.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

if __name__ == "__main__":
    info = set_seed(42)
    print("Reproducibility configuration:", info)

