"""
MedVision AI - Phase 2: Objective 6 - PyTorch DataLoader Implementation
Location: ml/data/dataloader.py

Implements CPU-optimized, memory-safe PyTorch DataLoaders for MedVision AI:
1. Configurable batch size (default: 8 for CPU operations).
2. Windows multiprocessing safeguards (num_workers=0 by default).
3. Configurable pin_memory (False for CPU execution).
4. Deterministic non-shuffled validation and test loaders.
5. Optional custom sampler integration for multi-label imbalance handling.
"""

from pathlib import Path
from typing import Optional, Dict, Tuple, List, Union
import torch
from torch.utils.data import DataLoader, Sampler

try:
    from ml.data.chest_xray_dataset import ChestXRayDataset, create_dataset
except ImportError:
    from chest_xray_dataset import ChestXRayDataset, create_dataset

def build_dataloader(
    dataset: ChestXRayDataset,
    batch_size: int = 8,
    shuffle: bool = False,
    sampler: Optional[Sampler] = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False
) -> DataLoader:
    """
    Constructs a robust PyTorch DataLoader instance.
    Note: If a custom sampler is provided, shuffle must be False.
    """
    if sampler is not None and shuffle:
        # PyTorch restriction: sampler and shuffle are mutually exclusive
        shuffle = False

    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last
    )

def build_all_dataloaders(
    train_csv: Union[str, Path],
    val_csv: Union[str, Path],
    test_csv: Union[str, Path],
    images_dir: Optional[Union[str, Path]] = None,
    batch_size: int = 8,
    img_size: int = 224,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
    train_sampler: Optional[Sampler] = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    return_metadata: bool = False
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Constructs train, validation, and test DataLoaders concurrently with verified configs.
    """
    train_dataset = create_dataset(
        split="train",
        split_csv_path=train_csv,
        images_dir=images_dir,
        img_size=img_size,
        mean=mean,
        std=std,
        return_metadata=return_metadata
    )

    val_dataset = create_dataset(
        split="validation",
        split_csv_path=val_csv,
        images_dir=images_dir,
        img_size=img_size,
        mean=mean,
        std=std,
        return_metadata=return_metadata
    )

    test_dataset = create_dataset(
        split="test",
        split_csv_path=test_csv,
        images_dir=images_dir,
        img_size=img_size,
        mean=mean,
        std=std,
        return_metadata=return_metadata
    )

    train_loader = build_dataloader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )

    val_loader = build_dataloader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=None,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )

    test_loader = build_dataloader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=None,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )

    return train_loader, val_loader, test_loader
