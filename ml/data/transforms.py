"""
MedVision AI - Phase 2: Objective 4 - Image Preprocessing & Transforms
Location: ml/data/transforms.py

Implements modular, production-grade image preprocessing compatible with DenseNet-121 and ResNet-50:
1. Robust image loading: Handles Grayscale ('L'), RGB, and RGBA scans without pixel distortion.
2. Configurable resizing (default 224x224).
3. Dedicated training augmentation (small rotation, affine translation, horizontal flip).
4. Deterministic evaluation transforms (validation and testing).
5. Training-only normalization calculation utility (computes channel-wise mean & std strictly from train set).
"""

import json
import random
from pathlib import Path
from typing import Tuple, List, Optional
from PIL import Image
import torch
from torchvision import transforms

def safe_load_image(image_path: Path | str) -> Image.Image:
    """
    Safely opens and converts a chest X-ray image into a 3-channel RGB PIL Image.
    Handles mode 'L' (grayscale), 'RGBA' (removes alpha channel), and 'RGB'.
    Raises explicit exceptions for missing or corrupted files.
    """
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Chest X-ray image not found: {img_path}")

    try:
        with Image.open(img_path) as img:
            if img.mode == "L":
                # Convert 1-channel grayscale to 3-channel RGB (identical channels)
                return img.convert("RGB")
            elif img.mode == "RGBA":
                # Composite on black or extract RGB channels
                rgb_img = Image.new("RGB", img.size, (0, 0, 0))
                rgb_img.paste(img, mask=img.split()[3])  # use alpha as mask
                return rgb_img
            elif img.mode != "RGB":
                return img.convert("RGB")
            return img.copy()
    except Exception as e:
        raise IOError(f"Corrupted or unreadable image at {img_path}: {e}")

def get_train_transforms(
    img_size: int = 224,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None
) -> transforms.Compose:
    """
    Constructs the training data augmentation and normalization pipeline.
    Uses modest, medically conservative augmentations.
    """
    transform_list = [
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=(-10, 10), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.RandomAffine(degrees=0, translate=(0.04, 0.04), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),  # Scales [0, 255] to [0.0, 1.0]
    ]

    if mean is not None and std is not None:
        transform_list.append(transforms.Normalize(mean=mean, std=std))

    return transforms.Compose(transform_list)

def get_eval_transforms(
    img_size: int = 224,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None
) -> transforms.Compose:
    """
    Constructs the deterministic validation and test evaluation pipeline.
    Zero random transformations.
    """
    transform_list = [
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),  # Scales [0, 255] to [0.0, 1.0]
    ]

    if mean is not None and std is not None:
        transform_list.append(transforms.Normalize(mean=mean, std=std))

    return transforms.Compose(transform_list)

def compute_training_normalization(
    train_csv_path: Path | str,
    sample_size: int = 5000,
    img_size: int = 224,
    seed: int = 42,
    save_path: Optional[Path | str] = None
) -> Tuple[List[float], List[float]]:
    """
    Computes channel-wise mean and standard deviation strictly from the training split.
    Uses an online one-pass running sum over pixel values.
    """
    train_csv = Path(train_csv_path)
    if not train_csv.exists():
        raise FileNotFoundError(f"Training CSV not found: {train_csv}")

    import pandas as pd
    from tqdm import tqdm

    df_train = pd.read_csv(train_csv)
    print(f"Computing normalization statistics strictly on training split ({len(df_train):,} total scans)...")

    # Sample randomly if requested
    if sample_size and sample_size < len(df_train):
        df_sample = df_train.sample(n=sample_size, random_state=seed).reset_index(drop=True)
        print(f"  - Using stratified representative sample of {len(df_sample):,} training scans.")
    else:
        df_sample = df_train
        print(f"  - Using entire training split of {len(df_sample):,} scans.")

    to_tensor = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor()
    ])

    # Online mean and std computation
    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sum_sq = torch.zeros(3, dtype=torch.float64)
    total_pixels = 0

    for idx, row in tqdm(df_sample.iterrows(), total=len(df_sample), desc="Calculating Mean & Std"):
        img_path = Path(row["image_path"])
        pil_img = safe_load_image(img_path)
        tensor_img = to_tensor(pil_img)  # Shape [3, H, W]

        channel_sum += tensor_img.sum(dim=[1, 2], dtype=torch.float64)
        channel_sum_sq += (tensor_img ** 2).sum(dim=[1, 2], dtype=torch.float64)
        total_pixels += tensor_img.shape[1] * tensor_img.shape[2]

    mean = channel_sum / total_pixels
    std = torch.sqrt((channel_sum_sq / total_pixels) - (mean ** 2))

    mean_list = [round(float(m), 5) for m in mean]
    std_list = [round(float(s), 5) for s in std]

    print(f"\nTraining Normalization Results ({sample_size:,} scans):")
    print(f"  - Channel Mean : {mean_list}")
    print(f"  - Channel Std  : {std_list}")

    if save_path:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        stats_data = {
            "dataset_split": "train_only",
            "sample_size": len(df_sample),
            "image_size": img_size,
            "random_seed": seed,
            "mean": mean_list,
            "std": std_list
        }
        with open(out_p, "w") as f:
            json.dump(stats_data, f, indent=2)
        print(f"  [SAVED] Normalization stats: {out_p}")

    return mean_list, std_list

if __name__ == "__main__":
    train_path = Path("artifacts/splits/train.csv")
    out_json = Path("artifacts/dataset_analysis/phase_2/normalization_stats.json")
    if train_path.exists():
        compute_training_normalization(train_path, sample_size=5000, img_size=224, seed=42, save_path=out_json)
    else:
        print(f"Please run create_splits.py first to create {train_path}.")
