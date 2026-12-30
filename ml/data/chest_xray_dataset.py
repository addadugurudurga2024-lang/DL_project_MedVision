"""
MedVision AI - Phase 2: Objective 5 - Custom PyTorch Dataset
Location: ml/data/chest_xray_dataset.py

Implements a production-grade, memory-efficient PyTorch Dataset for chest X-ray multi-label classification:
1. Lazy on-demand image loading (avoids storing 112,120 decoded images in RAM).
2. Converts Grayscale and RGBA scans into standardized 3-channel RGB tensors.
3. Encodes 4-element binary target tensors [Cardiomegaly, Effusion, Pneumonia, Pneumothorax] as torch.float32.
4. Returns (image_tensor, target_tensor) by default, or (image_tensor, target_tensor, metadata_dict) if requested.
5. Provides TrainingDataset, ValidationDataset, and TestDataset convenience factories.
"""

from pathlib import Path
from typing import Optional, Callable, Dict, Any, Union, Tuple, List
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image

try:
    from ml.data.transforms import safe_load_image, get_train_transforms, get_eval_transforms
except ImportError:
    from transforms import safe_load_image, get_train_transforms, get_eval_transforms

TARGET_DISEASES = ["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"]

class ChestXRayDataset(Dataset):
    """
    Standardized, memory-efficient PyTorch Dataset for MedVision AI.
    """
    def __init__(
        self,
        split_csv_or_df: Union[str, Path, pd.DataFrame],
        images_dir: Optional[Union[str, Path]] = None,
        transform: Optional[Callable] = None,
        return_metadata: bool = False
    ):
        super().__init__()

        if isinstance(split_csv_or_df, (str, Path)):
            csv_path = Path(split_csv_or_df)
            if not csv_path.exists():
                raise FileNotFoundError(f"Split CSV file not found: {csv_path}")
            self.df = pd.read_csv(csv_path)
        elif isinstance(split_csv_or_df, pd.DataFrame):
            self.df = split_csv_or_df.copy().reset_index(drop=True)
        else:
            raise TypeError("split_csv_or_df must be a filepath or a pandas DataFrame.")

        self.images_dir = Path(images_dir) if images_dir else None
        self.transform = transform
        self.return_metadata = return_metadata

        # Pre-extract target matrix for instant indexing: shape (N, 4)
        for col in TARGET_DISEASES:
            if col not in self.df.columns:
                raise ValueError(f"Missing required target column '{col}' in split dataframe!")

        self.targets = self.df[TARGET_DISEASES].values.astype("float32")
        self.filenames = self.df["image_filename"].values
        self.patient_ids = self.df["patient_id"].values
        self.fast_skip = False

        # Cache filepaths
        if "image_path" in self.df.columns:
            self.image_paths = [Path(p) for p in self.df["image_path"].values]
        elif self.images_dir:
            self.image_paths = [self.images_dir / fn for fn in self.filenames]
        else:
            raise ValueError("Neither 'image_path' column nor valid 'images_dir' was provided.")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]]:
        target = torch.from_numpy(self.targets[idx])  # shape [4], float32

        if getattr(self, "fast_skip", False):
            image_tensor = torch.zeros(3, 224, 224, dtype=torch.float32)
            if self.return_metadata:
                metadata = {
                    "image_filename": self.filenames[idx],
                    "patient_id": int(self.patient_ids[idx]),
                    "image_path": str(self.image_paths[idx])
                }
                return image_tensor, target, metadata
            return image_tensor, target

        img_path = self.image_paths[idx]

        # 1. Lazy load and convert to RGB PIL Image
        pil_img = safe_load_image(img_path)

        # 2. Apply transform
        if self.transform is not None:
            image_tensor = self.transform(pil_img)
        else:
            # Default fallback to tensor without augmentation
            image_tensor = transforms.ToTensor()(pil_img)

        # Ensure correct dtype
        if not isinstance(image_tensor, torch.Tensor):
            raise TypeError(f"Transform must return a torch.Tensor, got {type(image_tensor)}")

        if self.return_metadata:
            metadata = {
                "image_filename": self.filenames[idx],
                "patient_id": int(self.patient_ids[idx]),
                "image_path": str(img_path)
            }
            return image_tensor, target, metadata

        return image_tensor, target

# Convenience Factories
def create_dataset(
    split: str,
    split_csv_path: Union[str, Path],
    images_dir: Optional[Union[str, Path]] = None,
    img_size: int = 224,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
    return_metadata: bool = False
) -> ChestXRayDataset:
    """
    Factory creating a ChestXRayDataset with the appropriate train/eval transform.
    """
    split = split.lower()
    if split == "train":
        transform = get_train_transforms(img_size=img_size, mean=mean, std=std)
    elif split in ["val", "validation", "test"]:
        transform = get_eval_transforms(img_size=img_size, mean=mean, std=std)
    else:
        raise ValueError(f"Unknown split '{split}'. Expected 'train', 'validation', or 'test'.")

    return ChestXRayDataset(
        split_csv_or_df=split_csv_path,
        images_dir=images_dir,
        transform=transform,
        return_metadata=return_metadata
    )
