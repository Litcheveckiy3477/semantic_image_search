from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import datasets, transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass(frozen=True)
class SplitIndices:
    train: list[int]
    validation: list[int]
    test: list[int]


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_project_path(project_root: str | Path, path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return Path(project_root) / path


def get_transforms(image_size: int = 224, augment: bool = False) -> transforms.Compose:
    if augment:
        # Aerial imagery is invariant to north-aligned orientation, so rotations
        # are restricted to multiples of 90 degrees. Arbitrary-angle rotations
        # would introduce bilinear-interpolation artifacts and black corners
        # without adding any semantically useful variation.
        rotation_choice = transforms.RandomChoice(
            [
                transforms.RandomRotation((0, 0)),
                transforms.RandomRotation((90, 90)),
                transforms.RandomRotation((180, 180)),
                transforms.RandomRotation((270, 270)),
            ]
        )
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                rotation_choice,
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class PatternNetDataset(datasets.ImageFolder):
    def __init__(self, root: str | Path, image_size: int = 224, augment: bool = False) -> None:
        super().__init__(root=str(root), transform=get_transforms(image_size=image_size, augment=augment))

    @property
    def class_names(self) -> list[str]:
        return list(self.classes)

    @property
    def labels(self) -> list[int]:
        return [int(label) for label in self.targets]


class CsvImageDataset(Dataset):
    """Dataset that loads images from a CSV manifest with relative paths.

    The CSV must contain at least ``relative_path`` and ``label`` columns.
    The absolute image path is reconstructed as ``data_root / relative_path``.
    """

    def __init__(
        self,
        csv_path: str | Path,
        data_root: str | Path,
        transform: transforms.Compose | None = None,
    ) -> None:
        self.df = pd.read_csv(csv_path)
        self.data_root = Path(data_root)
        self.transform = transform
        self.labels: list[int] = self.df["label"].tolist()
        self.class_names: list[str] = sorted(self.df["class_name"].unique().tolist())

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> tuple:
        row = self.df.iloc[index]
        # Normalize Windows backslashes to forward slashes so that CSV files
        # produced on Windows can be consumed on POSIX systems (WSL, Linux, macOS).
        relative = str(row["relative_path"]).replace("\\", "/")
        image_path = self.data_root / relative
        image = Image.open(image_path).convert("RGB")
        label = int(row["label"])
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_image_manifest(data_root: str | Path) -> pd.DataFrame:
    data_root = Path(data_root)
    class_dirs = sorted(path for path in data_root.iterdir() if path.is_dir())
    class_to_label = {class_dir.name: label for label, class_dir in enumerate(class_dirs)}
    rows: list[dict[str, Any]] = []
    for class_dir in class_dirs:
        for image_path in sorted(class_dir.rglob("*")):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append(
                    {
                        "path": str(image_path.resolve()),
                        # Use POSIX-style forward slashes so CSV manifests are
                        # portable across Windows, WSL, Linux, and macOS.
                        "relative_path": image_path.relative_to(data_root).as_posix(),
                        "class_name": class_dir.name,
                        "label": class_to_label[class_dir.name],
                        "file_name": image_path.name,
                        "file_size_bytes": image_path.stat().st_size,
                    }
                )
    return pd.DataFrame(rows)


def inspect_image_metadata(manifest: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row in manifest.itertuples(index=False):
        path = Path(row.path)
        record = {
            "path": row.path,
            "is_valid": True,
            "width": np.nan,
            "height": np.nan,
            "mode": None,
            "error": None,
        }
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                record["width"] = int(image.width)
                record["height"] = int(image.height)
                record["mode"] = image.mode
        except (OSError, UnidentifiedImageError) as error:
            record["is_valid"] = False
            record["error"] = str(error)
        records.append(record)
    metadata = pd.DataFrame(records)
    if not metadata.empty:
        metadata["aspect_ratio"] = metadata["width"] / metadata["height"]
    return metadata


def create_stratified_splits(
    labels: list[int] | np.ndarray,
    validation_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> SplitIndices:
    labels = np.asarray(labels)
    indices = np.arange(len(labels))
    holdout_size = validation_size + test_size

    train_indices, holdout_indices = train_test_split(
        indices,
        test_size=holdout_size,
        random_state=seed,
        stratify=labels,
    )
    relative_test_size = test_size / holdout_size
    validation_indices, test_indices = train_test_split(
        holdout_indices,
        test_size=relative_test_size,
        random_state=seed,
        stratify=labels[holdout_indices],
    )
    return SplitIndices(
        train=train_indices.tolist(),
        validation=validation_indices.tolist(),
        test=test_indices.tolist(),
    )
