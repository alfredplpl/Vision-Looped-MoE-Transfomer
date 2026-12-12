import os
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from model import IMAGE_SIZE


DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent / "VisualAtom_dataset"
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def load_image(path: str | Path) -> torch.Tensor:
    with Image.open(path) as source:
        image = source.convert("RGB")
        if image.size != (IMAGE_SIZE, IMAGE_SIZE):
            image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    return pixels.reshape(IMAGE_SIZE, IMAGE_SIZE, 3).permute(2, 0, 1)


def normalize(images: torch.Tensor) -> torch.Tensor:
    return images.to(torch.float32).mul_(2.0 / 255.0).sub_(1.0)


class VisualAtomDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        return load_image(path), label


def split_visual_atom(
    root: Path,
    val_fraction: float,
    seed: int,
    max_classes: int | None,
    max_images_per_class: int | None,
) -> tuple[list[str], VisualAtomDataset, VisualAtomDataset]:
    if (root / "image").is_dir():
        root = root / "image"
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")

    folders = sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))
    rng = random.Random(seed)
    classes = []
    train_samples = []
    val_samples = []
    for folder in folders:
        with os.scandir(folder) as entries:
            paths = sorted(
                entry.path for entry in entries
                if entry.name.lower().endswith(IMAGE_EXTENSIONS) and entry.is_file()
            )
        if not paths:
            continue
        if len(paths) < 2:
            raise ValueError(f"Need at least two images for train/validation split: {folder}")
        rng.shuffle(paths)
        if max_images_per_class is not None:
            paths = paths[:max_images_per_class]
        val_count = max(1, min(len(paths) - 1, round(len(paths) * val_fraction)))
        label = len(classes)
        classes.append(folder.name)
        val_samples.extend((path, label) for path in paths[:val_count])
        train_samples.extend((path, label) for path in paths[val_count:])
        if len(classes) == max_classes:
            break

    if not classes:
        raise ValueError(f"No class folders containing images found in: {root}")
    return classes, VisualAtomDataset(train_samples), VisualAtomDataset(val_samples)
