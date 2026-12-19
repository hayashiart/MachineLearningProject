"""Transforms, dataset and data loaders.

`eval_transform()` is the single source of truth for preprocessing: training
validation, evaluation and the server all import it from here.
"""
import json
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from . import config

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def eval_transform(size=config.IMG_SIZE):
    return transforms.Compose([
        transforms.Resize(int(size * 256 / 224)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN, config.STD),
    ])


def train_transform(size=config.IMG_SIZE):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(25),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN, config.STD),
    ])


def scan_folder(data_dir, classes=None):
    """Return (classes, samples) for a folder with one sub-folder per class.

    samples is a list of [relative_path, label_index]. If `classes` is given,
    labels follow that order and unknown folders are skipped.
    """
    data_dir = Path(data_dir)
    folders = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    if classes is None:
        classes = folders
    index = {name: i for i, name in enumerate(classes)}
    samples = []
    for name in folders:
        if name not in index:
            print(f"  skipping folder not in the class list: {name}")
            continue
        for f in sorted((data_dir / name).iterdir()):
            if f.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append([f"{name}/{f.name}", index[name]])
    return classes, samples


class LeafDataset(Dataset):
    def __init__(self, data_dir, samples, transform):
        self.data_dir = Path(data_dir)
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        rel_path, label = self.samples[i]
        image = Image.open(self.data_dir / rel_path).convert("RGB")
        return self.transform(image), label


def load_split(split_file=config.SPLIT_FILE):
    with open(split_file, encoding="utf-8") as f:
        return json.load(f)


def make_loader(data_dir, samples, transform, batch_size, shuffle=False, workers=config.NUM_WORKERS):
    return DataLoader(
        LeafDataset(data_dir, samples, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=config.DEVICE.type == "cuda",
    )
