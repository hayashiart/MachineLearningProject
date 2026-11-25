"""Field-style augmentation (action plan A1) and MixUp/CutMix (A2).

A1 works on PIL images inside the DataLoader workers. A2 works on whole
batches on the training device, so it costs no CPU time and no host<->GPU
traffic.
"""

import numpy as np
import torch
from torchvision import transforms

import config


def baseline_train_transforms():
    """The Nov 11 recipe, kept for reproducing the baseline runs."""
    return transforms.Compose([
        transforms.RandomResizedCrop(config.IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2,
                               saturation=0.2, hue=0.05),
        transforms.GaussianBlur(3, sigma=(0.1, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


def field_train_transforms():
    """A1: geometry, light and camera variation seen in field photos.

    Geometry runs before the crop so rotation/perspective fill is mostly
    cropped away. Blur is applied to half the images (the plan's sigma up to
    2.0 on every image would erase the fine lesion texture most field photos
    still have).
    """
    return transforms.Compose([
        transforms.RandomRotation(45),
        transforms.RandomAffine(degrees=0, shear=20, translate=(0.1, 0.1)),
        transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
        transforms.RandomResizedCrop(config.IMG_SIZE, scale=(0.4, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.5, contrast=0.5,
                               saturation=0.4, hue=0.1),
        transforms.RandomGrayscale(p=0.05),
        transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.5),
        transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.2)),
    ])


def eval_transforms():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(config.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


class BatchMixer:
    """A2: MixUp on even batches, CutMix on odd batches (action plan).

    Returns the mixed batch, both label vectors and the mixing weight `lam`;
    the loss is lam * CE(y_a) + (1 - lam) * CE(y_b).
    """

    def __init__(self, mixup_alpha: float = 0.2, cutmix_alpha: float = 0.5,
                 seed: int = config.SEED):
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.rng = np.random.default_rng(seed)
        self.step = 0

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        n, _, h, w = x.shape
        perm = torch.from_numpy(self.rng.permutation(n)).to(x.device)
        use_mixup = self.step % 2 == 0
        self.step += 1
        if use_mixup:
            lam = float(self.rng.beta(self.mixup_alpha, self.mixup_alpha))
            x = lam * x + (1.0 - lam) * x[perm]
        else:
            lam = float(self.rng.beta(self.cutmix_alpha, self.cutmix_alpha))
            cut = np.sqrt(1.0 - lam)
            ch, cw = int(h * cut), int(w * cut)
            cy, cx = int(self.rng.integers(h)), int(self.rng.integers(w))
            y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
            x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
            x = x.clone()
            x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
            lam = 1.0 - (y2 - y1) * (x2 - x1) / (h * w)  # exact pasted area
        return x, y, y[perm], lam
