"""Leaf segmenter for two-stage inference (action plan D, lightweight option).

The plan names SAM or "a small U-Net with MobileNetV3 encoder on PlantVillage
pseudo-masks". We take the second route: torchvision LR-ASPP with a
MobileNetV3-Large backbone (ImageNet weights), trained on lab data only -
PlantVillage leaves composited onto scene/texture backgrounds, target = the
pasted leaf masks (all leaves = foreground). No field image is used, no extra
package or 375 MB SAM checkpoint is needed, and it runs in ~2 ms on MPS.

Usage:  python segment.py [--epochs 6]
Writes: runs/leafseg/seg.pt, runs/leafseg/seg_history.json
"""

import argparse
import json
import random
import sys
import time

if sys.platform == "darwin":
    import ctypes
    try:
        ctypes.CDLL("libc.dylib").pthread_set_qos_class_self_np(0x21, 0)
    except OSError:
        pass

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

import config
import dataset as ds
import synthetic_data as SD

SEG_SIZE = 224
SEG_DIR = config.RUNS_DIR / "leafseg"
NORM = transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)


def build_seg_model(pretrained_backbone: bool = True):
    wb = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained_backbone else None
    return models.segmentation.lraspp_mobilenet_v3_large(
        weights=None, weights_backbone=wb, num_classes=2)


class SegDataset(Dataset):
    def __init__(self, split: str, bg_pool: str, fixed: bool, max_images=None):
        index = SD.load_mask_index()
        rel = [p for p in (config.SPLITS_DIR / f"{split}.txt").read_text().splitlines()
               if p and SD.usable(index.get(p))]
        if max_images:
            rel = rel[::max(1, len(rel) // max_images)][:max_images]
        self.rel = rel
        self.comp = SD.Compositor(SD.load_backgrounds(bg_pool))
        self.fixed = fixed
        self.jitter = transforms.ColorJitter(0.4, 0.4, 0.3, 0.05)

    def __len__(self):
        return len(self.rel)

    def __getitem__(self, i):
        rng = random.Random(config.SEED * 7919 + i) if self.fixed else random
        leaf, mask = SD.load_leaf(self.rel[i])
        if not self.fixed and rng.random() < 0.15:     # plain lab photo too
            img, tgt = leaf, mask
        else:
            extras = [SD.load_leaf(rng.choice(self.rel))
                      for _ in range(rng.randint(1, 2))] if rng.random() < 0.3 else []
            img, tgt = self.comp.compose(leaf, mask, rng, extras, return_mask=True)
        img = img.resize((SEG_SIZE, SEG_SIZE), Image.BILINEAR)
        tgt = tgt.resize((SEG_SIZE, SEG_SIZE), Image.NEAREST)
        if not self.fixed:
            if rng.random() < 0.5:
                img, tgt = img.transpose(Image.FLIP_LEFT_RIGHT), tgt.transpose(Image.FLIP_LEFT_RIGHT)
            if rng.random() < 0.5:
                img, tgt = img.transpose(Image.FLIP_TOP_BOTTOM), tgt.transpose(Image.FLIP_TOP_BOTTOM)
            img = self.jitter(img)
        x = NORM(transforms.functional.to_tensor(img))
        y = torch.from_numpy((np.asarray(tgt) > 127).astype(np.int64))
        return x, y


@torch.no_grad()
def fg_iou(net, loader, device):
    inter = torch.zeros((), device=device)
    union = torch.zeros((), device=device)
    for x, y in loader:
        y = y.to(device)
        p = net(x.to(device))["out"].argmax(1)
        inter += ((p == 1) & (y == 1)).sum()
        union += ((p == 1) | (y == 1)).sum()
    return (inter / union).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(config.SEED); random.seed(config.SEED)
    device = torch.device(config.pick_device())
    lim = 256 if args.smoke else None
    tr = DataLoader(SegDataset("train", "train", fixed=False, max_images=lim),
                    batch_size=args.batch_size, shuffle=True, num_workers=config.TRAIN_WORKERS,
                    persistent_workers=True, worker_init_fn=ds._worker_init)
    va = DataLoader(SegDataset("val", "val", fixed=True, max_images=256 if args.smoke else 2000),
                    batch_size=args.batch_size, num_workers=config.NUM_WORKERS,
                    persistent_workers=True, worker_init_fn=ds._worker_init)
    net = build_seg_model().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 1 if args.smoke else args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    hist, t_all = [], time.time()
    for ep in range(1, epochs + 1):
        t0 = time.time()
        net.train()
        tot = torch.zeros((), device=device); n = 0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(net(x)["out"], y)
            loss.backward(); opt.step()
            tot += loss.detach() * x.size(0); n += x.size(0)
        sched.step()
        net.eval()
        iou = fg_iou(net, va, device)
        hist.append({"epoch": ep, "train_loss": (tot / n).item(), "val_fg_iou": iou,
                     "seconds": round(time.time() - t0, 1)})
        print(hist[-1], flush=True)
    torch.save({"model_state_dict": net.state_dict(), "seg_size": SEG_SIZE,
                "val_fg_iou": hist[-1]["val_fg_iou"],
                "trained_on": "PlantVillage train leaves composited on Places365/DTD train pool"},
               SEG_DIR / "seg.pt")
    (SEG_DIR / "seg_history.json").write_text(json.dumps(
        {"history": hist, "total_seconds": round(time.time() - t_all, 1)}, indent=2))
    print(f"saved {SEG_DIR / 'seg.pt'}")


if __name__ == "__main__":
    main()
