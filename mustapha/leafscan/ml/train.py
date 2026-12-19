"""Train a LeafScan model.

    python -m ml.train                                   # EfficientNet-B0, default settings
    python -m ml.train --model mobilenet_v3_large
    python -m ml.train --model small_cnn --epochs 15     # from scratch
    python -m ml.train --no-augment --name effb0_noaug   # ablation
    python -m ml.train --init runs/efficientnet_b0/best.pt --extra-data data/field/train \
                       --extra-repeat 8 --epochs 5 --name effb0_field   # fine-tune on field photos

Outputs go to runs/<name>/: best.pt, history.json, curves.png
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import config
from .dataset import eval_transform, load_split, make_loader, scan_folder, train_transform
from .model import MODEL_NAMES, build_model, is_pretrained_backbone, save_checkpoint


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over `loader`. Trains when an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    for step, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        seen += images.size(0)
        if training and step % 50 == 0:
            print(f"    step {step:>4}/{len(loader)}  loss {loss.item():.4f}", flush=True)
    return total_loss / seen, correct / seen


def plot_curves(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="validation")
    axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend()
    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="validation")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("epoch"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Train LeafScan")
    p.add_argument("--model", default=config.MODEL_NAME, choices=MODEL_NAMES)
    p.add_argument("--name", default=None, help="run folder name (default: model name)")
    p.add_argument("--epochs", type=int, default=config.FINETUNE_EPOCHS, help="fine-tuning epochs")
    p.add_argument("--head-epochs", type=int, default=config.HEAD_EPOCHS, help="head-only epochs")
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    p.add_argument("--no-pretrained", action="store_true", help="start from random weights")
    p.add_argument("--no-augment", action="store_true", help="train without augmentation (ablation)")
    p.add_argument("--init", default=None, help="start from this checkpoint (fine-tuning); skips the head phase")
    p.add_argument("--extra-data", default=None, help="extra training folder (one sub-folder per class), e.g. data/field/train")
    p.add_argument("--extra-repeat", type=int, default=1, help="repeat the extra images N times per epoch (oversampling)")
    p.add_argument("--extra-val-fraction", type=float, default=0.1,
                   help="hold out this fraction of the extra images for validation (never repeated)")
    p.add_argument("--base-fraction", type=float, default=1.0, help="use only this fraction of the main training set")
    p.add_argument("--lr", type=float, default=None, help="fine-tuning learning rate (default from config)")
    args = p.parse_args()

    random.seed(config.SEED); np.random.seed(config.SEED); torch.manual_seed(config.SEED)
    device = config.DEVICE
    print(f"Device: {device}")

    split = load_split()
    classes, data_dir = split["classes"], split["data_dir"]
    train_samples = list(split["train"])
    val_samples = list(split["val"])
    if args.base_fraction < 1.0:
        random.Random(config.SEED).shuffle(train_samples)
        train_samples = train_samples[:int(len(train_samples) * args.base_fraction)]
    if args.extra_data:
        extra_dir = Path(args.extra_data).resolve()
        _, extra = scan_folder(extra_dir, classes)
        # Absolute paths: Path(data_dir) / abs_path keeps the absolute path, so one loader serves both folders.
        extra = [[str(extra_dir / rel), label] for rel, label in extra]
        random.Random(config.SEED).shuffle(extra)
        n_val = int(len(extra) * args.extra_val_fraction)
        extra_val, extra = extra[:n_val], extra[n_val:]
        print(f"extra data: {len(extra)} train images from {extra_dir}, repeated x{args.extra_repeat}; "
              f"{len(extra_val)} held out for validation")
        train_samples += extra * args.extra_repeat
        # Validation mixes a slice of the main val set with the held-out extra images, so best.pt
        # is picked on both kinds of photos.
        val_samples = val_samples[:max(len(extra_val) * 4, 2000)] + extra_val
    print(f"{len(classes)} classes | train {len(train_samples)} | val {len(val_samples)}")

    train_tf = eval_transform() if args.no_augment else train_transform()
    train_loader = make_loader(data_dir, train_samples, train_tf, args.batch_size, shuffle=True, workers=args.workers)
    val_loader = make_loader(data_dir, val_samples, eval_transform(), args.batch_size * 2, workers=args.workers)
    if len(train_loader) == 0:
        raise SystemExit("Training set is smaller than one batch. Lower --batch-size or use more images.")

    pretrained = is_pretrained_backbone(args.model) and not args.no_pretrained
    model = build_model(args.model, len(classes), pretrained=pretrained).to(device)
    if args.init:
        ckpt = torch.load(args.init, map_location=device, weights_only=False)
        if ckpt["classes"] != classes:
            raise SystemExit("--init checkpoint classes differ from split.json classes.")
        if ckpt["model_name"] != args.model:
            raise SystemExit(f"--init checkpoint is a {ckpt['model_name']} model; pass --model {ckpt['model_name']}.")
        model.load_state_dict(ckpt["state_dict"])
        print(f"Loaded weights from {args.init}")
    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)

    run_dir = config.RUNS_DIR / (args.name or args.model)
    run_dir.mkdir(parents=True, exist_ok=True)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, epoch_no = -1.0, 0
    started = time.time()

    def fit(num_epochs, optimizer, phase):
        nonlocal best_acc, epoch_no
        for _ in range(num_epochs):
            epoch_no += 1
            t0 = time.time()
            train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
            val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
            for key, value in zip(history, (train_loss, train_acc, val_loss, val_acc)):
                history[key].append(value)
            note = ""
            if val_acc > best_acc:
                best_acc = val_acc
                save_checkpoint(run_dir / "best.pt", model, args.model, classes, config.IMG_SIZE,
                                val_acc=val_acc, epoch=epoch_no)
                note = "  <- saved best.pt"
            print(f"[{phase}] epoch {epoch_no:>2}  train {train_loss:.4f} / {train_acc:.2%}  "
                  f"val {val_loss:.4f} / {val_acc:.2%}  {time.time() - t0:.0f}s{note}", flush=True)
            with open(run_dir / "history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, indent=1)

    # Phase 1: train only the new head, backbone frozen (pretrained models only).
    if pretrained and args.head_epochs > 0 and not args.init:
        for param in model.parameters():
            param.requires_grad = False
        for param in model.classifier.parameters():
            param.requires_grad = True
        fit(args.head_epochs, torch.optim.AdamW(model.classifier.parameters(), lr=config.HEAD_LR), "head")

    # Phase 2: train all layers. A lower learning rate protects pretrained weights.
    for param in model.parameters():
        param.requires_grad = True
    lr = args.lr or (config.FINETUNE_LR if pretrained else config.HEAD_LR)
    fit(args.epochs, torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY), "all layers")

    plot_curves(history, run_dir / "curves.png")
    minutes = (time.time() - started) / 60
    print(f"\nDone in {minutes:.1f} min. Best validation accuracy: {best_acc:.2%}")
    print(f"Saved to {run_dir}")
    print(f"Next: python -m ml.evaluate --run {run_dir.name}")


if __name__ == "__main__":   # required for DataLoader workers on macOS and Windows
    main()
