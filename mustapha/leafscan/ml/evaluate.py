"""Evaluate a trained model.

    python -m ml.evaluate --run efficientnet_b0                 # held-out test split
    python -m ml.evaluate --run efficientnet_b0 --data data/real_world --tag real

Writes report[_tag].txt, confusion_matrix[_tag].png and metrics[_tag].json to the run folder.
"""
import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from . import config
from .dataset import eval_transform, load_split, make_loader, scan_folder
from .model import count_parameters, load_checkpoint


def measure_inference_ms(model, device, img_size, runs=30):
    """Average time for one image, batch size 1."""
    x = torch.randn(1, 3, img_size, img_size, device=device)
    with torch.no_grad():
        for _ in range(5):          # warm-up
            model(x)
        if device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            model(x)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000


def main():
    p = argparse.ArgumentParser(description="Evaluate LeafScan")
    p.add_argument("--run", default=config.MODEL_NAME, help="run folder name inside runs/")
    p.add_argument("--data", default=None, help="evaluate on another folder (one sub-folder per class)")
    p.add_argument("--tag", default="", help="suffix for the output files, e.g. 'real'")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    args = p.parse_args()

    device = config.DEVICE
    run_dir = config.RUNS_DIR / args.run
    weights = run_dir / "best.pt"
    model, classes, ckpt = load_checkpoint(weights, device)

    if args.data:
        data_dir = args.data
        _, samples = scan_folder(data_dir, classes)
        source = f"folder {data_dir}"
    else:
        split = load_split()
        if split["classes"] != classes:
            raise SystemExit("split.json classes differ from the checkpoint. Re-run prepare_data and train.")
        data_dir, samples = split["data_dir"], split["test"]
        source = "held-out test split"
    if not samples:
        raise SystemExit("No images to evaluate.")

    loader = make_loader(data_dir, samples, eval_transform(ckpt["img_size"]), args.batch_size, workers=args.workers)
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            y_pred += model(images.to(device)).argmax(1).cpu().tolist()
            y_true += labels.tolist()

    labels_idx = list(range(len(classes)))
    accuracy = float(np.mean(np.array(y_true) == np.array(y_pred)))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels_idx, average="macro", zero_division=0))
    metrics = {
        "model": ckpt["model_name"],
        "evaluated_on": source,
        "images": len(y_true),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "parameters": count_parameters(model),
        "weights_mb": round(weights.stat().st_size / 1e6, 2),
        "inference_ms_per_image": round(measure_inference_ms(model, device, ckpt["img_size"]), 2),
        "device": str(device),
    }

    suffix = f"_{args.tag}" if args.tag else ""
    report = classification_report(y_true, y_pred, labels=labels_idx, target_names=classes,
                                   digits=4, zero_division=0)
    header = "\n".join(f"{k}: {v}" for k, v in metrics.items())
    text = f"{header}\n\n{report}"
    print(text)
    (run_dir / f"report{suffix}.txt").write_text(text, encoding="utf-8")
    with open(run_dir / f"metrics{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros(cm.shape, dtype=float), where=row_sums > 0)
    n = len(classes)
    size = max(7, n * 0.42)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = ax.imshow(cm_norm, cmap="Greens", vmin=0, vmax=1)
    short = [c.replace("___", ": ").replace("_", " ")[:36] for c in classes]
    ax.set_xticks(labels_idx); ax.set_xticklabels(short, rotation=90, fontsize=7)
    ax.set_yticks(labels_idx); ax.set_yticklabels(short, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{ckpt['model_name']} on {source} (accuracy {accuracy:.2%})")
    fig.colorbar(im, fraction=0.03)
    fig.tight_layout()
    fig.savefig(run_dir / f"confusion_matrix{suffix}.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved report{suffix}.txt, metrics{suffix}.json and confusion_matrix{suffix}.png in {run_dir}")


if __name__ == "__main__":
    main()
