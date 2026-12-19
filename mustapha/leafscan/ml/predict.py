"""Predict one image from the command line.

    python -m ml.predict path/to/leaf.jpg
    python -m ml.predict path/to/leaf.jpg --heatmap out.png
"""
import argparse

from PIL import Image

from . import config
from .dataset import eval_transform
from .gradcam import overlay, predict_with_cam
from .model import load_checkpoint


def main():
    p = argparse.ArgumentParser(description="Predict a single leaf image")
    p.add_argument("image")
    p.add_argument("--run", default=config.MODEL_NAME, help="run folder name inside runs/")
    p.add_argument("--heatmap", default=None, help="save the Grad-CAM overlay to this file")
    args = p.parse_args()

    model, classes, ckpt = load_checkpoint(config.RUNS_DIR / args.run / "best.pt", config.DEVICE)
    image = Image.open(args.image).convert("RGB")
    x = eval_transform(ckpt["img_size"])(image).unsqueeze(0).to(config.DEVICE)
    probs, cam = predict_with_cam(model, x)

    conf, idx = probs.topk(min(3, len(classes)))
    for c, i in zip(conf.tolist(), idx.tolist()):
        print(f"{c:7.2%}  {classes[i]}")
    if args.heatmap:
        overlay(image, cam).save(args.heatmap)
        print(f"Saved heatmap to {args.heatmap}")


if __name__ == "__main__":
    main()
