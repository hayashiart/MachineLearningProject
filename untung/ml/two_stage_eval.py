"""Two-stage field inference (action plan D / variant V4).

Stage 1: the lab-trained leaf segmenter (segment.py) predicts a leaf mask.
         Crop = bounding box of the largest leaf component + 10% margin;
         fall back to the full image when the component covers < 3% of it.
Stage 2: the classifier (default: V3 WiSE-FT checkpoint, flip TTA) scores
         the crop. The background inside the crop is kept: the classifier was
         trained on leaves *with* backgrounds, so blacking them out would
         create a new domain gap instead of closing one.

All rules (threshold 0.5, margin, 3% fallback) are fixed up front; nothing is
tuned on PlantDoc.

Usage: python two_stage_eval.py --checkpoint ../runs/lab_synth_28/wise.pt
Writes field_*_twostage.* next to the checkpoint and
results/figures/two_stage_examples.jpg
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import augmentation as A
import config
import evaluate_field as EF
import segment as S

MARGIN, MIN_AREA, THRESH = 0.10, 0.03, 0.5


class SegInput(Dataset):
    def __init__(self, samples):
        self.samples = samples
        self.tf = transforms.Compose([
            transforms.Resize((S.SEG_SIZE, S.SEG_SIZE)), transforms.ToTensor(), S.NORM])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.tf(Image.open(self.samples[i][0]).convert("RGB")), i


class CropInput(Dataset):
    def __init__(self, samples, boxes):
        self.samples, self.boxes = samples, boxes
        self.tf = A.eval_transforms()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        im = Image.open(self.samples[i][0]).convert("RGB")
        b = self.boxes[i]
        if b is not None:
            w, h = im.size
            im = im.crop((b[0] * w, b[1] * h, b[2] * w, b[3] * h))
        return self.tf(im), self.samples[i][1]


def leaf_box(prob):
    """prob: HxW foreground probability -> relative (x0,y0,x1,y1) or None."""
    fg = prob > THRESH
    lab, n = ndimage.label(fg)
    if n == 0:
        return None
    sizes = ndimage.sum(fg, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    if sizes[k - 1] < MIN_AREA * fg.size:
        return None
    ys, xs = np.nonzero(lab == k)
    h, w = fg.shape
    x0, x1, y0, y1 = xs.min() / w, (xs.max() + 1) / w, ys.min() / h, (ys.max() + 1) / h
    mx, my = MARGIN * (x1 - x0), MARGIN * (y1 - y0)
    return (max(0.0, x0 - mx), max(0.0, y0 - my), min(1.0, x1 + mx), min(1.0, y1 + my))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(config.RUNS_DIR / "lab_synth_28" / "wise.pt"))
    ap.add_argument("--seg", default=str(S.SEG_DIR / "seg.pt"))
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--tag", default="twostage")
    args = ap.parse_args()

    device = torch.device(config.pick_device())
    net, ckpt = EF.load_checkpoint(args.checkpoint, device)
    classes = ckpt["classes"]
    seg = S.build_seg_model(pretrained_backbone=False).to(device).eval()
    seg_ckpt = torch.load(args.seg, map_location=device, weights_only=False)
    seg.load_state_dict(seg_ckpt["model_state_dict"])

    samples, _ = EF.collect_field({c: i for i, c in enumerate(classes)})
    boxes = [None] * len(samples)
    with torch.no_grad():
        for x, idx in DataLoader(SegInput(samples), batch_size=64,
                                 num_workers=config.NUM_WORKERS):
            prob = seg(x.to(device))["out"].softmax(1)[:, 1].cpu().numpy()
            for p, i in zip(prob, idx.tolist()):
                boxes[i] = leaf_box(p)

    loader = DataLoader(CropInput(samples, boxes), batch_size=config.BATCH_SIZE,
                        num_workers=config.NUM_WORKERS)
    probs = EF.predict(net, loader, device, tta=not args.no_tta)

    areas = np.array([(b[2] - b[0]) * (b[3] - b[1]) if b else 1.0 for b in boxes])
    results = {
        "checkpoint": args.checkpoint, "segmenter": args.seg,
        "segmenter_val_fg_iou_synthetic": seg_ckpt.get("val_fg_iou"),
        "model": ckpt.get("model_name"), "train_data": ckpt.get("train_data"),
        "recipe": ckpt.get("recipe"), "selection": ckpt.get("selection"),
        "wise_alpha": ckpt.get("wise_alpha"), "tta": not args.no_tta,
        "two_stage": {"threshold": THRESH, "margin": MARGIN, "min_area": MIN_AREA,
                      "fallback_full_image": int(sum(b is None for b in boxes)),
                      "mean_crop_area_fraction": round(float(areas.mean()), 4),
                      "crops_below_half_image": int((areas < 0.5).sum())},
        **EF.field_metrics(probs, samples, classes),
        "lab_val_acc_at_save": ckpt.get("val_acc"),
        "synth_val_acc_at_save": ckpt.get("synth_val_acc"),
    }
    out_dir = Path(args.checkpoint).parent
    EF.write_outputs(out_dir, args.tag, probs, samples, classes, results, " + two-stage")

    # qualitative grid: 12 field images with the crop box
    rng = np.random.default_rng(config.SEED)
    tiles = []
    for i in rng.choice(len(samples), 12, replace=False):
        im = Image.open(samples[i][0]).convert("RGB").resize((200, 200))
        if boxes[i]:
            b = [v * 200 for v in boxes[i]]
            ImageDraw.Draw(im).rectangle(b, outline=(42, 120, 214), width=4)
        tiles.append(np.asarray(im))
    grid = np.concatenate([np.concatenate(tiles[r * 6:(r + 1) * 6], 1) for r in range(2)], 0)
    (config.RESULTS_DIR / "figures").mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(config.RESULTS_DIR / "figures" / "two_stage_examples.jpg", quality=90)
    print(json.dumps(results["two_stage"], indent=2))


if __name__ == "__main__":
    main()
