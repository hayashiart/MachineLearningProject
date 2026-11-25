"""Score any checkpoint on the synthetic-field validation set (lab-only proxy).

Usage: python eval_synth.py --checkpoint ../runs/<run>/best.pt
Writes <run>/synth_val_<checkpoint stem>.json
"""

import argparse
import json
from pathlib import Path

import torch

import config
import dataset as ds
import evaluate_field as EF
from wise_ft import accuracy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    path = Path(args.checkpoint)
    device = torch.device(args.device or config.pick_device())
    net, _ = EF.load_checkpoint(path, device)
    acc = accuracy(net, ds.make_synth_val_loader(), device)
    out = {"checkpoint": str(path), "synth_val_acc": round(acc, 4)}
    (path.parent / f"synth_val_{path.stem}.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    main()
