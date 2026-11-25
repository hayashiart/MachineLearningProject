"""WiSE-FT weight-space ensembling (Wortsman et al., CVPR 2022).

theta(alpha) = (1 - alpha) * theta_LP + alpha * theta_FT

theta_LP is the end of stage 1 (ImageNet backbone untouched + trained head,
`lp.pt`), theta_FT the fine-tuned checkpoint (`best.pt`). Fine-tuning on a
narrow domain distorts pretrained features; interpolating back towards them
is known to recover out-of-distribution robustness at no inference cost
(same architecture, same latency).

alpha is chosen on the synthetic-field validation set only. With
--field-curve the field accuracy for every alpha is also written, as an
analysis plot; it plays no part in the choice.

Usage:
    python wise_ft.py --run ../runs/<run> [--field-curve]
Writes <run>/wise.pt, <run>/wise_ft.json, <run>/wise_ft.png
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

import config
import dataset as ds
import evaluate_field as EF
import model as M

ALPHAS = [round(a, 1) for a in np.linspace(0, 1, 11)]


def interpolate(sd_lp, sd_ft, alpha):
    out = {}
    for k, v in sd_ft.items():
        if v.is_floating_point():
            out[k] = (1 - alpha) * sd_lp[k] + alpha * v
        else:                      # BN num_batches_tracked
            out[k] = v.clone()
    return out


@torch.no_grad()
def accuracy(net, loader, device):
    correct = torch.zeros((), device=device)
    n = 0
    for x, y in loader:
        y = y.to(device)
        correct += (net(x.to(device)).argmax(1) == y).sum()
        n += y.numel()
    return (correct / n).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ft", default="best.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--field-curve", action="store_true",
                    help="also score every alpha on PlantDoc (analysis only)")
    args = ap.parse_args()

    run = Path(args.run)
    device = torch.device(args.device or config.pick_device())
    lp = torch.load(run / "lp.pt", map_location="cpu", weights_only=False)
    ft = torch.load(run / args.ft, map_location="cpu", weights_only=False)
    classes = ft["classes"]
    net = M.build_model(len(classes), pretrained=False).to(device).eval()

    synth = ds.make_synth_val_loader()
    lab_val = ds.make_loader("val")
    field_loader = None
    if args.field_curve:
        c2i = {c: i for i, c in enumerate(classes)}
        samples, _ = EF.collect_field(c2i)
        field_loader = DataLoader(EF.FieldDataset(samples), batch_size=config.BATCH_SIZE,
                                  num_workers=config.NUM_WORKERS)
        y_field = np.array([s[1] for s in samples])

    rows = []
    for a in ALPHAS:
        net.load_state_dict(interpolate(lp["model_state_dict"], ft["model_state_dict"], a))
        net.to(device).eval()
        row = {"alpha": a,
               "synth_val_acc": round(accuracy(net, synth, device), 4),
               "lab_val_acc": round(accuracy(net, lab_val, device), 4)}
        if field_loader is not None:
            p = EF.predict(net, field_loader, device)
            row["field_top1_analysis_only"] = round(float((p.argmax(1) == y_field).mean()), 4)
        rows.append(row)
        print(row, flush=True)

    # highest synthetic-val accuracy; ties go to the larger alpha (closer to FT)
    best = max(rows, key=lambda r: (r["synth_val_acc"], r["alpha"]))
    sd = interpolate(lp["model_state_dict"], ft["model_state_dict"], best["alpha"])
    ckpt = dict(ft)
    ckpt.update({"model_state_dict": sd, "wise_alpha": best["alpha"],
                 "synth_val_acc": best["synth_val_acc"], "val_acc": best["lab_val_acc"],
                 "selection": ft.get("selection", "") + " + WiSE-FT alpha on synthetic-field val"})
    torch.save(ckpt, run / "wise.pt")
    (run / "wise_ft.json").write_text(json.dumps(
        {"lp": "lp.pt", "ft": args.ft, "chosen_alpha": best["alpha"],
         "criterion": "max synthetic-field val acc", "curve": rows}, indent=2))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ALPHAS, [r["synth_val_acc"] for r in rows], "o-", label="synthetic-field val (selection)")
    ax.plot(ALPHAS, [r["lab_val_acc"] for r in rows], "s-", label="lab val")
    if field_loader is not None:
        ax.plot(ALPHAS, [r["field_top1_analysis_only"] for r in rows], "^-",
                label="PlantDoc field (analysis only)")
    ax.axvline(best["alpha"], color="grey", ls="--", lw=1)
    ax.set_xlabel("alpha (0 = linear probe, 1 = fine-tuned)")
    ax.set_ylabel("top-1 accuracy")
    ax.set_title(f"WiSE-FT, {run.name}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run / "wise_ft.png", dpi=150)
    print(f"chosen alpha={best['alpha']} -> {run / 'wise.pt'}")


if __name__ == "__main__":
    main()
