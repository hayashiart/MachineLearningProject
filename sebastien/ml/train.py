"""Training loop: MobileNetV3-Large on PlantVillage, Apple GPU via MPS.

Two stages (project plan, section 6):
  1. freeze backbone, train the new head       (lr 1e-3)
  2. unfreeze everything, fine-tune            (lr 1e-4, cosine schedule,
     label smoothing 0.1)

Recipes (action plan):
  baseline  Nov 11 recipe: light augmentation, 2 + 10 epochs, select on lab val
  field     A1 field augmentation + A2 MixUp/CutMix
  synth     A1 + A2 + B synthetic backgrounds (online compositing)
For `field`/`synth` the checkpoint is selected on the *synthetic* field
validation set (lab-val leaves on held-out backgrounds): lab val saturates at
~99.7% and cannot rank epochs, and PlantDoc must stay test-only.

Saves best.pt (selection metric), lp.pt (end of stage 1, for WiSE-FT),
last.pt, history.json, curves.png, train_summary.json.

Usage:
    python train.py                                   # baseline recipe (run A)
    python train.py --recipe synth --freeze-epochs 3 --finetune-epochs 25
    python train.py --smoke --recipe synth            # 500 images, 1 epoch
    python train.py --full-lab                        # 100% lab, no val, last epoch
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone

if sys.platform == "darwin":
    # Detached/background processes on macOS get a low QoS class, which
    # deprioritises their Metal command queues on the GPU scheduler.
    # Raise this process to USER_INTERACTIVE before torch initialises MPS.
    import ctypes
    try:
        ctypes.CDLL("libc.dylib").pthread_set_qos_class_self_np(0x21, 0)
    except OSError:
        pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import augmentation as A
import config
import dataset as ds
import model as M


def set_seed(seed: int):
    import random

    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer, device, train: bool,
              tag: str = "", mixer=None):
    """One pass over loader. Metrics accumulate on-device; a single sync at
    the end. Per-batch .item() would flush+wait the MPS queue every batch
    (~1000x per epoch) and serialise the CPU/GPU pipeline.

    With a mixer, train accuracy is the lam-weighted hit rate on both labels."""
    model.train() if train else model.eval()
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for i, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            if train and mixer is not None:
                x, ya, yb, lam = mixer(x, y)
                out = model(x)
                loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb)
                pred = out.argmax(1)
                hits = lam * (pred == ya).sum() + (1 - lam) * (pred == yb).sum()
            else:
                out = model(x)
                loss = criterion(out, y)
                hits = (out.argmax(1) == y).sum()
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.detach() * x.size(0)
            correct += hits
            n += x.size(0)
            if (i + 1) % 100 == 0:
                print(f"  {tag} {i + 1}/{len(loader)} batches", flush=True)
    return (total_loss / n).item(), (correct / n).item()


def plot_curves(history, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ep = [h["epoch"] for h in history]
    has_val = history[0]["val_loss"] is not None
    has_synth = history[0].get("synth_val_acc") is not None

    axes[0].plot(ep, [h["train_loss"] for h in history], label="train")
    if has_val:
        axes[0].plot(ep, [h["val_loss"] for h in history], label="lab val")
    if has_synth:
        axes[0].plot(ep, [h["synth_val_loss"] for h in history], label="synthetic-field val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend()

    axes[1].plot(ep, [h["train_acc"] for h in history], label="train")
    if has_val:
        axes[1].plot(ep, [h["val_acc"] for h in history], label="lab val")
    if has_synth:
        axes[1].plot(ep, [h["synth_val_acc"] for h in history], label="synthetic-field val")
    if history[0].get("field_val_acc") is not None:
        axes[1].plot(ep, [h["field_val_acc"] for h in history], label="PlantDoc val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("epoch"); axes[1].legend()

    axes[2].plot(ep, [h["lr"] for h in history], color="red")
    axes[2].set_title("Learning rate"); axes[2].set_xlabel("epoch")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help=f"{config.SMOKE_IMAGES} images, {config.SMOKE_EPOCHS} epoch")
    ap.add_argument("--full-lab", action="store_true",
                    help="train on train+val+test (all lab data); no validation, "
                         "fixed recipe, last-epoch checkpoint")
    ap.add_argument("--recipe", choices=ds.RECIPES, default="baseline")
    ap.add_argument("--mix", dest="mix", action="store_true", default=None,
                    help="MixUp/CutMix (default: on unless recipe=baseline)")
    ap.add_argument("--no-mix", dest="mix", action="store_false")
    ap.add_argument("--synth-p", type=float, default=0.5,
                    help="share of training images composited (recipe=synth)")
    ap.add_argument("--field-train", choices=["none", "mix", "only"], default="none",
                    help="Log 3: also train on PlantDoc train/ (mix) or only on it "
                         "(only); selection then uses the PlantDoc val split")
    ap.add_argument("--field-repeat", type=int, default=4,
                    help="PlantDoc train images are repeated this often per epoch")
    ap.add_argument("--freeze-epochs", type=int, default=config.FREEZE_EPOCHS)
    ap.add_argument("--finetune-epochs", type=int, default=config.FINETUNE_EPOCHS)
    ap.add_argument("--device", default=None, help="cuda|mps|cpu (default: auto)")
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()
    mix = (args.recipe != "baseline") if args.mix is None else args.mix

    set_seed(config.SEED)
    device = torch.device(args.device or config.pick_device())
    prefix = ("smoke_" if args.smoke else
              "fulllab_mobilenetv3_mps_" if args.full_lab else "mobilenetv3_mps_")
    run_name = args.run_name or prefix + \
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = config.RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"device={device} | run={run_name} | batch={args.batch_size} | "
          f"recipe={args.recipe} | mix={mix}")
    if device.type == "mps":
        print("MPS backend:", torch.backends.mps.is_available(),
              "| recommended_max_memory:",
              torch.mps.recommended_max_memory() // 2**20, "MiB")

    # ---------------------------------------------------------------- data
    limit = config.SMOKE_IMAGES if args.smoke else None
    train_split = "train+val+test" if args.full_lab else "train"
    train_data = ("full PlantVillage (100%)" if args.full_lab
                  else "PlantVillage train split (70%)")
    if args.recipe == "synth" and args.field_train != "only":
        train_data += f" + online synthetic backgrounds (p={args.synth_p})"
    train_loader = ds.make_train_loader(args.batch_size, args.recipe, args.synth_p,
                                        args.field_train, args.field_repeat,
                                        args.full_lab, limit)
    if args.field_train != "none":
        n_field = train_loader.dataset.n_field
        field_txt = f"PlantDoc train split ({n_field} imgs x{args.field_repeat}/epoch)"
        train_data = field_txt if args.field_train == "only" else f"{train_data} + {field_txt}"
    val_loader = (None if args.full_lab else
                  ds.make_loader("val", args.batch_size, max_images=limit))
    # synthetic val uses lab-val leaves: only honest when they are not trained on
    use_synth_val = (not args.full_lab and args.recipe != "baseline"
                     and (config.SYNTH_VAL_DIR / "index.txt").is_file())
    synth_loader = (ds.make_synth_val_loader(args.batch_size, max_images=limit)
                    if use_synth_val else None)
    # Log 3: PlantDoc val split (from train/, test/ untouched) selects the model
    field_loader = (ds.make_field_val_loader(args.batch_size, max_images=limit)
                    if args.field_train != "none" else None)
    selection = ("PlantDoc val acc" if field_loader is not None else
                 "synthetic-field val acc" if synth_loader is not None else
                 "lab val acc" if val_loader is not None else "last epoch")
    sel_key = ("field_val_acc" if field_loader is not None else
               "synth_val_acc" if synth_loader is not None else "val_acc")
    classes = train_loader.dataset.classes
    num_classes = len(classes)
    print(f"train={train_split} ({len(train_loader.dataset)} images, "
          f"{len(train_loader)} batches) | "
          f"val batches={len(val_loader) if val_loader else 0} | "
          f"synth-val batches={len(synth_loader) if synth_loader else 0} | "
          f"field-val batches={len(field_loader) if field_loader else 0} "
          f"| classes={num_classes} | selection={selection}")

    # ---------------------------------------------------------------- model
    net = M.build_model(num_classes, pretrained=not args.smoke).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    mixer = A.BatchMixer() if mix else None

    history = []
    best_score = -1.0
    t_start = time.time()

    def checkpoint(path, va_acc, sv_acc, fv_acc=None):
        torch.save({
            "field_val_acc": fv_acc,
            "field_train": args.field_train,
            "model_state_dict": net.state_dict(),
            "classes": classes,
            "img_size": config.IMG_SIZE,
            "mean": config.IMAGENET_MEAN,
            "std": config.IMAGENET_STD,
            "model_name": config.MODEL_NAME,
            "val_acc": va_acc,
            "synth_val_acc": sv_acc,
            "epoch": len(history),
            "device_trained_on": str(device),
            "train_data": train_data,
            "recipe": args.recipe,
            "mix": mix,
            "selection": selection,
        }, path)

    def stage(name, epochs, lr, sched_factory=None):
        nonlocal best_score
        trainable = [p for p in net.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr,
                                      weight_decay=config.WEIGHT_DECAY)
        scheduler = (sched_factory(optimizer) if sched_factory
                     else torch.optim.lr_scheduler.ConstantLR(optimizer, 1.0))
        total, trainable_n = M.count_params(net)
        print(f"\n=== {name}: {epochs} epochs, lr={lr}, "
              f"params {trainable_n:,}/{total:,} trainable ===")

        va_acc = sv_acc = fv_acc = None
        for ep in range(1, epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = run_epoch(net, train_loader, criterion,
                                        optimizer, device, train=True,
                                        tag=f"{name} {ep}/{epochs} train",
                                        mixer=mixer)
            va_loss = va_acc = sv_loss = sv_acc = fv_loss = fv_acc = None
            if field_loader is not None:
                fv_loss, fv_acc = run_epoch(net, field_loader, criterion,
                                            optimizer, device, train=False,
                                            tag=f"{name} {ep}/{epochs} field-val")
            if val_loader is not None:
                va_loss, va_acc = run_epoch(net, val_loader, criterion,
                                            optimizer, device, train=False,
                                            tag=f"{name} {ep}/{epochs} val")
            if synth_loader is not None:
                sv_loss, sv_acc = run_epoch(net, synth_loader, criterion,
                                            optimizer, device, train=False,
                                            tag=f"{name} {ep}/{epochs} synth-val")
            cur_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()
            dt = time.time() - t0

            history.append({
                "epoch": len(history) + 1, "stage": name,
                "train_loss": tr_loss, "train_acc": tr_acc,
                "val_loss": va_loss, "val_acc": va_acc,
                "synth_val_loss": sv_loss, "synth_val_acc": sv_acc,
                "field_val_loss": fv_loss, "field_val_acc": fv_acc,
                "lr": cur_lr, "epoch_seconds": round(dt, 1),
            })
            star = ""
            score = history[-1][sel_key]
            # Without validation the recipe is fixed up front, so the last
            # epoch is the model: no selection on any held-out data.
            if score is None or score > best_score:
                if score is not None:
                    best_score = score
                checkpoint(run_dir / "best.pt", va_acc, sv_acc, fv_acc)
                star = " *saved best.pt"
            va_txt = (f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}"
                      if va_acc is not None else "no val")
            sv_txt = f" | synth_val_acc={sv_acc:.4f}" if sv_acc is not None else ""
            fv_txt = f" | field_val_acc={fv_acc:.4f}" if fv_acc is not None else ""
            print(f"[{name} {ep}/{epochs}] train_loss={tr_loss:.4f} "
                  f"train_acc={tr_acc:.4f} | {va_txt}{sv_txt}{fv_txt} | {dt:.0f}s{star}",
                  flush=True)
        return va_acc, sv_acc, fv_acc

    if args.smoke:
        M.freeze_backbone(net)
        checkpoint(run_dir / "lp.pt", *stage("smoke-freeze", config.SMOKE_EPOCHS,
                                             config.LR_HEAD))
        M.unfreeze_backbone(net)
        stage("smoke-finetune", config.SMOKE_EPOCHS, config.LR_FINETUNE)
    else:
        # Stage 1: frozen backbone, head only (= linear probe, kept for WiSE-FT)
        M.freeze_backbone(net)
        checkpoint(run_dir / "lp.pt", *stage("freeze", args.freeze_epochs,
                                             config.LR_HEAD))

        # Stage 2: full fine-tune with cosine decay
        M.unfreeze_backbone(net)
        stage("finetune", args.finetune_epochs, config.LR_FINETUNE,
              lambda opt: torch.optim.lr_scheduler.CosineAnnealingLR(
                  opt, T_max=args.finetune_epochs))
    last = history[-1]
    checkpoint(run_dir / "last.pt", last["val_acc"], last["synth_val_acc"],
               last["field_val_acc"])

    total_s = time.time() - t_start

    # ---------------------------------------------------------------- save
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    plot_curves(history, run_dir / "curves.png")

    summary = {
        "run_name": run_name,
        "model": config.MODEL_NAME,
        "device": str(device),
        "smoke": args.smoke,
        "recipe": args.recipe,
        "mixup_cutmix": mix,
        "synth_p": args.synth_p if args.recipe == "synth" else None,
        "field_train": args.field_train,
        "field_repeat": args.field_repeat if args.field_train != "none" else None,
        "train_data": train_data,
        "train_images": len(train_loader.dataset),
        "seed": config.SEED,
        "batch_size": args.batch_size,
        "freeze_epochs": args.freeze_epochs,
        "finetune_epochs": args.finetune_epochs,
        "selection": selection,
        "best_selection_score": best_score if best_score >= 0 else None,
        "best_epoch": max(history, key=lambda h: h[sel_key] or 0)["epoch"]
        if (field_loader or synth_loader or val_loader) else len(history),
        "best_val_acc": max(h["val_acc"] for h in history) if val_loader else None,
        "total_train_seconds": round(total_s, 1),
        "epochs": len(history),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nDone. selection={selection} best={summary['best_selection_score']} "
          f"(epoch {summary['best_epoch']}) | total {total_s/60:.1f} min")
    print(f"Artifacts in {run_dir}")


if __name__ == "__main__":
    main()
