"""Batch-1 latency of the inference variants (the server's access pattern).

plain     classifier, 1 image
tta       classifier on [image, mirror] as one batch of 2
two-stage segmenter (224 px) + classifier TTA
WiSE-FT changes weights only, so its latency equals `plain`.

Usage: python benchmark_pipeline.py --checkpoint ../runs/lab_synth_28/wise.pt
Writes results/latency.json
"""

import argparse
import json
import time

import torch

import config
import evaluate_field as EF
import segment as S


def bench(fn, device, n_warmup=10, n_iter=100):
    def sync():
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
    with torch.no_grad():
        for _ in range(n_warmup):
            fn()
        sync()
        t0 = time.perf_counter()
        for _ in range(n_iter):
            fn()
        sync()
    return (time.perf_counter() - t0) / n_iter * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(config.RUNS_DIR / "lab_synth_28" / "wise.pt"))
    ap.add_argument("--seg", default=str(S.SEG_DIR / "seg.pt"))
    args = ap.parse_args()
    device = torch.device(config.pick_device())
    net, _ = EF.load_checkpoint(args.checkpoint, device)
    x1 = torch.rand(1, 3, config.IMG_SIZE, config.IMG_SIZE, device=device)
    x2 = torch.cat([x1, torch.flip(x1, dims=[3])])
    out = {"device": str(device), "torch": torch.__version__,
           "plain_ms": round(bench(lambda: net(x1), device), 2),
           "tta_ms": round(bench(lambda: net(x2).softmax(1).mean(0), device), 2)}
    try:
        seg = S.build_seg_model(pretrained_backbone=False).to(device).eval()
        seg.load_state_dict(torch.load(args.seg, map_location=device,
                                       weights_only=False)["model_state_dict"])
        xs = torch.rand(1, 3, S.SEG_SIZE, S.SEG_SIZE, device=device)
        out["segmenter_ms"] = round(bench(lambda: seg(xs)["out"], device), 2)
        out["two_stage_tta_ms"] = round(out["segmenter_ms"] + out["tta_ms"], 2)
        out["segmenter_params"] = sum(p.numel() for p in seg.parameters())
    except FileNotFoundError:
        pass
    out["classifier_params"] = sum(p.numel() for p in net.parameters())
    (config.RESULTS_DIR / "latency.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
