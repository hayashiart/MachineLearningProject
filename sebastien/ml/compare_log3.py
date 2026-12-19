"""Experiment Log 3: training WITH PlantDoc train/ - comparison on the
official PlantDoc test/ split (236 images), the only field data no model
in this log was trained or selected on.

Lab-only models of Logs 1-2 are NOT re-run: their saved softmax outputs over
all 2,572 field images (field_probs*.npy) are restricted to the 236 test rows,
so every model is scored on identical images (paired tests).

Final model rule, fixed before any Log 3 result existed: among the runs that
train on PlantDoc, the one with the highest PlantDoc *val* accuracy (363
images carved from train/), with flip TTA as in Log 2. Test never selects.

Writes untung/results_log3.md, results/log3/{results_log3.json, figures,
tables}.
"""

import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score

import compare as C
import config
import dataset as ds
import evaluate_field as EF

OUT = config.RESULTS_DIR / "log3"
# key, label, run, probs tag, trained on PlantDoc?
VARIANTS = [
    ("A",        "Lab only: baseline A (Log 1)",           "lab_mobilenetv3_mps", "",         False),
    ("V3+E",     "Lab only: V3 + WiSE + TTA (Log 2 final)", "lab_synth_28",        "wise_tta", False),
    ("PD",       "PlantDoc only",                          "pdonly_28",           "",         True),
    ("PD+TTA",   "PlantDoc only + TTA",                    "pdonly_28",           "tta",      True),
    ("MF",       "Lab + PlantDoc (A1+A2)",                 "mix_field_28",        "",         True),
    ("MF+TTA",   "Lab + PlantDoc (A1+A2) + TTA",           "mix_field_28",        "tta",      True),
    ("MS",       "Lab + synth. bg + PlantDoc",             "mix_synth_28",        "",         True),
    ("MS+TTA",   "Lab + synth. bg + PlantDoc + TTA",       "mix_synth_28",        "tta",      True),
]
CONTRASTS = [
    ("MS", "V3+E", "adding PlantDoc train to the Log 2 recipe"),
    ("MS", "PD", "adding PlantVillage (+ synth. bg) to PlantDoc"),
    ("MS", "MF", "synthetic backgrounds when field data is present"),
    ("MS+TTA", "MS", "flip TTA"),
]


def main():
    C.style()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    classes = ds.class_list()
    samples, _ = EF.collect_field({c: i for i, c in enumerate(classes)})
    test_idx = np.array([i for i, s in enumerate(samples) if s[2] == "test"])
    test = [samples[i] for i in test_idx]
    y = np.array([s[1] for s in test])

    vs = []
    for key, label, run, tag, field in VARIANTS:
        sfx = f"_{tag}" if tag else ""
        rd = config.RUNS_DIR / run
        f = rd / f"field_probs{sfx}.npy"
        if not f.is_file():
            continue
        p = np.load(f)
        if p.shape[0] == len(samples):        # lab-only model scored on all 2,572
            p = p[test_idx]
        assert p.shape[0] == len(test), f"{key}: unexpected row count {p.shape}"
        if field:   # Log 3 run: its own result file must list the same images
            res = json.loads((rd / f"field_results{sfx}.json").read_text())
            assert res.get("field_subset") == "test"
        summ = rd / "train_summary.json"
        train = json.loads(summ.read_text()) if summ.is_file() else {}
        h = rd / "history.json"
        fval = None
        if field and h.is_file():
            hist = json.loads(h.read_text())
            fval = max(e["field_val_acc"] for e in hist if e["field_val_acc"] is not None)
        m = EF.field_metrics(p, test, classes)
        vs.append({"key": key, "label": label, "run": run, "tag": tag, "field": field,
                   "probs": p, "pred": p.argmax(1), "correct": p.argmax(1) == y,
                   "m": m, "field_val": fval, "train": train})
    by = {v["key"]: v for v in vs}

    # final model: highest PlantDoc val accuracy among field-trained runs, + TTA
    cands = [v for v in vs if v["field"] and v["tag"] == "" and v["field_val"] is not None]
    final = None
    if cands:
        best = max(cands, key=lambda v: v["field_val"])
        final = best["key"] + "+TTA" if best["key"] + "+TTA" in by else best["key"]

    field_classes = sorted(set(json.loads(config.FIELD_MAPPING.read_text())["mapping"].values()))
    ref = by.get("V3+E")
    rows, pvals = [], []
    for v in vs:
        m = v["m"]
        row = {"key": v["key"], "label": v["label"], "run": v["run"], "tag": v["tag"],
               "trained_on_plantdoc": v["field"], "top1": m["top1_accuracy"],
               "ci95": m["top1_ci95_wilson"], "top3": m["top3_accuracy"],
               "top5": m["top5_accuracy"], "macro_f1": m["macro_f1_field_classes"],
               "crop": m["crop_accuracy"], "healthy_vs_diseased": m["healthy_vs_diseased_accuracy"],
               "coverage_at_0.6": m["coverage_at_threshold"], "acc_at_0.6": m["accuracy_at_threshold"],
               "off_field": round(float(np.mean([classes[k] not in field_classes for k in v["pred"]])), 4),
               "plantdoc_val": v["field_val"],
               "train_minutes": round(v["train"]["total_train_seconds"] / 60, 1)
               if v["train"].get("total_train_seconds") and v["tag"] == "" else None}
        if ref is not None and v is not ref:
            a_only, b_only, p = C.mcnemar(ref["correct"], v["correct"])
            lo, hi = C.boot_diff(ref["correct"], v["correct"])
            row.update({"diff_vs_log2": round(float(v["correct"].mean() - ref["correct"].mean()), 4),
                        "diff_vs_log2_ci95": [round(lo, 4), round(hi, 4)],
                        "only_log2": a_only, "only_this": b_only, "p": p})
            pvals.append(p)
        rows.append(row)
    for row, p in zip([r for r in rows if "p" in r], C.holm(np.array(pvals)) if pvals else []):
        row["p_holm"] = float(p)

    contrasts = []
    for new, old, what in CONTRASTS:
        if new in by and old in by:
            a_only, b_only, p = C.mcnemar(by[old]["correct"], by[new]["correct"])
            lo, hi = C.boot_diff(by[old]["correct"], by[new]["correct"])
            contrasts.append({"new": new, "old": old, "what": what,
                              "diff": round(float(by[new]["correct"].mean() - by[old]["correct"].mean()), 4),
                              "ci95": [round(lo, 4), round(hi, 4)],
                              "only_old": a_only, "only_new": b_only, "p": p})
    for c, p in zip(contrasts, C.holm(np.array([c["p"] for c in contrasts])) if contrasts else []):
        c["p_holm"] = float(p)

    json.dump({"test_images": len(test), "final": final,
               "final_rule": "highest PlantDoc val acc among PlantDoc-trained runs, + flip TTA",
               "reference": "V3+E (Log 2 final, lab only)", "variants": rows,
               "contrasts": contrasts},
              open(OUT / "results_log3.json", "w"), indent=2)

    # ---------------------------------------------------------------- figure
    fig, ax = plt.subplots(figsize=(7.2, 0.38 * len(vs) + 0.9))
    yy = np.arange(len(vs))[::-1]
    for yi, v, r in zip(yy, vs, rows):
        acc, (lo, hi) = r["top1"] * 100, (c * 100 for c in r["ci95"])
        col = C.NEUTRAL if not v["field"] else (C.BLUE if v["key"] == final else "#86b6ef")
        ax.barh(yi, acc, height=0.62, color=col, edgecolor="white", linewidth=1)
        ax.plot([lo, hi], [yi, yi], color=C.INK2, lw=1)
        ax.text(hi + 0.8, yi, f"{acc:.1f}%", va="center", fontsize=8.5, color=C.INK,
                fontweight="bold" if v["key"] == final else "normal")
    ax.set_yticks(yy, [v["label"] for v in vs])
    ax.set_xlim(0, 100)
    ax.set_xlabel("PlantDoc official test top-1 (%), n = 236, whiskers = Wilson 95% CI")
    ax.grid(axis="y", visible=False)
    ax.set_title("Grey: trained on lab data only  ·  blue: trained with PlantDoc train/",
                 loc="left", fontsize=9)
    fig.savefig(OUT / "figures" / "test_top1.png"); plt.close(fig)

    runs = [r for r in ("pdonly_28", "mix_field_28", "mix_synth_28")
            if (config.RUNS_DIR / r / "history.json").is_file()]
    if runs:
        fig, axes = plt.subplots(1, len(runs), figsize=(3.4 * len(runs), 3.0),
                                 sharey=True, squeeze=False)
        for ax, r in zip(axes[0], runs):
            h = json.loads((config.RUNS_DIR / r / "history.json").read_text())
            ep = [e["epoch"] for e in h]
            ax.plot(ep, [e["train_acc"] for e in h], color=C.NEUTRAL, label="train (mixed targets)")
            ax.plot(ep, [e["field_val_acc"] for e in h], color=C.BLUE, label="PlantDoc val (selects)")
            if h[0].get("synth_val_acc") is not None:
                ax.plot(ep, [e["synth_val_acc"] for e in h], color=C.ORANGE, label="synthetic-field val")
            ax.axvline(sum(e["stage"] == "freeze" for e in h) + 0.5, color=C.NEUTRAL, lw=1, ls=":")
            ax.set_title(r, loc="left", fontsize=9)
            ax.set_xlabel("epoch")
        axes[0][0].set_ylabel("top-1 accuracy")
        axes[0][-1].legend(fontsize=7, loc="lower right")
        fig.savefig(OUT / "figures" / "training_curves_log3.png"); plt.close(fig)

    if final:
        v = by[final]
        sfx = f"_{v['tag']}" if v["tag"] else ""
        src = config.RUNS_DIR / v["run"] / f"field_confusion{sfx}.png"
        if src.is_file():
            shutil.copy2(src, OUT / "figures" / "test_confusion_final.png")
    for r in runs:   # curated per-run artifacts
        dst = OUT / r
        dst.mkdir(exist_ok=True)
        for f in (config.RUNS_DIR / r).iterdir():
            if f.is_file() and f.name.startswith(("field_report", "field_results", "field_confusion",
                                                  "field_predictions", "train_summary", "history",
                                                  "curves")) and f.suffix != ".npy":
                shutil.copy2(f, dst / f.name)

    # ---------------------------------------------------------------- tables
    def p2(x):
        return f"{100 * x:.1f}"

    def ps(p):
        return r"$<10^{-4}$" if p < 1e-4 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"

    t = [r"\begin{tabular}{l r c c r r r r r}", r"\toprule",
         r"\textbf{Model} & \textbf{Top-1} & \textbf{95\% CI} & \textbf{$\Delta$ vs Log 2 [95\% CI]} & "
         r"\textbf{$p_{\mathrm{Holm}}$} & \textbf{Top-5} & \textbf{Macro F1} & \textbf{Off-field} & "
         r"\textbf{PD val} \\", r"\midrule"]
    for r in rows:
        b = r["key"] == final
        lab = rf"\textbf{{{r['label']}}}" if b else r["label"]
        top1 = rf"\textbf{{{p2(r['top1'])}}}" if b else p2(r["top1"])
        d = (f"${100*r['diff_vs_log2']:+.1f}$ [${100*r['diff_vs_log2_ci95'][0]:+.1f}$, "
             f"${100*r['diff_vs_log2_ci95'][1]:+.1f}$]" if "diff_vs_log2" in r else "---")
        pv = ps(r["p_holm"]) if "p_holm" in r else "---"
        fv = p2(r["plantdoc_val"]) if r["plantdoc_val"] is not None and r["tag"] == "" else "---"
        t.append(f"{lab} & {top1} & {p2(r['ci95'][0])}--{p2(r['ci95'][1])} & {d} & {pv} & "
                 f"{p2(r['top5'])} & {r['macro_f1']:.3f} & {p2(r['off_field'])} & {fv} \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_main.tex").write_text("\n".join(t) + "\n")

    t = [r"\begin{tabular}{l l c r r}", r"\toprule",
         r"\textbf{Question} & \textbf{Contrast} & \textbf{$\Delta$ top-1 [95\% CI]} & "
         r"\textbf{Only old / new} & \textbf{$p_{\mathrm{Holm}}$} \\", r"\midrule"]
    for c in contrasts:
        t.append(f"{c['what']} & {c['new']} vs {c['old']} & ${100*c['diff']:+.1f}$ "
                 f"[${100*c['ci95'][0]:+.1f}$, ${100*c['ci95'][1]:+.1f}$] & "
                 f"{c['only_old']} / {c['only_new']} & {ps(c['p_holm'])} \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_contrasts.tex").write_text("\n".join(t) + "\n")

    # ---------------------------------------------------------------- markdown
    L = ["# Log 3: training with PlantDoc train/ - PlantDoc official test (n = 236)", "",
         f"Final (rule fixed in advance: best PlantDoc val + TTA): **{by[final]['label'] if final else '—'}**.", "",
         "| Model | Test top-1 [95% CI] | Δ vs Log 2 final [95% CI] | p (Holm) | Top-5 | Macro F1 | "
         "Healthy/diseased | Off-field preds | PlantDoc val |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        d = (f"{100*r['diff_vs_log2']:+.1f} pp [{100*r['diff_vs_log2_ci95'][0]:+.1f}, "
             f"{100*r['diff_vs_log2_ci95'][1]:+.1f}]" if "diff_vs_log2" in r else "—")
        fv = f"{100*r['plantdoc_val']:.1f}%" if r["plantdoc_val"] is not None and r["tag"] == "" else "—"
        L.append(f"| {r['label']} | **{100*r['top1']:.1f}%** [{100*r['ci95'][0]:.1f}, {100*r['ci95'][1]:.1f}] "
                 f"| {d} | {r['p_holm']:.2g} | {100*r['top5']:.1f}% | {r['macro_f1']:.3f} | "
                 f"{100*r['healthy_vs_diseased']:.1f}% | {100*r['off_field']:.1f}% | {fv} |"
                 if "p_holm" in r else
                 f"| {r['label']} | **{100*r['top1']:.1f}%** [{100*r['ci95'][0]:.1f}, {100*r['ci95'][1]:.1f}] "
                 f"| — | — | {100*r['top5']:.1f}% | {r['macro_f1']:.3f} | "
                 f"{100*r['healthy_vs_diseased']:.1f}% | {100*r['off_field']:.1f}% | {fv} |")
    if contrasts:
        L += ["", "| Question | Contrast | Δ top-1 [95% CI] | only old / only new | p (Holm) |",
              "|---|---|---|---|---|"]
        for c in contrasts:
            L.append(f"| {c['what']} | {c['new']} vs {c['old']} | {100*c['diff']:+.1f} pp "
                     f"[{100*c['ci95'][0]:+.1f}, {100*c['ci95'][1]:+.1f}] | {c['only_old']} / "
                     f"{c['only_new']} | {c['p_holm']:.2g} |")
    (config.UNTUNG_DIR / "results_log3.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
