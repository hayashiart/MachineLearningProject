"""Compare all variants on the field set (action plan: "Compare all").

Reads field_results*.json / field_predictions*.csv from untung/runs/<run>/,
copies the curated artifacts into untung/results/<run>/, and writes:
  untung/results/results_comparison.json
  untung/results_comparison.md
  untung/results/figures/*.png

Statistics (all paired: every model is scored on the same 2,572 images):
  - Wilson 95% CI per model (already in field_results)
  - paired bootstrap 95% CI of the top-1 difference vs baseline A
  - exact McNemar vs baseline A, Holm-corrected across comparisons
  - Cochran's Q across the main variants (k related binary samples; the
    Friedman test reduces to it for 0/1 outcomes)
  - Friedman + Nemenyi critical difference on per-class F1 (28 classes as blocks)

The FINAL model is fixed a priori, before any field number of the new runs
was seen: the most complete pipeline, V3 + WiSE-FT + TTA. Every other
variant is reported as an ablation; none is picked by its field score.
"""

import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.metrics import f1_score

import config

FINAL = "V3+E"
# key, label, run dir, field tag, short description
VARIANTS = [
    ("A",       "Baseline A",          "lab_mobilenetv3_mps",      "",         "Nov 11 recipe, 70% lab, 12 ep"),
    ("A+TTA",   "Baseline A + TTA",    "lab_mobilenetv3_mps",      "tta",      "flip TTA only"),
    ("B",       "Baseline B",          "fulllab_mobilenetv3_mps",  "",         "Nov 11 recipe, 100% lab, 12 ep"),
    ("V1",      "V1  A1+A2",           "lab_field_28",             "",         "field aug + MixUp/CutMix, 28 ep"),
    ("V1+E",    "V1 + WiSE + TTA",     "lab_field_28",             "wise_tta", "V1, WiSE-FT + flip TTA"),
    ("V2",      "V2  A1+A2, 40 ep",    "lab_field_40",             "",         "field aug + MixUp/CutMix, 40 ep"),
    ("V3",      "V3  A1+A2+B",         "lab_synth_28",             "",         "+ synthetic backgrounds, 28 ep"),
    ("V3+TTA",  "V3 + TTA",            "lab_synth_28",             "tta",      "V3, flip TTA"),
    ("V3+WiSE", "V3 + WiSE",           "lab_synth_28",             "wise",     "V3, WiSE-FT"),
    ("V3+E",    "V3 + WiSE + TTA",     "lab_synth_28",             "wise_tta", "final pipeline (fixed a priori)"),
    ("V3full",  "V3 100% lab",         "fulllab_synth_28",         "",         "V3 recipe on 100% lab, last epoch"),
    ("V3full+TTA", "V3 100% lab + TTA", "fulllab_synth_28",        "tta",      "V3 100% lab, flip TTA"),
    ("V4",      "V4  two-stage",       "lab_synth_28",             "twostage", "V3+E + leaf-crop stage"),
]
MAIN = ["A", "V1", "V3", "V3+E"]
CONTRAST_WHAT = {
    ("V1", "A"): "A1+A2 + longer schedule (28 vs 12 ep)",
    ("V3", "V1"): "B: synthetic backgrounds",
    ("V3+E", "V3"): "E: WiSE-FT + TTA (inference only)",
    ("V4", "V3+E"): "D: two-stage leaf crop",
    ("V2", "V1"): "40 vs 28 epochs",
    ("V3full", "V3"): "100% vs 70% lab data",
}
CONTRASTS = list(CONTRAST_WHAT)

INK, INK2, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3df", "#a3a29c"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

FIG_DIR = config.RESULTS_DIR / "figures"


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
        "savefig.bbox": "tight", "lines.linewidth": 2,
    })


def load_variant(key, label, run, tag, desc):
    rd = config.RUNS_DIR / run
    sfx = f"_{tag}" if tag else ""
    res_f, pred_f = rd / f"field_results{sfx}.json", rd / f"field_predictions{sfx}.csv"
    if not (res_f.is_file() and pred_f.is_file()):
        return None
    res = json.loads(res_f.read_text())
    with open(pred_f) as fh:
        rows = list(csv.DictReader(fh))
    # synthetic-val score of the checkpoint itself: only for rows without TTA,
    # and never for 100%-lab runs (they trained on the val leaves)
    summ = rd / "train_summary.json"
    train = json.loads(summ.read_text()) if summ.is_file() else {}
    synth = None
    full_lab = "full" in str(res.get("train_data", "")).lower()
    if not full_lab and tag == "":
        sv = rd / "synth_val_best.json"
        synth = (json.loads(sv.read_text())["synth_val_acc"] if sv.is_file()
                 else res.get("synth_val_acc_at_save"))
    elif not full_lab and tag == "wise":
        synth = res.get("synth_val_acc_at_save")
    return {"key": key, "label": label, "run": run, "tag": tag, "desc": desc,
            "res": res, "path": [r["path"] for r in rows],
            "correct": np.array([int(r["correct"]) for r in rows], dtype=bool),
            "true": [r["true"] for r in rows], "pred": [r["pred"] for r in rows],
            "synth_val": synth, "train": train}


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def mcnemar(a, b):
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, float(p)


def boot_diff(a, b, n=10_000, seed=config.SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = b[idx].mean(1) - a[idx].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def cochran_q(mat):
    """mat: n_images x k binary."""
    k = mat.shape[1]
    col, row, total = mat.sum(0), mat.sum(1), mat.sum()
    q = (k - 1) * (k * (col ** 2).sum() - total ** 2) / (k * total - (row ** 2).sum())
    return float(q), float(stats.chi2.sf(q, k - 1))


def per_class_f1(v, classes_present):
    return f1_score(v["true"], v["pred"], labels=classes_present, average=None,
                    zero_division=0)


def lab_only_share(v, field_classes):
    return float(np.mean([p not in field_classes for p in v["pred"]]))


# ---------------------------------------------------------------- figures
def fig_top1(vs, out):
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(vs) + 0.9))
    y = np.arange(len(vs))[::-1]
    for yi, v in zip(y, vs):
        r = v["res"]
        acc = r["top1_accuracy"] * 100
        lo, hi = (c * 100 for c in r["top1_ci95_wilson"])
        base = v["key"] in ("A", "B", "A+TTA")
        col = NEUTRAL if base else (BLUE if v["key"] == FINAL else "#86b6ef")
        ax.barh(yi, acc, height=0.62, color=col, edgecolor="white", linewidth=1)
        ax.plot([lo, hi], [yi, yi], color=INK2, lw=1)
        ax.text(hi + 0.8, yi, f"{acc:.1f}%", va="center", fontsize=8.5,
                color=INK, fontweight="bold" if v["key"] == FINAL else "normal")
    ax.set_yticks(y, [v["label"] for v in vs])
    ax.set_xlabel("PlantDoc field top-1 accuracy (%), whiskers = Wilson 95% CI")
    ax.set_xlim(0, max(v["res"]["top1_ci95_wilson"][1] for v in vs) * 100 + 9)
    ax.grid(axis="y", visible=False)
    ax.set_title("Lab-trained MobileNetV3-Large on field images (n = 2,572)", loc="left")
    fig.savefig(out); plt.close(fig)


def fig_per_class(base, final, names, out):
    f_b = per_class_f1(base, names)
    f_f = per_class_f1(final, names)
    order = np.argsort(f_f - f_b)
    fig, ax = plt.subplots(figsize=(7.2, 7.4))
    y = np.arange(len(names))
    for yi, i in zip(y, order):
        ax.plot([f_b[i], f_f[i]], [yi, yi], color=GRID, lw=2, zorder=1)
    ax.scatter(f_b[order], y, s=36, color=NEUTRAL, edgecolor="white", lw=1.2,
               zorder=2, label=base["label"])
    ax.scatter(f_f[order], y, s=36, color=BLUE, edgecolor="white", lw=1.2,
               zorder=3, label=final["label"])
    ax.set_yticks(y, [names[i].replace("___", " · ").replace("_", " ") for i in order],
                  fontsize=7.5)
    ax.set_xlabel("F1 on field images, per class")
    ax.set_xlim(-0.02, 1.0)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Per-class field F1: baseline vs final pipeline", loc="left")
    fig.savefig(out); plt.close(fig)


def fig_curves(runs, out):
    runs = [r for r in runs if (config.RUNS_DIR / r / "history.json").is_file()]
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(3.6 * len(runs), 3.0), sharey=True,
                             squeeze=False)
    for ax, r in zip(axes[0], runs):
        h = json.loads((config.RUNS_DIR / r / "history.json").read_text())
        ep = [e["epoch"] for e in h]
        # lab-val curves stay in the local appendix (in-domain, not reported)
        series = [("train (MixUp/CutMix targets)", [e["train_acc"] for e in h], NEUTRAL)]
        if h[0].get("synth_val_acc") is not None:
            series.append(("synthetic-field val", [e["synth_val_acc"] for e in h], BLUE))
        for name, vals, col in series:
            ax.plot(ep, vals, color=col, label=name)
        n_freeze = sum(e["stage"] == "freeze" for e in h)
        ax.axvline(n_freeze + 0.5, color=NEUTRAL, lw=1, ls=":")
        ax.set_title(r, loc="left", fontsize=9)
        ax.set_xlabel("epoch")
    axes[0][0].set_ylabel("top-1 accuracy")
    axes[0][-1].legend(fontsize=7.5, loc="lower right")
    fig.savefig(out); plt.close(fig)


def fig_wise(runs, out):
    runs = [r for r in runs if (config.RUNS_DIR / r / "wise_ft.json").is_file()]
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(3.6 * len(runs), 3.0), squeeze=False)
    for ax, r in zip(axes[0], runs):
        w = json.loads((config.RUNS_DIR / r / "wise_ft.json").read_text())
        a = [c["alpha"] for c in w["curve"]]
        ax.plot(a, [c["synth_val_acc"] for c in w["curve"]], color=BLUE,
                marker="o", ms=4, label="synthetic-field val (selects alpha)")
        if "field_top1_analysis_only" in w["curve"][0]:
            ax.plot(a, [c["field_top1_analysis_only"] for c in w["curve"]], color=ORANGE,
                    marker="o", ms=4, label="PlantDoc field (analysis only)")
        ax.axvline(w["chosen_alpha"], color=NEUTRAL, lw=1, ls="--")
        ax.set_title(f"{r}: chosen alpha = {w['chosen_alpha']}", loc="left", fontsize=9)
        ax.set_xlabel("alpha  (0 = linear probe, 1 = fine-tuned)")
    axes[0][0].set_ylabel("top-1 accuracy")
    axes[0][-1].legend(fontsize=7.5, loc="center right")
    fig.savefig(out); plt.close(fig)


def copy_artifacts(vs):
    keep = ("field_report", "field_results", "field_confusion", "field_predictions",
            "curves.png", "history.json", "train_summary.json", "wise_ft",
            "synth_val_best.json")
    for run in sorted({v["run"] for v in vs}):
        src, dst = config.RUNS_DIR / run, config.RESULTS_DIR / run
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.is_file() and f.name.startswith(keep) and f.suffix != ".npy":
                shutil.copy2(f, dst / f.name)


def pct(x):
    return f"{100 * x:.2f}%"


def latex_tables(rows, out_dir):
    """Booktabs snippets for the report (\\input), so no number is retyped."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def p1(x):
        return f"{100 * x:.2f}"

    def tex(s):
        return s.replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")

    main = [r"\begin{tabular}{l r c c r r r r r}", r"\toprule",
            r"\textbf{Variant} & \textbf{Top-1} & \textbf{95\% CI} & "
            r"\textbf{$\Delta$ vs A [95\% CI]} & \textbf{$p_{\mathrm{Holm}}$} & "
            r"\textbf{Top-5} & \textbf{Macro F1} & \textbf{Off-field} & \textbf{PD test} \\",
            r"\midrule"]
    for r in rows:
        bold = r["key"] == FINAL
        top1 = p1(r["top1"])
        top1 = rf"\textbf{{{top1}}}" if bold else top1
        ci = f"{p1(r['ci95'][0])}--{p1(r['ci95'][1])}"
        if "diff_vs_A" in r:
            lo, hi = r["diff_vs_A_ci95"]
            d = f"${100*r['diff_vs_A']:+.2f}$ [${100*lo:+.1f}$, ${100*hi:+.1f}$]"
            p = r["mcnemar_p_holm"]
            ps = r"$<10^{-4}$" if p < 1e-4 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
        else:
            d, ps = "---", "---"
        label = rf"\textbf{{{tex(r['label'])}}}" if bold else tex(r["label"])
        main.append(f"{label} & {top1} & {ci} & {d} & {ps} & {p1(r['top5'])} & "
                    f"{r['macro_f1']:.3f} & {p1(r['pred_to_lab_only_classes'])} & "
                    f"{p1(r['plantdoc_test'])} \\\\")
    main += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "table_main.tex").write_text("\n".join(main) + "\n")

    sec = [r"\begin{tabular}{l r r r r r r r}", r"\toprule",
           r"\textbf{Variant} & \textbf{Crop} & \textbf{Healthy/dis.} & \textbf{28-way} & "
           r"\textbf{Conf.\ ok/wrong} & \textbf{Cov./acc.\ @0.6} & \textbf{Synth-val} & "
           r"\textbf{Train min} \\", r"\midrule"]
    for r in rows:
        sv = p1(r["synth_val"]) if r["synth_val"] is not None else "---"
        tm = f"{r['train_minutes']:.1f}" if r["train_minutes"] and r["tag"] == "" else "---"
        acc6 = p1(r["acc_at_0.6"]) if r["acc_at_0.6"] is not None else "---"
        sec.append(f"{tex(r['label'])} & {p1(r['crop'])} & {p1(r['healthy_vs_diseased'])} & "
                   f"{p1(r['restricted_28'])} & {r['conf_correct']:.2f} / {r['conf_wrong']:.2f} & "
                   f"{p1(r['coverage_at_0.6'])} / {acc6} & {sv} & {tm} \\\\")
    sec += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "table_secondary.tex").write_text("\n".join(sec) + "\n")


def main():
    style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    vs = [v for v in (load_variant(*spec) for spec in VARIANTS) if v is not None]
    # Rows with identical predictions (e.g. WiSE-FT picked alpha = 1.0) are
    # merged: keep the final pipeline, else the first, and note the others.
    groups = {}
    for v in vs:
        groups.setdefault(tuple(v["pred"]), []).append(v)
    identical = []
    for g in groups.values():
        if len(g) > 1:
            keep = next((v for v in g if v["key"] == FINAL), g[0])
            identical.append({"kept": keep["key"],
                              "identical": [v["key"] for v in g if v is not keep]})
    drop = {k for d in identical for k in d["identical"]}
    vs = [v for v in vs if v["key"] not in drop]
    by = {v["key"]: v for v in vs}
    base = by["A"]
    for v in vs:   # identical image order is what makes the tests paired
        assert v["path"] == base["path"], f"{v['key']}: field image order differs"

    mapping = json.loads(config.FIELD_MAPPING.read_text())["mapping"]
    field_classes = sorted(set(mapping.values()))

    rows, pvals = [], []
    for v in vs:
        r = v["res"]
        row = {"key": v["key"], "label": v["label"], "desc": v["desc"], "run": v["run"],
               "tag": v["tag"], "top1": r["top1_accuracy"], "ci95": r["top1_ci95_wilson"],
               "top3": r["top3_accuracy"], "top5": r["top5_accuracy"],
               "macro_f1": r["macro_f1_field_classes"],
               "weighted_f1": r.get("weighted_f1_field_classes"),
               "restricted_28": r["restricted_28way_accuracy"],
               "crop": r["crop_accuracy"], "healthy_vs_diseased": r["healthy_vs_diseased_accuracy"],
               "plantdoc_test": r["plantdoc_official_test_top1"],
               "conf_correct": r["mean_conf_correct"], "conf_wrong": r["mean_conf_wrong"],
               "coverage_at_0.6": r["coverage_at_threshold"],
               "acc_at_0.6": r["accuracy_at_threshold"],
               "pred_to_lab_only_classes": round(lab_only_share(v, field_classes), 4),
               "most_predicted": r["most_predicted_classes"][:3],
               "synth_val": v["synth_val"], "wise_alpha": r.get("wise_alpha"),
               "train_minutes": round(v["train"]["total_train_seconds"] / 60, 1)
               if v["train"].get("total_train_seconds") else None,
               "epochs": v["train"].get("epochs")}
        if v["key"] != "A":
            a_only, b_only, p = mcnemar(base["correct"], v["correct"])
            lo, hi = boot_diff(base["correct"], v["correct"])
            row.update({"diff_vs_A": round(float(v["correct"].mean() - base["correct"].mean()), 4),
                        "diff_vs_A_ci95": [round(lo, 4), round(hi, 4)],
                        "mcnemar_only_A": a_only, "mcnemar_only_this": b_only,
                        "mcnemar_p": p})
            pvals.append(p)
        rows.append(row)
    adj = holm(np.array(pvals)) if pvals else []
    for row, p in zip([r for r in rows if r["key"] != "A"], adj):
        row["mcnemar_p_holm"] = float(p)

    tests = {}
    # incremental contrasts: what each step adds on top of the previous one
    contrasts = []
    for new, old in CONTRASTS:
        if new in by and old in by:
            a_only, b_only, p = mcnemar(by[old]["correct"], by[new]["correct"])
            lo, hi = boot_diff(by[old]["correct"], by[new]["correct"])
            contrasts.append({"new": new, "old": old, "what": CONTRAST_WHAT[(new, old)],
                              "diff": round(float(by[new]["correct"].mean()
                                                  - by[old]["correct"].mean()), 4),
                              "ci95": [round(lo, 4), round(hi, 4)],
                              "only_old": a_only, "only_new": b_only, "p": p})
    for c, p in zip(contrasts, holm(np.array([c["p"] for c in contrasts]))
                    if contrasts else []):
        c["p_holm"] = float(p)
    tests["incremental"] = contrasts
    main_keys = [k for k in MAIN if k in by]
    if len(main_keys) >= 3:
        mat = np.stack([by[k]["correct"] for k in main_keys], 1).astype(int)
        q, p = cochran_q(mat)
        tests["cochran_q"] = {"variants": main_keys, "Q": round(q, 2), "df": len(main_keys) - 1,
                              "p": p}
        f1s = np.stack([per_class_f1(by[k], field_classes) for k in main_keys], 1)
        fr = stats.friedmanchisquare(*f1s.T)
        ranks = stats.rankdata(-f1s, axis=1).mean(0)   # rank 1 = best
        k, n = len(main_keys), f1s.shape[0]
        q_crit = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
        cd = q_crit * np.sqrt(k * (k + 1) / (6 * n))
        tests["friedman_per_class_f1"] = {
            "variants": main_keys, "blocks": n, "chi2": round(float(fr.statistic), 2),
            "p": float(fr.pvalue), "mean_rank": dict(zip(main_keys, np.round(ranks, 3).tolist())),
            "nemenyi_cd_0.05": round(float(cd), 3)}

    out = {"final_variant": FINAL, "variants": rows, "tests": tests,
           "identical_predictions": identical, "field_images": len(base["correct"])}
    (config.RESULTS_DIR / "results_comparison.json").write_text(json.dumps(out, indent=2))

    # ---------------------------------------------------------------- figures
    fig_top1(vs, FIG_DIR / "field_top1.png")
    if FINAL in by:
        fig_per_class(base, by[FINAL], field_classes, FIG_DIR / "per_class_f1.png")
    fig_curves([r for r in ("lab_field_28", "lab_synth_28", "lab_field_40")], FIG_DIR / "training_curves.png")
    fig_wise([r for r in ("lab_field_28", "lab_synth_28")], FIG_DIR / "wise_ft.png")
    copy_artifacts(vs)
    latex_tables(rows, config.RESULTS_DIR / "tables")
    inc = [r"\begin{tabular}{l l c r r}", r"\toprule",
           r"\textbf{Step} & \textbf{Contrast} & \textbf{$\Delta$ top-1 [95\% CI]} & "
           r"\textbf{Only old / new} & \textbf{$p_{\mathrm{Holm}}$} \\", r"\midrule"]
    for c in tests.get("incremental", []):
        p = c["p_holm"]
        ps = r"$<10^{-4}$" if p < 1e-4 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
        inc.append(f"{c['what'].replace('&', '+')} & {c['new']} vs {c['old']} & "
                   f"${100*c['diff']:+.2f}$ [${100*c['ci95'][0]:+.1f}$, ${100*c['ci95'][1]:+.1f}$] & "
                   f"{c['only_old']} / {c['only_new']} & {ps} \\\\")
    inc += [r"\bottomrule", r"\end{tabular}"]
    (config.RESULTS_DIR / "tables" / "table_incremental.tex").write_text("\n".join(inc) + "\n")

    # ---------------------------------------------------------------- markdown
    L = ["# Results comparison: lab -> field (PlantDoc, n = 2,572)", "",
         f"Final pipeline (fixed a priori): **{by[FINAL]['label'] if FINAL in by else FINAL}**. "
         "Everything else is an ablation. Field data was never used for training, "
         "checkpoint selection, alpha selection or any other choice.", "",
         "| Variant | Field top-1 [95% CI] | Δ vs A [95% CI] | McNemar p (Holm) | Top-5 | Macro F1 | "
         "Healthy/diseased | PlantDoc test (n=236) | Synth-val | Pred. to lab-only classes |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        d = (f"{100*r['diff_vs_A']:+.2f} pp [{100*r['diff_vs_A_ci95'][0]:+.1f}, "
             f"{100*r['diff_vs_A_ci95'][1]:+.1f}]" if "diff_vs_A" in r else "—")
        p = f"{r['mcnemar_p_holm']:.2g}" if "mcnemar_p_holm" in r else "—"
        sv = pct(r["synth_val"]) if r["synth_val"] is not None else "—"
        L.append(f"| {r['label']} | **{pct(r['top1'])}** [{100*r['ci95'][0]:.1f}, {100*r['ci95'][1]:.1f}] "
                 f"| {d} | {p} | {pct(r['top5'])} | {r['macro_f1']:.4f} | {pct(r['healthy_vs_diseased'])} "
                 f"| {pct(r['plantdoc_test'])} | {sv} | {pct(r['pred_to_lab_only_classes'])} |")
    if tests.get("incremental"):
        L += ["", "Incremental contrasts (paired, exact McNemar, Holm over contrasts):", "",
              "| Step | Contrast | Δ top-1 [95% CI] | only old / only new | p (Holm) |",
              "|---|---|---|---|---|"]
        for c in tests["incremental"]:
            L.append(f"| {c['what']} | {c['new']} vs {c['old']} | {100*c['diff']:+.2f} pp "
                     f"[{100*c['ci95'][0]:+.1f}, {100*c['ci95'][1]:+.1f}] | "
                     f"{c['only_old']} / {c['only_new']} | {c['p_holm']:.2g} |")
    if "cochran_q" in tests:
        c, f = tests["cochran_q"], tests["friedman_per_class_f1"]
        L += ["", f"Cochran's Q over {', '.join(c['variants'])}: Q = {c['Q']}, df = {c['df']}, p = {c['p']:.2g}.",
              f"Friedman on per-class F1 ({f['blocks']} classes): χ² = {f['chi2']}, p = {f['p']:.2g}; "
              f"mean ranks {f['mean_rank']}; Nemenyi CD(0.05) = {f['nemenyi_cd_0.05']}."]
    for d in identical:
        L += ["", f"Identical predictions on all 2,572 images (rows merged): "
                  f"{', '.join(d['identical'])} ≡ {d['kept']}."]
    L += ["", "Figures: `results/figures/`. Raw numbers: `results/results_comparison.json`."]
    (config.UNTUNG_DIR / "results_comparison.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
