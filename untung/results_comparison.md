# Results comparison: lab -> field (PlantDoc, n = 2,572)

Final pipeline (fixed a priori): **V3 + WiSE + TTA**. Everything else is an ablation. Field data was never used for training, checkpoint selection, alpha selection or any other choice.

| Variant | Field top-1 [95% CI] | Δ vs A [95% CI] | McNemar p (Holm) | Top-5 | Macro F1 | Healthy/diseased | PlantDoc test (n=236) | Synth-val | Pred. to lab-only classes |
|---|---|---|---|---|---|---|---|---|---|
| Baseline A | **25.04%** [23.4, 26.8] | — | — | 54.94% | 0.2225 | 77.45% | 31.78% | 59.33% | 24.18% |
| Baseline A + TTA | **24.96%** [23.3, 26.7] | -0.08 pp [-0.6, +0.4] | 1 | 55.60% | 0.2218 | 77.29% | 32.63% | — | 24.30% |
| Baseline B | **25.43%** [23.8, 27.2] | +0.39 pp [-0.7, +1.5] | 1 | 53.89% | 0.2255 | 78.97% | 33.05% | — | 19.95% |
| V1  A1+A2 | **26.32%** [24.7, 28.1] | +1.28 pp [-0.2, +2.7] | 0.27 | 55.21% | 0.2441 | 78.42% | 34.75% | 74.33% | 22.20% |
| V1 + WiSE + TTA | **26.75%** [25.1, 28.5] | +1.71 pp [+0.3, +3.1] | 0.09 | 57.04% | 0.2452 | 78.46% | 34.32% | — | 21.81% |
| V3  A1+A2+B | **36.28%** [34.4, 38.1] | +11.24 pp [+9.4, +13.1] | 1.5e-31 | 69.40% | 0.3313 | 84.41% | 41.53% | 97.90% | 12.79% |
| V3 + WiSE + TTA | **37.09%** [35.2, 39.0] | +12.05 pp [+10.2, +13.9] | 6.2e-36 | 69.28% | 0.3408 | 84.56% | 41.53% | — | 12.64% |
| V4  two-stage | **36.39%** [34.5, 38.3] | +11.35 pp [+9.5, +13.2] | 1.2e-31 | 69.21% | 0.3302 | 84.80% | 39.41% | — | 12.09% |

Incremental contrasts (paired, exact McNemar, Holm over contrasts):

| Step | Contrast | Δ top-1 [95% CI] | only old / only new | p (Holm) |
|---|---|---|---|---|
| A1+A2 + longer schedule (28 vs 12 ep) | V1 vs A | +1.28 pp [-0.2, +2.7] | 163 / 196 | 0.18 |
| B: synthetic backgrounds | V3 vs V1 | +9.95 pp [+8.2, +11.7] | 145 / 401 | 3.7e-28 |
| E: WiSE-FT + TTA (inference only) | V3+E vs V3 | +0.82 pp [+0.1, +1.5] | 32 / 53 | 0.088 |
| D: two-stage leaf crop | V4 vs V3+E | -0.70 pp [-1.8, +0.4] | 118 / 100 | 0.25 |

Cochran's Q over A, V1, V3, V3+E: Q = 349.26, df = 3, p = 2.2e-75.
Friedman on per-class F1 (28 classes): χ² = 36.71, p = 5.3e-08; mean ranks {'A': 3.339, 'V1': 3.054, 'V3': 1.982, 'V3+E': 1.625}; Nemenyi CD(0.05) = 0.886.

Identical predictions on all 2,572 images (rows merged): V3+WiSE ≡ V3.

Identical predictions on all 2,572 images (rows merged): V3+TTA ≡ V3+E.

Figures: `results/figures/`. Raw numbers: `results/results_comparison.json`.
