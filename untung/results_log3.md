# Log 3: training with PlantDoc train/ - PlantDoc official test (n = 236)

Final (rule fixed in advance: best PlantDoc val + TTA): **Lab + synth. bg + PlantDoc + TTA**.

| Model | Test top-1 [95% CI] | Δ vs Log 2 final [95% CI] | p (Holm) | Top-5 | Macro F1 | Healthy/diseased | Off-field preds | PlantDoc val |
|---|---|---|---|---|---|---|---|---|
| Lab only: baseline A (Log 1) | **31.8%** [26.2, 38.0] | -9.8 pp [-16.1, -3.4] | 0.0032 | 61.9% | 0.308 | 83.0% | 16.1% | — |
| Lab only: V3 + WiSE + TTA (Log 2 final) | **41.5%** [35.4, 47.9] | — | — | 74.2% | 0.409 | 89.8% | 9.3% | — |
| PlantDoc only | **68.6%** [62.5, 74.2] | +27.1 pp [+19.5, +34.8] | 4.1e-10 | 95.3% | 0.683 | 94.5% | 0.0% | 73.0% |
| PlantDoc only + TTA | **70.3%** [64.2, 75.8] | +28.8 pp [+21.2, +36.4] | 1.8e-11 | 95.8% | 0.695 | 96.2% | 0.0% | — |
| Lab + PlantDoc (A1+A2) | **66.1%** [59.9, 71.8] | +24.6 pp [+17.8, +31.4] | 3.9e-10 | 93.6% | 0.655 | 94.9% | 0.4% | 73.8% |
| Lab + PlantDoc (A1+A2) + TTA | **67.8%** [61.6, 73.4] | +26.3 pp [+19.5, +33.1] | 2.8e-11 | 94.9% | 0.670 | 96.2% | 0.0% | — |
| Lab + synth. bg + PlantDoc | **64.0%** [57.7, 69.8] | +22.5 pp [+15.7, +29.2] | 3.8e-09 | 94.1% | 0.633 | 94.5% | 0.4% | 75.5% |
| Lab + synth. bg + PlantDoc + TTA | **65.2%** [59.0, 71.0] | +23.7 pp [+17.0, +30.5] | 6.8e-10 | 94.1% | 0.643 | 94.5% | 0.0% | — |

| Question | Contrast | Δ top-1 [95% CI] | only old / only new | p (Holm) |
|---|---|---|---|---|
| adding PlantDoc train to the Log 2 recipe | MS vs V3+E | +22.5 pp [+15.7, +29.2] | 14 / 67 | 7.6e-09 |
| adding PlantVillage (+ synth. bg) to PlantDoc | MS vs PD | -4.7 pp [-10.6, +1.3] | 33 / 22 | 0.53 |
| synthetic backgrounds when field data is present | MS vs MF | -2.1 pp [-6.8, +2.5] | 17 / 12 | 0.75 |
| flip TTA | MS+TTA vs MS | +1.3 pp [-0.4, +3.4] | 1 / 4 | 0.75 |
