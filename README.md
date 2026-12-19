# LeafScan — a mobile app that detects plant diseases from a photo of a leaf

Course project for **Deep Learning for Visual Intelligence**, Harbin Institute of Technology, December 2026.

LeafScan lets a user photograph a leaf with a phone and get, in a few seconds:

- the crop and the disease (or "healthy"), among **38 classes** covering 14 crops,
- a confidence score and the three most likely classes,
- a **Grad-CAM heatmap** showing where the model looked,
- a short description of the disease and practical advice.

A Flutter app sends the photo over Wi-Fi to a Flask server on a laptop, which runs the trained model and returns the result. Behind the app, each team member trained a different model on the same data and evaluated it with a shared protocol, to study **why models that are perfect on laboratory photos fail on real field photos, and what fixes it**.

The full write-up is in the final report (`LeafScan_Report.pdf`).

---

## Team

| Member | Student ID | Contribution |
| --- | --- | --- |
| **Untung Tanujaya** | 26SF03016 | Shared data pipeline and evaluation protocol; MobileNetV3-Large; three experiment rounds on lab-to-field generalisation (`untung/`) |
| **Mustafa Jamal** | 26SF03001 | EfficientNet-B0 (lab-only and fine-tuned with field photos); Flask inference server with Grad-CAM; Flutter mobile app (`mustapha/`) |
| **Sebastien Lin** | 26SF03006 | Compact CNN trained from scratch on an NVIDIA GPU (CUDA) to measure the value of ImageNet pretraining; comparative synthesis and final report (`sebastien/`) |

---

## Main results

All models are tested on the **official PlantDoc test set (236 real field photos)**, the one benchmark every model shares. Laboratory accuracy is on the 8,146-image PlantVillage test split.

| Model | Author | Pretrained | Field photos in training | Lab test | **Field test (236)** |
| --- | --- | --- | --- | --- | --- |
| Compact CNN (0.4 M params) | Sebastien | No | No | 97.7% | **14.4%** |
| EfficientNet-B0 | Mustafa | ImageNet | No | 99.7% | **30.9%** |
| MobileNetV3-Large | Untung | ImageNet | No | 99.7% | **31.8%** |
| MobileNetV3-Large + synthetic backgrounds | Untung | ImageNet | No | — | **41.5%** |
| MobileNetV3-Large (lab + synthetic backgrounds + PlantDoc, TTA) | Untung | ImageNet | Yes | — | **65.2%** |
| EfficientNet-B0 `effb0_field` (used by the app) | Mustafa | Lab model | Yes | 99.5% | **67.4%** |

What the comparison shows:

1. **Laboratory accuracy is misleading.** Every model is close to perfect on PlantVillage (97.7–99.7%) but much weaker on real photos.
2. **Field images in training matter most** (about +35 points). Synthetic backgrounds help without real field data (about +11 points).
3. **ImageNet pretraining matters next** (about +17 points over the compact CNN trained from scratch).
4. **The architecture barely matters.** MobileNetV3-Large and EfficientNet-B0 are statistically tied, with and without field images.

---

## Repository structure

```
MachineLearningProject/
├── README.md                    this file
├── data/                        datasets, downloaded locally (NOT in git)
├── untung/                      MobileNetV3-Large + shared pipeline
│   ├── ml/                      training / evaluation code; splits/ = shared split lists
│   ├── weights/best.pt          lab-only MobileNetV3-Large (Log 1)
│   ├── results/                 field metrics, per-image predictions, figures (Logs 1–3)
│   ├── report/                  experiment logs 1–3 (PDF + LaTeX)
│   └── README.md                all commands for Logs 1–3
├── mustapha/                    EfficientNet-B0, server and app
│   ├── leafscan/ml/             split, training, evaluation, Grad-CAM
│   ├── leafscan/server/         Flask server (main.py, disease_info.json)
│   ├── leaf_scan_app/           Flutter app (iOS and Android)
│   ├── weights/                 efficientnet_b0/best.pt, effb0_field/best.pt
│   ├── results/                 metrics, reports, curves, confusion matrices
│   └── README.md
└── sebastien/                   compact CNN from scratch
    ├── ml/                      copy of the shared pipeline with the SmallCNN model
    ├── weights/lab_smallcnn_cuda/best.pt
    └── results/lab_smallcnn_cuda/   metrics, predictions, curves, confusion matrices
```

The datasets (`data/`) and training folders (`runs/`) are excluded by `.gitignore`. The trained weights (`best.pt`) are committed so that every result can be checked without retraining.

---

## 1. Look at the results without installing anything

| What | Where |
| --- | --- |
| Final report | `LeafScan_Report.pdf` |
| Untung: experiment logs with all tables and figures | `untung/report/experiment_log.pdf`, `experiment_log_v2.pdf`, `experiment_log_v3.pdf` |
| Untung: field results and per-image predictions | `untung/results/` (`field_results.json`, `field_predictions.csv`, `field_confusion.png`), `untung/results_comparison.md`, `untung/results_log3.md` |
| Mustafa: lab and PlantDoc metrics for both models | `mustapha/results/efficientnet_b0/`, `mustapha/results/effb0_field/` |
| Sebastien: lab and field metrics | `sebastien/results/lab_smallcnn_cuda/` (`results.json`, `report.txt`, `field_results.json`, `field_report.txt`, `curves.png`, confusion matrices) |

---

## 2. Installation

Requirements:

- Python 3.10 or newer, git, about 3 GB of free disk space for the datasets.
- A GPU is recommended (NVIDIA with CUDA, or Apple Silicon with MPS) but not required: the code falls back to the CPU automatically.
- For the mobile app only: the [Flutter SDK](https://docs.flutter.dev/get-started/install), plus an iOS simulator, an Android emulator or a real phone.

```bash
git clone https://github.com/hayashiart/MachineLearningProject.git
cd MachineLearningProject
python3 -m venv .venv
source .venv/bin/activate
pip install -r untung/requirements.txt flask
```

On Windows, use WSL (Ubuntu), as was done for the compact CNN. On Linux, `pip install torch torchvision` already includes CUDA support.

---

## 3. Download the datasets

Both datasets are public and go into `data/raw/` at the root of the repository, where the code expects them.

```bash
mkdir -p data/raw

# PlantVillage (lab images): only the raw/color folder is needed
git clone --depth 1 --filter=blob:none --sparse \
    https://github.com/spMohanty/PlantVillage-Dataset data/raw/PlantVillage-Dataset
git -C data/raw/PlantVillage-Dataset sparse-checkout set raw/color

# PlantDoc (field images)
git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset data/raw/PlantDoc-Dataset
```

Check: `data/raw/PlantVillage-Dataset/raw/color/` must contain **38 class folders (54,305 images)**, and `data/raw/PlantDoc-Dataset/` must contain `train/` and `test/`.

```bash
ls data/raw/PlantVillage-Dataset/raw/color | wc -l           # 38
find data/raw/PlantVillage-Dataset/raw/color -type f | wc -l  # 54305
```

The data split (70 / 15 / 15, stratified, seed 42) is **committed** in `untung/ml/splits/` (copied in `sebastien/ml/splits/`), so every model uses exactly the same images. It does not need to be regenerated.

---

## 4. Re-evaluate the trained models

The evaluation scripts write their outputs next to the checkpoint. To keep the committed folders clean, copy the checkpoint into a local `runs/check/` folder first (`runs/` is ignored by git).

### MobileNetV3-Large (Untung, lab-only model of Log 1)

```bash
cd untung/ml
mkdir -p ../runs/check && cp ../weights/best.pt ../runs/check/
python evaluate.py --checkpoint ../runs/check/best.pt                                     # lab test (8,146 images)
python evaluate_field.py --checkpoint ../runs/check/best.pt                               # all PlantDoc (2,572 images)
python evaluate_field.py --checkpoint ../runs/check/best.pt --subset test --tag _test     # official PlantDoc test (236)
cd ../..
```

### Compact CNN (Sebastien)

```bash
cd sebastien/ml
mkdir -p ../runs/check && cp ../weights/lab_smallcnn_cuda/best.pt ../runs/check/
python evaluate.py --checkpoint ../runs/check/best.pt
python evaluate_field.py --checkpoint ../runs/check/best.pt
python evaluate_field.py --checkpoint ../runs/check/best.pt --subset test --tag _test
cd ../..
```

Each command prints the accuracy and writes, in `runs/check/`:

- lab test: `report.txt`, `results.json`, `confusion_matrix.png`
- field test: `field_report.txt`, `field_results.json`, `field_predictions.csv`, `field_confusion.png`

The numbers should match those in the `results/` folders.

### EfficientNet-B0 (Mustafa)

Mustafa's pipeline has its own layout (data in `mustapha/leafscan/data/`, outputs in `mustapha/leafscan/runs/`). Its training and evaluation commands are in `mustapha/leafscan/README.md`. The committed metrics are in `mustapha/results/`. The quickest way to see both EfficientNet-B0 models at work is the server below.

---

## 5. Run the inference server and test it

```bash
cd mustapha/leafscan
LEAFSCAN_WEIGHTS=../weights/efficientnet_b0/best.pt,../weights/effb0_field/best.pt \
    python -m server.main
```

The server starts on port 8000 (change it with `LEAFSCAN_PORT`) and uses the GPU if one is available. In a second terminal, from the repository root with the virtual environment activated:

```bash
# server status and loaded models
curl http://localhost:8000/health

# classify one PlantDoc test photo with the field-trained model (no heatmap, to keep the output short)
IMG=$(ls data/raw/PlantDoc-Dataset/test/"Corn leaf blight"/* | head -1)
curl -F "image=@$IMG" -F "model=effb0_field" -F "heatmap=0" http://localhost:8000/predict
```

`/predict` returns JSON with the crop, the disease, the healthy flag, the confidence, the top-3 classes, an "uncertain" flag (confidence below 0.6), a description, advice and the inference time. Without `heatmap=0`, it also returns the Grad-CAM heatmap as a base64 PNG. Uploads above 12 MB are refused.

---

## 6. Run the mobile app

```bash
cd mustapha/leaf_scan_app
flutter pub get
flutter test     # runs the 16 automated tests
flutter run      # choose a simulator, emulator or phone
```

With the server running, open the **Settings** tab, enter the server address and tap **Test connection**. Then go to **Scan** and photograph a leaf or pick one from the gallery.

| App runs on | Server address |
| --- | --- |
| iOS simulator (same computer) | `http://localhost:8000` |
| Android emulator (same computer) | `http://10.0.2.2:8000` |
| Real phone on the same Wi-Fi | `http://<IP address of the computer>:8000` |

The app shows the result with the heatmap, the alternatives and the advice; if the confidence is below 60% it shows an "Uncertain" screen instead. Every scan is saved in the **History** tab.

---

## 7. Retrain a model (optional)

Retraining is not needed to verify the results, since the weights are committed. A smoke test on about 500 images checks the whole pipeline in a few minutes before a full run.

```bash
# MobileNetV3-Large, lab-only baseline (about 20 min on an Apple M5 Pro)
cd untung/ml
python train.py --smoke
python train.py --run-name lab_mobilenetv3_mps

# Compact CNN from scratch (about 70 min on an RTX 3050 laptop GPU)
cd ../../sebastien/ml
python train.py --smoke
python train.py --freeze-epochs 0 --finetune-epochs 15 --run-name lab_smallcnn_cuda
```

Outputs go to `runs/<run-name>/`: `best.pt`, `history.json`, `curves.png`, `train_summary.json`.

- **Untung's Log 2 and Log 3** (synthetic backgrounds, training with PlantDoc images) need extra preparation steps. Their exact commands are in `untung/README.md`. Log 2 also needs the `raw/segmented` folder of PlantVillage.
- **EfficientNet-B0** training (lab-only, then fine-tuning with field images) is documented in `mustapha/leafscan/README.md`.

---

## Training settings at a glance

| | MobileNetV3-Large | EfficientNet-B0 | Compact CNN |
| --- | --- | --- | --- |
| Parameters | 4.25 M | 4.06 M | 0.40 M |
| Initialisation | ImageNet | ImageNet | Random |
| Schedule | 2 frozen + 10 fine-tuning epochs | Head first, then all layers | 15 epochs, no frozen stage |
| Optimiser | AdamW, cosine decay, label smoothing 0.1 | AdamW | AdamW, cosine decay, label smoothing 0.1 |
| Batch size | 64 | 32 | 64 |
| Hardware | Apple M5 Pro (MPS) | Apple M1 Pro (MPS) | RTX 3050 Laptop 4 GB (CUDA) |

---

## Datasets and references

- **PlantVillage**: Hughes, D. P., and Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060. https://github.com/spMohanty/PlantVillage-Dataset
- **PlantDoc**: Singh, D., et al. (2020). *PlantDoc: a dataset for visual plant disease detection.* CoDS-COMAD 2020. https://github.com/pratikkayal/PlantDoc-Dataset
- Howard, A., et al. (2019). *Searching for MobileNetV3.* ICCV 2019.
- Tan, M., and Le, Q. V. (2019). *EfficientNet: rethinking model scaling for convolutional neural networks.* ICML 2019.
- Selvaraju, R. R., et al. (2017). *Grad-CAM: visual explanations from deep networks via gradient-based localization.* ICCV 2017.
- Mohanty, S. P., Hughes, D. P., and Salathé, M. (2016). *Using deep learning for image-based plant disease detection.* Frontiers in Plant Science, 7, 1419.
