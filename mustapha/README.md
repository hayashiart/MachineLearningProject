# Mustafa: EfficientNet-B0 (MPS), inference server and mobile app

LeafScan end to end: training code, a Flask inference server and the Flutter app.

| Folder | Contents |
| --- | --- |
| `leafscan/` | Python project: `ml/` (split, training, evaluation, Grad-CAM) and `server/` (Flask, `/health` and `/predict`). See `leafscan/README.md`. |
| `leaf_scan_app/` | Flutter app (iOS and Android) that sends a leaf photo to the server and shows the result, heatmap and history. |
| `weights/` | Trained EfficientNet-B0 checkpoints: `efficientnet_b0/best.pt` (PlantVillage only) and `effb0_field/best.pt` (fine-tuned on PlantVillage + PlantDoc `train/`). |
| `results/` | Metrics, classification reports, training curves and confusion matrices for both runs. |

## Results

| Model | Test set | Images | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- |
| `efficientnet_b0` | PlantVillage test split | 8,146 | 99.68% | 0.995 |
| `efficientnet_b0` | PlantDoc `test/` | 236 | 30.93% | 0.220 |
| `effb0_field` | PlantVillage test split | 8,146 | 99.50% | 0.991 |
| `effb0_field` | PlantDoc `test/` | 236 | 67.37% | 0.476 |

Macro F1 is averaged over all 38 classes; 10 of them have no PlantDoc test images and count as zero.

## Run the server with these weights

The datasets and the `runs/` folder are not in git. Point the server at the committed weights:

```bash
cd mustapha/leafscan
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
LEAFSCAN_WEIGHTS=../weights/efficientnet_b0/best.pt,../weights/effb0_field/best.pt python -m server.main
```

The server names each model after the folder that holds its `best.pt`, so the app's request for
`model=effb0_field` works with this layout.

## Run the app

```bash
cd mustapha/leaf_scan_app
flutter pub get
flutter run
```

Set the server address in the app's Settings tab (`http://localhost:8000` on the iOS simulator,
`http://10.0.2.2:8000` on the Android emulator, `http://<computer IP>:8000` on a real phone).
