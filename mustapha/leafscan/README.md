# LeafScan (Python part)

Plant disease recognition: training code and a local inference server.
The mobile app talks to the server over the local network.

```
leafscan/
├── ml/
│   ├── config.py          paths, device, hyperparameters
│   ├── prepare_data.py    stratified train / val / test split
│   ├── dataset.py         transforms, dataset, loaders
│   ├── model.py           EfficientNet-B0, MobileNetV3-Large, small CNN
│   ├── train.py           two-phase training, saves best.pt
│   ├── evaluate.py        test metrics, confusion matrix
│   ├── gradcam.py         heatmap of where the model looked
│   └── predict.py         predict one image from the terminal
├── server/
│   ├── main.py            Flask app: /health and /predict
│   └── disease_info.json  description and advice per disease
├── data/raw/              the dataset goes here (not in git)
├── runs/                  outputs (not in git)
└── requirements.txt
```

Run every command from the `leafscan/` folder.

## 1. Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.backends.mps.is_available())"   # True on Apple Silicon
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

## 2. Dataset

Download PlantVillage (Kaggle, or the `spMohanty/PlantVillage-Dataset` repository on GitHub,
folder `raw/color`) and place the class folders in `data/raw/`:

```
data/raw/Apple___Apple_scab/xxx.jpg
data/raw/Tomato___healthy/yyy.jpg
...
```

## 3. Dry run (a few minutes)

Check the whole pipeline on 500 images before the real training.

```bash
python -m ml.prepare_data --limit 500
python -m ml.train --head-epochs 1 --epochs 1 --name dryrun
python -m ml.evaluate --run dryrun
```

## 4. Train and evaluate

```bash
python -m ml.prepare_data                 # full dataset, writes runs/split.json
python -m ml.train                        # EfficientNet-B0: 2 head epochs + 10 fine-tuning epochs
python -m ml.evaluate --run efficientnet_b0
```

Outputs in `runs/efficientnet_b0/`: `best.pt`, `history.json`, `curves.png`,
`report.txt`, `metrics.json`, `confusion_matrix.png`.

## 5. Try one image

```bash
python -m ml.predict path/to/leaf.jpg --heatmap heatmap.png
```

## 6. Start the server

```bash
python -m server.main
```

Test it from another terminal:

```bash
curl http://localhost:8000/health
curl -F "image=@path/to/leaf.jpg" http://localhost:8000/predict
curl -F "image=@path/to/leaf.jpg" -F "heatmap=0" http://localhost:8000/predict   # without the heatmap
curl -F "image=@path/to/leaf.jpg" -F "model=effb0_field" http://localhost:8000/predict   # one model only
```

The server loads every checkpoint in `LEAFSCAN_WEIGHTS` (comma separated;
default: `runs/efficientnet_b0/best.pt,runs/effb0_field/best.pt`) and averages
their probabilities. The form field `model` picks a single run by name or
`all` (default). `/health` lists the loaded models.

Address to use in the mobile app:

| App runs on | Address |
| --- | --- |
| iOS simulator | `http://localhost:8000` |
| Android emulator | `http://10.0.2.2:8000` |
| Real phone, same Wi-Fi | `http://<Mac IP>:8000` (find it with `ipconfig getifaddr en0`) |

To serve another model: `LEAFSCAN_WEIGHTS=runs/mobilenet_v3_large/best.pt python -m server.main`

### `/predict` response

```json
{
  "label": "Tomato___Late_blight",
  "crop": "Tomato",
  "disease": "Late blight",
  "healthy": false,
  "confidence": 0.97,
  "uncertain": false,
  "top3": [{"label": "...", "confidence": 0.97}],
  "description": "...",
  "advice": ["...", "..."],
  "heatmap": "<base64 PNG>",
  "inference_ms": 40.0
}
```

`uncertain` is true when the confidence is below `CONFIDENCE_THRESHOLD` in `ml/config.py`.
The values above are an example of the format, not measured results.

## 7. Experiments for the report

```bash
python -m ml.train --model mobilenet_v3_large
python -m ml.train --model small_cnn --epochs 15            # from scratch
python -m ml.train --no-augment --name effb0_noaug          # ablation
python -m ml.evaluate --run mobilenet_v3_large
python -m ml.evaluate --run small_cnn
python -m ml.evaluate --run effb0_noaug

# Real-world photos, in the same folder-per-class layout:
python -m ml.evaluate --run efficientnet_b0 --data data/real_world --tag real
```

## 8. Field photos: PlantDoc

PlantVillage images are single leaves on a plain background, so the model drops sharply on
photos taken in the field. PlantDoc (2,598 field photos, CC BY 4.0) maps onto 28 of the 38 classes.

```bash
git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset data/downloads/PlantDoc-Dataset
python -m ml.import_plantdoc                 # writes data/field/train and data/field/test

# 1. Measure the gap before training on field photos
python -m ml.evaluate --run efficientnet_b0 --data data/field/test --tag plantdoc

# 2. Fine-tune from the PlantVillage weights on PlantVillage + PlantDoc (oversampled x8)
python -m ml.train --init runs/efficientnet_b0/best.pt --extra-data data/field/train \
                   --extra-repeat 8 --base-fraction 0.5 --epochs 5 --name effb0_field

# 3. Measure again: field test set and the original PlantVillage test set
python -m ml.evaluate --run effb0_field --data data/field/test --tag plantdoc
python -m ml.evaluate --run effb0_field
```

`--init` skips the head-only phase and starts from the given weights. `--extra-repeat` repeats the
field images so they are not drowned out by PlantVillage. 10% of the extra images are held out and
mixed into the validation set (`--extra-val-fraction`), so `best.pt` is picked on both kinds of photos.
`data/field/test` is never used for training.

Serve the new model with `LEAFSCAN_WEIGHTS=runs/effb0_field/best.pt python -m server.main`.

Other field datasets in the same spirit: PlantWild (18k images, 89 classes, Hugging Face
`uqtwei2/PlantWild`, CC BY-NC-ND) and FieldPlant (IEEE Access 2023, mirrors on Roboflow Universe).

Each `metrics.json` holds accuracy, macro F1, parameter count, weight file size and
inference time, ready for the comparison table.

## Notes

- Settings live in `ml/config.py`.
- The text in `server/disease_info.json` is general guidance. Check it against a reliable
  agricultural source before citing it in the report.
- The server uses Flask's built-in server, which is fine for a local demo and not meant
  for public deployment.
