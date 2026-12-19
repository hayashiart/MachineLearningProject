"""Copy PlantDoc into the folder-per-class layout with PlantVillage class names.

    python -m ml.import_plantdoc                       # expects data/downloads/PlantDoc-Dataset
    python -m ml.import_plantdoc --src path/to/PlantDoc-Dataset

Writes data/field/train/<class>/ and data/field/test/<class>/.
"""
import argparse
import shutil
from pathlib import Path

from . import config
from .dataset import IMAGE_EXTENSIONS

# PlantDoc folder name -> PlantVillage class name
PLANTDOC_TO_PV = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato leaf": "Tomato___healthy",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf black rot": "Grape___Black_rot",
    "grape leaf": "Grape___healthy",
}


def main():
    p = argparse.ArgumentParser(description="Import PlantDoc with PlantVillage class names")
    p.add_argument("--src", default=str(config.ROOT / "data" / "downloads" / "PlantDoc-Dataset"))
    p.add_argument("--dst", default=str(config.FIELD_DIR))
    args = p.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    if not (src / "train").is_dir():
        raise SystemExit(f"{src} has no train/ folder. Clone https://github.com/pratikkayal/PlantDoc-Dataset first.")

    for part in ("train", "test"):
        total = 0
        for folder in sorted((src / part).iterdir()):
            if not folder.is_dir():
                continue
            target = PLANTDOC_TO_PV.get(folder.name)
            if target is None:
                print(f"  skipping unmapped folder: {folder.name}")
                continue
            out = dst / part / target
            out.mkdir(parents=True, exist_ok=True)
            n = 0
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() in IMAGE_EXTENSIONS:
                    # Prefix avoids name clashes with PlantVillage files.
                    shutil.copy2(f, out / f"plantdoc_{f.name.lower()}")
                    n += 1
            total += n
            print(f"  {n:>4}  {folder.name:40s} -> {target}")
        print(f"{part}: {total} images\n")
    print(f"Saved to {dst}")


if __name__ == "__main__":
    main()
