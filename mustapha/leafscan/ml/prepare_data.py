"""Split the dataset into train / validation / test (stratified, fixed seed).

    python -m ml.prepare_data
    python -m ml.prepare_data --limit 500      # small subset for a dry run
"""
import argparse
import json
import random
from collections import Counter

from sklearn.model_selection import train_test_split

from . import config
from .dataset import scan_folder


def main():
    p = argparse.ArgumentParser(description="Create runs/split.json")
    p.add_argument("--data", default=str(config.DATA_DIR), help="folder with one sub-folder per class")
    p.add_argument("--limit", type=int, default=0, help="use only N images (dry run)")
    p.add_argument("--seed", type=int, default=config.SEED)
    args = p.parse_args()

    classes, samples = scan_folder(args.data)
    if not samples:
        raise SystemExit(f"No images found in {args.data}. Expected one sub-folder per class.")

    if args.limit and args.limit < len(samples):
        random.Random(args.seed).shuffle(samples)
        samples = samples[:args.limit]

    labels = [s[1] for s in samples]
    counts = Counter(labels)
    # Stratifying needs at least 2 images per class in each split step.
    stratify = labels if min(counts.values()) >= 4 else None
    if stratify is None:
        print("Warning: some classes have fewer than 4 images, splitting without stratification.")

    hold = config.VAL_FRACTION + config.TEST_FRACTION
    train, rest = train_test_split(samples, test_size=hold, stratify=stratify, random_state=args.seed)
    rest_labels = [s[1] for s in rest]
    rest_stratify = rest_labels if stratify is not None and min(Counter(rest_labels).values()) >= 2 else None
    val, test = train_test_split(rest, test_size=config.TEST_FRACTION / hold,
                                 stratify=rest_stratify, random_state=args.seed)

    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.SPLIT_FILE, "w", encoding="utf-8") as f:
        json.dump({"data_dir": args.data, "classes": classes, "seed": args.seed,
                   "train": train, "val": val, "test": test}, f)

    print(f"Classes: {len(classes)}")
    print(f"Train: {len(train)}  Val: {len(val)}  Test: {len(test)}  Total: {len(samples)}")
    print("Images per class:")
    for i, name in enumerate(classes):
        print(f"  {counts.get(i, 0):>6}  {name}")
    print(f"Saved {config.SPLIT_FILE}")


if __name__ == "__main__":
    main()
