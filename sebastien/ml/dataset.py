"""Dataset, augmentation and DataLoader factories.

Preprocessing is identical to what the inference server must apply:
resize 224x224 + ImageNet normalisation. Augmentation is train-only.

Training recipes (`recipe=`):
  baseline  Nov 11 augmentation (light)                       - reproduces runs A/B
  field     A1 field-style augmentation (MixUp/CutMix in train.py)
  synth     A1 + B: with prob `synth_p` the lab leaf is cut out with its
            mask and composited onto a natural background before A1
"""

import ctypes
import json
import random
import sys

from PIL import Image
from torch.utils.data import DataLoader, Dataset

import augmentation as A
import config
import synthetic_data as SD

RECIPES = ("baseline", "field", "synth")


def class_list():
    meta = json.loads((config.SPLITS_DIR / "meta.json").read_text())
    return meta["classes"]


def build_transforms(train: bool, recipe: str = "baseline"):
    if not train:
        return A.eval_transforms()
    return A.baseline_train_transforms() if recipe == "baseline" else A.field_train_transforms()


def _worker_init(_):
    """Same QoS fix as train.py, for the CPU-heavy augmentation workers:
    background QoS would pin them to efficiency cores."""
    if sys.platform == "darwin":
        try:
            ctypes.CDLL("libc.dylib").pthread_set_qos_class_self_np(0x19, 0)  # USER_INITIATED
        except OSError:
            pass


class LeafDataset(Dataset):
    """Reads split file lists (one relative path per line).

    `split` may join several splits with "+", e.g. "train+val+test" = all lab data.
    """

    def __init__(self, split: str, transform=None, max_images: int | None = None,
                 recipe: str = "baseline", synth_p: float = 0.5,
                 to_tensor: bool = True):
        if recipe not in RECIPES:
            raise ValueError(f"recipe must be one of {RECIPES}")
        relpaths = []
        for name in split.split("+"):
            split_file = config.SPLITS_DIR / f"{name}.txt"
            if not split_file.is_file():
                raise SystemExit(f"{split_file} missing - run prepare_data.py first")
            relpaths += [p for p in split_file.read_text().splitlines() if p]

        self.classes = class_list()
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.root = config.DATA_ROOT

        if max_images is not None:
            # Deterministic subset for the smoke test: spread across classes
            by_class = {}
            for rp in relpaths:
                by_class.setdefault(rp.split("/", 1)[0], []).append(rp)
            per_class = max(1, max_images // len(by_class))
            relpaths = sorted(
                rp for paths in by_class.values() for rp in paths[:per_class]
            )[:max_images]

        self.samples = [(rp, self.class_to_idx[rp.split("/", 1)[0]])
                        for rp in relpaths]
        self.train = split.startswith("train")
        self.recipe = recipe
        self.synth = recipe == "synth" and self.train
        self.synth_p = synth_p
        if self.synth:
            self.mask_index = SD.load_mask_index()
            self.compositor = SD.Compositor(SD.load_backgrounds("train"))
            self.by_class = {}
            for i, (rp, lbl) in enumerate(self.samples):
                if SD.usable(self.mask_index.get(rp)):
                    self.by_class.setdefault(lbl, []).append(i)
        if to_tensor:
            self.transform = transform or build_transforms(self.train, recipe)
        else:
            self.transform = transform

    def __len__(self):
        return len(self.samples)

    def composite(self, idx, rng):
        rp, label = self.samples[idx]
        leaf, mask = SD.load_leaf(rp)
        extras = []
        if rng.random() < self.compositor.extra_p:
            pool = self.by_class[label]
            for _ in range(rng.randint(1, 2)):
                extras.append(SD.load_leaf(self.samples[rng.choice(pool)][0]))
        return self.compositor.compose(leaf, mask, rng, extras)

    def __getitem__(self, idx):
        rp, label = self.samples[idx]
        # `random` is reseeded per worker by the DataLoader, so workers differ
        if (self.synth and random.random() < self.synth_p
                and SD.usable(self.mask_index.get(rp))):
            img = self.composite(idx, random)
        else:
            img = Image.open(self.root / rp).convert("RGB")
        return (self.transform(img) if self.transform else img), label


class SynthValDataset(Dataset):
    """Fixed synthetic-field validation set (lab-val leaves, held-out
    backgrounds). Model-selection signal for the field-oriented recipes."""

    def __init__(self, max_images: int | None = None):
        index = config.SYNTH_VAL_DIR / "index.txt"
        if not index.is_file():
            raise SystemExit(f"{index} missing - run: python synthetic_data.py val")
        rel = [p for p in index.read_text().splitlines() if p]
        if max_images is not None:
            rel = rel[::max(1, len(rel) // max_images)][:max_images]
        self.classes = class_list()
        c2i = {c: i for i, c in enumerate(self.classes)}
        self.samples = [(rp, c2i[rp.split("/", 1)[0]]) for rp in rel]
        self.transform = A.eval_transforms()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rp, label = self.samples[idx]
        img = Image.open(config.SYNTH_VAL_DIR / rp).convert("RGB")
        return self.transform(img), label


class FieldTrainDataset(Dataset):
    """PlantDoc images listed in splits/plantdoc_<split>.txt (made by
    field_splits.py), labelled with the PlantVillage class they map to.
    Only for the Log 3 protocol, where PlantDoc train/ is training data."""

    def __init__(self, split: str, transform, max_images: int | None = None):
        f = config.SPLITS_DIR / f"plantdoc_{split}.txt"
        if not f.is_file():
            raise SystemExit(f"{f} missing - run field_splits.py first")
        rel = [p for p in f.read_text().splitlines() if p]
        if max_images is not None:
            rel = rel[::max(1, len(rel) // max_images)][:max_images]
        mapping = json.loads(config.FIELD_MAPPING.read_text())["mapping"]
        self.classes = class_list()
        c2i = {c: i for i, c in enumerate(self.classes)}
        self.samples = [(rp, c2i[mapping[rp.split("/")[1]]]) for rp in rel]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rp, label = self.samples[idx]
        img = Image.open(config.FIELD_ROOT / rp).convert("RGB")
        return self.transform(img), label


def make_train_loader(batch_size: int, recipe: str, synth_p: float,
                      field_train: str = "none", field_repeat: int = 4,
                      full_lab: bool = False, max_images: int | None = None):
    """field_train: none = lab only (Logs 1-2) | mix = lab + PlantDoc train
    (repeated `field_repeat` times per epoch) | only = PlantDoc train only."""
    from torch.utils.data import ConcatDataset

    split = "train+val+test" if full_lab else "train"
    if field_train == "none":
        return make_loader(split, batch_size, max_images=max_images,
                           recipe=recipe, synth_p=synth_p)
    tf = build_transforms(True, recipe)
    field = FieldTrainDataset("train", tf, max_images)
    parts = [field] * field_repeat
    if field_train == "mix":
        parts = [LeafDataset(split, max_images=max_images, recipe=recipe,
                             synth_p=synth_p)] + parts
    cat = ConcatDataset(parts)
    cat.classes = class_list()
    cat.n_field = len(field)
    return _loader(cat, batch_size, True, config.TRAIN_WORKERS)


def make_field_val_loader(batch_size: int = config.BATCH_SIZE,
                          max_images: int | None = None):
    return _loader(FieldTrainDataset("val", A.eval_transforms(), max_images),
                   batch_size, False, config.NUM_WORKERS)


def _loader(ds, batch_size, shuffle, workers):
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=workers, persistent_workers=workers > 0,
        pin_memory=False,  # MPS does not benefit from pinned host memory
        worker_init_fn=_worker_init,
    )


def make_loader(split: str, batch_size: int = config.BATCH_SIZE,
                shuffle: bool | None = None, max_images: int | None = None,
                recipe: str = "baseline", synth_p: float = 0.5,
                workers: int | None = None):
    ds = LeafDataset(split, max_images=max_images, recipe=recipe, synth_p=synth_p)
    if shuffle is None:
        shuffle = split.startswith("train")
    if workers is None:
        workers = config.TRAIN_WORKERS if ds.train else config.NUM_WORKERS
    return _loader(ds, batch_size, shuffle, workers)


def make_synth_val_loader(batch_size: int = config.BATCH_SIZE,
                          max_images: int | None = None):
    return _loader(SynthValDataset(max_images), batch_size, False, config.NUM_WORKERS)
