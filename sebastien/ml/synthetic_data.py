"""Synthetic field data from lab data (action plan, intervention B).

PlantVillage ships a `segmented` copy of every image (leaf on black). We turn
it into a clean binary mask once, then composite the *colour* leaf onto
natural scene / texture photos (Places365 val, DTD) that contain no
plant-disease imagery. Labels are the original PlantVillage labels.

Deviation from the plan: compositing is done online in the DataLoader (a new
background, pose and scale every epoch) instead of writing a fixed 50k-150k
image set to disk once. Same distribution, far more diversity, no disk cost.
A *fixed* synthetic set is still written once for validation
(`val_synth`): lab-val leaves on a disjoint pool of held-out backgrounds. It
is the model-selection signal, so PlantDoc stays test-only.

Usage (from untung/ml):
    python synthetic_data.py backgrounds   # extract + split background pools
    python synthetic_data.py masks         # segmented -> binary masks (once)
    python synthetic_data.py val           # fixed synthetic validation set
    python synthetic_data.py preview       # grid of training composites
"""

import argparse
import json
import random
import shutil
import tarfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from scipy import ndimage

import config

MIN_COVERAGE = 0.02   # below this the mask is broken -> no compositing
MAX_COVERAGE = 0.85   # leaf fills the frame (e.g. corn close-ups) -> nothing to replace
MASK_INDEX = config.DERIVED_DIR / "masks_index.json"


# ---------------------------------------------------------------- masks
def _mask_path(relpath: str) -> Path:
    p = Path(relpath)
    return config.MASKS_DIR / p.parent / (p.stem + ".png")


_SEG_BY_SUFFIX = {}


def _segmented_path(relpath: str) -> Path:
    p = Path(relpath)
    direct = config.SEGMENTED_ROOT / p.parent / (p.stem + "_final_masked.jpg")
    if direct.is_file():
        return direct
    # Some colour files (e.g. Corn Common rust) lack the "<uuid>___" prefix
    # their segmented twin has: match on the part after "___".
    cls = str(p.parent)
    if cls not in _SEG_BY_SUFFIX:
        _SEG_BY_SUFFIX[cls] = {
            f.name.split("___", 1)[-1].removesuffix("_final_masked.jpg"): f
            for f in (config.SEGMENTED_ROOT / cls).glob("*_final_masked.jpg")}
    return _SEG_BY_SUFFIX[cls].get(p.stem, direct)


def _make_mask(relpath: str):
    seg_path = _segmented_path(relpath)
    if not seg_path.is_file():
        return relpath, None
    seg = np.asarray(Image.open(seg_path).convert("RGB"), dtype=np.int16)
    m = seg.sum(2) > 45                      # black background, JPEG noise
    m = ndimage.binary_opening(m, iterations=2)
    m = ndimage.binary_fill_holes(m)         # dark lesions inside the leaf
    lab, n = ndimage.label(m)
    if n > 1:                                # drop specks, keep leaf + stem parts
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        keep = np.flatnonzero(sizes >= 0.05 * sizes.max()) + 1
        m = np.isin(lab, keep)
    color_size = Image.open(config.DATA_ROOT / relpath).size
    mask = Image.fromarray((m * 255).astype(np.uint8), "L")
    if mask.size != color_size:
        mask = mask.resize(color_size, Image.NEAREST)
    out = _mask_path(relpath)
    out.parent.mkdir(parents=True, exist_ok=True)
    mask.save(out)
    return relpath, round(float(m.mean()), 4)


def all_lab_relpaths():
    rel = []
    for name in ("train", "val", "test"):
        rel += [p for p in (config.SPLITS_DIR / f"{name}.txt").read_text().splitlines() if p]
    return rel


def build_masks(workers: int = 12):
    rel = all_lab_relpaths()
    with Pool(workers) as pool:
        res = pool.map(_make_mask, rel, chunksize=256)
    index = {rp: cov for rp, cov in res}
    MASK_INDEX.parent.mkdir(parents=True, exist_ok=True)
    MASK_INDEX.write_text(json.dumps(index))
    cov = np.array([c for c in index.values() if c is not None])
    usable = ((cov >= MIN_COVERAGE) & (cov <= MAX_COVERAGE)).sum()
    print(f"masks: {len(cov)}/{len(rel)} have a segmented twin | "
          f"usable for compositing: {usable} | median coverage {np.median(cov):.3f}")


def load_mask_index():
    if not MASK_INDEX.is_file():
        raise SystemExit(f"{MASK_INDEX} missing - run: python synthetic_data.py masks")
    return json.loads(MASK_INDEX.read_text())


def usable(cov) -> bool:
    return cov is not None and MIN_COVERAGE <= cov <= MAX_COVERAGE


# ---------------------------------------------------------------- backgrounds
def _resize_short(src: Path, dst: Path, short: int = 320):
    im = Image.open(src).convert("RGB")
    s = short / min(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=90)


def _resize_job(args):
    try:
        _resize_short(*args)
        return True
    except Exception:
        return False


def _safe_extract(tar_path: Path, dest: Path):
    """Extract member by member (filter="data" refuses absolute / .. paths).
    A truncated download keeps every complete member; the broken tail file
    is dropped later by _readable()."""
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(tar_path) as tf:
        try:
            for m in tf:
                tf.extract(m, dest, filter="data")
                n += 1
        except (tarfile.ReadError, EOFError, OSError) as e:
            print(f"{tar_path.name}: truncated archive, kept {n} members ({e})")


def _readable(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.load()
        return min(im.size) >= 128
    except Exception:
        return False


def _places_row_group(args):
    import io

    import pyarrow.parquet as pq
    parquet, rg, out_dir = args
    t = pq.ParquetFile(parquet).read_row_group(rg).to_pydict()
    n = 0
    for i, (img, label) in enumerate(zip(t["image"], t["label"])):
        try:
            im = Image.open(io.BytesIO(img["bytes"])).convert("RGB")
        except Exception:
            continue
        s = 320 / min(im.size)
        if s < 1:
            im = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR)
        im.save(out_dir / f"{Path(parquet).stem}_{rg:03d}_{i:03d}_c{label}.jpg", quality=90)
        n += 1
    return n


def prepare_backgrounds(workers: int = 12):
    """Places365 val (scene photos, all 365 categories; one HF parquet shard
    of dpdl-benchmark/Places365-Validation, 7,300 images) + DTD (5,640
    texture photos). Downscaled to 320 px short side."""
    import pyarrow.parquet as pq

    root = config.BACKGROUNDS_DIR
    places_dir = root / "places365_val"
    dtd_dir = root / "dtd_320"
    if not places_dir.is_dir():
        places_dir.mkdir(parents=True)
        jobs = [(str(p), rg, places_dir)
                for p in sorted((root / "_dl_places_hf").glob("*.parquet"))
                for rg in range(pq.ParquetFile(p).metadata.num_row_groups)]
        with Pool(workers) as pool:
            print(f"Places365: wrote {sum(pool.map(_places_row_group, jobs))} images")
    if not dtd_dir.is_dir():
        _safe_extract(root / "_dl_dtd" / "dtd.tar.gz", root / "_x_dtd")
        srcs = sorted((root / "_x_dtd" / "dtd" / "images").rglob("*.jpg"))
        jobs = [(s, dtd_dir / f"{s.parent.name}__{s.name}") for s in srcs]
        with Pool(workers) as pool:
            ok = pool.map(_resize_job, jobs, chunksize=64)
        print(f"DTD: resized {sum(ok)}/{len(jobs)}")
        shutil.rmtree(root / "_x_dtd")

    files = sorted(p for d in (places_dir, dtd_dir) for p in d.glob("*.jpg"))
    with Pool(workers) as pool:
        ok = pool.map(_readable, files, chunksize=128)
    paths = [str(p.relative_to(root)) for p, good in zip(files, ok) if good]
    print(f"backgrounds readable: {len(paths)}/{len(files)}")
    rng = random.Random(config.SEED)
    rng.shuffle(paths)
    n_val = int(len(paths) * config.BG_VAL_FRAC)
    config.BG_LISTS["val"].parent.mkdir(parents=True, exist_ok=True)
    config.BG_LISTS["val"].write_text("\n".join(sorted(paths[:n_val])) + "\n")
    config.BG_LISTS["train"].write_text("\n".join(sorted(paths[n_val:])) + "\n")
    n_places = sum(p.startswith("places") for p in paths)
    print(f"backgrounds: {len(paths)} ({n_places} Places365 scenes, "
          f"{len(paths) - n_places} DTD textures) -> train {len(paths) - n_val} "
          f"/ val {n_val} (disjoint)")


def load_backgrounds(pool: str):
    f = config.BG_LISTS[pool]
    if not f.is_file():
        raise SystemExit(f"{f} missing - run: python synthetic_data.py backgrounds")
    return [config.BACKGROUNDS_DIR / p for p in f.read_text().splitlines() if p]


# ---------------------------------------------------------------- compositing
class Compositor:
    """Paste a masked lab leaf (plus optional same-class leaves) onto a
    background. All randomness comes from the `rng` passed per call, so the
    validation set is reproducible and training workers stay independent."""

    def __init__(self, backgrounds, size: int = 256, plain_p: float = 0.10,
                 extra_p: float = 0.30):
        self.backgrounds = backgrounds
        self.size = size
        self.plain_p = plain_p     # stock-photo style flat backgrounds
        self.extra_p = extra_p     # whole-plant shots: more leaves in frame

    def background(self, rng: random.Random) -> Image.Image:
        s = self.size
        if rng.random() < self.plain_p:
            if rng.random() < 0.5:   # near-white studio / stock background
                v = rng.randint(215, 255)
                col = (v, v, v)
            else:
                col = tuple(rng.randint(0, 255) for _ in range(3))
            return Image.new("RGB", (s, s), col)
        bg = Image.open(rng.choice(self.backgrounds)).convert("RGB")
        w, h = bg.size
        side = int(min(w, h) * rng.uniform(0.5, 1.0))
        x0, y0 = rng.randint(0, w - side), rng.randint(0, h - side)
        bg = bg.crop((x0, y0, x0 + side, y0 + side)).resize((s, s), Image.BILINEAR)
        if rng.random() < 0.5:
            bg = bg.transpose(Image.FLIP_LEFT_RIGHT)
        bg = ImageEnhance.Brightness(bg).enhance(rng.uniform(0.6, 1.4))
        return ImageEnhance.Contrast(bg).enhance(rng.uniform(0.7, 1.3))

    def _paste(self, canvas, leaf, mask, scale, cx, cy, angle, mask_canvas=None):
        box = mask.getbbox()
        if box is None:
            return
        leaf, mask = leaf.crop(box), mask.crop(box)
        k = scale * self.size / max(leaf.size)
        new = (max(1, round(leaf.width * k)), max(1, round(leaf.height * k)))
        leaf = leaf.resize(new, Image.BILINEAR)
        mask = mask.resize(new, Image.BILINEAR)
        leaf = leaf.rotate(angle, resample=Image.BILINEAR, expand=True)
        mask = mask.rotate(angle, resample=Image.BILINEAR, expand=True)
        mask = mask.filter(ImageFilter.GaussianBlur(0.8))   # soft edge, no halo
        xy = (round(cx - leaf.width / 2), round(cy - leaf.height / 2))
        canvas.paste(leaf, xy, mask)
        if mask_canvas is not None:   # segmentation target (two-stage, V4)
            mask_canvas.paste(255, xy + (xy[0] + leaf.width, xy[1] + leaf.height), mask)

    def compose(self, leaf, mask, rng: random.Random, extras=(), return_mask=False):
        s = self.size
        canvas = self.background(rng)
        target = Image.new("L", (s, s), 0) if return_mask else None
        for e_leaf, e_mask in extras:          # behind the labelled leaf
            self._paste(canvas, e_leaf, e_mask, rng.uniform(0.35, 0.7),
                        rng.uniform(0, s), rng.uniform(0, s), rng.uniform(0, 360), target)
        self._paste(canvas, leaf, mask, rng.uniform(0.45, 1.0),
                    rng.uniform(0.3, 0.7) * s, rng.uniform(0.3, 0.7) * s,
                    rng.uniform(0, 360), target)
        return (canvas, target) if return_mask else canvas


def load_leaf(relpath: str):
    leaf = Image.open(config.DATA_ROOT / relpath).convert("RGB")
    mask = Image.open(_mask_path(relpath)).convert("L")
    return leaf, mask


# ---------------------------------------------------------------- fixed val set
def _val_job(args):
    idx, rp, same_class = args
    index = _VAL_STATE["index"]
    comp = _VAL_STATE["comp"]
    rng = random.Random(config.SEED * 1_000_003 + idx)
    out = config.SYNTH_VAL_DIR / Path(rp).parent / (Path(rp).stem + ".jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    if not usable(index.get(rp)):
        Image.open(config.DATA_ROOT / rp).convert("RGB").save(out, quality=92)
        return False
    leaf, mask = load_leaf(rp)
    extras = []
    if rng.random() < comp.extra_p:
        pool = [p for p in same_class if p != rp and usable(index.get(p))]
        for p in rng.sample(pool, min(len(pool), rng.randint(1, 2))):
            extras.append(load_leaf(p))
    comp.compose(leaf, mask, rng, extras).save(out, quality=92)
    return True


_VAL_STATE = {}


def _val_init():
    _VAL_STATE["index"] = load_mask_index()
    _VAL_STATE["comp"] = Compositor(load_backgrounds("val"))


def build_synth_val(workers: int = 12):
    rel = [p for p in (config.SPLITS_DIR / "val.txt").read_text().splitlines() if p]
    by_class = {}
    for rp in rel:
        by_class.setdefault(rp.split("/", 1)[0], []).append(rp)
    jobs = [(i, rp, by_class[rp.split("/", 1)[0]]) for i, rp in enumerate(rel)]
    with Pool(workers, initializer=_val_init) as pool:
        done = pool.map(_val_job, jobs, chunksize=64)
    (config.SYNTH_VAL_DIR / "index.txt").write_text(
        "\n".join(str(Path(rp).parent / (Path(rp).stem + ".jpg")) for rp in rel) + "\n")
    print(f"val_synth: {len(rel)} images, {sum(done)} composited, "
          f"{len(rel) - sum(done)} kept as lab image (no usable mask)")


# ---------------------------------------------------------------- preview
def preview(out_path: Path, n: int = 24):
    import dataset as ds   # local import: dataset imports this module
    d = ds.LeafDataset("train", recipe="synth", to_tensor=False)
    rng = random.Random(7)
    tiles = []
    while len(tiles) < n:
        i = rng.randrange(len(d))
        if not usable(d.mask_index.get(d.samples[i][0])):
            continue
        tiles.append(d.composite(i, rng).resize((160, 160)))
    rows = [np.concatenate([np.asarray(t) for t in tiles[r * 8:(r + 1) * 8]], 1)
            for r in range(n // 8)]
    Image.fromarray(np.concatenate(rows, 0)).save(out_path, quality=90)
    print(f"preview -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["backgrounds", "masks", "val", "preview", "all"])
    args = ap.parse_args()
    if args.step in ("backgrounds", "all"):
        prepare_backgrounds()
    if args.step in ("masks", "all"):
        build_masks()
    if args.step in ("val", "all"):
        build_synth_val()
    if args.step in ("preview", "all"):
        preview(config.RESULTS_DIR / "synthetic_examples.jpg")


if __name__ == "__main__":
    main()
