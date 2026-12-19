"""PlantDoc splits for training WITH field data (Experiment Log 3).

Protocol change (requested Nov 25, 2026): PlantDoc `train/` becomes training
data; the official PlantDoc `test/` (236 images) stays the untouched test set.

1. Near-duplicate check train/ <-> test/ with the same method as
   check_overlap.py (64-bit dHash, Hamming <= 6, confirmed by 64x64 grayscale
   pixel correlation >= 0.95). Confirmed duplicates of a test image are
   REMOVED from train/ (the official test set is kept intact).
2. Near-duplicates inside train/ are grouped (union-find) so a group never
   straddles the train/val boundary.
3. Stratified group split of the remaining train/: 85% train / 15% val
   (val = model selection), seed 42.

Writes ml/splits/plantdoc_{train,val,test}.txt (paths relative to
FIELD_ROOT) and ml/splits/plantdoc_meta.json.

Usage: python field_splits.py
"""

import json
import random
from collections import defaultdict

import numpy as np

import check_overlap as CO
import config
import evaluate_field as EF
import dataset as ds

VAL_FRAC = 0.15


def pairs_within(hashes_a, hashes_b, same: bool):
    """Index pairs with Hamming distance <= THRESHOLD (numpy, chunked)."""
    a = np.array(hashes_a, dtype=np.uint64)
    b = np.array(hashes_b, dtype=np.uint64)
    out = []
    for i0 in range(0, len(a), 256):
        x = a[i0:i0 + 256, None] ^ b[None, :]
        d = CO.popcount64(x)
        ii, jj = np.nonzero(d <= CO.THRESHOLD)
        for i, j in zip(ii + i0, jj):
            if not same or i < j:
                out.append((int(i), int(j), int(d[i - i0, j])))
    return out


def main():
    classes = ds.class_list()
    samples, skipped = EF.collect_field({c: i for i, c in enumerate(classes)})
    root = config.FIELD_ROOT
    train = [s for s in samples if s[2] == "train"]
    test = [s for s in samples if s[2] == "test"]
    h_train = CO.hash_all([str(s[0]) for s in train])
    h_test = CO.hash_all([str(s[0]) for s in test])

    # 1. train <-> test duplicates
    dup_train, dup_pairs = set(), []
    for i, j, d in pairs_within(h_train, h_test, same=False):
        c = CO.pixel_corr(train[i][0], test[j][0])
        if c >= CO.CONFIRM_CORR:
            dup_train.add(i)
            dup_pairs.append({"train": str(train[i][0].relative_to(root)),
                              "test": str(test[j][0].relative_to(root)),
                              "hamming": d, "corr": round(c, 4)})

    # 2. groups of near-duplicates inside train/
    parent = list(range(len(train)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    n_inner = 0
    for i, j, _ in pairs_within(h_train, h_train, same=True):
        if CO.pixel_corr(train[i][0], train[j][0]) >= CO.CONFIRM_CORR:
            parent[find(i)] = find(j)
            n_inner += 1

    # 3. stratified group split
    groups = defaultdict(list)
    for i in range(len(train)):
        if i not in dup_train:
            groups[find(i)].append(i)
    by_class = defaultdict(list)
    for g in groups.values():
        by_class[train[g[0]][1]].append(g)
    rng = random.Random(config.SEED)
    tr_idx, va_idx = [], []
    for label in sorted(by_class):
        gs = sorted(by_class[label], key=lambda g: str(train[g[0]][0]))
        rng.shuffle(gs)
        n_total = sum(len(g) for g in gs)
        taken = 0
        for g in gs:
            if taken < VAL_FRAC * n_total:
                va_idx += g
                taken += len(g)
            else:
                tr_idx += g

    def rel(lst, idx):
        return sorted(str(lst[i][0].relative_to(root)) for i in idx)

    out = {"train": rel(train, tr_idx), "val": rel(train, va_idx),
           "test": rel(test, range(len(test)))}
    for name, paths in out.items():
        (config.SPLITS_DIR / f"plantdoc_{name}.txt").write_text("\n".join(paths) + "\n")
    meta = {
        "protocol": "PlantVillage + PlantDoc train/ (minus test duplicates) for training; "
                    "PlantDoc official test/ untouched for testing",
        "seed": config.SEED, "val_frac": VAL_FRAC,
        "plantdoc_train_dir": len(train), "plantdoc_test_dir": len(test),
        "unreadable_skipped": len(skipped),
        "train_removed_as_test_duplicates": len(dup_train),
        "train_internal_duplicate_pairs": n_inner,
        "split_counts": {k: len(v) for k, v in out.items()},
        "duplicate_pairs_train_test": dup_pairs,
    }
    (config.SPLITS_DIR / "plantdoc_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "duplicate_pairs_train_test"}, indent=2))
    for p in dup_pairs[:10]:
        print(p)


if __name__ == "__main__":
    main()
