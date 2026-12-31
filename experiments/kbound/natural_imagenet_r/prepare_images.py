#!/usr/bin/env python3
"""ImageNet-R study of the K-Bound gate: the list of kept images and the pixel cache.

Label-free except for the class folder name, which is the label of an image. No model is run here.

Step 1 (protocol 2.2): byte-identical files. If the copies carry different class labels, all copies are
removed; if they carry the same label, the first path in alphabetical order is kept.
Step 2 (protocol 2.2b): near-copies, found without labels or model outputs: a 256-bit difference hash at most
12 bits apart, then a mean absolute difference of at most 8 grey levels at 32 x 32 pixels (flat images, with a
standard deviation below 8, are not matched). For a pair in different rendition types both images are removed.
For a pair within one type the first path is kept; if the classes differ, both are removed.
Step 3 (protocol 3.3): every kept image is converted to RGB, resized so that its shorter side is 256 (bilinear,
antialiased), centre-cropped to 224 and stored as unsigned 8-bit values, one array per rendition type.

Usage:
  python -I prepare_images.py --images DIR --out kept_images.json [--cache DIR] [--types art,cartoon]
DIR is the folder that holds the 200 class folders.
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

NAME = re.compile(r"^([a-z_]+)_(\d+)\.jpg$")


def rendition(file_name):
    m = NAME.match(file_name)
    if not m:
        raise ValueError(f"unexpected file name {file_name}")
    return m.group(1)


def fingerprint(path):
    data = Path(path).read_bytes()
    im = Image.open(path).convert("RGB")
    grey = np.asarray(im.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    small = np.asarray(im.resize((32, 32), Image.BILINEAR), dtype=np.uint8)
    return hashlib.sha256(data).hexdigest(), np.packbits(grey[:, 1:] > grey[:, :-1]), small


def crop(path):
    # torchvision's standard evaluation preprocessing on a Pillow image: shorter side to 256 with bilinear
    # interpolation (Pillow antialiases when it reduces), then a centre crop of 224.
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as F
    im = Image.open(path).convert("RGB")
    im = F.center_crop(F.resize(im, 256, interpolation=InterpolationMode.BILINEAR), 224)
    return np.asarray(im, dtype=np.uint8)


def kept_list(root, workers):
    files = sorted(p for p in root.glob("n*/*.jpg") if not p.name.startswith("."))
    ids = [f"{p.parent.name}/{p.name}" for p in files]
    cls = [p.parent.name for p in files]
    typ = [rendition(p.name) for p in files]
    with ProcessPoolExecutor(workers) as ex:
        fp = list(ex.map(fingerprint, map(str, files), chunksize=100))
    # step 1: exact copies
    groups = defaultdict(list)
    for i, f in enumerate(fp):
        groups[f[0]].append(i)
    drop_exact = set()
    n_groups_diff = n_groups_same = 0
    for g in groups.values():
        if len(g) > 1:
            if len({cls[i] for i in g}) > 1:
                drop_exact |= set(g)
                n_groups_diff += 1
            else:
                drop_exact |= set(sorted(g)[1:])
                n_groups_same += 1
    keep = [i for i in range(len(files)) if i not in drop_exact]
    # step 2: near copies among the kept images
    H = np.ascontiguousarray(np.stack([fp[i][1] for i in keep])).view(np.uint64)
    S = np.stack([fp[i][2] for i in keep]).astype(np.int16).reshape(len(keep), -1)
    flat = S.std(axis=1) < 8
    drop_near = set()
    pairs = Counter()
    for a in range(len(keep) - 1):
        if flat[a]:
            continue
        d = np.bitwise_count(H[a + 1:] ^ H[a]).sum(1)
        for j in np.flatnonzero(d <= 12):
            b = a + 1 + int(j)
            if np.abs(S[a] - S[b]).mean() > 8:
                continue
            ia, ib = keep[a], keep[b]
            if typ[ia] != typ[ib]:
                drop_near |= {ia, ib}
                pairs["different types"] += 1
            elif cls[ia] != cls[ib]:
                drop_near |= {ia, ib}
                pairs["same type, different classes"] += 1
            else:
                drop_near.add(max(ia, ib))
                pairs["same type, same class"] += 1
    final = [i for i in keep if i not in drop_near]
    wnids = sorted(set(cls))
    index = {w: k for k, w in enumerate(wnids)}
    kept = [dict(id=ids[i], type=typ[i], wnid=cls[i], label=index[cls[i]]) for i in final]
    summary = dict(files=len(files), exact_copy_groups_with_different_labels=n_groups_diff,
                   exact_copy_groups_with_same_label=n_groups_same, removed_as_exact_copies=len(drop_exact),
                   near_copy_pairs=dict(pairs), removed_as_near_copies=len(drop_near), kept=len(kept))
    return kept, wnids, summary


def eligibility(kept):
    """Protocol 2.3: at least 10 classes with 10 or more images, and at least 400 images left for the pool
    after the largest possible stream side (the larger of 64 images and half of the largest class plus 10)."""
    out = {}
    for t in sorted({k["type"] for k in kept}):
        counts = Counter(k["label"] for k in kept if k["type"] == t)
        n = sum(counts.values())
        big = max(counts.values())
        side = max(64, big // 2 + 10)
        out[t] = dict(images=n, classes_with_10_or_more=sum(c >= 10 for c in counts.values()), largest_class=big,
                      left_for_pool=n - side, eligible=(sum(c >= 10 for c in counts.values()) >= 10 and n - side >= 400))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache")
    ap.add_argument("--types", default="")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    root = Path(a.images)
    out = Path(a.out)
    if out.exists():
        doc = json.loads(out.read_text())
        kept = doc["images"]
        print("kept list read from", out.name, len(kept))
    else:
        kept, wnids, summary = kept_list(root, a.workers)
        doc = dict(schema="kbound-imagenet-r-kept-images-v1", summary=summary, eligibility=eligibility(kept),
                   wnids=wnids, images=kept)
        out.write_text(json.dumps(doc))
        print(json.dumps(summary, indent=1))
        for t, e in doc["eligibility"].items():
            print(f"{t:11s} {e}")
    if a.cache:
        cache = Path(a.cache)
        cache.mkdir(parents=True, exist_ok=True)
        types = [t for t in a.types.split(",") if t] or sorted({k["type"] for k in kept})
        for t in types:
            rows = sorted((k for k in kept if k["type"] == t), key=lambda k: k["id"])
            target = cache / f"{t}.npy"
            if target.exists() and (cache / f"{t}.json").exists():
                print("cache exists:", t)
                continue
            with ProcessPoolExecutor(a.workers) as ex:
                arr = np.stack(list(ex.map(crop, (str(root / r["id"]) for r in rows), chunksize=50)))
            np.save(target, arr)
            (cache / f"{t}.json").write_text(json.dumps(dict(ids=[r["id"] for r in rows], labels=[r["label"] for r in rows])))
            print(f"cached {t}: {arr.shape}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
