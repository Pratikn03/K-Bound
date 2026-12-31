"""Do zips of the run code look like the invented zips on which the whole analysis was tested?

  python3.11 compare_formats.py --run RESULTS_ZIP PREDICTIONS_ZIP... --invented RESULTS_ZIP PREDICTIONS_ZIP...

Every file name is reduced to its kind (model, stream seed, type and severity are taken out). For each kind the program compares: names of
the fields of a record and the types of their values; names, number types and shapes of the arrays. A shape is compared without the numbers
that a test makes smaller (conditions, long images, adapted values of the small network). Files that the analysis does not read are only listed.
"""
import argparse
import collections
import io
import json
import re
import zipfile

import numpy as np

# sizes that differ in a test: 3 instead of 32 conditions, 1 instead of 8 with batch 200, short long streams, the small network
FREE = {32: "C", 8000: "L", 9600: "P", 8448: "P"}


def kind(n):
    n = re.sub(r"(resnet18_s201|vgg16bn_s202)", "<model>", n)
    n = re.sub(r"seed\d", "seed<S>", n)
    n = re.sub(r"[a-z_]+_s[015](?=[_./])", "<block>", n)
    return re.sub(r"sessions/[A-D]/", "sessions/<X>/", re.sub(r"_[0-9a-zA-Z]{8}\.json$", "_<session>.json", n))


def name_of(v):
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    return {type(None): "null", str: "text", list: "list", dict: "object"}[type(v)]


def fields(rows, before=""):
    out = collections.defaultdict(set)
    for r in rows:
        for k, v in r.items():
            out[before + k].add(name_of(v))
            if isinstance(v, dict) and k in ("poem", "src"):
                for a, b in fields([v], before + k + ".").items():
                    out[a] |= b
    return out


def read(paths, small):
    records, arrays, other = collections.defaultdict(lambda: collections.defaultdict(set)), collections.defaultdict(lambda: collections.defaultdict(set)), set()
    for p in paths:
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                k = kind(n)
                if n.endswith(".jsonl"):
                    for a, b in fields(map(json.loads, z.read(n).splitlines())).items():
                        records[k][a] |= b
                elif n.endswith(".npz"):
                    with np.load(io.BytesIO(z.read(n)), allow_pickle=False) as q:
                        for a in q.files:
                            v = q[a]
                            arrays[k][a].add(("text" if v.dtype.kind == "U" else str(v.dtype), tuple(small.get(x, FREE.get(x, x)) if i < v.ndim else x for i, x in enumerate(v.shape))))
                else:
                    other.add(k)
    return records, arrays, other


p = argparse.ArgumentParser()
p.add_argument("--run", nargs="+", required=True)
p.add_argument("--invented", nargs="+", required=True)
p.add_argument("--conditions", type=int, default=3)
p.add_argument("--long-images", type=int, default=240)
a = p.parse_args()
R, I = read(a.run, {a.conditions: "C", a.long_images: "L", 176: "P"}), read(a.invented, {3: "C"})      # 3 methods and 3 conditions look alike in a test
faults = 0
for what, r, i in (("records", R[0], I[0]), ("arrays", R[1], I[1])):
    for k in sorted(set(r) | set(i)):
        if k not in r or k not in i:
            print(f"{what}: {k} only in the {'run' if k in r else 'invented'} zips")
            faults += k not in r
            continue
        for f in sorted(set(r[k]) | set(i[k])):
            x, y = r[k].get(f), i[k].get(f)
            if f == "invented" or x == y:
                continue
            if what == "arrays" and x and y and {(d, len(s)) for d, s in x} == {(d, len(s)) for d, s in y} and f in ("basic_pred", "basic_bn"):
                continue                                         # number of conditions with batch 200
            print(f"{what}: {k}: {f}: run {sorted(map(str, x)) if x else 'ABSENT'}, invented {sorted(map(str, y)) if y else 'ABSENT'}")
            faults += x is None
print("other files, run only:", sorted(R[2] - I[2]))
print("other files, invented only:", sorted(I[2] - R[2]))
print(f"{len(set(R[0]) & set(I[0]))} kinds of record files and {len(set(R[1]) & set(I[1]))} kinds of array files compared; {faults} things that the analysis was tested with are absent from the run")
