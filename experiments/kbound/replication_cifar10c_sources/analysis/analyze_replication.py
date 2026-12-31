#!/usr/bin/env python3
"""Analysis of the CIFAR-10-C replication on three source checkpoints (protocol/PROTOCOL_v2.md; its statement
numbers are given in brackets). README.md explains the modes and the output files, CHOICES.md the open choices.

    python3.11 analyze_replication.py --results FOLDER_OR_ZIP                 the real analysis, once
    python3.11 analyze_replication.py --g4                                    gate G4: saved records of M0 only
    python3.11 analyze_replication.py --m0-compare --results FOLDER_OR_ZIP    M0c against M0s; opens no M101 or M102
    python3.11 analyze_replication.py --make-invented DIR                     invented records for a dry run
    python3.11 analyze_replication.py --dry-run --results DIR --out DIR2      invented records only
    python3.11 analyze_replication.py --print-freeze                          the entry "analysis" for FREEZE_COLAB.json

Names: M0s = the saved panel as published; M0c = the rerun of the same checkpoint; M101, M102 = the new checkpoints.
B = adapted minus frozen accuracy. All fits, splits, radii, gates and tests come from functions of the repository,
imported and not changed. At most two worker processes; nothing uses a GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import sys
import tempfile
import zipfile
from fractions import Fraction
from itertools import combinations, product
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
KB = STUDY.parent
REPO = KB.parents[1]
sys.path[:0] = [str(REPO), str(STUDY / "colab")]


def _module(path):
    """Import a repository script by path. All of them only define things when imported."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = m
    spec.loader.exec_module(m)
    return m


s7 = _module(KB / "revision_r5_paper_support/s7_unseen_type_designs.py")     # U2, U3; loads e1 (U1) and the simple gates
CI = _module(REPO / "docs/research/kbound/scripts/analyze_current_policy_cluster_inference.py")     # bootstrap, sign flip, Holm
import check_against_saved as CAS  # noqa: E402  (rule and summary of gate G2)
import kb_common as K  # noqa: E402  (names and order of the grid)

from kga.calibration_value import digest, exact_radius, grouped_roles, semantic_group  # noqa: E402
from kga.crossfit import _stable_order, controlled_grid_crossfit  # noqa: E402

E1, R4 = s7.E1, s7.R4

# ---- places
FREEZE = STUDY / "protocol/FREEZE_COLAB.json"
PROTOCOL = STUDY / "protocol/PROTOCOL_v2.md"
AMENDMENTS = STUDY / "protocol/AMENDMENTS.md"
BUNDLE = STUDY / "colab/colab_bundle.zip"
RESULTS = STUDY / "results"
G4_REPORT = HERE / "G4_REPORT.json"
SAVED = KB / "results/reconciled_panels_v1/source/cifar10c"
MARKER = "INVENTED.txt"

# ---- fixed by the protocol
VERSIONS = dict(python="3.11.14", numpy="2.3.5", scipy="1.17.1", scikit_learn="1.9.0")                  # 4.1
CROSSFIT_SHA256 = "a82b16337e12f469f09b732caaa7c8305ff05edac8713fe2f4b2d12ff33ec5ac"                     # 4.2
ALPHA, N_BOOT, N_ASSIGN, CAL_SHARE, WORKERS = 0.10, 20_000, 100, 0.30, 2
SEEDS, ADAPTERS, TYPES, CONDITIONS = K.SEEDS, K.METHODS, K.CORRUPTIONS, K.all_conditions()
EVAL_IMAGES = 2000                                                                                       # 2.1
CKPT = {"M0": "original", "M101": "seed101", "M102": "seed102"}                                          # 1.3
NEW = ("M101", "M102")
NAME = {"tent": "Tent", "eata": "EATA", "sar": "SAR"}
BOOT_SEED = {a: 20260827 + 10 * i for i, a in enumerate(ADAPTERS)}                                       # 4.3; +1 for always freeze
GATES = {"confidence_gate": "Confidence", "entropy_gate": "Entropy", "drift_kl_gate": "Drift/KL", "atc_style_gate": "ATC-style"}
MIN_ENV_CELLS = 300                                                                                      # 2.4
assert (E1.ALPHA, s7.ALPHA, s7.CAL_SHARE) == (ALPHA, ALPHA, CAL_SHARE)
assert E1.GBRT["A"] == dict(n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)

REFERENCE = {   # gate G4: 4.2 and 4.4
    "tent": dict(regret_pp=0.1804, adapt=1094, freeze=333, abstain=733, inclusion_pct=90.42, point_false_adapt=94,
                 U1_inclusion_pct=60.69, U3_inclusion_pct=88.10, U3_gap_always_adapt_pp=0.2215, U3_false_adapt=0),
    "eata": dict(regret_pp=0.1600, adapt=1208, freeze=120, abstain=832, inclusion_pct=90.42, point_false_adapt=67,
                 U1_inclusion_pct=54.44, U3_inclusion_pct=88.15, U3_gap_always_adapt_pp=-0.5263, U3_false_adapt=0),
    "sar": dict(regret_pp=0.1682, adapt=1427, freeze=0, abstain=733, inclusion_pct=89.72, point_false_adapt=145,
                U1_inclusion_pct=49.54, U3_inclusion_pct=91.67, U3_gap_always_adapt_pp=-1.3116, U3_false_adapt=0)}
LOCAL_PATH = re.compile("|".join(["/Users/", "/home/", "/private/", "/Volumes/", "/content/", re.escape(str(Path.home()))]))
T0_REFERENCE = {"tent": 90.7, "eata": 89.8, "sar": 91.0}                                                 # 5.5; not part of G4


def say(*a):
    print(*a, flush=True)


# ================================================================ freeze, versions, files
def sha256(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256(Path(path).read_bytes())


def versions():
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__)


def check_versions():
    if versions() != VERSIONS:
        sys.exit(f"refused: software versions {versions()} are not those of protocol 4.1, {VERSIONS}")
    if sha256_file(REPO / "kga/crossfit.py") != CROSSFIT_SHA256:
        sys.exit("refused: kga/crossfit.py is not the file named in protocol 4.2")


def repository_files():
    """This script and every repository file loaded so far: relative path -> SHA-256."""
    files = {Path(__file__).resolve()}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and f.endswith(".py") and Path(f).is_absolute() and Path(f).resolve().is_relative_to(REPO):
            if (STUDY / "analysis/tests") not in Path(f).resolve().parents:
                files.add(Path(f).resolve())
    return {f.relative_to(REPO).as_posix(): sha256_file(f) for f in sorted(files)}


def read_freeze():
    if not FREEZE.exists():
        sys.exit("refused: protocol/FREEZE_COLAB.json does not exist")
    return json.loads(FREEZE.read_text())


def saved_files():
    """The 15 files behind M0s: relative path -> SHA-256. They are part of the freeze, like the code [0.3, 4.7]."""
    return {f.relative_to(REPO).as_posix(): sha256_file(f) for f in (SAVED / f"per_condition_cifar10c_{a}_seed{s}.json" for a in ADAPTERS for s in SEEDS)}


def check_freeze():
    """[0.3] Called before any record of M101 or M102 is opened, and again after the analysis."""
    entry = read_freeze().get("analysis")
    if not isinstance(entry, dict) or not isinstance(entry.get("sha256"), dict):
        sys.exit('refused: FREEZE_COLAB.json has no key "analysis" with the hashes of the analysis code (protocol 0.3)')
    for f, h in repository_files().items():
        if entry["sha256"].get(f) != h:
            sys.exit(f"refused: FREEZE_COLAB.json does not hold the current hash of {f} (protocol 0.3)")
    if entry.get("saved_records_sha256") != saved_files():
        sys.exit("refused: FREEZE_COLAB.json does not hold the current hashes of the saved records of M0 (protocol 0.3)")
    if read_freeze()["files_of_the_bundle"].get("protocol/PROTOCOL_v2.md") != sha256_file(PROTOCOL):
        sys.exit("refused: the protocol is not the frozen one")
    g4 = json.loads(G4_REPORT.read_text()) if G4_REPORT.exists() else {}
    if g4.get("passed") is not True or g4.get("code_sha256") != repository_files() or g4.get("saved_records_sha256") != saved_files():
        sys.exit("refused: analysis/G4_REPORT.json does not show that this code passed gate G4 on these saved records (protocol 0.3, 3.3)")
    if entry.get("g4_report_sha256") not in (None, sha256_file(G4_REPORT)):
        sys.exit("refused: G4_REPORT.json is not the frozen one")


def draw_hashes():
    """The stored draw hashes, from the frozen bundle."""
    name = "reference/draw_hashes.json"
    with zipfile.ZipFile(BUNDLE) as z:
        data = z.read(name)
    if sha256(data) != read_freeze()["files_of_the_bundle"][name]:
        sys.exit("refused: the draw hashes in colab_bundle.zip are not the frozen ones")
    return json.loads(data)["draws"]


def expected_manifest(ckpt):
    """The field "fixed" that the frozen runner writes [2.1, 2.3, 2.4, 2.7]."""
    f = read_freeze()["files_of_the_bundle"]
    return dict(checkpoint_sha256=f[K.CHECKPOINTS[CKPT[ckpt]]], generator_sha256=f[K.GENERATOR], runner_sha256=f["run_replication.py"], methods=K.METHODS,
                eval_pool=EVAL_IMAGES, eval_chunk=512, stream_batches_require_gradient=True, float32_shortcuts_tf32=False)


# ================================================================ results folder or zip [2.7]
class Source:
    """Reads a results folder or zip. Files of M101 and M102 can be read only after unlock()."""

    def __init__(self, path):
        self.path, self.locked, self.opened = Path(path), True, []
        if self.path.is_dir():
            self.zip = None
            self.names = sorted(p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file())
        elif zipfile.is_zipfile(self.path):
            self.zip = zipfile.ZipFile(self.path)
            self.names = sorted(self.zip.namelist())
        else:
            sys.exit("refused: --results is neither a folder nor a zip")
        self.manifest = json.loads(self._bytes("MANIFEST.json")) if "MANIFEST.json" in self.names else None
        if self.zip and not self.manifest:
            sys.exit("refused: the zip holds no MANIFEST.json")
        self.sums = {f["file"]: f["sha256"] for f in self.manifest["files"]} if self.manifest else {}
        if self.zip and set(self.sums) != set(self.names) - {"MANIFEST.json"}:
            sys.exit("refused: the zip does not hold exactly the files named in its manifest")

    def _bytes(self, name):
        return self.zip.read(name) if self.zip else (self.path / name).read_bytes()

    def unlock(self):
        self.locked = False

    def read(self, name):
        if self.locked and ("seed101" in name or "seed102" in name) and not name.startswith("reports/gradient_guard_"):
            raise PermissionError(f"{name} may not be opened yet (protocol 0.3)")
        data = self._bytes(name)
        if name in self.sums and sha256(data) != self.sums[name]:
            sys.exit(f"refused: {name} is damaged (its hash is not the one in MANIFEST.json)")
        self.opened.append(name)
        return data

    def json(self, name):
        return json.loads(self.read(name)) if name in self.names else None

    @property
    def invented(self):
        return MARKER in self.names


def block_path(ckpt, seed, file="cells.jsonl"):
    return f"records/{CKPT[ckpt]}/seed{seed}/{file}"


def read_block(src, ckpt, seed, invented):
    """Records of one block. An unfinished last line is ignored, as in the runner; the mark must fit the mode."""
    name = block_path(ckpt, seed)
    if name not in src.names:
        return []
    lines = src.read(name).split(b"\n")
    lines.pop()
    out = []
    for i, line in enumerate(lines, 1):
        try:
            r = json.loads(line)
        except ValueError:
            sys.exit(f"refused: line {i} of {name} is damaged")
        if (r.get("invented") is True) != invented:
            sys.exit(f"refused: line {i} of {name} is " + ("not marked as invented; a dry run takes invented records only" if invented
                                                            else "marked as invented data"))
        if not invented and "INVENTED" in str(r.get("device_name")).upper():
            sys.exit(f"refused: line {i} of {name} names an invented GPU")
        out.append(r)
    return out


def check_block(records, manifest, ckpt, seed, draws, invented=False):
    """Problems of form, without outcomes. Empty = the block is complete [2.7, 2.10, 2.11]."""
    want = {(c, m) for c in CONDITIONS for m in ADAPTERS}
    seen, bad = set(), []
    for r in records:
        key = (r["condition"], r["method"])
        whole = all(K.finite(r[k]) and 0 <= r[k] <= 1 and abs(r[k] - round(EVAL_IMAGES * r[k]) / EVAL_IMAGES) <= 1e-6 for k in ("a0", "a_adapted"))
        tests = {"not planned": key in want, "present twice": key not in seen,
                 "wrong checkpoint or stream seed": (r["checkpoint"], r["stream_seed"], r["seed"]) == (CKPT[ckpt], seed, seed),
                 "wrong benchmark": r.get("benchmark") == "cifar10c", "not computed on an NVIDIA GPU": r.get("device") == "cuda",
                 "wrong stream": draws[str(seed)].get(r["condition"]) == r["draw_sha"],
                 "wrong features": r["Z_names"] == K.Z_NAMES and len(r["Z"]) == 11,
                 "B not finite": all(K.finite(r[k]) for k in ("B", "a0", "a_adapted")),
                 "an accuracy is not a whole number of the 2,000 images": whole,
                 "B is not the difference of the accuracies": not all(K.finite(r[k]) for k in ("B", "a0", "a_adapted")) or abs(r["B"] - (r["a_adapted"] - r["a0"])) < 1e-9}
        seen.add(key)
        bad += [f"{'|'.join(key)}: {k}" for k, ok in tests.items() if not ok]
    if want - seen:
        bad.append(f"{len(want - seen)} of {len(want)} cells missing")
    fixed = (manifest or {}).get("fixed", {})
    bad += [f"manifest.json: {k} is not the frozen one" for k, v in expected_manifest(ckpt).items() if records and fixed.get(k) != v]
    if records and not invented and not (manifest or {}).get("sessions"):
        bad.append("manifest.json: no session")
    return bad


def parse_stop(text):
    """[2.9, 2.11] The last stop entry of AMENDMENTS.md, in the form given in README.md; None if there is none."""
    parts = re.split(r"(?m)^## ", text)
    entries = [p for p in parts[1:] if p.split("\n", 1)[0].strip().upper() == "STOP"]
    if not entries:
        return None
    field = lambda k: (re.search(rf"(?mi)^{k}:[ \t]*(\S.*)$", entries[-1]) or [None, ""])[1].strip()  # noqa: E731
    e = dict(date=field("date"), reason=field("reason"), signed=field("signed"),
             blocks=sorted(b.strip() for b in field("blocks complete").split(",") if b.strip() and b.strip() != "none"))
    if not re.fullmatch(r"\d{4}-\d\d-\d\d", e["date"]) or not e["signed"]:
        sys.exit("refused: the stop entry in AMENDMENTS.md lacks a date (YYYY-MM-DD) or a signature (protocol 2.9, 2.11)")
    if not re.match(r"(time|hardware|failed cell)\b", e["reason"], re.I):
        sys.exit("refused: the reason of the stop entry must begin with time, hardware or failed cell (protocol 2.11)")
    if "no outcome of m101 or m102 opened" not in " ".join(entries[-1].lower().split()):
        sys.exit('refused: the stop entry does not state "no outcome of M101 or M102 opened" (protocol 2.11)')
    return e


def select_seeds(complete, amendments):
    """[2.11] complete: set of (checkpoint, seed). Returns the stream seeds analysed, those of M0c, and the stop entry."""
    everything = {(c, s) for c in CKPT for s in SEEDS}
    if complete == everything:
        return list(SEEDS), list(SEEDS), None
    stop = parse_stop(amendments)
    if stop is None:
        gone = ", ".join(K.job_name(CKPT[c], s) for c, s in sorted(everything - complete))
        sys.exit(f"refused: blocks not complete ({gone}) and no stop entry in AMENDMENTS.md (protocol 2.9, 2.11)")
    found = sorted(K.job_name(CKPT[c], s) for c, s in complete)
    if stop["blocks"] != found:
        sys.exit(f"refused: the stop entry names other complete blocks than those found: {', '.join(found) or 'none'}")
    seeds = [s for s in SEEDS if all((c, s) in complete for c in NEW)]
    return seeds, [s for s in seeds if ("M0", s) in complete], stop


# ================================================================ panels
ENV_KEYS = ("device_name", "python", "torch", "cuda", "cudnn", "torchvision", "numpy")


def panel(records, adapter, seeds):
    """Arrays of one adapter, by stream seed and then in the order of the grid, whatever the order of the file."""
    pos = {c: i for i, c in enumerate(CONDITIONS)}
    seed_of = lambda r: r.get("stream_seed", r["seed"])  # noqa: E731
    rows = sorted((r for r in records if r["method"] == adapter and seed_of(r) in seeds), key=lambda r: (seed_of(r), pos[r["condition"]]))
    col = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    d = dict(B=col("B"), a0=col("a0"), aa=col("a_adapted"), Z=np.array([r["Z"] for r in rows], float).reshape(len(rows), 11),
             seed=np.array([seed_of(r) for r in rows], int), cond=np.array([r["condition"] for r in rows], str),
             ids=np.array([f"{adapter}|seed={seed_of(r)}|condition={r['condition']}" for r in rows], str),
             env=np.array([", ".join(f"{k} {r[k]}" for k in ENV_KEYS) if "device_name" in r else "saved" for r in rows], str))
    d["type"] = np.array([c.split("|")[0] for c in d["cond"]], str)
    d["group"] = np.array([semantic_group(c) for c in d["cond"]], str)
    d["finite"] = np.isfinite(d["Z"]).all(1)
    return d


def take(d, m):
    return {k: v[m] for k, v in d.items()}


def load_saved():
    """M0s: the published records, per adapter and stream seed."""
    out = []
    for a in ADAPTERS:
        for s in SEEDS:
            rec = json.loads((SAVED / f"per_condition_cifar10c_{a}_seed{s}.json").read_text())["records"]
            assert [r["condition"] for r in rec] == CONDITIONS and all((r["seed"], r["method"]) == (s, a) and r["Z_names"] == K.Z_NAMES for r in rec)
            out += rec
    return out


# ================================================================ work done in the worker processes
def job_primary(d, k):
    """[4.2; 4.8 for k > 0] One stream seed, cells with finite features only."""
    ids = d["ids"].tolist() if k == 0 else [f"salt={k}|{i}" for i in d["ids"]]
    q = controlled_grid_crossfit(d["Z"], d["B"], sample_ids=ids, alpha=ALPHA, n_folds=5, n_estimators=250, max_depth=2,
                                 learning_rate=0.05, subsample=0.8, random_state=0)
    if q.protocol["status"] != "ok":
        raise RuntimeError(f"cross-fit failed: {q.protocol.get('reason')}")
    assert (q.action.astype(str) == actions(q.prediction, q.radius)).all()
    folds = [f["score_ids_sha256"] for f in q.protocol["folds"]]
    return q.prediction, q.radius, folds


def job_u1(d, adapter):
    """[4.4] U1: e1_coverage_factorial, variant shared/family/B, split salt 0, with its own functions."""
    rows = [dict(id=digest([f"cifar10c/{adapter}", int(s), c]), group=g, environment=t, z=z, B=b, y=aa - a0, i=i)
            for i, (s, c, g, t, z, b, aa, a0) in enumerate(zip(d["seed"], d["cond"].tolist(), d["group"].tolist(), d["type"].tolist(),
                                                               d["Z"], d["B"], d["aa"], d["a0"], strict=True))]
    p, r = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for t in sorted({q["environment"] for q in rows}):
        roles = grouped_roles([q for q in rows if q["environment"] != t], salt=f"environment:{t}:all:all")
        score = [q for q in rows if q["environment"] == t]
        pred, rad, *_ = E1.fit_eval(roles["fit"], roles["cal"], score, "B", "y")
        i = [q["i"] for q in score]
        p[i], r[i] = pred, rad
    return p, r


def job_u23(d, adapter, seed, t):
    """[4.4] U2 = D2 and U3 = D3 of s7_unseen_type_designs, by its function held_out; its by-product D3b is off."""
    before = s7.load, s7.N_DIV
    s7.load, s7.N_DIV = (lambda _panel, _cand: d), 0
    try:
        _, te, out = s7.held_out(("P1", adapter, seed, t))
    finally:
        s7.load, s7.N_DIV = before
    return te, out["D2"][:2], out["D3"][:2]


def job_transfer(fit, cal, crossed, Z):
    """[4.5] Radius from cal with the final model (T0-T3), or from models fitted on one checkpoint and scored on the other (T4)."""
    m = s7.fit(*fit)
    res = [np.abs(m.predict(cal[0]) - cal[1])] if cal else [np.abs(s7.fit(*f).predict(c[0]) - c[1]) for f, c in crossed]
    return m.predict(Z), exact_radius(np.concatenate(res), ALPHA)


def work(job):
    return globals()[job[0]](*job[1:])


class Pool:
    """map() over at most two worker processes, results in the order of the jobs; workers=0 runs in this process."""

    def __init__(self, workers):
        self.pool = get_context("spawn").Pool(min(workers, WORKERS)) if workers else None

    def map(self, jobs):
        return self.pool.map(work, jobs, chunksize=4) if self.pool else [work(j) for j in jobs]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        if self.pool:
            self.pool.terminate()
            self.pool.join()


# ================================================================ measures [4.1 to 4.3]
def actions(p, r):
    with np.errstate(invalid="ignore"):
        return np.where(p - r > 0, "ADAPT", np.where(p + r < 0, "FREEZE", "ABSTAIN"))


def images(acc):
    """[4.1] Accuracies as whole images of the 2,000. The runner stores them as 32-bit numbers, off by up to 3e-8; without
    this step an exact tie is decided by that noise. Everything that is scored is summed in whole images."""
    acc = np.asarray(acc, float)
    k = np.rint(EVAL_IMAGES * acc)
    if not (np.abs(acc - k / EVAL_IMAGES) <= 1e-6).all():
        raise ValueError("an accuracy is not a whole number of the 2,000 evaluation images")
    return k.astype(np.int64)


def benefit_images(d):
    return images(d["aa"]) - images(d["a0"])


def points(total, cells):
    """A sum of images over cells as a mean in percentage points."""
    return float(Fraction(100 * int(total), EVAL_IMAGES * int(cells)))


def regret(k, adapt):
    """In images per cell."""
    return np.maximum(k, 0) - k * adapt


def gap_interval(d, diff, seed):
    """[4.3] diff: comparator minus KGA per cell, in whole images. Types have equal numbers of cells, so sums by type stand for
    means by type, and zeros and ties are exact in the interval and in the sign-flip test."""
    types = sorted(set(d["type"].tolist()))
    assert len({int((d["type"] == t).sum()) for t in types}) == 1, "types have unequal numbers of cells"
    e = np.array([diff[d["type"] == t].sum() for t in types], float)
    to_pp = 100 * len(types) / (EVAL_IMAGES * len(diff))
    b = CI.cluster_bootstrap_ci(e, n_boot=N_BOOT, seed=seed, ci_level=0.95)
    half = float(stats.t.ppf(0.975, len(e) - 1) * e.std(ddof=1) / math.sqrt(len(e)))
    lo, hi = (to_pp * v for v in b["ci"])
    t = [to_pp * float(e.mean() - half), to_pp * float(e.mean() + half)]
    side = lambda c: "above" if c[0] > 0 else "below" if c[1] < 0 else "includes zero"  # noqa: E731
    return dict(mean_of_type_means_pp=points(diff.sum(), len(diff)), bootstrap95_pp=[lo, hi], bootstrap_seed=seed, resolved=side((lo, hi)) != "includes zero",
                t95_pp=t, t_interval_agrees=side(t) == side((lo, hi)), by_type_pp={k: to_pp * float(v) for k, v in zip(types, e, strict=True)},
                sign_flip_p_one_sided=CI.exact_sign_flip_pvalue(e))


def measure(d, p, r, adapter):
    """Everything of 4.2 except the simple gates. A cell without a prediction counts as ABSTAIN and as not included [2.10].
    Regrets, gaps and signs of B are counted in whole images (k); inclusion, as the fits, uses the stored B."""
    B, k, act = d["B"], benefit_images(d), actions(p, r)
    ok = np.isfinite(p) & np.isfinite(r)
    with np.errstate(invalid="ignore"):
        ad, fr, inc, point = act == "ADAPT", act == "FREEZE", ok & (np.abs(p - B) <= r), ok & (p > 0)
    n, one = len(B), np.ones(len(B), bool)
    reg = {c: regret(k, a) for c, a in (("kga", ad), ("always_adapt", one), ("always_freeze", ~one), ("point_rule", point))}
    S = {c: int(v.sum()) for c, v in reg.items()}
    gap = {c: S[c] - S["kga"] for c in ("always_adapt", "always_freeze")}
    return dict(
        cells=n, mean_B_pp=points(k.sum(), n), cells_B_not_positive=int((k <= 0).sum()), cells_B_positive=int((k > 0).sum()),
        regret_pp={c: points(v, n) for c, v in S.items()}, regret_images=S, gap_pp={c: points(v, n) for c, v in gap.items()}, gap_images=gap,
        intervals={c: gap_interval(d, reg[c] - reg["kga"], BOOT_SEED[adapter] + i) for i, c in enumerate(gap)},
        adapt=int(ad.sum()), freeze=int(fr.sum()), abstain=int(n - ad.sum() - fr.sum()),
        adapt_count_over_cells_B_positive=float(ad.sum() / max((k > 0).sum(), 1)), share_of_cells_B_positive_adapted=float((ad & (k > 0)).sum() / max((k > 0).sum(), 1)),
        false_adapt=int((ad & (k <= 0)).sum()), false_freeze=int((fr & (k >= 0)).sum()), included=int(inc.sum()), inclusion_pct=100 * float(inc.mean()),
        inclusion_by_type_pct={t: 100 * float(inc[d["type"] == t].mean()) for t in sorted(set(d["type"].tolist()))},
        mean_radius_pp=100 * float(r[ok].mean()) if ok.any() else None, point_rule_adapt=int(point.sum()), point_rule_false_adapt=int((point & (k <= 0)).sum()),
        mean_signed_error_pp=100 * float((p[ok] - B[ok]).mean()) if ok.any() else None)


def simple_gates(d):
    """[4.2] The four gates of rule_comparison.py. Two versions for a cell with a non-finite feature (CHOICES.md, 5):
    'own': the gate uses its own features if they are finite; 'frozen': every gate keeps the frozen model there."""
    d = dict(d, Z=d["Z"].copy())
    Z, fin = d["Z"], d["finite"]
    lost = ~np.isfinite(Z[:, [R4.PRE_CONF, R4.POST_CONF]]).all(1)
    Z[np.ix_(lost, [R4.PRE_CONF, R4.POST_CONF])] = 0.0                       # equal: both confidence gates keep the frozen model
    Z[~np.isfinite(Z[:, R4.MKL]), R4.MKL] = np.inf
    Z[~np.isfinite(Z[:, R4.ENT_DROP]), R4.ENT_DROP] = 0.0
    drift, atc, _ = R4.tuned_gates(d, [(d["type"] == t, (d["type"] != t) & fin) for t in sorted(set(d["type"].tolist()))])
    act = dict(confidence_gate=Z[:, R4.POST_CONF] > Z[:, R4.PRE_CONF], entropy_gate=Z[:, R4.ENT_DROP] > 0,
               drift_kl_gate=drift == "ADAPT", atc_style_gate=atc == "ADAPT")
    k = benefit_images(d)

    def one(a):
        total = int(regret(k, a).sum())
        return dict(regret_pp=points(total, len(k)), regret_images=total, adapt=int(a.sum()), false_adapt=int((a & (k <= 0)).sum()))
    return {v: {g: one(a & keep) for g, a in act.items()} for v, keep in (("own", np.ones(len(k), bool)), ("frozen", fin))}


def spread(v):
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))


def analyse_panels(panels, pool, assignments=0, skip=()):
    """[4.2 to 4.4, 4.8] panels: checkpoint -> adapter -> arrays. Names in skip get no fold sensitivity."""
    jobs, where = [], []
    for c, by in panels.items():
        for a, d in by.items():
            f = np.flatnonzero(d["finite"])
            e = take(d, f)
            strip = {k: e[k] for k in ("Z", "B", "ids")}
            for s in sorted(set(d["seed"].tolist())):
                m = e["seed"] == s
                for k in range(1 + (0 if c in skip else assignments)):
                    jobs.append(("job_primary", take(strip, m), k))
                    where.append((c, a, "primary", k, f[m]))
                jobs += [("job_u23", take(e, m), a, s, t) for t in sorted(set(e["type"][m].tolist()))]
                where += [(c, a, "U23", None, f[m])] * (len(jobs) - len(where))
            jobs.append(("job_u1", {k: v for k, v in e.items() if k != "env"}, a))
            where.append((c, a, "U1", None, f))
    raw = {}
    def put(c, a, design, i, p, r):
        x = raw.setdefault((c, a, design), np.full((2, len(panels[c][a]["B"])), np.nan))
        x[0, i], x[1, i] = p, r
    folds = {}
    for (c, a, what, k, idx), res in zip(where, pool.map(jobs), strict=True):
        if what == "U23":
            te, d2, d3 = res
            put(c, a, "U2", idx[te], *d2)
            put(c, a, "U3", idx[te], *d3)
        else:
            put(c, a, (what, k) if what == "primary" else what, idx, res[0], res[1])
            if what == "primary" and k == 0:
                folds.setdefault((c, a), []).extend(res[2])
    out = {}
    for c, by in panels.items():
        out[c] = {}
        for a, d in by.items():
            q = dict(primary=measure(d, *raw[c, a, ("primary", 0)], a), gates=simple_gates(d),
                     unseen={u: measure(d, *raw[c, a, u], a) for u in ("U1", "U2", "U3")},
                     folds_sha256=sha256(json.dumps(folds[c, a]).encode()), cells_not_finite=int((~d["finite"]).sum()))
            if assignments and c not in skip:
                b = benefit_images(d)
                total = lambda a: int(regret(b, a).sum())  # noqa: E731,B023
                rows = []
                for k in range(1, assignments + 1):
                    p, r = raw[c, a, ("primary", k)]
                    ad = actions(p, r) == "ADAPT"
                    kga, n = total(ad), len(b)
                    with np.errstate(invalid="ignore"):
                        rows.append(dict(regret_kga_pp=points(kga, n), gap_always_adapt_pp=points(total(np.ones(n, bool)) - kga, n),
                                         gap_always_freeze_pp=points(total(np.zeros(n, bool)) - kga, n), false_adapt=int((ad & (b <= 0)).sum()), inclusion_pct=100 * float((np.abs(p - d["B"]) <= r).mean())))
                q["fold_sensitivity"] = dict(assignments=assignments, **{k: spread([x[k] for x in rows]) for k in rows[0]})
            q["raw"] = dict(p=raw[c, a, ("primary", 0)][0], r=raw[c, a, ("primary", 0)][1])
            out[c][a] = q
        if set(by) == set(ADAPTERS):                                      # Holm over the six contrasts of a checkpoint [4.3]
            iv = {(a, k): out[c][a]["primary"]["intervals"][k] for a in by for k in ("always_adapt", "always_freeze")}
            for key, v in CI.holm_adjust({k: x["sign_flip_p_one_sided"] for k, x in iv.items()}).items():
                iv[key]["sign_flip_p_holm_over_six"] = v
    return out


# ================================================================ transfer between source models [4.5]
def row_ids(ckpt, d, idx):
    return [f"{ckpt}|{i}" for i in d["ids"][idx]]


def assert_disjoint(ids, target, scored_seed, target_allowed=False):
    """[4.5] Development rows contain neither the target checkpoint (except T0) nor the scored stream seed."""
    for i in ids:
        ckpt, _, seed, _ = i.split("|", 3)
        if ckpt == target and not target_allowed:                            # raised, not asserted: python -O removes assert
            raise AssertionError(f"development row of the target checkpoint: {i}")
        if seed == f"seed={scored_seed}":
            raise AssertionError(f"development row of the scored stream seed: {i}")


def development_seed(S, seeds, has):
    """[4.5] The next analysed stream seed in cyclic order. A seed that a source lacks is passed over (CHOICES.md, 9)."""
    i = seeds.index(S)
    return next((s for s in (seeds[(i + k) % len(seeds)] for k in range(1, len(seeds))) if all(s in h for h in has)), None)


def transfer_plan(names):
    out = [("T0", (c,), c) for c in names]
    out += [(t, (a, c), c) for t in ("T1", "T2") for c in names for a in names if a != c]
    out = [(t, src[:1], c) for t, src, c in out]
    if len(names) == 3:
        out += [(t, tuple(a for a in names if a != c), c) for t in ("T3", "T4") for c in names]
    return out


def transfer(panels, seeds, pool):
    """T0 to T4 by adapter. T0 to T3 in two versions of the order of the fitting rows; T4 has no split and no salt, so it has the
    order of the grid only (CHOICES.md, 6)."""
    names = [c for c in CKPT if c in panels]
    jobs, where, info = [], [], {}
    for a in ADAPTERS:
        D = {c: panels[c][a] for c in names}
        has = {c: set(D[c]["seed"].tolist()) for c in names}
        for design, sources, target in transfer_plan(names):
            for order in (("grid", "hash") if design != "T4" else ("grid",)):
                key = (a, design, sources, target, order)
                info[key] = dict(fit=[], cal=[], missing=[], n=[])
                for S in sorted(has[target] & set(seeds)):
                    dev = development_seed(S, seeds, [has[c] for c in sources])
                    if dev is None:
                        info[key]["missing"].append(S)
                        continue
                    for t in (TYPES if design == "T2" else [None]):
                        te = np.flatnonzero((D[target]["seed"] == S) & D[target]["finite"] & ((D[target]["type"] == t) | (t is None)))
                        if not len(te):
                            continue
                        rows = {c: np.flatnonzero((D[c]["seed"] == dev) & D[c]["finite"] & ((D[c]["type"] != t) | (t is None))) for c in sources}
                        XY = lambda part: (np.concatenate([D[c]["Z"][i] for c, i in part]), np.concatenate([D[c]["B"][i] for c, i in part]))  # noqa: E731,B023
                        if design == "T4":
                            fit, cal, (x, y) = [(c, rows[c]) for c in sources], [], sources
                            crossed = [(XY([(x, rows[x])]), XY([(y, rows[y])])), (XY([(y, rows[y])]), XY([(x, rows[x])]))]
                            cal_ids = [i for c in sources for i in row_ids(c, D[c], rows[c])]
                        else:
                            salt = f"loco:{a}|{target}|seed={dev}" if design == "T3" else f"transfer:{a}|{sources[0]}|seed={dev}"
                            groups = sorted({g for c in sources for g in D[c]["group"][rows[c]].tolist()})
                            groups = [groups[i] for i in _stable_order(groups, salt=salt, random_state=0)]
                            chosen = groups[:math.ceil(CAL_SHARE * len(groups))]
                            fit = [(c, i[~np.isin(D[c]["group"][i], chosen)]) for c, i in rows.items()]
                            cal = [(c, i[np.isin(D[c]["group"][i], chosen)]) for c, i in rows.items()]
                            if order == "hash":
                                rank = {g: i for i, g in enumerate(groups)}
                                fit = [(c, np.array(sorted(i, key=lambda q: rank[D[c]["group"][q]]))) for c, i in fit]  # noqa: B023
                            crossed = None
                            cal_ids = [i for c, q in cal for i in row_ids(c, D[c], q)]
                            info[key]["n"].append(len(chosen))
                        fit_ids = [i for c, q in fit for i in row_ids(c, D[c], q)]
                        assert_disjoint(fit_ids + cal_ids, target, S, design == "T0")
                        info[key]["fit"].append(sorted(fit_ids))
                        info[key]["cal"].append(sorted(cal_ids))
                        jobs.append(("job_transfer", XY(fit), XY(cal) if cal else None, crossed, D[target]["Z"][te]))
                        where.append((key, te))
    raw = {}
    for (key, te), (p, r) in zip(where, pool.map(jobs), strict=True):
        x = raw.setdefault(key, np.full((2, len(panels[key[3]][key[0]]["B"])), np.nan))
        x[0, te], x[1, te] = p, r
    out = {a: [] for a in ADAPTERS}
    for key, i in info.items():
        a, design, sources, target, order = key
        row = dict(design=design, sources=list(sources), target=target, row_order=order)
        if i["missing"] or key not in raw:
            out[a].append(dict(row, not_computed="no development stream seed for " + ", ".join(map(str, i["missing"]))))
            continue
        row.update(measure(panels[target][a], *raw[key], a), fits=len(i["fit"]), calibration_groups=sorted(set(i["n"])),
                   fit_rows_sha256=sha256(json.dumps(i["fit"]).encode()), calibration_rows_sha256=sha256(json.dumps(i["cal"]).encode()))
        ref = next((x for x in out[a] if x["design"] == "T0" and x["target"] == target and x["row_order"] == order and "included" in x), None)
        row["inclusion_minus_T0_points"] = row["inclusion_pct"] - ref["inclusion_pct"] if ref else None
        out[a].append(row)
    return out


CARRIED = ["inclusion carried over between these checkpoints", "carried over in part", "did not carry over"]


def transfer_wording(rows, share=1, provisional=False):
    """[5.5] The fixed wording for one adapter; the least favourable of the versions counts."""
    out = {}
    for order in ("grid", "hash"):
        pairs = [r for r in rows if r["design"] == "T1" and r["row_order"] == order and r["target"] in NEW and "included" in r]
        inc = [Fraction(100 * r["included"], r["cells"]) for r in pairs]
        level = 2 if inc and min(inc) < 80 else None if len(pairs) != 4 else 0 if min(inc) >= 87 else 1
        out[order] = dict(level=max(level, 1) if provisional and level is not None else level, pairs=[dict(
            pair=f"{r['sources'][0]} -> {r['target']}", inclusion_pct=r["inclusion_pct"], false_adapt=r["false_adapt"],
            named_for_false_adapt=r["false_adapt"] > 5 * share, gap_pp=r["gap_pp"]) for r in pairs],
            T0_below_87=[r["target"] for r in rows if r["design"] == "T0" and r["row_order"] == order and "included" in r
                         and Fraction(100 * r["included"], r["cells"]) < 87])
    worst = max(out, key=lambda o: -1 if out[o]["level"] is None else out[o]["level"])
    level, n = out[worst]["level"], min(len(v["pairs"]) for v in out.values())
    text = "not stated: not all four pairs could be computed" if level is None else ("provisional: " if provisional else "") + CARRIED[level]
    if level is not None and n < 4:
        text += f" (only {n} of the four pairs could be computed)"
    named = {p["pair"] for v in out.values() for p in v["pairs"] if p["named_for_false_adapt"]}
    limit = "6 or more" if share == 1 else f"more than {float(5 * share):g}"
    return dict(wording=text + (f"; pairs with {limit} false ADAPT: {', '.join(sorted(named))}" if named else ""), version_that_counts=worst, versions=out)


# ================================================================ verdicts [5]
REP, PART, NOT, UNTESTABLE, CONTRA = "replicated", "partly replicated", "not replicated", "not testable", "contradictory"
SEVERITY = {REP: 0, PART: 1, UNTESTABLE: 2, CONTRA: 3, NOT: 4}
REFS = {  # as printed in 5.1
    "H1": dict(tent="12.21", eata="12.97", sar="13.88"), "H2": dict(tent="0.62"), "H3": dict(eata="0.17"), "H4": dict(sar="-0.13"),
    "H6": dict(tent="88", eata="70", sar="142"), "H10": dict(tent="0.22", eata="-0.53", sar="-1.31")}
RESULTS_5 = {
    "H1": ("KGA has lower regret than always freeze", "basic check"), "H2": ("Tent: lower regret than always adapt", "main result"),
    "H3": ("EATA: lower regret than always adapt, not resolved", "main result"), "H4": ("SAR: higher regret than always adapt", "main result"),
    "H5": ("KGA makes almost no false ADAPT", "main result"), "H6": ("The point rule has lower regret than KGA but many more false ADAPT", "secondary"),
    "H7": ("Inclusion near 90% when the types are represented", "basic check"), "H8": ("Inclusion far below 90% on an unseen type (U1)", "main result"),
    "H9": ("A radius from held-out types (U3) restores pooled inclusion without false ADAPT", "secondary"),
    "H10": ("Regret under U3 against always adapt", "secondary"), "H11": ("KGA has lower regret than each of the four simple gates", "secondary")}
ONLY = {"H2": ("tent",), "H3": ("eata",), "H4": ("sar",)}
FOR_ALL_THREE = ("H1", "H5", "H6", "H7", "H8", "H9", "H11")                                              # 5.3
READINGS = [dict(gates=g, exposure=e) for g, e in product(("own", "frozen"), ("fixed", "scaled"))]


def reading_name(r):
    return f"gates {r['gates']}, exposure limit {r['exposure']}"


def judge(adapter, q, share=1, reading=READINGS[0]):
    """[5.1, 5.2] Verdicts of one checkpoint and adapter. share: stream seeds analysed / 5; count limits are scaled with it.
    Regrets and gaps are compared as exact fractions of whole images."""
    P, U1, U3 = q["primary"], q["unseen"]["U1"], q["unseen"]["U3"]
    R, share = P["regret_images"], Fraction(share)
    pct = lambda m: Fraction(100 * m["included"], m["cells"])  # noqa: E731

    def signed(h, m, k, resolved=True):
        """gap with the sign of the reference; resolved=False: being resolved is not asked."""
        ref = Fraction(REFS[h][adapter])
        sgn = 1 if ref > 0 else -1
        g = sgn * Fraction(100 * m["gap_images"][k], EVAL_IMAGES * m["cells"])
        if not g > 0:
            return NOT
        size = abs(ref) / 2 <= g <= abs(ref) * 2
        return REP if size and (not resolved or min(sgn * v for v in m["intervals"][k]["bootstrap95_pp"]) > 0) else PART

    out = {"H1": signed("H1", P, "always_freeze")}
    if adapter == "sar":
        out["H4"] = signed("H4", P, "always_adapt")
    elif adapter == "eata":
        out["H3"] = signed("H3", P, "always_adapt", resolved=False)
    else:
        out["H2"] = signed("H2", P, "always_adapt")

    testable = P["cells_B_not_positive"] >= 50 * (share if reading["exposure"] == "scaled" else 1)
    fa, pfa = P["false_adapt"], P["point_rule_false_adapt"]
    out["H5"] = UNTESTABLE if not testable else NOT if fa > 21 * share else REP if fa <= 5 * share and 2 * P["adapt"] >= P["cells_B_positive"] else PART
    ref = int(REFS["H6"][adapter]) * share
    out["H6"] = (UNTESTABLE if not testable else NOT if not (R["point_rule"] < R["kga"] and pfa > fa)
                 else REP if pfa >= 10 * max(fa, 1) and ref / 2 <= pfa <= 2 * ref else PART)
    x = pct(P)
    out["H7"] = REP if 87 <= x <= 93 else PART if 84 <= x <= 96 else NOT
    x1, x3 = pct(U1), pct(U3)
    out["H8"] = REP if x1 <= 70 else PART if x1 < 80 else NOT
    good = x3 >= 84 and U3["false_adapt"] <= 5 * share and 2 * U3["regret_images"]["kga"] <= U3["regret_images"]["always_freeze"]
    out["H9"] = REP if good else PART if x3 >= 80 and x3 - x1 >= 10 else NOT
    out["H10"] = signed("H10", U3, "always_adapt", resolved=False)
    below = sum(g["regret_images"] > R["kga"] for g in q["gates"][reading["gates"]].values())
    out["H11"] = REP if below == 4 else PART if below >= 2 else NOT
    return out


def worst(verdicts):
    return max(verdicts, key=SEVERITY.get)


def over_checkpoints(a, b):
    """[5.3]"""
    if UNTESTABLE in (a, b):
        return b if a == UNTESTABLE else a
    if a == b:
        return a
    return CONTRA if {a, b} == {REP, NOT} else PART


def cap(v, provisional):
    return PART if provisional and v == REP else v


def gate_versions(q):
    """The versions of the simple gates to be shown, with a label: both if they differ (CHOICES.md, 5)."""
    return [("own", "")] if q["gates"]["own"] == q["gates"]["frozen"] else [("own", "version own: "), ("frozen", "version frozen: ")]


def observed(h, adapter, q):
    """The numbers a verdict rests on, as text."""
    P, U1, U3 = q["primary"], q["unseen"]["U1"], q["unseen"]["U3"]
    def g(k, m=P):
        i = m["intervals"][k]
        return (f"gap {m['gap_pp'][k]:+.4f} pp, bootstrap [{i['bootstrap95_pp'][0]:+.4f}, {i['bootstrap95_pp'][1]:+.4f}] "
                f"{'resolved' if i['resolved'] else 'unresolved'}, t [{i['t95_pp'][0]:+.4f}, {i['t95_pp'][1]:+.4f}] {'agrees' if i['t_interval_agrees'] else 'does not agree'}")
    return {"H1": lambda: g("always_freeze"), "H2": lambda: g("always_adapt"), "H3": lambda: g("always_adapt"), "H4": lambda: g("always_adapt"),
            "H5": lambda: f"{P['false_adapt']} false ADAPT; {P['adapt']} ADAPT; {P['cells_B_positive']} cells with B > 0, {P['cells_B_not_positive']} with B <= 0",
            "H6": lambda: f"false ADAPT {P['point_rule_false_adapt']} (point rule), {P['false_adapt']} (KGA); regret {P['regret_pp']['point_rule']:.4f} against {P['regret_pp']['kga']:.4f} pp",
            "H7": lambda: f"{P['inclusion_pct']:.2f}%", "H8": lambda: f"{U1['inclusion_pct']:.2f}%",
            "H9": lambda: f"{U3['inclusion_pct']:.2f}%, {U3['false_adapt']} false ADAPT, regret {U3['regret_pp']['kga']:.4f} pp (always freeze {U3['regret_pp']['always_freeze']:.4f}), U1 {U1['inclusion_pct']:.2f}%",
            "H10": lambda: g("always_adapt", U3),
            "H11": lambda: f"KGA {P['regret_pp']['kga']:.4f} pp; " + "; ".join(name + ", ".join(f"{GATES[k]} {v['regret_pp']:.4f}" for k, v in q["gates"][w].items()) for w, name in gate_versions(q))}[h]()


def shown(v):
    """[2.11] A verdict as it is printed: every verdict of a stopped run carries the label."""
    return ("provisional: " if v["provisional"] and v["verdict"] in SEVERITY else "") + v["verdict"]


def verdicts(panels, seeds, provisional):
    """All verdicts; seeds: checkpoint -> its stream seeds; provisional: the run was stopped. None if fewer than two
    complete stream seeds [2.11]."""
    if min(len(seeds[c]) for c in NEW) < 2:
        return None
    out = {}
    for h in RESULTS_5:
        out[h] = {}
        for a in ONLY.get(h, ADAPTERS):
            each, own = {}, {}
            for c in panels:
                share = Fraction(len(seeds[c]), 5)
                own[c] = [judge(a, panels[c][a], share, r)[h] for r in READINGS] if len(seeds[c]) >= 2 else None
                each[c] = dict(verdict=cap(worst(own[c]), provisional) if own[c] else "none: fewer than two stream seeds", provisional=provisional,
                               observed=observed(h, a, panels[c][a]), by_reading={reading_name(r): cap(v, provisional) for r, v in zip(READINGS, own[c] or [])})
            joint = [over_checkpoints(x, y) for x, y in zip(own["M101"], own["M102"], strict=True)]
            v = cap(worst(joint), provisional)
            i, joint = joint.index(worst(joint)), [cap(x, provisional) for x in joint]
            rests = [c for c in NEW if own[c][i] != UNTESTABLE]
            out[h][a] = dict(verdict=v, provisional=provisional, rests_on=rests, by_checkpoint=each,
                             readings_differ=len(set(joint)) > 1, by_reading={reading_name(r): x for r, x in zip(READINGS, joint, strict=True)})
    return out


def headline(h, by):
    """[5.3] A result stated for all three adapters is called replicated only if it is so for all three."""
    if h in FOR_ALL_THREE and len(by) == 3 and all(v["verdict"] == REP and len(v["rests_on"]) == 2 for v in by.values()):
        return "replicated for all three adapters"
    return "; ".join(f"{NAME[a]}: {shown(v)}"
                     + (f" (rests on {v['rests_on'][0]} alone, the other is not testable)" if len(v["rests_on"]) == 1 else "") for a, v in by.items())


# ================================================================ across checkpoints [4.6]
def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            if k not in ("raw", "bootstrap_seed"):
                yield from leaves(v, f"{path}/{k}" if path else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}/{i}")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield path, x


def ranges(by, new=NEW):
    """by: checkpoint (or pair) -> nested numbers. Values and ranges, over all and over the new checkpoints (or the pairs with a
    new target); no interval or test."""
    flat = {c: dict(leaves(q)) for c, q in by.items()}
    out = {}
    for k in flat[new[0]]:
        v = {c: f[k] for c, f in flat.items() if k in f}
        two = [v[c] for c in new if c in v]
        out[k] = dict(v, range_all=[min(v.values()), max(v.values())], range_M101_M102=[min(two), max(two)])
    return out


def transfer_ranges(rows):
    """[4.6] T0, T3 and T4 by target; T1 and T2 by ordered pair, with the ranges over the pairs that could be computed."""
    out = {}
    for design, order in dict.fromkeys((r["design"], r["row_order"]) for r in rows):
        by = {r["target"] if design in ("T0", "T3", "T4") else f"{r['sources'][0]} -> {r['target']}": r
              for r in rows if (r["design"], r["row_order"]) == (design, order) and "included" in r}
        if {r["target"] for r in by.values()} >= set(NEW):
            out[f"{design}, {order}"] = ranges(by, [k for k, r in by.items() if r["target"] in NEW])
    return out


def paired(x, y):
    """[4.6] Paired description of B on the cells both panels have."""
    common = sorted(set(x["ids"].tolist()) & set(y["ids"].tolist()))
    a, b = (dict(zip(d["ids"].tolist(), range(len(d["ids"])))) for d in (x, y))
    i, j = np.array([a[k] for k in common]), np.array([b[k] for k in common])
    u, v, t = x["B"][i], y["B"][j], x["type"][i]
    return dict(cells=len(common), correlation_of_B=float(np.corrcoef(u, v)[0, 1]), share_same_sign=float((np.sign(u) == np.sign(v)).mean()),
                share_same_side_of_the_false_adapt_limit=float(((u > 0) == (v > 0)).mean()),
                mean_difference_in_B_pp_by_type={k: 100 * float((v - u)[t == k].mean()) for k in TYPES if (t == k).any()})


# ================================================================ M0c against M0s [4.7, 3.3 G2, 2.4b]
def compare_cells(rerun, saved):
    """rerun, saved: records. The rule is that of gate G2; the summary function is that of the bundle."""
    ref = {(r["method"], r["seed"], r["condition"]): r for r in saved}
    rows, whole = [], lambda r: [int(v) for v in images([r["a0"], r["a_adapted"]])]
    for r in rerun:
        s = ref[r["method"], r["stream_seed"], r["condition"]]
        (a, b), (x, y) = whole(r), whole(s)                                  # benefits from whole images, so that equal ones are equal
        rows.append(dict(method=r["method"], seed=r["stream_seed"], condition=r["condition"], B=(b - a) / EVAL_IMAGES, B_saved=(y - x) / EVAL_IMAGES,
                         d_B=(b - a - y + x) / EVAL_IMAGES, d_a0=(a - x) / EVAL_IMAGES, d_Z=[abs(u - v) if K.finite(u) and K.finite(v) else math.nan for u, v in zip(r["Z"], s["Z"], strict=True)],
                         reference=not (r["method"] in ("tent", "eata") and r["stream_seed"] == 0), env=", ".join(f"{k} {r.get(k)}" for k in ENV_KEYS)))

    def block(sel):
        if not sel:
            return dict(cells=0)
        out = CAS.describe(sel)
        out["share_identical_B"] = sum(q["d_B"] == 0 for q in sel) / len(sel)
        # over finite values only: the function of the bundle would give a result that depends on the order of the cells
        out["largest_difference_of_each_feature"] = {z: max((q["d_Z"][i] for q in sel if math.isfinite(q["d_Z"][i])), default=None) for i, z in enumerate(K.Z_NAMES)}
        out["cells_with_a_feature_not_finite"] = sum(not all(map(math.isfinite, q["d_Z"])) for q in sel)
        out["largest_difference_update_norm"] = out["largest_difference_of_each_feature"]["update_norm"]
        return out

    def status(sel):
        good = [q for q in sel if q["reference"]]
        off = sum(abs(q["d_B"]) > CAS.LIMIT for q in good)
        return dict(verdict=None if not good else "NOT_CLOSE" if off > CAS.SHARE * len(good) else "CLOSE", reference_cells=len(good), off_by_more_than_2_pp=off)

    good = [q for q in rows if q["reference"]]
    by_env = {}
    for e in sorted({q["env"] for q in rows}):
        sel = [q for q in rows if q["env"] == e]
        st = status(sel)
        by_env[e] = dict(st, **block([q for q in sel if q["reference"]]), report_with_the_main_results=st["verdict"] == "NOT_CLOSE" and st["reference_cells"] >= MIN_ENV_CELLS)
    return dict(
        rule="NOT_CLOSE if B differs by more than 2 pp in more than 10% of the reference cells", **status(rows),
        reference=block(good), reference_by_adapter={a: block([q for q in good if q["method"] == a]) for a in ADAPTERS},
        defect_cells=block([q for q in rows if not q["reference"]]),
        by_adapter_and_seed={a: {str(s): dict(block([q for q in rows if q["method"] == a and q["seed"] == s]), made_under_the_defect=a != "sar" and s == 0)
                                 for s in SEEDS if any(q["method"] == a and q["seed"] == s for q in rows)} for a in ADAPTERS},
        by_environment=by_env)


def rerun_changes(new, old, dn, share, provisional=False):
    """[4.7] Where M0c gives another sign of a gap, another resolved status or another verdict than M0s, and the cells concerned.
    With fewer than two stream seeds there is no verdict to compare [2.11]."""
    judged = 5 * share >= 2
    out = []
    for a in ADAPTERS:
        n, o = new[a], old[a]
        for name, x, y in (("primary", n["primary"], o["primary"]), *((u, n["unseen"][u], o["unseen"][u]) for u in ("U1", "U2", "U3"))):
            for k in ("always_adapt", "always_freeze"):
                if np.sign(x["gap_images"][k]) != np.sign(y["gap_images"][k]):
                    out.append(f"{NAME[a]}, {name}: the gap to {k.replace('_', ' ')} changes sign ({y['gap_pp'][k]:+.4f} pp saved, {x['gap_pp'][k]:+.4f} pp rerun)")
                if x["intervals"][k]["resolved"] != y["intervals"][k]["resolved"]:
                    out.append(f"{NAME[a]}, {name}: the gap to {k.replace('_', ' ')} is {'resolved' if x['intervals'][k]['resolved'] else 'unresolved'} in the rerun and was not so in the saved panel")
        for h in judge(a, n, share) if judged else ():
            v, w = (worst([judge(a, q, share, r)[h] for r in READINGS]) for q in (n, o))
            if v != w:
                x, y = (shown(dict(verdict=cap(z, provisional), provisional=provisional)) for z in (v, w))
                out.append(f"{NAME[a]}, {h}: verdict '{x}' in the rerun, '{y}' on the saved panel" + (" (they differ before the cap of 2.11)" if x == y else ""))
    cells = {}
    for a in ADAPTERS:
        x, y = (actions(q[a]["raw"]["p"], q[a]["raw"]["r"]) for q in (new, old))
        cells[a] = [f"{i}: {v} saved, {u} rerun" for i, u, v in zip(dn[a]["ids"].tolist(), x, y, strict=True) if u != v]
    return dict(changes=out, verdicts_compared=judged, cells_with_another_action=cells)


# ================================================================ environments, bad cells, gates [2.4, 2.10, 6.1]
def environment_report(records):
    """records: checkpoint -> list."""
    env = lambda r: ", ".join(f"{k} {r.get(k)}" for k in ENV_KEYS)  # noqa: E731
    counts, seen = {}, {}
    for c, rec in records.items():
        for r in rec:
            counts.setdefault(env(r), {}).setdefault(c, 0)
            counts[env(r)][c] += 1
            seen.setdefault((r["stream_seed"], r["condition"], r["method"]), {})[c] = env(r)
    differ = [k for k, v in seen.items() if len(set(v.values())) > 1]
    return dict(cells_by_environment_and_checkpoint={k: counts[k] for k in sorted(counts)},
                cells_seed_condition_adapter=len(seen), cells_not_in_the_same_environment=len(differ),
                conditions_by_stream_seed=len({k[:2] for k in seen}), conditions_by_stream_seed_not_in_the_same_environment=len({k[:2] for k in differ}),
                condition_names_not_in_the_same_environment=len({k[1] for k in differ}))


def bad_cells(records):
    before = {}
    for c, rec in records.items():
        for r in rec:
            before.setdefault((c, r["stream_seed"], r["condition"]), set()).add(int(images(r["a0"])))
    return dict(
        conditions=len(before), conditions_where_a0_differs_between_adapters=sum(len(v) > 1 for v in before.values()),
        not_finite=[f"{c}|{r['method']}|seed={r['stream_seed']}|{r['condition']}" for c, rec in records.items() for r in rec if not all(K.finite(z) for z in r["Z"])],
        computed_twice={c: sum(r.get("attempts", 1) > 1 for r in rec) for c, rec in records.items()})


def gate_reports(src, manifests):
    """Reports of the bundle on gates G1 to G3. No outcome of M101 or M102 is in them."""
    guards = {}
    for n in src.names:
        if n.startswith("reports/gradient_guard_"):
            g = src.json(n)
            guards.setdefault(g["checkpoint"], []).append({k: g.get(k) for k in ("passed", "machine_id", "relative_difference_all_parameters",
                "relative_difference_first_layer_weight", "relative_difference_first_layer_bias", "clean_accuracy", "clean_accuracy_expected")})
    missing = sorted({f"{CKPT[c]} on machine {s.get('machine_id')}" for (c, _), m in manifests.items() for s in (m or {}).get("sessions", [])
                      if s.get("cells_computed", 1) and not any(g["machine_id"] == s.get("machine_id") and g["passed"] for g in guards.get(CKPT[c], []))})
    self_test, short = src.json("reports/self_test.json"), src.json("reports/check_short_test.json")
    return dict(G1_and_G3c=guards, sessions_without_a_passed_gradient_check=missing, G3_self_test=self_test, G2_24_cell_test=short,
                G2_last_check_of_the_run=(src.json("reports/check_against_saved.json") or {}).get("verdict"))


# ================================================================ the whole analysis
def group_panels(records, seeds):
    return {c: {a: panel(rec, a, seeds[c]) for a in ADAPTERS} for c, rec in records.items() if seeds[c]}


def analyse(records, seeds, seeds_m0, pool, assignments=N_ASSIGN, provisional=False):
    """records: checkpoint (M0, M101, M102) -> complete blocks of the analysed stream seeds."""
    saved = load_saved()
    sd = {"M0": seeds_m0, "M101": seeds, "M102": seeds}
    data = group_panels(records, sd)
    fits = dict(data)
    if seeds_m0:
        fits["M0s"] = {a: panel(saved, a, seeds_m0) for a in ADAPTERS}
    say("primary analysis, unseen types and fold assignments")
    q = analyse_panels(fits, pool, assignments, skip=("M0s",))
    say("transfer between source models")
    T = transfer(data, seeds, pool) if len(seeds) >= 2 else None
    share = Fraction(len(seeds), 5)
    V = verdicts(q, dict(sd, M0s=seeds_m0), provisional) if seeds else None
    R = dict(stream_seeds=list(seeds), stream_seeds_M0c=list(seeds_m0), provisional=provisional, panels=q, transfer=T, verdicts=V,
             transfer_wording={a: transfer_wording(T[a], share, provisional) for a in ADAPTERS} if T else None)
    if seeds:
        R["across_checkpoints"] = {a: dict(quantities=ranges({c: q[c][a] for c in data}),
                                           transfer=transfer_ranges(T[a]) if T else {},
                                           paired={f"{x} and {y}": paired(data[x][a], data[y][a]) for x, y in combinations(data, 2)}) for a in ADAPTERS}
    if seeds_m0:
        R["M0c_against_M0s"] = dict(cells=compare_cells(records["M0"], saved),
                                    changes=rerun_changes(q["M0"], q["M0s"], data["M0"], Fraction(len(seeds_m0), 5), provisional))
    return R


def clean(x):
    """Plain JSON values; the raw predictions are left out."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items() if k != "raw"}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, Fraction):
        return str(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


# ================================================================ output
LABEL = {"M0s": "M0, saved", "M0": "M0, rerun", "M101": "M101", "M102": "M102"}


def tex_number(x, k=3, sign=False):
    if x is None:
        return "--"
    s = f"{x:+.{k}f}" if sign else f"{x:.{k}f}"
    return f"${s}$" if s[0] in "+-" else s


def tables(R, invented):
    """LaTeX fragments (booktabs). Numbers are rounded for print only."""
    out = {}

    def tab(name, spec, head, rows):
        width = len(re.sub(r"[^lrc]", "", spec))
        top = [rf"\multicolumn{{{width}}}{{l}}{{\textbf{{INVENTED DATA, NOT EVIDENCE}}}} \\"] if invented else []
        out[name] = "\n".join([rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *top, head + r" \\", r"\midrule", *(r if r == r"\midrule" else r + r" \\" for r in rows),
                               r"\bottomrule", r"\end{tabular}"]) + "\n"

    def by_adapter(f):
        rows = []
        for a in ADAPTERS:
            rows += ([r"\midrule"] if rows else []) + [r for c in LABEL if c in q for r in f(a, c, q[c][a])]
        return rows

    q, n = R["panels"], tex_number
    tab("tab_primary.tex", "llrrrrrrrr", r"Adapter & Checkpoint & mean $B$ & $B\le 0$ & KGA & adapt & freeze & point & A/F/U & false A (KGA, point)", by_adapter(
        lambda a, c, x: [f"{NAME[a]} & {LABEL[c]} & {n(x['primary']['mean_B_pp'], 2, True)} & {x['primary']['cells_B_not_positive']} & " + " & ".join(
            n(x["primary"]["regret_pp"][k]) for k in ("kga", "always_adapt", "always_freeze", "point_rule"))
            + f" & {x['primary']['adapt']}/{x['primary']['freeze']}/{x['primary']['abstain']} & {x['primary']['false_adapt']}, {x['primary']['point_rule_false_adapt']}"]))
    tab("tab_gaps.tex", "lllrrrrr", r"Adapter & Checkpoint & Comparator & gap (pp) & bootstrap 95\% & $t$ 95\% & $p$ & $p$, Holm", by_adapter(
        lambda a, c, x: [f"{NAME[a]} & {LABEL[c]} & {k.replace('_', ' ')} & {n(x['primary']['gap_pp'][k], 3, True)} & [{n(i['bootstrap95_pp'][0], 3, True)}, {n(i['bootstrap95_pp'][1], 3, True)}] & "
                         f"[{n(i['t95_pp'][0], 3, True)}, {n(i['t95_pp'][1], 3, True)}] & {n(i['sign_flip_p_one_sided'])} & {n(i.get('sign_flip_p_holm_over_six'))}"
                         for k, i in x["primary"]["intervals"].items()]))
    tab("tab_inclusion.tex", "ll" + "r" * 8, "Adapter & Checkpoint & pooled & " + " & ".join(t.replace("_", " ") for t in sorted(TYPES)) + " & radius (pp)", by_adapter(
        lambda a, c, x: [f"{NAME[a]} & {LABEL[c]} & {n(x['primary']['inclusion_pct'], 1)} & " + " & ".join(n(x["primary"]["inclusion_by_type_pct"][t], 1) for t in sorted(TYPES))
                         + f" & {n(x['primary']['mean_radius_pp'], 2)}"]))
    tab("tab_simple_gates.tex", "llrrrrr", "Adapter & Checkpoint & KGA & " + " & ".join(GATES.values()), by_adapter(
        lambda a, c, x: [f"{NAME[a]} & {LABEL[c]}{', ' + name.rstrip(': ') if name else ''} & {n(x['primary']['regret_pp']['kga'])} & " + " & ".join(n(x["gates"][w][g]["regret_pp"]) for g in GATES) for w, name in gate_versions(x)]))
    tab("tab_unseen_types.tex", "lllrrrrrr", r"Adapter & Checkpoint & Design & inclusion (\%) & regret & gap to adapt & gap to freeze & A/F/U & false A (KGA, point)", by_adapter(
        lambda a, c, x: [f"{NAME[a]} & {LABEL[c]} & {u} & {n(m['inclusion_pct'], 1)} & {n(m['regret_pp']['kga'])} & {n(m['gap_pp']['always_adapt'], 3, True)} & {n(m['gap_pp']['always_freeze'], 3, True)} & "
                         f"{m['adapt']}/{m['freeze']}/{m['abstain']} & {m['false_adapt']}, {m['point_rule_false_adapt']}" for u, m in x["unseen"].items()]))
    tab("tab_fold_sensitivity.tex", "llrrrrr", r"Adapter & Checkpoint & KGA regret & gap to adapt & gap to freeze & false A & inclusion (\%)", by_adapter(
        lambda a, c, x: [f"{NAME[a]} & {LABEL[c]} & " + " & ".join(f"{n(x['fold_sensitivity'][k]['min'], j)} to {n(x['fold_sensitivity'][k]['max'], j)}" for k, j in (
            ("regret_kga_pp", 3), ("gap_always_adapt_pp", 3), ("gap_always_freeze_pp", 2), ("false_adapt", 0), ("inclusion_pct", 1)))] if "fold_sensitivity" in x else []))
    if R["transfer"]:
        rows = []
        for a in ADAPTERS:
            rows += ([r"\midrule"] if rows else []) + [
                f"{NAME[a]} & {r['design']} & {', '.join(r['sources'])} & {r['target']} & " + (
                    f"{n(r['inclusion_pct'], 1)} & {n(r['inclusion_minus_T0_points'], 1, True)} & {n(r['regret_pp']['kga'])} & {n(r['gap_pp']['always_adapt'], 3, True)} & {n(r['gap_pp']['always_freeze'], 3, True)} & "
                    f"{r['false_adapt']} & {n(r['mean_signed_error_pp'], 2, True)}" if "included" in r else "not computed & & & & & &") for r in R["transfer"][a] if r["row_order"] == "grid"]
        tab("tab_transfer.tex", "llllrrrrrrr", r"Adapter & Design & Source & Target & inclusion (\%) & minus T0 & regret & gap to adapt & gap to freeze & false A & signed error (pp)", rows)
    if R["verdicts"]:
        cols = [c for c in ("M101", "M102", "M0") if c in q]
        rows = [f"{h} & {NAME[a]} & " + " & ".join(shown(v["by_checkpoint"][c]) for c in cols) + f" & {shown(v)}"
                for h, by in R["verdicts"].items() for a, v in by.items()]
        tab("tab_verdicts.tex", "ll" + "l" * (len(cols) + 1), "Result & Adapter & " + " & ".join(LABEL[c] for c in cols) + " & M101 and M102 together", rows)
    if "across_checkpoints" in R:
        keys = [("primary/regret_pp/kga", "regret of KGA (pp)", 3), ("primary/gap_pp/always_adapt", "gap to always adapt (pp)", 3), ("primary/gap_pp/always_freeze", "gap to always freeze (pp)", 2),
                ("primary/false_adapt", "false ADAPT", 0), ("primary/point_rule_false_adapt", "false ADAPT, point rule", 0), ("primary/inclusion_pct", r"inclusion (\%)", 1),
                ("unseen/U1/inclusion_pct", r"inclusion, U1 (\%)", 1), ("unseen/U3/inclusion_pct", r"inclusion, U3 (\%)", 1), ("unseen/U3/gap_pp/always_adapt", "gap to always adapt, U3 (pp)", 3)]
        rows, pairs = [], []
        for a in ADAPTERS:
            x = R["across_checkpoints"][a]
            rows += ([r"\midrule"] if rows else []) + [f"{NAME[a]} & {t} & " + " & ".join(n(v.get(c), k) for c in CKPT) + " & " + " & ".join(f"{n(v[w][0], k)} to {n(v[w][1], k)}" for w in ("range_all", "range_M101_M102"))
                                                       for key, t, k in keys for v in [x["quantities"][key]]]
            pairs += ([r"\midrule"] if pairs else []) + [f"{NAME[a]} & {k} & {v['cells']} & {n(v['correlation_of_B'])} & {n(100 * v['share_same_sign'], 1)} & "
                                                         + " & ".join(n(v["mean_difference_in_B_pp_by_type"][t], 2, True) for t in sorted(TYPES)) for k, v in x["paired"].items()]
        tab("tab_ranges.tex", "llrrrrr", "Adapter & Quantity & M0, rerun & M101 & M102 & range, all three & range, M101 and M102", rows)
        tab("tab_pairs.tex", "llrrr" + "r" * 6, r"Adapter & Pair & cells & corr.\ of $B$ & same sign (\%) & " + " & ".join(t.replace("_", " ") for t in sorted(TYPES)), pairs)
    if "M0c_against_M0s" in R:
        rows = [f"{NAME[a]} & {s}{'*' if x['made_under_the_defect'] else ''} & {x['cells']} & {n(100 * x['share_identical_B'], 1)} & {n(x['abs_difference_in_points']['mean'])} & "
                f"{n(x['abs_difference_in_points']['largest'])} & {x['sign_changes']} & {n(x['largest_difference_update_norm'], 4)}"
                for a, by in R["M0c_against_M0s"]["cells"]["by_adapter_and_seed"].items() for s, x in by.items()]
        tab("tab_m0_rerun.tex", "llrrrrrr", r"Adapter & Stream seed & cells & identical $B$ (\%) & mean $|\Delta B|$ (pp) & largest (pp) & sign changes & largest $\Delta$ update norm", rows)
    return out


PRIOR = """Known before the analysis was written (protocol 0.2): all published results of the original checkpoint; Tent outcomes of M101 and M102 on small
panels (36 hand-picked conditions each, and a separate 108-run panel), which already indicated the directions of H1 and H2 for Tent; 27 regenerated grid
cells of the original checkpoint. This is a replication with criteria fixed in advance. It is not a preregistered or prospective confirmation."""


def compare_lines(m):
    c = m["cells"]
    if not c["reference"]["cells"]:
        return ["No reference cell to compare."]
    d = c["reference"]["abs_difference_in_points"]
    out = [f"Reference cells: {c['reference_cells']}. Status of gate G2: **{c['verdict']}** ({c['off_by_more_than_2_pp']} cells off by more than 2 pp).",
           f"Identical B: {100 * c['reference']['share_identical_B']:.1f}%. |Difference in B| in pp: mean {d['mean']:.3f}, median {d['median']:.3f}, 90% {d['q90']:.3f}, 99% {d['q99']:.3f}, "
           f"largest {d['largest']:.3f}. Sign changes: {c['reference']['sign_changes']}."]
    if c["verdict"] == "NOT_CLOSE":
        out.append("**NOT_CLOSE: the protocol asks for a dated amendment before the run goes on (3.3). This program cannot check that; see AMENDMENTS.md.**")
    if c["defect_cells"]["cells"]:
        e = c["defect_cells"]
        out.append(f"Tent and EATA at stream seed 0 (saved records made under the defect; {e['cells']} cells): identical B {100 * e['share_identical_B']:.1f}%, mean {e['abs_difference_in_points']['mean']:.3f} pp, "
                   f"largest {e['abs_difference_in_points']['largest']:.3f} pp, sign changes {e['sign_changes']}. These differences mix defect and platform.")
    out += [f"Environment `{k}`: {v['reference_cells']} reference cells, {v['verdict']}" + (" -- **to be reported with the main results (2.4)**" if v["report_with_the_main_results"] else "")
            for k, v in c["by_environment"].items()]
    if "changes" in m:
        out += ["", "Changes of a gap's sign, of resolved or unresolved, or of a verdict, rerun against saved (4.7; to be reported in the main text):", ""]
        out += [f"- {x}" for x in m["changes"]["changes"]] or ["- none"]
        if not m["changes"]["verdicts_compared"]:
            out += ["- Verdicts were not compared: the rerun has fewer than two complete stream seeds (2.11)."]
        out += ["", "Cells with another KGA action: " + ", ".join(f"{NAME[a]} {len(v)}" for a, v in m["changes"]["cells_with_another_action"].items()) + " (named in the JSON file)."]
    return out


def order_line(rows):
    """[0.4] What the open order of the fitting rows does to inclusion, by design."""
    inc = {(r["design"], *r["sources"], r["target"], r["row_order"]): r["inclusion_pct"] for r in rows if "included" in r}
    far = {}
    for (*k, order), v in inc.items():
        if order == "hash":
            far[k[0]] = max(far.get(k[0], 0.0), abs(v - inc[(*k, "grid")]))
    return ("- Largest difference in inclusion between the orders 'grid' and 'hash', in points: " + (", ".join(f"{d} {v:.2f}" for d, v in sorted(far.items())) or "not computed")
            + ". The tables show 'grid'. T4 exists in the order 'grid' only, because the protocol gives it no split and no salt (0.4; CHOICES.md, 6).")


def gate_lines(g):
    """[6.1] Passed or failed, whatever the result."""
    t, s = g["G3_self_test"], g["G2_24_cell_test"]
    return ["- G3, self-test: " + ("no report found" if not t else "passed" if t.get("passed") is True else f"**FAILED** ({t.get('problem', 'no reason given')})")
            + ". The file holds the last self-test only.",
            "- G2, 24-cell test of a new machine (2.4): " + ("no report found" if not s else "CLOSE" if s.get("verdict") == "CLOSE" else f"**{s.get('verdict')}**")
            + ". The file holds the last machine only, because the notebook overwrites it; results of earlier machines are not known here."]


def verdicts_markdown(R):
    L = ["# Verdicts of the CIFAR-10-C replication", ""]
    if R["invented"]:
        L += ["**INVENTED DATA, NOT EVIDENCE.** Output of a dry run.", ""]
    L += [f"Stream seeds analysed: {R['stream_seeds']}; for the rerun of M0: {R['stream_seeds_M0c']}."]
    if R["stop"]:
        L += [f"**The run was stopped** on {R['stop']['date']} ({R['stop']['reason']}). Every verdict is provisional and cannot be better than 'partly replicated' (2.11)."]
        if R["stream_seeds_M0c"] != R["stream_seeds"]:
            L += ["M0c is not complete for all of these stream seeds and uses the rest (2.11)."]
    L += ["", PRIOR, "", "Gaps are comparator regret minus KGA regret; positive favours KGA. Where the protocol leaves a choice open, all versions were computed and the least favourable verdict is shown (0.4; CHOICES.md).", ""]
    if R["verdicts"] is None:
        L += ["**No verdict is given: fewer than two complete stream seeds (2.11).**", ""]
    else:
        L += ["## Results over M101 and M102", "", "| | Result | Kind | Verdict |", "|---|---|---|---|"]
        L += [f"| {h} | {RESULTS_5[h][0]} | {RESULTS_5[h][1]} | {headline(h, by)} |" for h, by in R["verdicts"].items()]
        bad = [f"{h} ({NAME[a]}): {shown(v)}" for h, by in R["verdicts"].items() for a, v in by.items() if RESULTS_5[h][1] != "secondary" and v["verdict"] in (NOT, CONTRA)]
        L += ["", "Main results and basic checks that are not replicated or contradictory (6.2; to be stated with the original result): " + ("; ".join(bad) or "none") + ".",
              "H1 and H7 are basic checks; their success is not evidence of replication on its own (5.4). There is no overall score (5.3).", ""]
        L += ["## By checkpoint", "", "| | Adapter | Checkpoint | Verdict | Observed |", "|---|---|---|---|---|"]
        for h, by in R["verdicts"].items():
            for a, v in by.items():
                L += [f"| {h} | {NAME[a]} | {c} | {shown(x)} | {x['observed']} |" for c in NEW for x in [v["by_checkpoint"][c]]]
        diff = [f"{h}, {NAME[a]}: " + "; ".join(f"{k}: {shown(dict(v, verdict=x))}" for k, x in v["by_reading"].items()) for h, by in R["verdicts"].items() for a, v in by.items() if v["readings_differ"]]
        L += ["", "Verdicts that depend on an open choice: " + ("none." if not diff else ""), *[f"- {x}" for x in diff], ""]
        if "M0" in R["panels"]:
            L += ["## Original checkpoint, rerun", "", "A check of the original result. It never counts as a replication (3.4).", "", "| | Adapter | Rerun (M0c) | Saved (M0s), same software | Observed in the rerun |", "|---|---|---|---|---|"]
            for h, by in R["verdicts"].items():
                L += [f"| {h} | {NAME[a]} | {shown(v['by_checkpoint']['M0'])} | {shown(v['by_checkpoint']['M0s'])} | {v['by_checkpoint']['M0']['observed']} |" for a, v in by.items()]
            L += [""]
    if R["transfer_wording"]:
        L += ["## Transfer between source models (5.5)", "", "'Carried over' refers to inclusion only.", ""]
        for a, w in R["transfer_wording"].items():
            L += [f"**{NAME[a]}: {w['wording']}.**", ""]
            for o, v in w["versions"].items():
                L += [f"- Order of the fitting rows '{o}': " + "; ".join(
                    f"{p['pair']} {p['inclusion_pct']:.2f}%, {p['false_adapt']} false ADAPT, gap to always adapt {p['gap_pp']['always_adapt']:+.3f}, "
                    f"to always freeze {p['gap_pp']['always_freeze']:+.3f} pp" for p in v["pairs"]) + ("" if v["pairs"] else "no pair could be computed")
                    + (f". T0 itself is below 87.0% for {', '.join(v['T0_below_87'])}: the loss there is not due to the source model alone" if v["T0_below_87"] else "") + "."]
            to_m0 = [r for r in R["transfer"][a] if r["design"] == "T1" and r["target"] == "M0" and r["row_order"] == "grid" and "included" in r]
            L += ["- Target M0, outside the wording: " + ("; ".join(f"{r['sources'][0]} -> M0 {r['inclusion_pct']:.2f}% ({'at least 87.0%' if Fraction(100 * r['included'], r['cells']) >= 87 else 'below 80.0%' if Fraction(100 * r['included'], r['cells']) < 80 else 'between 80.0% and 87.0%'})" for r in to_m0) or "not computed") + ".", order_line(R["transfer"][a]), ""]
    if "M0c_against_M0s" in R:
        L += ["## M0 rerun against the saved records (4.7)", "", *compare_lines(R["M0c_against_M0s"]), ""]
    e, b, g = R["environments"], R["bad_cells"], R["gates"]
    L += ["## Environments, bad cells, gates (2.4, 2.10, 6.1)", ""] + [f"- `{k}`: " + ", ".join(f"{c} {v}" for c, v in x.items()) for k, x in e["cells_by_environment_and_checkpoint"].items()]
    L += [f"- Conditions (stream seed x condition) in which the checkpoints were not computed in the same environment: {e['conditions_by_stream_seed_not_in_the_same_environment']} of {e['conditions_by_stream_seed']}; "
          f"cells (with adapter): {e['cells_not_in_the_same_environment']} of {e['cells_seed_condition_adapter']}.",
          f"- Cells with a non-finite feature: {len(b['not_finite'])}" + (": " + "; ".join(b["not_finite"]) if b["not_finite"] else "") + ".",
          "- Cells computed twice because a feature was not finite: " + ", ".join(f"{c} {v}" for c, v in b["computed_twice"].items()) + ".",
          f"- G1 and G3c: {sum(len(v) for v in g['G1_and_G3c'].values())} reports, {sum(not x['passed'] for v in g['G1_and_G3c'].values() for x in v)} not passed; sessions without a passed report: "
          + (", ".join(g["sessions_without_a_passed_gradient_check"]) or "none") + f". G2, last check of the run: {g['G2_last_check_of_the_run'] or 'no report found'}. G4: see analysis/G4_REPORT.json.",
          *gate_lines(g),
          f"- Conditions (checkpoint x stream seed x condition) in which the accuracy before adaptation differs between the adapters: {b['conditions_where_a0_differs_between_adapters']} of {b['conditions']}.",
          "- Blocks not used: " + ("; ".join(f"{k}: {v[0]}" for k, v in R["blocks_with_problems"].items()) or "none") + ".",
          "- AMENDMENTS.md: " + ("; ".join(R["amendments"]["headings"]) or "no heading found" if R["amendments"] else "no such file") + ".", ""]
    L += ["## Limits of this study", "", "Two new checkpoints, one architecture, one dataset, the same test images. No interval or test across checkpoints is given (4.6). Intervals within a checkpoint rest on six corruption types and are coarse. "
          "Run-to-run noise of the NVIDIA GPU was not measured (3.5). Differences between M0 and the other two mix seed and recipe (1.3).", ""]
    return "\n".join(L)


def refuse_local_path(text, what):
    hit = LOCAL_PATH.search(text)
    if hit:
        sys.exit(f"refused: {what} would hold a local path ({hit.group(0)})")


def write_outputs(out, R, stem, mode):
    texts = {f"{stem}.json": json.dumps(clean(R), indent=1, allow_nan=False, sort_keys=True) + "\n"}
    if stem == "analysis":
        texts["VERDICTS.md"] = verdicts_markdown(R)
        texts.update({f"tables/{k}": v for k, v in tables(R, R["invented"]).items()})
    for name, t in texts.items():
        refuse_local_path(t, name)
    (out / "tables").mkdir(parents=True, exist_ok=True) if stem == "analysis" else out.mkdir(parents=True, exist_ok=True)
    for name, t in texts.items():
        with open(out / name, mode) as f:
            f.write(t)
    return sorted(texts)


# ================================================================ modes
def load_results(src, invented, amendments, unlock):
    """Everything between opening the source and the analysis. No outcome is printed."""
    if not unlock:
        raise PermissionError("load_results opens records of M101 and M102")
    if not src.zip and not invented:
        quick = [K.job_name(CKPT[c], s) for c in CKPT for s in SEEDS if block_path(c, s) not in src.names]
    else:
        quick = [j["job"] for j in (src.manifest or {}).get("jobs", []) if j["status"] != "COMPLETE"]
    if quick and parse_stop(amendments) is None:
        sys.exit(f"refused: blocks not complete ({', '.join(quick)}) and no stop entry in AMENDMENTS.md (protocol 2.9, 2.11)")
    src.unlock()
    draws, records, manifests, problems = draw_hashes(), {}, {}, {}
    for c in CKPT:
        for s in SEEDS:
            records[c, s] = read_block(src, c, s, invented)
            manifests[c, s] = src.json(block_path(c, s, "manifest.json"))
            p = check_block(records[c, s], manifests[c, s], c, s, draws, invented)
            if p:
                problems[K.job_name(CKPT[c], s)] = p
    complete = {k for k in records if K.job_name(CKPT[k[0]], k[1]) not in problems}
    try:
        seeds, seeds_m0, stop = select_seeds(complete, amendments)
    except SystemExit as e:
        sys.exit(f"{e}\n" + "\n".join(f"  {k}: {v[0]}" for k, v in problems.items()))
    use = {c: [r for s in (seeds_m0 if c == "M0" else seeds) for r in records[c, s]] for c in CKPT}
    return use, seeds, seeds_m0, stop, problems, manifests


def full_run(src, invented, amendments, assignments, workers):
    use, seeds, seeds_m0, stop, problems, manifests = load_results(src, invented, amendments, True)
    known = dict(status="DRY RUN ON INVENTED DATA, NOT EVIDENCE" if invented else "analysis under PROTOCOL_v2.md", invented=invented, stop=stop, versions=versions(),
                 protocol_sha256=sha256_file(PROTOCOL), saved_records_sha256=saved_files(), blocks_with_problems=problems, environments=environment_report(use), bad_cells=bad_cells(use),
                 gates=gate_reports(src, manifests), records_sha256=sha256(json.dumps(use, sort_keys=True).encode()), readings=[reading_name(r) for r in READINGS], fold_assignments=assignments,
                 amendments=dict(sha256=sha256(amendments.encode()), headings=[h.strip() for h in re.findall(r"(?m)^#+ (.*)$", amendments)]) if amendments else None)
    refuse_local_path(json.dumps(clean(known), ensure_ascii=False), "the output (from AMENDMENTS.md or the reports of the run)")      # before the long computation
    with Pool(workers) as pool:
        R = analyse(use, seeds, seeds_m0, pool, assignments, stop is not None) if seeds else dict(stream_seeds=[], stream_seeds_M0c=[], provisional=True, panels={}, transfer=None, verdicts=None, transfer_wording=None)
    R.update(known, code_sha256=repository_files())
    return R


def real_mode(a):
    if a.out:
        sys.exit("refused: --out is for --dry-run and --m0-compare; the real analysis is written to results/")
    if a.assignments != N_ASSIGN:
        sys.exit("refused: the number of fold assignments is fixed at 100 (protocol 4.8)")
    if (RESULTS / "analysis.json").exists() or (RESULTS / "VERDICTS.md").exists():
        sys.exit("refused: a real analysis exists already in results/; the records are analysed once")
    check_versions()
    check_freeze()                                                           # before the records are opened
    src = Source(a.results)
    if src.invented:
        sys.exit("refused: these results are marked as invented data")
    R = full_run(src, False, AMENDMENTS.read_text() if AMENDMENTS.exists() else "", N_ASSIGN, a.workers)
    check_freeze()                                                           # nothing changed or was loaded meanwhile
    say("written to results/: " + ", ".join(write_outputs(RESULTS, R, "analysis", "x")))


def dry_run(results, out, assignments, workers):
    out = Path(out).resolve()
    if out == RESULTS.resolve() or RESULTS.resolve() in out.parents:
        sys.exit("refused: a dry run may not write into results/")
    src = Source(results)
    if not src.invented:
        sys.exit(f"refused: a dry run takes invented records only, and there is no {MARKER} in the results")
    text = src.read("AMENDMENTS.md").decode() if "AMENDMENTS.md" in src.names else ""
    R = full_run(src, True, text, assignments, workers)
    names = write_outputs(out, R, "analysis", "w")
    say("INVENTED DATA, NOT EVIDENCE. Written: " + ", ".join(names))
    return R


def m0_compare(a):
    """[4.7; allowed by 0.3 before freezing] Opens records/original only. A partial rerun is compared cell by cell; the full
    analysis is made on its complete stream seeds."""
    check_versions()
    src = Source(a.results)
    if src.invented:
        sys.exit("refused: these results are marked as invented data")
    draws, saved, recs, whole, problems = draw_hashes(), load_saved(), [], [], {}
    for s in SEEDS:
        r = read_block(src, "M0", s, False)
        p = check_block(r, src.json(block_path("M0", s, "manifest.json")), "M0", s, draws)
        hard = [x for x in p if "missing" not in x]
        if hard:
            sys.exit(f"refused: original_seed{s}: {hard[0]}")
        recs += r
        whole += [] if p else [s]
        if p:
            problems[f"original_seed{s}"] = p
    if not recs:
        sys.exit("refused: no record of the original checkpoint found")
    R = dict(status="comparison of the rerun of M0 with its saved records; no record of M101 or M102 was opened", stream_seeds_complete=whole, versions=versions(), code_sha256=repository_files(),
             incomplete=problems, M0c_against_M0s=dict(cells=compare_cells(recs, saved)))
    if whole:
        data = {"M0": {x: panel(recs, x, whole) for x in ADAPTERS}, "M0s": {x: panel(saved, x, whole) for x in ADAPTERS}}
        with Pool(a.workers) as pool:
            q = analyse_panels(data, pool)
        share = Fraction(len(whole), 5)
        R["panels"] = q
        R["M0c_against_M0s"]["changes"] = rerun_changes(q["M0"], q["M0s"], data["M0"], share, share < 1)
        if len(whole) >= 2:
            R["verdicts"] = {c: {x: {h: shown(dict(verdict=cap(worst([judge(x, q[c][x], share, r)[h] for r in READINGS]), share < 1), provisional=share < 1)) for h in judge(x, q[c][x], share)} for x in ADAPTERS} for c in q}
    assert not [n for n in src.opened if "seed101" in n or "seed102" in n]
    out = Path(a.out) if a.out else RESULTS / "m0_compare"
    text = "\n".join(["# M0 rerun against the saved records", "", f"Complete stream seeds of the rerun: {whole}. No record of M101 or M102 was opened.", "", *compare_lines(R["M0c_against_M0s"]), ""])
    write_outputs(out, R, "m0_compare", "w")
    (out / "M0_COMPARE.md").write_text(text)
    say(text)


def make_invented(folder, not_finite=(), drop=(), stop=None, seed=20261227):
    """[3.3 G4] M0 = the saved records; M101 and M102 = copies of them with the outcome (a0, a_adapted, B) shuffled within
    adapter and stream seed. Every record is marked as invented."""
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        sys.exit("refused: the folder for invented records is not empty")
    saved, draws = load_saved(), draw_hashes()
    by = {(r["method"], r["seed"], r["condition"]): r for r in saved}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MARKER).write_text("Every record in this folder is invented. Nothing here is evidence.\n")
    for i, c in enumerate(CKPT):
        for s in SEEDS:
            if (c, s) in drop:
                continue
            order = {m: np.arange(432) if c == "M0" else np.random.default_rng([seed, i, j, s]).permutation(432) for j, m in enumerate(ADAPTERS)}
            lines = []
            for n, cond in enumerate(CONDITIONS):
                for m in ADAPTERS:
                    z, o = by[m, s, cond], by[m, s, CONDITIONS[order[m][n]]]
                    Z = [float("nan")] + z["Z"][1:] if (c, m, s, cond) in not_finite else z["Z"]
                    lines.append(json.dumps(dict(
                        invented=True, benchmark="cifar10c", checkpoint=CKPT[c], stream_seed=s, seed=s, method=m, condition=cond, B=o["a_adapted"] - o["a0"], a0=o["a0"], a_adapted=o["a_adapted"],
                        Z=Z, Z_names=K.Z_NAMES, draw_sha=draws[str(s)][cond], attempts=1 + (Z is not z["Z"]), seconds=1.0, device="cuda", device_name="INVENTED GPU B" if (c, s) == ("M102", 4) else "INVENTED GPU A",
                        torch="invented", torchvision="invented", numpy="invented", python="invented", cuda="invented", cudnn=0)))
            block = folder / block_path(c, s)
            block.parent.mkdir(parents=True)
            block.write_text("\n".join(lines) + "\n")
            block.with_name("manifest.json").write_text(json.dumps(dict(checkpoint=CKPT[c], stream_seed=s, fixed=expected_manifest(c), sessions=[])))
    if stop:
        (folder / "AMENDMENTS.md").write_text(stop)


def g4_part_one(workers):
    """Reference values of 4.2 and 4.4 on the saved records: counts equal, regret and gap within 0.0001 pp, inclusion within 0.01 points."""
    data = {"M0s": {a: panel(load_saved(), a, SEEDS) for a in ADAPTERS}}
    with Pool(workers) as pool:
        q = analyse_panels(data, pool)["M0s"]
        T = transfer({"M0": data["M0s"]}, SEEDS, pool)
    rows = []
    for a in ADAPTERS:
        P, U1, U3 = q[a]["primary"], q[a]["unseen"]["U1"], q[a]["unseen"]["U3"]
        got = dict(regret_pp=P["regret_pp"]["kga"], adapt=P["adapt"], freeze=P["freeze"], abstain=P["abstain"], inclusion_pct=P["inclusion_pct"], point_false_adapt=P["point_rule_false_adapt"],
                   U1_inclusion_pct=U1["inclusion_pct"], U3_inclusion_pct=U3["inclusion_pct"], U3_gap_always_adapt_pp=U3["gap_pp"]["always_adapt"], U3_false_adapt=U3["false_adapt"])
        for k, ref in REFERENCE[a].items():
            limit = 0 if isinstance(ref, int) else 0.01 if "inclusion" in k else 0.0001
            rows.append(dict(adapter=a, quantity=k, reference=ref, reproduced=got[k], limit=limit, ok=abs(got[k] - ref) <= limit))
    t0 = {a: dict(reference_of_5_5=T0_REFERENCE[a], **{r["row_order"]: r["inclusion_pct"] for r in T[a]}) for a in ADAPTERS}
    v = {a: {h: worst([judge(a, q[a], 1, r)[h] for r in READINGS]) for h in judge(a, q[a])} for a in ADAPTERS}
    return rows, t0, v


def g4(workers):
    check_versions()
    rows, t0, v = g4_part_one(workers)
    for r in rows:
        say(f"{'ok    ' if r['ok'] else 'FAILED'} {r['adapter']:5s}{r['quantity']:26s} reference {r['reference']:<9} reproduced {r['reproduced']:.6f}")
    one = all(r["ok"] for r in rows)
    rep = dict(gate="G4 (protocol 3.3)", passed=False, part_1_reference_values=dict(passed=one, rows=rows), versions=versions(), code_sha256=repository_files(), saved_records_sha256=saved_files(),
               T0_on_the_saved_records_not_part_of_the_gate=t0, table_of_section_5_applied_to_the_saved_records_not_part_of_the_gate=v)
    if one:
        with tempfile.TemporaryDirectory() as tmp:
            make_invented(Path(tmp) / "records")
            R = dry_run(Path(tmp) / "records", Path(tmp) / "out", N_ASSIGN, workers)
            files = {p.relative_to(Path(tmp) / "out").as_posix(): p.stat().st_size for p in sorted((Path(tmp) / "out").rglob("*")) if p.is_file()}
        # M0 is an exact copy of the saved records here, so the rerun must equal the saved panel
        same = R["M0c_against_M0s"]["changes"] == dict(changes=[], verdicts_compared=True, cells_with_another_action={a: [] for a in ADAPTERS}) and R["M0c_against_M0s"]["cells"]["reference"]["share_identical_B"] == 1
        done = same and bool(R["verdicts"]) and all(files.values()) and not R["blocks_with_problems"]
        rep["part_2_whole_program_on_shuffled_copies"] = dict(
            passed=done, what="M101 and M102 are copies of the saved records with the outcome shuffled within adapter and stream seed; the values mean nothing", files_bytes=files,
            copy_of_M0_equals_the_saved_panel=same, verdicts_on_shuffled_data={h: headline(h, by) for h, by in R["verdicts"].items()})
        rep["passed"] = bool(done and rep["code_sha256"] == repository_files() and rep["saved_records_sha256"] == saved_files())
    G4_REPORT.write_text(json.dumps(clean(rep), indent=1, allow_nan=False) + "\n")
    say(f"GATE G4 {'PASSED' if rep['passed'] else 'FAILED'}; written: G4_REPORT.json")
    return 0 if rep["passed"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", help="results folder or kbound_replication_results.zip")
    ap.add_argument("--out", help="output folder of --dry-run or --m0-compare")
    ap.add_argument("--workers", type=int, default=2, choices=(0, 1, 2))
    ap.add_argument("--assignments", type=int, default=N_ASSIGN, help="fold assignments of 4.8; other values in a dry run only")
    mode = ap.add_mutually_exclusive_group()
    for m in ("--g4", "--m0-compare", "--dry-run", "--print-freeze"):
        mode.add_argument(m, action="store_true")
    mode.add_argument("--make-invented", metavar="DIR")
    a = ap.parse_args(argv)
    if not __debug__:
        sys.exit("refused: python -O removes the checks of this program")
    if a.print_freeze:
        print(json.dumps(dict(analysis=dict(sha256=repository_files(), saved_records_sha256=saved_files(), g4_report_sha256=sha256_file(G4_REPORT) if G4_REPORT.exists() else None)), indent=1))
    elif a.g4:
        return g4(a.workers)
    elif a.make_invented:
        make_invented(a.make_invented)
    elif not a.results:
        ap.error("--results is needed")
    elif a.dry_run:
        if not a.out:
            ap.error("--dry-run needs --out")
        dry_run(a.results, a.out, a.assignments, a.workers)
    elif a.m0_compare:
        m0_compare(a)
    else:
        real_mode(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
