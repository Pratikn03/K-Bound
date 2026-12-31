"""Opening the zips, the checks of PLAN.md (section D) and the rules for reading in stages (A3). Nothing is analysed here.

The names of files and fields are those of PLAN.md, section F, with the changes of the amendment of 28 December 2026 in section G:
POEM (one pass) and AETTA are run parts of their own, and one set of zips holds the jobs of all Colab sessions.
"""
from __future__ import annotations

import datetime
import functools
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
from c100_base import (ALL_CONDITIONS, AR, BATCH, BLOCK_NAMES, CANDS, K_CLASSES, KB, MODELS, N_POOL, PUB, SEEDS, SETTINGS, STUDY, TYPES, Z_NAMES, sha_file)

ME = "c100_data"
MARKER = AR.MARKER                                       # INVENTED.txt
PLAN, METHODS_MD, CODE_ZIP = STUDY / "PLAN.md", STUDY / "METHODS.md", STUDY / "colab/cifar100c_code.zip"
FILE_SUMS = STUDY / "CIFAR100C_FILE_CHECKSUMS.json"
GENERATOR_SHA256 = "485b73fe1e79836c24c2a30f6cd6336e846037afa265f8657c0f92ecd0f72a2b"
PUB_SHA256 = sha_file(KB / "published_baselines_cifar10c/colab/pub_scores.py")
RESNET, VGG = MODELS
PARTS = ("R0", "R1", "R1p", "R5", "R5p", "R2", "R5x", "R1a", "R7", "R3", "R6", "R2p", "R7p", "R2a", "R7a")          # in order of importance
GRID_JOBS = {"R1": [(RESNET, s) for s in SEEDS], "R2": [(VGG, s) for s in (0, 1, 2)], "R7": [(VGG, s) for s in (3, 4)]}
POEM_PARTS, AETTA_PARTS = ({p + x: p for p in GRID_JOBS} for x in "pa")          # part -> the grid part it belongs to
LONG_PARTS = ("R5", "R5p", "R5x")
SMALL_PARTS = ("R3", *LONG_PARTS, "R6")
WHAT = {"R0": "data and source models", "R1": "grid, ResNet-18, stream seeds 0 to 4", "R2": "grid, VGG-16, stream seeds 0 to 2", "R7": "grid, VGG-16, stream seeds 3 and 4",
        "R1p": "POEM, one pass, ResNet-18", "R2p": "POEM, one pass, VGG-16, stream seeds 0 to 2", "R7p": "POEM, one pass, VGG-16, stream seeds 3 and 4", "R1a": "AETTA, ResNet-18",
        "R2a": "AETTA, VGG-16, stream seeds 0 to 2", "R7a": "AETTA, VGG-16, stream seeds 3 and 4", "R5": "long streams, learning rate 0.001", "R5p": "long streams, POEM at the other five published learning rates",
        "R5x": "long streams, Tent, EATA and SAR at the other five rates, and batches of 4",
        "R3": "clean streams", "R6": "POEM-style, replayed"}
RECORDS = ("cells.jsonl", "estimates.jsonl", "morpheus.jsonl")
LONG = [(t, s) for t in TYPES for s in (1, 5)] + [("clean", 0)]
RATES = (0.00001, 0.00005, 0.0001, 0.0005, 0.005)
MAIN_RUNS = ("poem", "poem_basic", "tent", "eata", "sar", "bn")
STEPS = {"mild": 40, "aggressive": 200}
LONG_IMAGES = 8000
EXTRA_CODE = ("run_extras.py", "run_cells.py", "run_core.py", "poem_adapter.py", "pub_scores.py", "morpheus_features.py", "source_models.py", "side_work.py")   # named in the line of every extra unit
MORPHEUS_KEYS = ("ENT", "NC1_app", "NC1_text", "NC2a", "NC2b", "NC3", "NC4", "NC5")


def refuse(text):
    sys.exit(f"refused: {text}")


# ================================================================ zips
class Store:
    """A zip of the run. Its files are exactly those named in its MANIFEST.json, and verify() compares every hash."""

    def __init__(self, path):
        self.path = Path(path)
        if not zipfile.is_zipfile(self.path):
            refuse(f"{self.path.name} is not a zip")
        self.zip = zipfile.ZipFile(self.path)
        self.names = self.zip.namelist()
        if len(self.names) != len(set(self.names)):
            refuse(f"{self.path.name} holds a file name twice")
        if "MANIFEST.json" not in self.names:
            refuse(f"{self.path.name} holds no MANIFEST.json")
        self.manifest = json.loads(self.zip.read("MANIFEST.json"))
        self.files = self.manifest.get("files")
        if not isinstance(self.files, dict) or set(self.files) != set(self.names) - {"MANIFEST.json"}:
            refuse(f"{self.path.name} does not hold exactly the files named in its manifest")
        self.names = set(self.names)

    def verify(self):
        for n, f in self.files.items():
            h, size = hashlib.sha256(), 0
            try:
                with self.zip.open(n) as z:
                    for block in iter(lambda: z.read(1 << 22), b""):
                        h.update(block)
                        size += len(block)
            except zipfile.BadZipFile:
                refuse(f"{n} is damaged")
            if h.hexdigest() != f["sha256"] or size != f["size"]:
                refuse(f"{n} is damaged (it is not the file named in MANIFEST.json)")
        return self

    @property
    def invented(self):
        return MARKER in self.names

    def read(self, name):
        return self.zip.read(name)

    def json(self, name, default=None):
        return json.loads(self.read(name)) if name in self.names else default

    def find(self, pattern):
        """Reports by file name: they stand under reports/ or, for each session, under sessions/<letter>/reports/."""
        return sorted(n for n in self.names if re.fullmatch(rf"(sessions/[A-Z]/)?reports/{pattern}", n))

    def lines(self, name):
        """Every line of a finished record file is complete."""
        data = self.read(name) if name in self.names else b""
        if data and not data.endswith(b"\n"):
            refuse(f"the last line of {name} is cut off")
        try:
            return [json.loads(x) for x in data.splitlines()]
        except ValueError:
            refuse(f"a line of {name} is damaged")

    def npz(self, name):
        with np.load(io.BytesIO(self.read(name)), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


@functools.lru_cache(maxsize=8)
def open_store(path):
    """For the worker processes: the main process has verified the zip before."""
    return Store(path)


# ================================================================ the plan: Part C, stages, frozen code
def part_c_confirmed(plan):
    """The line at the top of PLAN.md. Anything but a clear confirmation with a date counts as not confirmed."""
    lines = [x for x in plan.splitlines() if x.startswith("> Part C:")]
    if len(lines) != 1:
        refuse("PLAN.md must have exactly one line that begins with '> Part C:'")
    text = lines[0].replace("*", "")
    date = r"(\d{1,2} (January|February|March|April|May|June|July|August|September|October|November|December) \d{4}|\d{4}-\d\d-\d\d)"
    return bool(re.match(rf"> Part C: confirmed by the authors on {date}(?!\s*/)", text)) and "not confirmed" not in text.lower() and "not yet" not in text.lower()


def section_g(plan):
    if "\n# G." not in plan:
        refuse("PLAN.md has no section G")
    return plan[plan.index("\n# G."):]


READING_FORM = "READING <n> | <YYYY-MM-DD> | finished: R0, R1 | still to be run: R5, R3 | not run: R2, ... | stream seeds: resnet18_s201 = 0 1 2 3 4"


def readings(plan):
    """[A3] The entries on reading in stages in section G, one line each, in the form READING_FORM."""
    out, given_up = [], set()
    for line in section_g(plan).splitlines():
        line = line.strip().strip("`*").strip()
        if not re.match(r"READING \d+ \|", line):
            continue
        f = [x.strip() for x in line.split("|")]
        keys = ("finished:", "still to be run:", "not run:", "stream seeds:")
        if len(f) != 6 or not re.fullmatch(r"\d{4}-\d\d-\d\d", f[1]) or not all(x.startswith(k) for x, k in zip(f[2:], keys)):
            refuse(f"an entry on reading in section G does not have the form: {READING_FORM}")
        part = {k: [x.strip() for x in v[len(k):].split(",") if x.strip() not in ("", "none")] for k, v in zip(keys, f[2:5])}
        named = sum(part.values(), [])
        if sorted(named) != sorted(PARTS):
            refuse(f"entry {f[0]} in section G must name each of the parts {', '.join(PARTS)} once")
        seeds = {}
        for x in f[5][len(keys[3]):].split(";"):
            m = re.fullmatch(r"\s*(\S+) = ([0-4](?: [0-4])*)\s*", x)
            if not m or m[1] not in MODELS:
                refuse(f"the stream seeds of {f[0]} in section G are not readable; the form is: {READING_FORM}")
            seeds[m[1]] = sorted({int(s) for s in m[2].split()})
        if given_up & (set(named) - set(part["not run:"])):
            refuse(f"{f[0]} in section G names a part as run or to be run that an earlier entry gave up")
        given_up |= set(part["not run:"])
        out.append(dict(number=int(f[0].split()[1]), date=f[1], finished=part["finished:"], to_be_run=part["still to be run:"], not_run=part["not run:"], stream_seeds=seeds))
    return out


def check_frozen_code(plan):
    """[A5, D] Section G holds the SHA-256 of the analysis files and of every imported file of the repository."""
    known = {(m[2], m[1]) for m in re.finditer(r"(?m)^\W*([0-9a-f]{64})\s+(\S.*?)\W*$", section_g(plan).replace("`", ""))}
    missing = [f for f, h in AR.repository_files().items() if (f, h) not in known]
    if missing:
        refuse(f"section G of PLAN.md does not hold the current SHA-256 of {len(missing)} file(s) of the analysis, e.g. {missing[0]}. "
               "Run --print-freeze and enter its lines before any result is opened")


# ================================================================ checks of one block, in a worker process
def draw_sha(stream, pool, batch):
    """The hash of the runner: length and numbers of every stream batch, then of the pool."""
    h = hashlib.sha256()
    for x in [stream[i:i + batch] for i in range(0, len(stream), batch)] + [pool]:
        h.update(np.int32(len(x)).tobytes() + np.asarray(x, "<i4").tobytes())
    return h.hexdigest()[:16]


def shapes(z, want, name):
    return [f"{name}: {k} is missing or has another shape" for k, s in want.items() if k not in z or z[k].shape != s]


def job_check_block(path, model, seed, block, cells, y_test):
    """[D, checks 5 and 6] The stored predictions of a block against its records. cells: (condition, method) -> (k0, ka, draw_sha)."""
    st, bad = open_store(path), []
    z, name = st.npz(f"outputs/{model}/seed{seed}/{block}.npz"), f"{model}, stream seed {seed}, {block}"
    f = st.npz(f"frozen/{model}/{block}.npz")
    C, n = len(SETTINGS), N_POOL
    bad = shapes(z, dict(condition=(C,), method=(3,), pool=(C, n), y=(C, n), stream=(C, 800), stream_len=(C,), f0_pred=(C, n), f0_conf=(C, n), f0_entropy=(C, n), fa_pred=(C, 3, n),
                         fa_conf=(C, 3, n), fa_entropy=(C, 3, n), clean_pred=(C, 3, 5000), block_pred=(C, 3, 10000)), name)
    bad += shapes(f, dict(pred=(10000,), entropy=(10000,), epoch=(20,), checkpoint_pred=(20, 10000)), name + ", frozen")
    if bad:
        return bad, {}
    t, s = block.rsplit("_s", 1)
    if z["condition"].tolist() != [f"{t}|s{s}|{x}" for x in SETTINGS] or z["method"].tolist() != list(CANDS):
        return [f"{name}: other conditions or methods than planned"], {}
    if f["epoch"].tolist() != list(range(5, 101, 5)) or not np.array_equal(f["checkpoint_pred"][-1], f["pred"]):
        bad.append(f"{name}: the last checkpoint is not the source model")
    same = 1.0
    for i, cond in enumerate(z["condition"].tolist()):
        batch = BATCH[cond.split("|")[2]]
        pool, stream, y = z["pool"][i].astype(int), z["stream"][i][:z["stream_len"][i]].astype(int), z["y"][i]
        if len(stream) != 4 * batch or (z["stream"][i][4 * batch:] != 65535).any() or np.intersect1d(pool, stream).size or len(np.unique(pool)) != n:
            bad.append(f"{name}, {cond}: pool or stream is not as planned, or they share an image")
        if not np.array_equal(y, y_test[pool]) or (np.bincount(y, minlength=K_CLASSES) != n // K_CLASSES).any():
            bad.append(f"{name}, {cond}: classes of the pool")
        sha = draw_sha(stream, pool, batch)
        right = [int((p == y).sum()) for p in (z["f0_pred"][i], *z["fa_pred"][i])]
        same = min(same, float((z["f0_pred"][i] == f["pred"][pool]).mean()))
        rows = [(m, right[j + 1]) for j, m in enumerate(CANDS)]
        bad += [f"{name}, {cond}, {m}: correct images counted from the stored classes differ from the record" for m, ka in rows if cells[cond, m][:2] != (right[0], ka)]
        bad += [f"{name}, {cond}, {m}: another draw" for m, _ in rows if cells[cond, m][2] != sha]
    if same < 0.999:
        bad.append(f"{name}: frozen predictions on a pool agree with those of the whole block in {same:.2%} only (at least 99.9%)")
    return bad, dict(frozen_agreement=same, frozen_accuracy=float((f["pred"] == y_test).mean()), draws={c: cells[c, "tent"][2] for c in z["condition"].tolist()})


def split_long(unit):
    """'fog_s5_seed0_rates_poem' -> ('fog_s5_seed0', 'rates_poem')."""
    return re.fullmatch(r"(.+_seed\d)_(.+)", unit).groups()


def long_runs(group):
    if group in ("rates_poem", "rates_other"):
        return [(m, r, 16) for r in RATES for m in (MAIN_RUNS[:2] if group == "rates_poem" else MAIN_RUNS[2:5])]
    return [(m, None if m == "bn" else 0.001, 4 if group == "batch4" else 16) for m in MAIN_RUNS]


def unit_records(part, model, seed, unit):
    """The file with the records of an extra unit."""
    folder = "extras/poem_grid" if part in POEM_PARTS else "extras/aetta" if part in AETTA_PARTS else {"R3": "extras/clean_streams", "R6": "extras/poem_replay"}.get(part, "extras/long_streams")
    return f"{folder}/{model}/{unit}.jsonl" if part == "R3" or part in LONG_PARTS else f"{folder}/{model}/seed{seed}/{unit}.jsonl"


def origin(rows, part, model, seed, guards, invented):
    """[D, check 8] Who made the rows of an extra unit. guards: labels of the sessions that passed the gradient check for this model.
    Returns (problems, notes). AETTA rows hold the session only."""
    bad, notes = [], []
    for r in rows:
        who = " ".join(str(r[k]) for k in ("condition", "type", "severity", "method", "lr", "batch") if k in r)
        if r.get("session") not in guards:
            bad.append(f"{who}: its session has no passed gradient check")
        if part in AETTA_PARTS:
            continue
        if (r.get("benchmark"), r.get("model"), r.get("stream_seed")) != ("cifar100c", model, seed):
            bad.append(f"{who}: wrong benchmark, model or stream seed")
        gpu = str(r.get("device_name")).upper()
        if r.get("device") != "cuda" or (not invented and "NVIDIA" not in gpu):
            bad.append(f"{who}: not computed on an NVIDIA GPU")
        if (r.get("invented") is True) != invented or (not invented and "INVENTED" in gpu):
            bad.append(f"{who}: " + ("not marked as invented" if invented else "marked as invented"))
        q = r.get("poem")
        if (q is not None) != str(r.get("method")).startswith("poem"):
            bad.append(f"{who}: the field poem does not fit the method")
        elif q is not None:
            if q.get("loss") != ("basic" if r["method"] == "poem_basic" else "full"):
                bad.append(f"{who}: made with the other loss")
            if q.get("loss_not_finite") is not False:
                notes.append(f"{who}: the loss was not finite in at least one step, which was left out")
    return bad, notes


def job_check_unit(pred, res, part, model, seed, unit, y_test, y_held, guards, invented):
    """An extra unit: where its rows come from, and its records against its arrays. Returns (problems, notes)."""
    name = f"{part}, {model}, stream seed {seed}, {unit}"
    bad, notes = origin(open_store(res).lines(unit_records(part, model, seed, unit)), part, model, seed, guards, invented)
    return [f"{name}: {x}" for x in bad] + check_unit_arrays(pred, res, part, model, seed, unit, y_test, y_held), [f"{name}: {x}" for x in notes]


def check_unit_arrays(pred, res, part, model, seed, unit, y_test, y_held):
    """The records of an extra unit against its arrays."""
    P, R, name = open_store(pred), open_store(res), f"{part}, {model}, stream seed {seed}, {unit}"
    if part in AETTA_PARTS:
        got = [(r.get("condition"), r.get("method")) for r in R.lines(f"extras/aetta/{model}/seed{seed}/{unit}.jsonl") if number(r.get("aetta"))]
        return [] if got == [(c, m) for c in conditions_of(unit) for m in ("frozen", *CANDS)] else [f"{name}: other records than planned"]
    if part in POEM_PARTS:
        rows, z = R.lines(f"extras/poem_grid/{model}/seed{seed}/{unit}.jsonl"), P.npz(f"extras/poem_grid/{model}/seed{seed}/{unit}.npz")
        o, want = P.npz(f"outputs/{model}/seed{seed}/{unit}.npz"), conditions_of(unit)
        bad = shapes(z, dict(condition=(len(SETTINGS),), fa_pred=(len(SETTINGS), N_POOL), basic_pred=(sum(map(large, want)), N_POOL)), name)
        if bad or z["condition"].tolist() != want or [(r["condition"], r["method"]) for r in rows] != planned_poem(unit):
            return bad or [f"{name}: other conditions than planned"]
        k0, ka = (o["f0_pred"] == o["y"]).sum(1), [*(z["fa_pred"] == o["y"]).sum(1), *(z["basic_pred"] == o["y"][[i for i, c in enumerate(want) if large(c)]]).sum(1)]
        for r, a in zip(rows, ka, strict=True):
            i = want.index(r["condition"])
            sha = draw_sha(o["stream"][i][:o["stream_len"][i]].astype(int), o["pool"][i].astype(int), BATCH[r["condition"].split("|")[2]])
            if not whole(r) or (r["k0"], r["ka"]) != (k0[i], a) or (r["model"], r["stream_seed"], r["draw_sha"]) != (model, seed, sha) or not isinstance(r["poem"], dict) or len(r["Z"]) != 11:
                bad.append(f"{name}: {r['condition']}, {r['method']}: correct images differ from the stored classes, or another draw")
        return bad
    if part == "R3":
        rows, z = R.lines(f"extras/clean_streams/{model}/{unit}.jsonl"), P.npz(f"extras/clean_streams/{model}/{unit}.npz")
        want = [f"clean|s0|{x}" for x in SETTINGS]
        if z["condition"].tolist() != want or z["method"].tolist() != list(CANDS) or z["clean_pred"].shape != (len(SETTINGS), 3, 5000) or [(r["condition"], r["method"]) for r in rows] != [(c, m) for c in want for m in CANDS]:
            return [f"{name}: other conditions, methods or shapes than planned"]
        return [f"{name}: damaged row {r['condition']}, {r['method']}" for r in rows if not whole(r) or (r["model"], r["stream_seed"]) != (model, seed)]
    if part == "R6":
        rows, z = R.lines(f"extras/poem_replay/{model}/seed{seed}/{unit}.jsonl"), P.npz(f"extras/poem_replay/{model}/seed{seed}/{unit}.npz")
        o = P.npz(f"outputs/{model}/seed{seed}/{unit}.npz")
        t, s = unit.rsplit("_s", 1)
        want = [f"{t}|s{s}|{x}" for x in SETTINGS]
        if z["condition"].tolist() != want or [(r["condition"], r["method"]) for r in rows] != [(c, "poem_replay") for c in want]:
            return [f"{name}: other conditions than planned"]
        ka, k0 = (z["fa_pred"] == o["y"]).sum(1), (o["f0_pred"] == o["y"]).sum(1)
        return [f"{name}: {r['condition']}: correct images differ from the stored classes" for i, r in enumerate(rows) if not whole(r) or (r["k0"], r["ka"]) != (k0[i], ka[i])]
    stem, group = split_long(unit)
    rows, z = R.lines(f"extras/long_streams/{model}/{unit}.jsonl"), P.npz(f"extras/long_streams/{model}/{unit}.npz")
    if [(r["method"], r["lr"], r["batch"]) for r in rows] != long_runs(group) or z["online_pred"].shape != (len(rows), LONG_IMAGES) or z["clean_online_pred"].shape != (len(rows), LONG_IMAGES):
        return [f"{name}: other runs or shapes than planned"]
    bad, pool, stream = [], z["pool"].astype(int), z["stream"].astype(int)
    if len(stream) != LONG_IMAGES or len(np.unique(np.concatenate([pool, stream]))) != len(pool) + len(stream) or (np.bincount(y_test[pool], minlength=K_CLASSES) != 20).any():
        bad.append(f"{name}: pool and stream are not as planned")
    y, yc = y_test[stream], y_held[z["clean_index"].astype(int)]
    count = lambda p, c: int((p == c).sum())  # noqa: E731
    for i, r in enumerate(rows):
        got = (count(z["f0_pred"], y_test[pool]), count(z["fa_pred"][i], y_test[pool]), count(z["f0_online_pred"], y), count(z["online_pred"][i], y), count(z["clean_online_pred"][i], yc))
        if (r["k0"], r["ka"], r["online_k0"], r["online_ka"], r["clean_ka"]) != got or not whole(r) or f"{r['type']}_s{r['severity']}_seed{r['stream_seed']}" != stem:
            bad.append(f"{name}, {r['method']}, rate {r['lr']}: correct images differ from the stored classes")
    if group == "main" and len(R.lines(f"extras/long_streams/{model}/{stem}_morpheus.jsonl")) != 1:
        bad.append(f"{name}: features of the long stream")
    return bad


def number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def whole(r):
    """Both accuracies are whole numbers of the 2,000 images, agree with the counts, and B is their difference."""
    a, b, B = r["a0"], r["a_adapted"], r["B"]
    return (all(number(v) and math.isfinite(v) for v in (a, b, B)) and abs(a - r["k0"] / N_POOL) <= 1e-6 and abs(b - r["ka"] / N_POOL) <= 1e-6 and abs(B - (b - a)) < 1e-9
            and 0 <= r["k0"] <= N_POOL and 0 <= r["ka"] <= N_POOL)


# ================================================================ checks of a job
def large(condition):
    """Batch 200: the conditions in which POEM can make a step; only there the basic loss is run."""
    return "|large_iid|" in condition


def conditions_of(block):
    t, s = block.rsplit("_s", 1)
    return [f"{t}|s{s}|{x}" for x in SETTINGS]


CELL_FIELDS = ("benchmark", "model", "stream_seed", "condition", "method", "a0", "a_adapted", "B", "k0", "ka", "Z", "Z_names", "draw_sha", "steps_without_a_reliable_image", "src", "poem",
               "session", "device", "device_name", "torch")


def planned_cells(block):
    return [(x, m) for x in conditions_of(block) for m in CANDS]


def planned_poem(block):
    c = conditions_of(block)
    return [(x, "poem") for x in c] + [(x, "poem_basic") for x in c if large(x)]


def job_state(R, model, seed):
    """How much of a job is there, by its list of finished blocks: COMPLETE, INCOMPLETE or NOT_RUN."""
    found = {x["block"] for x in R.lines(f"records/{model}/seed{seed}/blocks.jsonl")}
    return "NOT_RUN" if not found else "COMPLETE" if set(BLOCK_NAMES) <= found else "INCOMPLETE"


def read_job(R, model, seed, invented, sums):
    """Records of a job and everything that is wrong with them. Returns (cells, estimates, morpheus, problems, info)."""
    folder, bad, who = f"records/{model}/seed{seed}", [], f"{model}, stream seed {seed}"
    lines = {x["block"]: x for x in R.lines(f"{folder}/blocks.jsonl")}         # if a block has two lines, the last one counts
    if set(lines) != set(BLOCK_NAMES):
        return [], [], [], [f"{who}: {len(set(BLOCK_NAMES) - set(lines))} of 30 blocks missing, or a block that was not planned"], {}
    for name in RECORDS:                                 # the joined file is made of the block files, in the order of the blocks
        data, at = R.read(f"{folder}/{name}"), 0
        for b in BLOCK_NAMES:
            f = lines[b]["files"].get(f"{folder}/blocks/{b}/{name}")
            part = data[at:at + f["size"]] if f else b""
            if not f or hashlib.sha256(part).hexdigest() != f["sha256"]:
                bad.append(f"{who}: {name} of {b} is not the file named in blocks.jsonl")
                break
            at += f["size"]
        else:
            if at != len(data):
                bad.append(f"{who}: {name} holds more than the finished blocks")
    if bad:
        return [], [], [], bad, {}
    cells, est, mor = (R.lines(f"{folder}/{n}") for n in RECORDS)
    want = [c for b in BLOCK_NAMES for c in planned_cells(b)]
    conds = [c for b in BLOCK_NAMES for c in dict.fromkeys(x for x, _ in planned_cells(b))]
    for name, rows, second, plan in (("cells", cells, "method", want), ("estimates", est, "method", [(c, m) for c in conds for m in ("frozen", *CANDS)]),
                                     ("morpheus", mor, "set", [(c, s) for c in conds for s in ("stream", "pool")])):
        got = [(r.get("condition"), r.get(second)) for r in rows]
        if got != plan:
            twice, missing = len(got) - len(set(got)), len(set(plan) - set(got))
            bad.append(f"{who}: {name}.jsonl does not hold every planned record once in the planned order ({missing} missing, {twice} present twice, {len(set(got) - set(plan))} not planned)")
    if bad:
        return [], [], [], bad, {}
    draws, frozen = R.json(f"reference/draws_seed{seed}.json", {}), {}
    if set(draws) != set(ALL_CONDITIONS):
        bad.append(f"stream seed {seed}: the reference does not hold the draws of all 1,080 conditions")
    for r in cells:
        name = f"{who}, {r['condition']}, {r['method']}"
        lost = [k for k in CELL_FIELDS if k not in r]
        if lost:
            bad.append(f"{name}: field absent: {', '.join(lost)}")
            continue
        if (r["benchmark"], r["model"], r["stream_seed"]) != ("cifar100c", model, seed):
            bad.append(f"{name}: wrong benchmark, model or stream seed")
        if r["device"] != "cuda" or (not invented and "NVIDIA" not in str(r["device_name"]).upper()):
            bad.append(f"{name}: not computed on an NVIDIA GPU")
        if (r.get("invented") is True) != invented or (not invented and "INVENTED" in str(r["device_name"]).upper()):
            bad.append(f"{name}: " + ("not marked as invented; a rehearsal takes invented records only" if invented else "marked as invented"))
        if draws.get(r["condition"]) != r["draw_sha"]:
            bad.append(f"{name}: wrong stream")
        if r["Z_names"] != Z_NAMES or len(r["Z"]) != 11 or not all(map(number, r["Z"])):
            bad.append(f"{name}: wrong features")
        if not whole(r):
            bad.append(f"{name}: accuracies are not whole numbers of the 2,000 images or not finite, or B is not their difference")
        if frozen.setdefault(r["condition"], r["k0"]) != r["k0"]:
            bad.append(f"{name}: another accuracy of the frozen model than in the other cells of the condition")
        if r["poem"] is not None or not isinstance(r["src"], dict):
            bad.append(f"{name}: the fields poem and src do not fit the method")
    man = R.json(f"{folder}/manifest.json", {})
    fixed = man.get("fixed", {})
    aetta = fixed.get("aetta_passes") == 10              # off in the grid jobs by default: then AETTA is a run part of its own
    keys, alive = [k for k in PUB.KEYS if k != "aetta" or aetta], {}
    for r in est:
        if not aetta:
            r["aetta"] = math.nan
        lost = [k for k in keys if not number(r.get(k))]
        if lost:
            bad.append(f"{who}, {r['condition']}, {r['method']}: score absent: {', '.join(lost)}")
        for k in keys:
            alive[r["method"] == "frozen", k] = alive.get((r["method"] == "frozen", k), False) or (number(r.get(k)) and math.isfinite(r[k]))
    bad += [f"{who}: {k} of the {'frozen' if f else 'adapted'} models is finite in no record" for (f, k), v in alive.items() if not v]
    bad += [f"{who}, {r['condition']}, {r['set']}: feature absent" for r in mor if not all(number(r.get(k)) for k in MORPHEUS_KEYS)]
    expect = dict(sums, model=R.json(f"models/{model}_training.json", {}).get("sha256"))
    bad += [f"{who}: manifest.json: SHA-256 of {k} is not the planned one" for k, v in expect.items() if not v or fixed.get("sha256", {}).get(k) != v]
    plan = dict(eval_pool=2000, eval_chunk=512, benchmark="cifar100c", stream_batches_require_gradient=True, float32_shortcuts_tf32=False, test_settings={})
    bad += [f"{who}: manifest.json: {k} is not the planned value" for k, v in plan.items() if fixed.get(k) != v]
    if fixed.get("aetta_passes") not in (0, 10):
        bad.append(f"{who}: manifest.json: aetta_passes is neither 0 nor 10")
    sessions = {s["session"] for s in man.get("sessions", [])}
    if not {x["session"] for x in lines.values()} <= sessions or not {r["session"] for r in cells} <= sessions:
        bad.append(f"{who}: a session that manifest.json does not name")
    for r in cells + est + mor:
        r["model"], r["stream_seed"] = model, seed
    return cells, est, mor, bad, dict(sessions=sorted({x["session"] for x in lines.values()}), outputs={b: lines[b]["files"].get(f"outputs/{model}/seed{seed}/{b}.npz") for b in BLOCK_NAMES},
                                      fixed={k: v for k, v in fixed.items() if k != "sha256"}, hashes=fixed.get("sha256", {}), aetta=aetta)


def planned_units(part):
    """(model, stream seed, unit) of every unit of a part that is not a grid part."""
    if part in POEM_PARTS or part in AETTA_PARTS:
        return [(m, s, b) for m, s in GRID_JOBS[part[:-1]] for b in BLOCK_NAMES]
    if part == "R3":
        return [(m, s, f"seed{s}") for m in MODELS for s in SEEDS]
    if part == "R5":
        return [(RESNET, s, f"{t}_s{v}_seed{s}_main") for s in SEEDS for t, v in LONG]
    if part == "R5p":
        return [(RESNET, s, f"{t}_s{v}_seed{s}_rates_poem") for s in SEEDS for t, v in LONG]
    if part == "R5x":
        return [(RESNET, s, f"{t}_s{v}_seed{s}_rates_other") for s in SEEDS for t, v in LONG] + [(RESNET, 0, f"{t}_s{v}_seed0_batch4") for t, v in LONG]
    return [(RESNET, s, b) for s in SEEDS for b in BLOCK_NAMES]


def part_jobs(part):
    """(model, stream seed) of the planned jobs of a part."""
    return GRID_JOBS[part] if part in GRID_JOBS else list(dict.fromkeys(u[:2] for u in planned_units(part)))


def part_states(R):
    """Counted here from the lists of finished units, not taken from the manifest: the state of each part, and its complete jobs."""
    listed = {(x["part"], x["model"], x["stream_seed"], x["unit"]) for x in R.lines("extras/extras_done.jsonl")}
    r0 = all(f"models/{m}_training.json" in R.names for m in MODELS) and "models/source_split.npz" in R.names
    state, ready = {"R0": "COMPLETE" if r0 else "INCOMPLETE"}, {"R0": [None] * r0}
    for p in PARTS[1:]:
        if p in GRID_JOBS:
            v = {j: job_state(R, *j) for j in GRID_JOBS[p]}
        else:
            v = {}
            for u in planned_units(p):
                v.setdefault(u[:2], []).append((p, *u) in listed)
            v = {j: "COMPLETE" if all(x) else "INCOMPLETE" if any(x) else "NOT_RUN" for j, x in v.items()}
        ready[p] = [j for j, x in v.items() if x == "COMPLETE"]
        state[p] = "COMPLETE" if v and len(ready[p]) == len(v) else "NOT_RUN" if set(v.values()) <= {"NOT_RUN"} else "INCOMPLETE"
    return state, ready


def jobs_of_parts(ready):
    return {p: (len(v), 1 if p == "R0" else len(part_jobs(p))) for p, v in ready.items()}


def proposed_entry(results, later=()):
    """The line on this reading for section G, made from the lists of finished units only: no score is opened. Parts that are not complete
    are named as not run, except those in `later`, which are still to be run."""
    R = Store(results)
    states, jobs = part_states(R)
    count = jobs_of_parts(jobs)
    ready = [p for p in PARTS if states[p] == "COMPLETE"]
    notes, seeds = [], {m: [s for p in GRID_JOBS if p in ready for n, s in GRID_JOBS[p] if n == m] for m in MODELS}
    if "R1" not in ready and count["R1"][0]:             # the case that the amendment leaves to the rule of A5
        ready.insert(1, "R1")
        seeds[RESNET] = [s for _, s in jobs["R1"]]
        notes.append(f"R1 has only {count['R1'][0]} of 5 complete stream seeds. They can be read, but every verdict is then provisional and at most \"partly replicated\".")
    if seeds[VGG] and "R2" not in ready:
        seeds[VGG], ready = [], [p for p in ready if p != "R7"]
    wait = [p for p in PARTS if p in later and p not in ready]
    if "R7" in wait and seeds[VGG]:
        seeds[VGG] = []
        ready = [p for p in ready if p not in ("R2", "R2p", "R2a")]
        wait = [p for p in PARTS if p in wait or p in ("R2", "R2p", "R2a")]
        notes.append("R7 is still to be run, so the grid of the second source model must not be read yet (A3); R2 stands under \"still to be run\" for this reading.")
    lost = [p for p in PARTS if p not in ready and p not in wait]
    if lost:
        notes.append("Parts under \"not run\" are given up: they cannot come back in a later entry. To keep one open, name it after --later.")
    text = lambda v: ", ".join(v) or "none"  # noqa: E731
    known = "; ".join(f"{m} = {' '.join(map(str, v))}" for m, v in seeds.items() if v)
    number_ = 1 + max([e["number"] for e in readings(PLAN.read_text())], default=0)
    line = f"READING {number_} | {datetime.date.today()} | finished: {text(ready)} | still to be run: {text(wait)} | not run: {text(lost)} | stream seeds: {known or 'none complete'}"
    table = [f"  {p:4} {count[p][0]:2} of {count[p][1]:2} jobs complete   {WHAT[p]}" for p in PARTS]
    return line, table, notes


# ================================================================ everything between opening and analysing
class Data:
    """What the analysis works on. cells, estimates, morpheus: records of the analysed jobs, by model."""


def source_checks(R, models, invented):
    """[D, checks 1 to 4b, 7]"""
    bad, warn, info = [], [], {}
    sums = R.json("reference/data_sha256.json", {})
    lost = [t for t in TYPES if not any(k.endswith(f"{t}.npy") for k in sums)]
    if lost or not any(k.endswith("labels.npy") for k in sums):
        bad.append("reference/data_sha256.json does not name all files of CIFAR-100-C")
    if not invented:                                     # hashes of the published files, kept beside the plan; the notebook itself checks the MD5 of the archive
        if not FILE_SUMS.exists():
            refuse(f"{FILE_SUMS.name} is missing beside PLAN.md; check 1 cannot be made")
        known = json.loads(FILE_SUMS.read_text())["files"]
        bad += [f"check 1: {k} has another SHA-256 than in {FILE_SUMS.name}" for k, v in sums.items() if known.get(k.rsplit("/", 1)[-1], {}).get("sha256", v) != v]
    y = R.zip.read("reference/test_labels.npz") if "reference/test_labels.npz" in R.names else None
    y_test = R.npz("reference/test_labels.npz")["y"].astype(int) if y else None
    if y_test is None or len(y_test) != 10000 or (np.bincount(y_test, minlength=100) != 100).any():
        return [*bad, "reference/test_labels.npz does not hold 100 images for each of 100 classes"], warn, info, None, None
    split = R.npz("models/source_split.npz")
    held, y_held = split["held_out"], split["y_held_out"].astype(int)
    if len(held) != 5000 or (np.diff(held.astype(int)) <= 0).any() or (np.bincount(y_held, minlength=100) != 50).any() or np.intersect1d(held, split["train"]).size or len(split["train"]) != 45000:
        bad.append("models/source_split.npz is not the planned split of the training images")
    for m in models:
        log = R.json(f"models/{m}_training.json", {})
        losses = [e.get("loss") for e in log.get("epochs", [])]
        if len(losses) != 100 or not all(number(v) and math.isfinite(v) for v in losses):
            bad.append(f"{m}: the training log does not hold 100 epochs with finite losses")
        if not number(log.get("held_out_accuracy")) or log["held_out_accuracy"] < 0.5:
            bad.append(f"{m}: accuracy on the held-out training images is below 50% or missing")
        info[m] = {k: log.get(k) for k in ("held_out_accuracy", "clean_test_accuracy", "attempt", "sha256")}
    guards = [R.json(n) for n in R.find(r"gradient_guard_.*\.json")]
    info["gradient_guard"] = {f"{g.get('model')}, session {g.get('session')}": dict(passed=g.get("passed"), difference=g.get("difference_here", {}).get("all")) for g in guards}
    used, tests = used_sessions(R), {n: R.json(n).get("passed") for n in R.find(r"self_test\.json")}
    judged = [n for n in tests if counts(n, used)]
    if not judged or any(tests[n] is not True for n in judged) or used and used - {letter(n) for n in judged}:
        bad.append("reports/self_test.json does not show that the self-test passed" + (f" in each of the sessions {', '.join(sorted(used))}" if used else ""))
    warn += [f"session {letter(n)} did not pass its self-test; it made none of the packed jobs" for n, x in tests.items() if x is not True and n not in judged]
    for n in R.find(r"session_check_.*\.json"):
        for m, q in R.json(n).items():
            if isinstance(q, dict) and q.get("verdict") not in (None, "equal"):
                (bad if q["verdict"] == "stop" and counts(n, used) else warn).append(f"check 4b, {m}, {Path(n).stem.rsplit('_', 1)[1]}: a later session does not repeat the stored cells exactly ({q['verdict']})")
    return bad, warn, info, y_test, y_held


def letter(name):
    """'sessions/C/reports/timing.json' -> 'C'; reports that belong to no session: None."""
    return name.split("/")[1] if name.startswith("sessions/") else None


def used_sessions(R):
    """The sessions that made at least one of the packed jobs, from the list of jobs in the manifest. Only their checks can stop the analysis."""
    return {e["session"] for e in R.manifest.get("jobs", []) if e.get("status") == "COMPLETE" and e.get("session")}


def counts(name, used):
    return not used or letter(name) in used or letter(name) is None


def logit_check(R, models):
    """[D, check 7] The timing test: estimates from the stored 16-bit logits, and models rebuilt from the stored weights. Each session
    measures the source models of its own jobs: every check that was made must have passed, and each model needs one."""
    used = used_sessions(R)
    bad, found = [], [R.json(n) for n in R.find(r"timing\.json") if counts(n, used)]
    for m in models:
        checks = [q[m].get("check_7") for q in found if isinstance(q.get(m), dict)]
        if not checks or any(not isinstance(q, dict) or not number(q.get("largest_difference_16bit")) or not isinstance(q.get("rebuilt_models_equal"), bool) for q in checks):
            bad.append(f"check 7, {m}: no reports/timing.json holds the check of the stored logits and weights")
        elif not all(q["largest_difference_16bit"] <= 0.001 + 1e-9 and q["rebuilt_models_equal"] for q in checks):
            bad.append(f"check 7, {m}: the stored logits or weights did not pass")
    return bad


def load(results, predictions, pool, invented=False, joint=True):
    """All checks, then the records. Exits with a message if anything is missing or wrong."""
    R = Store(results)
    P = [Store(p) for p in predictions]
    for s in (R, *P):
        if s.invented != invented:
            refuse(f"{s.path.name} is " + ("marked as invented data; use --invented for a rehearsal" if s.invented else "not marked as invented; --invented takes invented data only"))
        s.verify()
    pool.inputs = sorted(sha_file(s.path) for s in (R, *P))
    plan_zip, plan = R.read("PLAN.md").decode(), PLAN.read_text()
    if not invented:
        if not plan.startswith(plan_zip):
            refuse("PLAN.md of the repository does not begin with the copy that was in the code zip")
        check_frozen_code(plan)
    states, ready = part_states(R)
    notes = []
    claimed = R.manifest.get("status", {})
    odd = [p for p in PARTS if (claimed.get(p) == "COMPLETE") != (states[p] == "COMPLETE")]
    if odd:
        notes.append("the states of the parts in MANIFEST.json differ from those counted here: " + ", ".join(f"{p} {claimed.get(p)} / {states[p]}" for p in odd))
    whole_seeds = {m: [s for p in GRID_JOBS for n, s in ready[p] if n == m] for m in MODELS}
    if invented:                                         # every complete job is read, so that small rehearsals are possible
        usable = lambda p: states[p] == "COMPLETE" or p not in SMALL_PARTS and len(ready[p]) > 0  # noqa: E731
        entry = dict(number=0, date="rehearsal", finished=[p for p in PARTS if usable(p)], to_be_run=[], not_run=[p for p in PARTS if not usable(p)], stream_seeds={m: v for m, v in whole_seeds.items() if v})
    else:
        entries = readings(plan)
        if not entries:
            refuse(f"section G of PLAN.md has no entry on this reading. Before any score is opened, add a line of the form: {READING_FORM}")
        entry = entries[-1]
    for p in entry["finished"]:                          # only R1 may be read with some of its stream seeds, if the entry names them (provisional)
        given = (p == "R1" or invented) and p not in SMALL_PARTS and len(ready.get(p, ())) > 0
        if states[p] != "COMPLETE" and not given:
            refuse(f"the run is INCOMPLETE: section G calls {p} finished, but it is {states[p]} in the results zip. Nothing was analysed")
    for m, v in entry["stream_seeds"].items():
        lost = [s for s in v if not any((m, s) in GRID_JOBS[p] for p in GRID_JOBS if p in entry["finished"])]
        if lost:
            refuse(f"section G names stream seed(s) {lost} of {m}, but not their run part as finished")
    seeds = {}
    for m, v in entry["stream_seeds"].items():
        lost = [s for s in v if s not in whole_seeds[m]]
        if lost:
            refuse(f"the run is INCOMPLETE: {m}, stream seed(s) {lost} are not complete. Nothing was analysed")
        if v:
            seeds[m] = v
    if VGG in seeds and not invented and "R7" not in entry["finished"] and "R7" not in entry["not_run"]:
        refuse("the grid of the second source model is read only after R7, or after an entry that R7 will not be run (PLAN.md, A3)")
    if RESNET not in seeds:
        refuse("the run is INCOMPLETE: no complete stream seed of the first source model. Nothing was analysed")
    if invented and VGG in seeds and not joint:
        seeds.pop(VGG)
    models, found = [m for m in MODELS if m in seeds], {}
    for s in P:
        found[s.manifest.get("model")] = s
        want = R.manifest.get("prediction_zips", {}).get(f"kbound_cifar100c_predictions_{s.manifest.get('model')}.zip")
        if want is None:
            notes.append(f"the results zip does not name the SHA-256 of {s.path.name}; every array was compared with the records instead")
        elif want != sha_file(s.path):
            refuse(f"{s.path.name} is not the zip named in the manifest of the results zip")
    lost = [m for m in models if m not in found]
    if lost:
        refuse(f"the predictions zip of {', '.join(lost)} is needed (--predictions)")

    bad, warn, info, y_test, y_held = source_checks(R, models, invented)
    bad += logit_check(R, models)
    for x in (R, *(found[m] for m in models)):
        q = x.manifest.get("settings", {})
        if q.get("benchmark") != "cifar100c" or q.get("test") != {}:
            bad.append(f"{x.path.name} was made with test settings or for another benchmark")
    if y_test is None:
        refuse(bad[-1])
    sums = {"generator": GENERATOR_SHA256, "pub_scores": PUB_SHA256, "PLAN.md": hashlib.sha256(R.read("PLAN.md")).hexdigest(), "METHODS.md": hashlib.sha256(R.read("METHODS.md")).hexdigest()}
    if not invented and METHODS_MD.read_bytes() != R.read("METHODS.md"):
        warn.append("METHODS.md of the repository is not the copy of the run")
    inside = None
    if not invented:
        if not CODE_ZIP.exists():
            refuse(f"{CODE_ZIP.name} is missing in {CODE_ZIP.parent.name}/. The code zip that was uploaded must lie there: the hashes of the run are compared with it")
        with zipfile.ZipFile(CODE_ZIP) as z:
            inside = {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if not n.endswith("/")}
        if inside.get("PLAN.md") != sums["PLAN.md"]:
            bad.append("PLAN.md of the results is not that of the code zip")
        by_file = dict(runner="run_cells.py", core="run_core.py", model_code="source_models.py", poem="poem_adapter.py", morpheus="morpheus_features.py", side_work="side_work.py")
        sums.update({k: inside.get(f) for k, f in by_file.items()})
    D = Data()
    D.cells, D.estimates, D.morpheus, D.jobs = {}, {}, {}, {}
    for m in models:
        D.cells[m], D.estimates[m], D.morpheus[m] = [], [], []
        for s in seeds[m]:
            c, e, f, b, q = read_job(R, m, s, invented, sums)
            bad += b
            D.jobs[m, s] = q
            for x, y in ((D.cells[m], c), (D.estimates[m], e), (D.morpheus[m], f)):
                x += y
            for session in q.get("sessions", []):
                g = [R.json(n) for n in R.find(re.escape(f"gradient_guard_{m}_{session}.json"))]
                if not g or any(x.get("passed") is not True for x in g):
                    bad.append(f"{m}, session {session}: no passed gradient check")
    stop_if(bad)
    hashes = {json.dumps({k: v for k, v in q["hashes"].items() if k != "model"}, sort_keys=True) for q in D.jobs.values()}
    if len(hashes) > 1:
        bad.append("the jobs were not made by the same code files")
    todo = []
    for m in models:
        st = found[m]
        for s in seeds[m]:
            rows = {}
            for r in D.cells[m]:
                if r["stream_seed"] == s:
                    rows.setdefault("{}_{}".format(*r["condition"].split("|")[:2]), {})[r["condition"], r["method"]] = (r["k0"], r["ka"], r["draw_sha"])
            for b in BLOCK_NAMES:
                name = f"outputs/{m}/seed{s}/{b}.npz"
                known = D.jobs[m, s]["outputs"][b]
                if name not in st.names or not known or st.files[name]["sha256"] != known["sha256"]:
                    bad.append(f"{m}, stream seed {s}, {b}: the predictions are missing or not those named in blocks.jsonl")
                else:
                    todo.append((ME, "job_check_block", str(st.path), m, s, b, rows[b], y_test))
        if "models/%s.pt" % m not in st.names or st.files[f"models/{m}.pt"]["sha256"] != info[m]["sha256"]:
            bad.append(f"{m}: the model file is not the one of the training log")
        src = st.npz(f"models/{m}_source.npz")
        gap = abs(float((src["pred"] == y_held).mean()) - info[m]["held_out_accuracy"])
        if gap > 0.001:                                  # the log rests on a pass with other blocks: single images may differ
            bad.append(f"{m}: the held-out accuracy of the training log differs from that of the stored classes by {gap:.2%}")
        elif gap > 1e-6:
            warn.append(f"{m}: the held-out accuracy of the training log differs from that of the stored classes by {gap:.2%} (single images; another pass)")
        ck = st.npz(f"models/{m}_checkpoint_pred.npz")
        if ck["clean_pred"].shape != (20, 5000) or not np.array_equal(ck["clean_pred"][-1], src["pred"]):
            bad.append(f"{m}: the last checkpoint is not the source model")
    stop_if(bad)
    frozen, agree = {m: {} for m in models}, {m: 1.0 for m in models}
    for job, (b, q) in zip(todo, pool.map(todo, 4), strict=True):
        bad += b
        if q:
            frozen[job[3]][job[5]] = 100 * q["frozen_accuracy"]
            agree[job[3]] = min(agree[job[3]], q["frozen_agreement"])
    extras = [p for p in PARTS if p in (*SMALL_PARTS, *POEM_PARTS, *AETTA_PARTS) and p in entry["finished"]]
    units = [(p, *u) for p in extras for u in planned_units(p) if u[0] in models and u[:2] in ready[p]]
    listed = {(x["part"], x["model"], x["stream_seed"], x["unit"]): x["files"] for x in R.lines("extras/extras_done.jsonl")}
    for u in units:
        for n, f in listed[u].items():
            store = R if n.endswith(".jsonl") else found[u[1]]
            if n not in store.names or store.files[n]["sha256"] != f["sha256"]:
                bad.append(f"{u[0]}: {n} is missing or not the file named in extras_done.jsonl")
    stop_if(bad)
    made_by = {(x["part"], x["model"], x["stream_seed"], x["unit"]): x.get("code") for x in R.lines("extras/extras_done.jsonl")}
    codes = {json.dumps(made_by[u], sort_keys=True) for u in units}
    if inside is not None and units:                     # the code that made each extra unit is that of the uploaded zip
        want = {n: inside.get(n) for n in EXTRA_CODE}
        bad += [f"{', '.join(map(str, u))}: made by other code files than those of {CODE_ZIP.name}, or without their hashes" for u in units if made_by[u] != want]
    elif len(codes) > 1:
        bad.append("the units of the extra parts were not made by the same code files")
    passed = {m: sorted({g.get("session") for g in (R.json(n) for n in R.find(rf"gradient_guard_{m}_.*\.json")) if g.get("passed") is True}) for m in models}
    todo = [(ME, "job_check_unit", str(found[u[1]].path), str(R.path), *u, y_test, y_held, passed[u[1]], invented) for u in units if u[0] in ("R3", *LONG_PARTS) or u[2] in seeds[u[1]]]
    not_finite = []
    for b, q in pool.map(todo, 8):
        bad += b
        not_finite += q
    if not_finite:
        notes.append(f"POEM: {len(not_finite)} runs with a loss that was not finite: " + "; ".join(not_finite[:10]) + ("; ..." if len(not_finite) > 10 else ""))
    stop_if(bad)

    D.poem, D.poem_seeds, D.aetta_seeds = {}, {}, {}     # POEM on the grid and AETTA: records, and the analysed stream seeds that have them
    of = lambda parts, m: [s for s in seeds[m] if any((m, s) in ready[p] for p in parts if p in extras)]  # noqa: E731
    for m in models:
        D.poem_seeds[m] = of(POEM_PARTS, m)
        D.poem[m] = [r for s in D.poem_seeds[m] for b in BLOCK_NAMES for r in R.lines(f"extras/poem_grid/{m}/seed{s}/{b}.jsonl")]
        late, inside = of(AETTA_PARTS, m), [s for s in seeds[m] if D.jobs[m, s]["aetta"]]
        D.aetta_seeds[m] = sorted({*late, *inside})
        value = {(s, r["condition"], r["method"]): r["aetta"] for s in late if s not in inside for b in BLOCK_NAMES for r in R.lines(f"extras/aetta/{m}/seed{s}/{b}.jsonl")}
        for r in D.estimates[m]:
            r["aetta"] = value.get((r["stream_seed"], r["condition"], r["method"]), r["aetta"])
    D.results, D.predictions, D.seeds, D.models, D.extras = R, {m: str(found[m].path) for m in models}, seeds, models, extras
    D.y_test, D.y_held, D.invented, D.states, D.entry = y_test, y_held, invented, states, entry
    D.part_c = part_c_confirmed(plan_zip)
    hardware, sessions = {}, {}
    for m in models:
        for r in D.cells[m]:
            for q, k in ((hardware, f"{r['device_name']}, torch {r['torch']}"), (sessions, f"{m}, session {r['session']}")):
                q[k] = q.get(k, 0) + 1
    D.info = dict(invented=invented, reading=entry, part_states=states, jobs_of_parts=jobs_of_parts(ready), stream_seeds=seeds, poem_stream_seeds=D.poem_seeds, aetta_stream_seeds=D.aetta_seeds, notes=notes, warnings=warn, hardware=hardware, cells_by_session=sessions, source_models=info,
                  results_sha256=sha_file(R.path), predictions_sha256={m: sha_file(p) for m, p in D.predictions.items()}, files_verified=len(R.files) + sum(len(found[m].files) for m in models),
                  settings=next(iter(D.jobs.values()))["fixed"], frozen_accuracy_pct=frozen, smallest_agreement_of_frozen_predictions=agree,
                  part_c="confirmed" if D.part_c else "not confirmed", observations={m: observations(D.cells[m] + D.poem[m]) for m in models})
    return D


def stop_if(bad):
    if bad:
        refuse(f"{len(bad)} problem(s) in the results. Nothing was analysed. The first ones:\n  " + "\n  ".join(bad[:10]))


def observations(cells):
    """[D, check 9] Reported, no stop."""
    out = {}
    for m in (*CANDS, "poem", "poem_basic"):
        rows = [r for r in cells if r["method"] == m]
        if not rows:
            continue
        still = [r for r in rows if r["Z"][10] == 0]
        never = [r for r in still if r["steps_without_a_reliable_image"] == STEPS[r["condition"].split("|")[4]]]
        out[m] = dict(cells=len(rows), cells_B_not_positive=sum(r["ka"] <= r["k0"] for r in rows), feature_not_finite=[f"{r['stream_seed']}|{r['condition']}" for r in rows if not all(map(math.isfinite, r["Z"]))],
                      computed_twice=sum(r.get("attempts", 1) > 1 for r in rows), update_norm_zero=len(still), of_these_no_reliable_image_in_any_step=len(never))
    return out
