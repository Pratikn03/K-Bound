"""Shared pieces of the CIFAR-100-C run: names, the grid, the jobs of each session, files, hashes, locks.

Uses only the standard library. It has another name than the kb_common.py of the earlier runs, because the
analysis loads one of those in the same Python process.
"""
import fcntl
import hashlib
import json
import math
import os
import secrets
import shutil
import sys
import time

BUNDLE = os.path.dirname(os.path.abspath(__file__))
GENERATOR = "docs/research/kbound/scripts/cifar_tent_mps_v2.py"
GENERATOR_SHA256 = "485b73fe1e79836c24c2a30f6cd6336e846037afa265f8657c0f92ecd0f72a2b"
FIRST = 20261228                    # first number of every random generator made by our own code (PLAN.md, F1)

# "which" is the name the generator uses. "invented100": small invented images, made in memory, for rehearsals.
BENCHMARKS = {"cifar100c": {"classes": 100, "which": "100"}, "cifar10c": {"classes": 10, "which": "10"},
              "invented100": {"classes": 100, "which": "100"}}
MODELS = {"resnet18_s201": {"network": "resnet18", "seed": 201}, "vgg16bn_s202": {"network": "vgg16bn", "seed": 202}}
RESNET, VGG = list(MODELS)
SEEDS = [0, 1, 2, 3, 4]

TYPES = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
         "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
CLEAN_TYPE = 15                     # type number of the clean images
SEVERITIES = [1, 5]
BATCHES = ["large_iid", "small", "tiny"]
MIXES = ["iid", "imbalanced", "single_class"]
STRENGTHS = ["mild", "aggressive"]
REPEATS = 2
ADAPTERS = ["tent", "eata", "sar"]  # the candidates of the generator: the methods of a grid job
Z_NAMES = ["pre_entropy", "pre_conf", "pre_pbal", "post_entropy", "post_conf", "post_pbal",
           "pbal_drop", "entropy_drop", "frac_highconf", "marginal_KL", "update_norm"]
EVAL_POOL, EVAL_CHUNK, SET_SIZE, STREAM_PLACES, UNUSED = 2000, 512, 10000, 800, 65535
HELD_OUT = 5000

LONG_RATE = 0.001
OTHER_RATES = [0.00001, 0.00005, 0.0001, 0.0005, 0.005]
MAIN_RUNS = ["poem", "poem_basic", "tent", "eata", "sar", "bn"]
LONG_BATCH, LONG_STREAM = 16, 8000

GRID_PARTS = {"R1": [(RESNET, s) for s in SEEDS], "R2": [(VGG, s) for s in (0, 1, 2)], "R7": [(VGG, s) for s in (3, 4)]}
POEM_PARTS = {"R1p": "R1", "R2p": "R2", "R7p": "R7"}               # POEM, one pass, on the conditions of a grid part
AETTA_PARTS = {"R1a": "R1", "R2a": "R2", "R7a": "R7"}              # AETTA from the stored weights of a grid part
PARTS = ["R0", "R1", "R1p", "R5", "R5p", "R2", "R5x", "R1a", "R7", "R3", "R6", "R2p", "R7p", "R2a", "R7a"]
PART_JOBS = {**GRID_PARTS, **{p: GRID_PARTS[g] for p, g in {**POEM_PARTS, **AETTA_PARTS}.items()},
             "R3": [(m, s) for m in MODELS for s in SEEDS], "R5": GRID_PARTS["R1"], "R5p": GRID_PARTS["R1"],
             "R5x": GRID_PARTS["R1"], "R6": GRID_PARTS["R1"]}

# The jobs of each session, the most important first (PLAN.md, amendment of 28 December 2026, d). A job is
# (run part, source model, stream seed). Every job of the plan stands in exactly one list.
LETTERS = ["A", "B", "C", "D"]


def _jobs(part, model, *seeds):
    return [(part, model, s) for s in seeds]


SESSION_JOBS = {
    "A": (_jobs("R1", RESNET, 0, 1) + _jobs("R1p", RESNET, *SEEDS) + _jobs("R5p", RESNET, 2, 3, 4)
          + _jobs("R1a", RESNET, *SEEDS) + _jobs("R3", RESNET, *SEEDS)),
    "B": (_jobs("R1", RESNET, 2, 3) + _jobs("R5", RESNET, *SEEDS) + _jobs("R5p", RESNET, 0, 1)
          + _jobs("R5x", RESNET, 3, 4) + _jobs("R6", RESNET, *SEEDS)),
    "C": (_jobs("R1", RESNET, 4) + _jobs("R2", VGG, 0) + _jobs("R5x", RESNET, 0, 1, 2)
          + _jobs("R2p", VGG, 0, 1, 2) + _jobs("R2a", VGG, 0, 1, 2)),
    "D": (_jobs("R2", VGG, 1, 2) + _jobs("R7", VGG, 3, 4) + _jobs("R3", VGG, *SEEDS)
          + _jobs("R7p", VGG, 3, 4) + _jobs("R7a", VGG, 3, 4)),
}


def planned_session(job):
    """The letter of the session whose list holds a job."""
    return next(x for x, jobs in SESSION_JOBS.items() if tuple(job) in jobs)


# ---- the grid -----------------------------------------------------------------------------------
def suffixes(full=False):
    """The settings of a block in order: 36 of the full design, or the 32 that are run."""
    return [f"{b}|{k}|{a}|r{r}" for b in BATCHES for k in MIXES for a in STRENGTHS for r in range(REPEATS)
            if full or (b, k) != ("large_iid", "imbalanced")]


def design_conditions():
    """All 1,080 conditions of the full design, in the order in which the random draws are made."""
    return [f"{t}|s{s}|{x}" for t in TYPES for s in SEVERITIES for x in suffixes(full=True)]


def blocks():
    return [f"{t}_s{s}" for t in TYPES for s in SEVERITIES]


def sets():
    return blocks() + ["clean_s0"]


def split_block(block):
    """'fog_s5' -> ('fog', 5); 'clean_s0' -> ('clean', 0)."""
    t, s = block.rsplit("_s", 1)
    return t, int(s)


def type_number(t):
    return CLEAN_TYPE if t == "clean" else TYPES.index(t)


def block_conditions(block, picked=None):
    """The conditions of a block. `picked` (tests only) chooses some of the 32 by number."""
    t, s = split_block(block)
    names = suffixes()
    return [f"{t}|s{s}|{names[i]}" for i in (picked if picked is not None else range(len(names)))]


def setting_of(condition):
    p = condition.split("|")
    return p[2], p[4]


def is_large(condition):
    return setting_of(condition)[0] == "large_iid"


def cell_names(conditions):
    """(condition, method) of the cells of a block, in the order of the record file."""
    return [(c, m) for c in conditions for m in ADAPTERS]


def poem_names(conditions):
    """(condition, method) of the POEM cells of a block: the basic loss only where POEM can make a step."""
    return [(c, "poem") for c in conditions] + [(c, "poem_basic") for c in conditions if is_large(c)]


def aetta_names(conditions):
    return [(c, m) for c in conditions for m in ["frozen"] + ADAPTERS]


def job_name(model, seed):
    return f"{model}_seed{seed}"


def full_name(job):
    """('R1', 'resnet18_s201', 0) -> 'R1_resnet18_s201_seed0'."""
    return f"{job[0]}_{job_name(*job[1:])}"


# ---- settings of a results folder ---------------------------------------------------------------
TEST_DEFAULTS = {"tiny_net": False, "conditions": None, "blocks": None, "seeds": None, "aetta_passes": 10,
                 "training": None, "long_images": None, "long_streams": None}


def settings_path(out):
    return os.path.join(out, "run_settings.json")


def make_settings(benchmark, save_logits=False, aetta_in_grid=False, **test):
    unknown = set(test) - set(TEST_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown test settings: {sorted(unknown)}")
    changed = {k: v for k, v in test.items() if v != TEST_DEFAULTS[k]}
    return {"benchmark": benchmark, "save_logits": bool(save_logits), "aetta_in_grid": bool(aetta_in_grid), "test": changed}


def fix_settings(out, wanted):
    """The settings are fixed at the first start of a results folder and never change afterwards."""
    old = read_json(settings_path(out))
    if old and old != wanted:
        raise SystemExit("ERROR: this results folder was started with other settings:\n"
                         f"  then: {json.dumps(old)}\n  now:  {json.dumps(wanted)}\n"
                         "Set them back, or use a new results folder.")
    if not old:
        write_json(settings_path(out), wanted)
    return wanted


class Settings:
    def __init__(self, out):
        raw = read_json(settings_path(out))
        if not raw:
            raise SystemExit("ERROR: this results folder has no settings yet. Run the first cells of the notebook.")
        self.raw = raw
        self.benchmark, self.save_logits, self.aetta_in_grid = raw["benchmark"], raw["save_logits"], raw["aetta_in_grid"]
        self.classes, self.which = BENCHMARKS[self.benchmark]["classes"], BENCHMARKS[self.benchmark]["which"]
        for k, v in TEST_DEFAULTS.items():
            setattr(self, k, raw["test"].get(k, v))
        self.is_test = bool(raw["test"]) or self.benchmark != "cifar100c"

    def seeds_of(self, seeds):
        return [s for s in seeds if self.seeds is None or s in self.seeds]

    def block_list(self):
        return blocks() if self.blocks is None else list(self.blocks)

    def set_list(self):
        return self.block_list() + ["clean_s0"]

    def conditions_of(self, block):
        return block_conditions(block, self.conditions)

    def jobs(self, part):
        """(source model, stream seed) of the planned jobs of a run part."""
        return [(m, s) for m, s in PART_JOBS[part] if self.seeds is None or s in self.seeds]

    def session_jobs(self, letter):
        return [j for j in SESSION_JOBS[letter] if self.seeds is None or j[2] in self.seeds]


# ---- units of the extra parts -------------------------------------------------------------------
def long_streams(st):
    """(type, severity) of the long streams of one stream seed: 30 corrupted ones and one clean one."""
    if st.long_streams is not None:
        return [split_block(b) for b in st.long_streams]
    return [split_block(b) for b in sets()]


def job_units(job, st):
    """The units of a job in the order of the work, as they are named in the list of finished units."""
    part, model, seed = job
    if part in GRID_PARTS:
        return st.block_list()
    if part == "R3":
        names = [f"seed{seed}"]
    elif part == "R5":
        names = [f"{t}_s{v}_seed{seed}_main" for t, v in long_streams(st)]
    elif part == "R5p":
        names = [f"{t}_s{v}_seed{seed}_rates_poem" for t, v in long_streams(st)]
    elif part == "R5x":
        names = [f"{t}_s{v}_seed{seed}_rates_other" for t, v in long_streams(st)]
        names += [f"{t}_s{v}_seed0_batch4" for t, v in long_streams(st)] if seed == 0 else []
    else:                                                  # POEM on the grid, AETTA, replay: one unit for each block
        names = st.block_list()
    return [(part, model, seed, n) for n in names]


def job_list_file(job):
    return block_list_file(*job[1:]) if job[0] in GRID_PARTS else EXTRAS_LIST


def units_done(out, job, st):
    """Number of finished units of a job, from the lists in a results folder."""
    done = finished(out, job_list_file(job))
    return sum(u in done for u in job_units(job, st))


def split_long(unit):
    """'fog_s5_seed0_rates_poem' -> ('fog_s5', 'rates_poem')."""
    block, rest = unit.split("_seed")
    return block, rest.split("_", 1)[1]


def long_runs(group):
    """(method, learning rate, batch size) of the runs of a group, in order."""
    if group == "main":
        return [(m, None if m == "bn" else LONG_RATE, LONG_BATCH) for m in MAIN_RUNS]
    if group in ("rates_poem", "rates_other"):             # POEM with both losses; Tent, EATA and SAR
        return [(m, r, LONG_BATCH) for r in OTHER_RATES for m in (MAIN_RUNS[:2] if group == "rates_poem" else MAIN_RUNS[2:5])]
    if group == "batch4":
        return [(m, None if m == "bn" else LONG_RATE, 4) for m in MAIN_RUNS]
    raise ValueError(group)


# ---- files --------------------------------------------------------------------------------------
def say(*a):
    print(*a, flush=True)


PAUSE = float(os.environ.get("KB_PAUSE", 1))               # tests and rehearsals shorten every pause


def pause(seconds):
    time.sleep(seconds * PAUSE)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def tmp_name(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    return f"{path}.tmp{os.getpid()}"


def write_json(path, obj):
    tmp = tmp_name(path)
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def write_lines(path, rows):
    """A record file is written as a whole, under a temporary name first."""
    tmp = tmp_name(path)
    with open(tmp, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_line(path, row):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    drop_unfinished_line(path)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_lines(path):
    """Complete lines only. A half-written last line is ignored; damage elsewhere is an error."""
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        lines = f.read().split(b"\n")
    lines.pop()                       # empty after a complete file, else the unfinished line
    out = []
    for i, line in enumerate(lines):
        try:
            out.append(json.loads(line))
        except ValueError:
            raise SystemExit(f"ERROR: line {i + 1} of {os.path.basename(path)} is damaged. Do not continue; "
                             "bring this file back.")
    return out


def drop_unfinished_line(path):
    if not os.path.exists(path):
        return False
    with open(path, "rb+") as f:
        data = f.read()
        keep = data.rfind(b"\n") + 1
        if keep == len(data):
            return False
        f.truncate(keep)
    return True


def bundle_path(rel):
    return os.path.join(BUNDLE, rel)


def generator_path():
    """In the code zip the generator is under "repo"; in the repository it is found by going up."""
    path = bundle_path(os.path.join("repo", GENERATOR))
    folder = BUNDLE
    while not os.path.exists(path):
        folder, before = os.path.dirname(folder), folder
        if folder == before:
            raise SystemExit("ERROR: the generator file is missing. Unpack the code zip again.")
        path = os.path.join(folder, GENERATOR)
    return path


def document_path(name):
    """PLAN.md and METHODS.md: next to the code in the zip, one folder up in the repository."""
    p = bundle_path(name)
    return p if os.path.exists(p) else os.path.join(os.path.dirname(BUNDLE), name)


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


# ---- the folder on Drive ------------------------------------------------------------------------
READY = "models/READY.json"
SHARED = ("models/", "frozen/", "frozen_large/", "reference/")


def results_folder(root, letter):
    """Each session has its own results folder on Drive; it never writes into another one."""
    return os.path.join(root, f"results_{letter}")


EXTRA_CODE = ("run_extras.py", "run_cells.py", "run_core.py", "poem_adapter.py", "pub_scores.py", "morpheus_features.py",
              "source_models.py", "side_work.py")           # their hashes stand in the line of every extra unit


def is_shared(rel):
    return rel.startswith(SHARED)


def shared_place(rel):
    """Where a shared file lies on Drive: everything that session A writes once is inside models/."""
    return rel if rel.startswith("models/") else "models/" + rel


def code_hashes():
    """SHA-256 of every code file and of the two documents."""
    names = [n for n in sorted(os.listdir(BUNDLE)) if n.endswith(".py") and not n.startswith(("test_", "build_"))]
    return {**{n: sha256(bundle_path(n)) for n in names}, **{n: sha256(document_path(n)) for n in ("PLAN.md", "METHODS.md")}}


# ---- names of files, relative to the results folder ---------------------------------------------
def job_dir(model, seed):
    return f"records/{model}/seed{seed}"


def block_list_file(model, seed):
    return f"{job_dir(model, seed)}/blocks.jsonl"


EXTRAS_LIST = "extras/extras_done.jsonl"
RECORD_FILES = ["cells.jsonl", "estimates.jsonl", "morpheus.jsonl"]


def record_file(model, seed, block, name):
    return f"{job_dir(model, seed)}/blocks/{block}/{name}"


def array_file(kind, model, seed, block):
    """kind: outputs, outputs_large or weights."""
    return f"{kind}/{model}/seed{seed}/{block}.npz"


def extra_files(part, model, seed, unit):
    if part == "R3":
        return [f"extras/clean_streams/{model}/{unit}.{e}" for e in ("jsonl", "npz")]
    if part == "R6":
        return [f"extras/poem_replay/{model}/seed{seed}/{unit}.{e}" for e in ("jsonl", "npz")]
    if part in POEM_PARTS:
        return [f"extras/poem_grid/{model}/seed{seed}/{unit}.{e}" for e in ("jsonl", "npz")]
    if part in AETTA_PARTS:
        return [f"extras/aetta/{model}/seed{seed}/{unit}.jsonl"]
    names = [f"extras/long_streams/{model}/{unit}.{e}" for e in ("jsonl", "npz")]
    if unit.endswith("_main"):
        names.append(f"extras/long_streams/{model}/{unit[:-len('main')]}morpheus.jsonl")
    return names


def list_files():
    """The files whose lines say what is finished: one for each job, and one for all extra parts."""
    return [block_list_file(m, s) for m in MODELS for s in SEEDS] + [EXTRAS_LIST]


def line_key(line):
    """What a line of such a file stands for."""
    return line["block"] if "block" in line else (line["part"], line["model"], line["stream_seed"], line["unit"])


def finished(out, list_file):
    """key -> line of the finished units. If a unit has two lines, the last one counts."""
    return {line_key(x): x for x in read_lines(os.path.join(out, list_file))}


def describe_files(out, names):
    return {n: {"size": os.path.getsize(os.path.join(out, n)), "sha256": sha256(os.path.join(out, n))} for n in names}


# ---- locks, machine, session --------------------------------------------------------------------
class Lock:
    """A lock on the local disk. The system frees it when the process ends, however it ends."""

    def __init__(self, out, name):
        os.makedirs(os.path.join(out, "locks"), exist_ok=True)
        self.path = os.path.join(out, "locks", name + ".lock")
        self.f = None

    def take(self, wait=0):
        self.f = open(self.path, "w")
        end = time.time() + wait
        while True:
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except OSError:
                if time.time() >= end:
                    self.free()
                    return False
                time.sleep(1)

    def free(self):
        if self.f:
            self.f.close()
            self.f = None


def is_running(out, name):
    lock = Lock(out, name)
    if lock.take():
        lock.free()
        return False
    return True


def new_session(out):
    """Draw a new session label. It is kept in "locks", which is never copied to Drive."""
    label = secrets.token_hex(4)
    write_json(os.path.join(out, "locks", "session.json"), {"session": label, "started_at": round(time.time(), 1)})
    return label


def session_label(out):
    s = read_json(os.path.join(out, "locks", "session.json"))
    return s["session"] if s else new_session(out)


# ---- times --------------------------------------------------------------------------------------
def hours(seconds):
    if seconds is None:
        return "not known yet"
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


def free_bytes(folder):
    while not os.path.isdir(folder):
        folder = os.path.dirname(folder)
    return shutil.disk_usage(folder).free


if __name__ == "__main__":
    sys.exit("This file is a helper of the other scripts.")
