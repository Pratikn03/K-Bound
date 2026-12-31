#!/usr/bin/env python3
"""Confirmatory analysis of the ImageNet-R study (protocol/PROTOCOL_v1.md, sections 6 to 8).

Every definition is the protocol's; numbers in brackets are its sections. Gates, simple rules and intervals come from
the repository's own functions, called unchanged:
  s7_unseen_type_designs      held_out (D2, D3), comparators (rules 9 to 16), gap (regret gap, bootstrap over types)
  s8_other_panels_and_...     loss (weighted loss), PROTOCOL (configuration of DS)
  s10_few_cluster_intervals   record (Student t interval, "excludes zero")
  s11_cost_weighted_rule      factor (rule 17)
  kga/calibration_value.py    build_folds, calibrate_fold, decide (DS)
Name clash: what s7 calls "type" is the rendition here, and what s7 calls "group" is the condition without its
replicate tag. The records call the rendition "group". No main() of the repository is run.

Refusals. Without --dry-run the script stops BEFORE it opens the records file unless
  - protocol/LOCK.json (part 1) exists, its hashes of the protocol, the runner, the generator, the image list,
    prepare_images.py and the class-index file hold, and it holds the deadline and the pilot result (the output of
    pilot_choice.py under "pilot"), whose choice is the locked variant;
  - protocol/LOCK_PART2.json exists, names the hash of part 1, and holds the current hash of this script, of every
    repository file it has imported and of the DS configuration file;
  - the software versions are those of protocol 6.12;
  - no results/analysis.json exists yet. A real analysis is written there and nowhere else: --out-dir is refused.
It then stops if any of the 288 conditions x 3 candidates is missing, doubled or not as planned, or if
B = (n10 - n01)/400 fails on any cell. --print-lock-part2 prints the content for LOCK_PART2.json and opens no records.

--dry-run is for INVENTED data only. It skips the lock and the completeness refusals, marks every output as not
evidence, needs its own --out-dir, and stops at the first record that does not carry "invented": true. So it cannot be
used on records of the study. A real run stops if a record does carry that mark.

--r0-fallback analyses the complete replicate r0 alone (9.5). It is refused if every planned cell is present,
whatever the form of its record, before the "deadline_of_9_5" of LOCK.json has passed, or without protocol/DEVIATIONS.md.

    python -I analyze.py --records records/confirmatory_v1.jsonl
    python -I analyze.py --print-lock-part2
    python -I analyze.py --dry-run --records INVENTED.jsonl --out-dir DIR
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import platform
import sys
import time
from itertools import combinations
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
R5 = REPO / "experiments/kbound/revision_r5_paper_support"
sys.path[:0] = [str(REPO), str(R5)]
import s7_unseen_type_designs as s7  # noqa: E402  (all four: guarded main; importing writes nothing)
import s8_other_panels_and_corrections as s8  # noqa: E402
import s10_few_cluster_intervals as s10  # noqa: E402
import s11_cost_weighted_rule as s11  # noqa: E402

from kga.calibration_value import build_folds, calibrate_fold, decide, digest, semantic_group  # noqa: E402

PROTOCOL_DIR = HERE / "protocol"
RESULTS_DIR = HERE / "results"

# ---- design of the study (protocol 2 to 4); tests/test_analysis.py compares it with gen_cells.py
TYPES = ["embroidery", "graffiti", "graphic", "misc", "origami", "painting", "sculpture", "sketch", "sticker",
         "tattoo", "toy", "videogame"]
BATCHES = [16, 8]
COMPOSITIONS = ["iid", "imbalanced", "single_class"]
STRENGTHS = ["mild", "aggressive"]
REPLICATES = [0, 1]
METHODS = ["tent", "eata", "sar"]
MILD = (10, 1e-3)
AGGRESSIVE = {"S1": (50, 2.5e-3), "S2": (50, 4e-3)}
STREAM_BATCHES, POOL = 4, 400
WEIGHTS_SHA256 = "19c8e3572231adff6824a2da93fd67b5986919a2e65f8b6007eab4edee220097"
VERSIONS = dict(python="3.12.13", numpy="2.4.6", scipy="1.17.1", scikit_learn="1.9.0")   # 6.12
# ---- limits (6.10, 7.2, 7.3), in whole per cent so that no rounding enters
ALPHA, P_CLEAR, TOL = 0.10, 0.05, 1e-9
SHARE_SIGN, SHARE_CLEAR, MIN_TYPES, SHARE_ADAPT, MAX_FALSE, MIN_INCLUSION = 15, 10, 4, 10, 10, 85
LARGE = 8                       # |B| > 2 points means more than 8 of 400 images
HARM_WEIGHTS = (5, 20)
assert (s7.ALPHA, s7.SEED, s7.N_BOOT, s7.CAL_SHARE, s10.TOL) == (ALPHA, 20261227, 10_000, 0.30, TOL)
assert s7.E1.GBRT["A"] == dict(n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)

GATES = {"D2": "KGA, usual radius (D2, primary)", "D3": "KGA, radius from held-out groups (D3)",
         "DS": "KGA, scaled radius (DS)"}
RULES = {  # key: (number in 6.7, name)
    "KGA_D2": ("1", GATES["D2"]), "KGA_D3": ("2", GATES["D3"]), "KGA_DS": ("3", GATES["DS"]),
    "point_D2": ("4", "point rule, D2 prediction"), "point_D3": ("4", "point rule, D3 prediction"),
    "point_DS": ("4", "point rule, DS prediction"),
    "always_adapt": ("5", "always adapt"), "always_freeze": ("6", "always freeze"),
    "fixed_per_candidate": ("7", "fixed policy per candidate"), "fixed_per_setting": ("8", "fixed policy per setting"),
    "confidence_gate": ("9", "confidence gate"), "entropy_gate": ("10", "entropy gate"),
    "drift_kl_gate": ("11", "drift/KL gate"), "atc_style_gate": ("12", "ATC-style gate"),
    "tuned_confidence_drop": ("13", "tuned threshold, confidence drop"),
    "tuned_entropy_drop": ("14", "tuned threshold, entropy drop"),
    "tuned_marginal_KL": ("15", "tuned threshold, marginal KL"),
    "tuned_pbal_drop": ("16", "tuned threshold, pbal drop"),
    "cost_weighted_w5": ("17", "cost-weighted gate, w = 5"), "cost_weighted_w20": ("17", "cost-weighted gate, w = 20")}
NAME = {"tent": "Tent", "eata": "EATA", "sar": "SAR"}

CHOICES = [  # left open by the protocol; to be copied into LOCK part 2 and named in the paper (9.2)
    "Order of the cells: records are put in the order of protocol 4.9 before any fit, whatever their order in the file, "
    "because the subsampling of the regressor depends on the order of its rows.",
    "Accuracies and B are taken as whole numbers of images divided by 400 (B = (n10 - n01)/400 exactly). The stored "
    "single-precision values must agree within 1e-6; only their rounding is removed. The scaled-radius function takes the two "
    "accuracies and forms their difference itself; its fit therefore uses B up to about 1e-16.",
    "Rounding check, not named in the protocol, added for disclosure, changes no result; the verdicts of 7.3 use the image counts only: B takes few distinct values, so many tree splits tie "
    "and are decided by rounding errors far below one image. The three KGA gates are therefore fitted a second time on the stored "
    "single-precision values of B and the accuracies; decisions that differ, and the verdict they would give, are listed.",
    "Rows of the scaled-radius rule: one checkpoint label for all cells; the environment is the rendition type.",
    "On a cell with a non-finite feature KGA has no prediction and no radius: it is listed as 'no decision' beside ADAPT, "
    "FREEZE and ABSTAIN, and mean radii are over the other cells.",
    "The mean B of the fixed policies (rules 7 and 8) leaves out cells with a non-finite feature, as 3.12 says for all "
    "fitting; its sign is taken from whole image counts.",
    "If always adapt and always freeze have equal regret (within 1e-9 points), both are named as the better fixed policy.",
    "'Lower regret' and 'a gap changes sign' use the same tolerance of 1e-9 points as 'excludes zero'.",
    "For the cost-weighted gate both the regret gap and the gap in weighted loss at its own weight are given.",
    "Of the intervals that the imported function gap returns, only the one over rendition types is kept (6.8).",
    "The by-product D3b of held_out is switched off (N_DIV = 0); this does not touch D2 or D3.",
    "The deadline of 9.5 is written in LOCK part 1 as local time; it is read with the UTC offset of the lock's own time stamp.",
    "Fallback of 9.5: the run counts as complete if every planned cell has a record, whatever the form of the record. A record that is present "
    "but malformed or doubled is a matter for 9.4 and does not open the fallback.",
    "Overlap of the pools of a type: shared images divided by 400, averaged over all pairs of its conditions.",
]


# ---------------------------------------------------------------- lock
def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def repository_files():
    """Every repository file loaded so far, this script and the DS configuration: relative path -> SHA-256."""
    files = {Path(__file__).resolve(), Path(s8.PROTOCOL).resolve()}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and Path(f).suffix == ".py" and Path(f).is_absolute() and Path(f).resolve().is_relative_to(REPO):
            files.add(Path(f).resolve())
    return {f.relative_to(REPO).as_posix(): sha256_file(f) for f in sorted(files)}


def versions():
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                scikit_learn=sklearn.__version__)


def lock_part2_content():
    part1 = PROTOCOL_DIR / "LOCK.json"
    return dict(time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                lock_part1_sha256=sha256_file(part1) if part1.exists() else None, versions=versions(),
                sha256=repository_files(), choices=CHOICES)


def check_code(part2):
    for f, h in repository_files().items():
        if part2["sha256"].get(f) != h:
            sys.exit(f"refused: LOCK_PART2.json does not hold the current hash of {f}")


def deadline(part1):
    """Of 9.5, with a UTC offset; None if absent or unreadable. 'local time' means the offset of the lock's own time stamp."""
    try:
        text = part1["deadline_of_9_5"]
        if text.endswith(" local time"):
            offset = datetime.datetime.fromisoformat(part1["written_at"]).tzinfo
            t = datetime.datetime.fromisoformat(text.removesuffix(" local time")).replace(tzinfo=offset)
        else:
            t = datetime.datetime.fromisoformat(text)
    except (KeyError, ValueError, AttributeError, TypeError):
        return None
    return t if t.tzinfo else None


def check_lock():
    p1, p2 = PROTOCOL_DIR / "LOCK.json", PROTOCOL_DIR / "LOCK_PART2.json"
    for p in (p1, p2):
        if not p.exists():
            sys.exit(f"refused: protocol/{p.name} does not exist")
    part1, part2 = json.loads(p1.read_text()), json.loads(p2.read_text())
    files = dict(protocol=HERE / "protocol/PROTOCOL_v1.md", runner=HERE / "gen_cells.py", kept_images=HERE / "kept_images.json",
                 generator=REPO / "docs/research/kbound/scripts/cifar_tent_mps_v2.py",
                 class_index=HERE / "dataset_counts.json", prepare_images=HERE / "prepare_images.py")
    for key, f in files.items():
        if part1["sha256"].get(key) != sha256_file(f):
            sys.exit(f"refused: LOCK.json does not hold the current hash of the {key} (key sha256.{key})")
    if part1["sha256"].get("weights") != WEIGHTS_SHA256:
        sys.exit("refused: LOCK.json names other weights than protocol 1.2")
    if part1.get("variant") not in AGGRESSIVE:
        sys.exit("refused: LOCK.json names no variant S1 or S2")
    pilot = part1.get("pilot") or {}
    if (pilot.get("variant") != part1["variant"] or set(pilot.get("share_of_cells_with_B_above_0") or {}) != set(AGGRESSIVE)
            or not deadline(part1)):
        sys.exit("refused: LOCK.json lacks a readable deadline or the pilot result with its shares (8.1), or its variant is not the one the pilot chose")
    if part2.get("lock_part1_sha256") != sha256_file(p1):
        sys.exit("refused: LOCK_PART2.json does not hold the hash of LOCK.json")
    check_code(part2)
    if versions() != VERSIONS:
        sys.exit(f"refused: software versions {versions()} are not those of protocol 6.12, {VERSIONS}")
    return part1, part2


# ---------------------------------------------------------------- records
def condition_name(t, b, comp, strength, rep):
    return f"{t}|b{b}|{comp}|{strength}|r{rep}"


def plan(replicates):
    """Protocol 4.9."""
    rows = [(t, b, c, s, r) for r in replicates for t in TYPES for b in BATCHES for c in COMPOSITIONS for s in STRENGTHS]
    return [condition_name(*q) for q in sorted(rows, key=lambda q: (q[4], q[0], condition_name(*q)))]


def read_records(path, invented):
    out = []
    with open(path) as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                r = json.loads(line)
                if (r.get("invented") is True) != invented:
                    sys.exit(f"refused: line {number} is not marked as invented, and --dry-run takes invented data only"
                             if invented else f"refused: line {number} is marked as invented data")
                out.append(r)
    return out


def near(x, y, tolerance=1e-6):
    return isinstance(x, (int, float)) and math.isfinite(x) and abs(x - y) < tolerance


def check_records(records, wanted, variant):
    """Problems in coverage and form, by condition name. Says nothing about outcomes."""
    want = {(c, m) for c in wanted for m in METHODS}
    seen, first, bad = set(), {}, []
    for r in records:
        key = (r["condition"], r["method"])
        if key not in want:
            bad.append(f"{key}: not in the plan")
            continue
        if key in seen:
            bad.append(f"{key}: present twice")
            continue
        seen.add(key)
        aggressive = r["strength"] == "aggressive"
        steps_lr = MILD if not aggressive else AGGRESSIVE.get(variant or r["variant"])
        kind = lambda i: i.split("/")[-1].rsplit("_", 1)[0]  # noqa: E731
        tests = {
            "name": r["condition"] == condition_name(r["group"], r["batch"], r["composition"], r["strength"], r["replicate"]),
            "benchmark or seed": r["benchmark"] == "imagenet_r" and r["seed"] == 0,
            "variant": r["variant"] == ((variant or r["variant"]) if aggressive else "shared"),
            "steps or learning rate": (r["steps"], r["lr"]) == steps_lr,
            "random seed": r["rng_seed"] == int.from_bytes(
                hashlib.sha256(f"kbound-imagenet-r-v1|{r['condition']}".encode()).digest()[:8], "big"),
            "features": r["Z_names"] == s7.R4.NAMES and len(r["Z"]) == 11,
            "pool": len(r["pool_ids"]) == len(set(r["pool_ids"])) == POOL,
            "stream": len(r["stream_ids"]) == STREAM_BATCHES * r["batch"] and not set(r["stream_ids"]) & set(r["pool_ids"]),
            "type of the images": all(kind(i) == r["group"] for i in r["pool_ids"] + r["stream_ids"]),
        }
        q = first.setdefault(r["condition"], r)
        tests["same stream, pool and controls for the three candidates"] = all(
            q[k] == r[k] for k in ("stream_ids", "pool_ids", "a0", "a_bn", "dominant_class"))
        bad += [f"{key}: {name}" for name, ok in tests.items() if not ok]
    missing = sorted(want - seen)
    if missing:
        bad.append(f"{len(missing)} of {len(want)} cells are missing, the first is {missing[0]}")
    return bad


def check_counts(records):
    """Stops if B = (n10 - n01)/400 fails on any cell (6.13), or if the accuracies are not whole image counts."""
    for r in records:
        k0, ka, kb = (round(POOL * r[k]) if near(r[k], r[k]) else -1 for k in ("a0", "a_adapted", "a_bn"))
        ok = (near(r["B"], (r["n10"] - r["n01"]) / POOL) and ka - k0 == r["n10"] - r["n01"]
              and near(r["a0"], k0 / POOL) and near(r["a_adapted"], ka / POOL) and near(r["a_bn"], kb / POOL)
              and 0 <= r["n01"] <= k0 and 0 <= r["n10"] <= POOL - k0)
        if not ok:
            sys.exit(f"stopped: accuracies, B, n10 and n01 do not agree for {r['condition']}, {r['method']}")


def arrays(records):
    """One candidate, in the order of the protocol. Keys B a0 aa Z seed cond ids type group are those s7 expects."""
    col = lambda k, t=None: np.array([r[k] for r in records], t)  # noqa: E731
    k0, kb = np.rint(POOL * col("a0", float)).astype(int), np.rint(POOL * col("a_bn", float)).astype(int)
    n10, n01 = col("n10", int), col("n01", int)
    d = dict(B=(n10 - n01) / POOL, a0=k0 / POOL, aa=(k0 + n10 - n01) / POOL, abn=kb / POOL, Z=col("Z", float),
             seed=col("seed"), cond=col("condition"), type=col("group"), n10=n10, n01=n01, batch=col("batch"),
             composition=col("composition"), strength=col("strength"),
             stored=np.stack([col("B", float), col("a0", float), col("a_adapted", float)], 1),
             ids=np.array([f"{r['method']}|seed={r['seed']}|condition={r['condition']}" for r in records]))
    d["group"] = np.array([semantic_group(c) for c in d["cond"]])
    d["finite"] = np.isfinite(d["Z"]).all(1)
    p = lambda a, b: np.array([binomtest(int(x), int(x + y), 0.5, alternative="greater").pvalue if x + y else 1.0  # noqa: E731
                               for x, y in zip(a, b, strict=True)])
    d["clear_helpful"], d["clear_harmful"] = p(n10, n01) <= P_CLEAR, p(n01, n10) <= P_CLEAR
    return d


def take(d, mask):
    return {k: v[mask] for k, v in d.items()}


def stack(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


# ---------------------------------------------------------------- the three KGA gates
def rank(n):
    return math.ceil((n + 1) * (1 - ALPHA))


def held_out_gates(d, cand):
    """D2 and D3 for every stream seed and type, by s7.held_out in this process. d: cells with finite features."""
    out = {k: (np.full(len(d["B"]), np.nan), np.full(len(d["B"]), np.nan)) for k in ("D2", "D3")}
    info = {k: {} for k in out}
    before = s7.load, s7.N_DIV
    s7.load, s7.N_DIV = (lambda panel, c: d), 0
    try:
        for s in sorted(set(d["seed"].tolist())):
            for t in sorted(set(d["type"].tolist())):
                _, te, res = s7.held_out(("NEW", cand, s, t))
                for k in out:
                    p, r, (n_fit, n_res) = res[k]
                    out[k][0][te], out[k][1][te] = p, r
                    info[k][t if len(set(d["seed"].tolist())) == 1 else f"{t}, seed {s}"] = dict(
                        fitting_cells=n_fit, residuals=n_res, rank=rank(n_res), radius_pp=100 * r)
    finally:
        s7.load, s7.N_DIV = before
    return out, info


def scaled_gate(d, cand):
    """DS (S23.12): arm scaled_cell_alpha0.1, and the constant radius of the same fit for disclosure."""
    rows = [dict(id=digest([cand, int(s), c]), group=g, environment=t, checkpoint="one_source_checkpoint", features=z.tolist(),
                 frozen_score=float(a), candidate_score=float(b)) for s, c, g, t, z, a, b in
            zip(d["seed"], d["cond"].tolist(), d["group"].tolist(), d["type"].tolist(), d["Z"], d["a0"], d["aa"], strict=True)]
    pos = {r["id"]: i for i, r in enumerate(rows)}
    assert len(pos) == len(rows)
    config = s8.read(s8.PROTOCOL)["config"]
    arms = {"DS": "scaled_cell_alpha0.1", "DS_constant": "constant_cell_alpha0.1"}
    out, info = {k: (np.full(len(rows), np.nan), np.full(len(rows), np.nan)) for k in arms}, {}
    for f in build_folds(rows, "environment"):
        trained = calibrate_fold(f["fit"], f["tune"], f["cal"], config)
        for q in decide(trained, f["score_features"]):
            for k, arm in arms.items():
                if q["arm"] == arm:
                    out[k][0][pos[q["id"]]] = q["prediction"]
                    out[k][1][pos[q["id"]]] = np.inf if q["radius"] is None else q["radius"]
        n = len(f["cal"])
        info[f["score_features"][0]["environment"]] = dict(
            fitting_cells=len(f["fit"]), tuning_cells_not_used=len(f["tune"]), residuals=n, rank=rank(n),
            factor_q=trained["radii"][str(ALPHA)]["scaled_cell"], constant_radius_pp=100 * trained["radii"][str(ALPHA)]["constant_cell"])
    return out, info


def rounding_check(d, cand, act, pr, mixed, regrets):
    """The three gates fitted on the stored single-precision values instead of the image counts; scored on the counts."""
    fin, out = d["finite"], {}
    f = take(d, fin)
    f["B"], f["a0"], f["aa"] = f["stored"].T
    again = held_out_gates(f, cand)[0] | scaled_gate(f, cand)[0]
    for g in GATES:
        p, r = np.full(len(fin), np.nan), np.full(len(fin), np.nan)
        p[fin], r[fin] = again[g]
        adapt = p - r > 0
        m = measures(d, adapt, (p, r))
        gaps = {k: regret_gap(d, act[k], adapt, NAME[cand], f"{k} minus KGA_{g}, rounding check") for k in ("always_adapt", "always_freeze")}
        out[g] = dict(adapt_decisions_that_differ=int((adapt != act[f"KGA_{g}"]).sum()), adapt=m["adapt"], false_adapt=m["false_adapt"],
                      regret_pp=m["regret_pp"], inclusion_pct=m["inclusion_pct"], verdict=verdict(mixed, m, regrets, gaps)["label"],
                      largest_prediction_difference_pp=float(100 * np.abs(p - pr[g][0])[fin].max()))
    return out


# ---------------------------------------------------------------- the rules of 6.7
def all_rules(d, cand):
    """Decisions on ALL cells. Nothing is fitted on, and every gate freezes, a cell with a non-finite feature (3.12)."""
    fin, n = d["finite"], len(d["B"])
    f = take(d, fin)
    pr, info = held_out_gates(f, cand)
    ds, info["DS"] = scaled_gate(f, cand)
    pr.update(ds)

    def full(v, fill, kind):
        x = np.full(n, fill, kind)
        x[fin] = v
        return x
    pr = {k: (full(p, np.nan, float), full(r, np.nan, float)) for k, (p, r) in pr.items()}
    act = {f"KGA_{k}": pr[k][0] - pr[k][1] > 0 for k in GATES}
    act.update({f"point_{k}": pr[k][0] > 0 for k in GATES})
    comp, fitted = s7.comparators(f)
    for k, a in comp.items():
        act[k] = full(a, False, bool)
    act["always_adapt"] = np.ones(n, bool)           # also on cells with a non-finite feature
    images = d["n10"] - d["n01"]
    act["fixed_per_candidate"], act["fixed_per_setting"] = np.zeros(n, bool), np.zeros(n, bool)
    for t in sorted(set(d["type"].tolist())):
        act["fixed_per_candidate"][d["type"] == t] = images[fin & (d["type"] != t)].sum() > 0
        for s in STRENGTHS:
            for b in BATCHES:
                here = (d["strength"] == s) & (d["batch"] == b)
                act["fixed_per_setting"][here & (d["type"] == t)] = images[here & fin & (d["type"] != t)].sum() > 0
    for w in HARM_WEIGHTS:
        act[f"cost_weighted_w{w}"] = pr["D2"][0] > s11.factor(w) * pr["D2"][1]
    assert set(act) == set(RULES)
    assert all(not a[~fin].any() for k, a in act.items() if k not in ("always_adapt", "fixed_per_candidate", "fixed_per_setting"))
    return act, pr, dict(calibration=info, thresholds=fitted)


# ---------------------------------------------------------------- measures and gaps
def pct(k, n):
    return 100 * k / n if n else None


def measures(d, adapt, pr=None):
    B, n = d["B"], len(d["B"])
    bad = adapt & (B <= 0)
    out = dict(cells=n, regret_pp=float(100 * s7.regret_cells(B, adapt).mean()), adapt=int(adapt.sum()),
               adapt_share_pct=pct(int(adapt.sum()), n), false_adapt=int(bad.sum()),
               false_adapt_share_of_adapt_pct=pct(int(bad.sum()), int(adapt.sum())), false_adapt_share_of_cells_pct=pct(int(bad.sum()), n),
               false_adapt_clearly_harmful=int((bad & d["clear_harmful"]).sum()),
               accuracy_pct=float(100 * np.where(adapt, d["aa"], d["a0"]).mean()),
               weighted_loss_pp={str(w): float(s8.loss(B, s8.binary(adapt), w).mean()) for w in HARM_WEIGHTS},
               regret_by_type_pp={t: float(100 * s7.regret_cells(B, adapt)[d["type"] == t].mean()) for t in sorted(set(d["type"].tolist()))},
               adapt_by_type={t: int(adapt[d["type"] == t].sum()) for t in sorted(set(d["type"].tolist()))},
               false_adapt_by_type={t: int(bad[d["type"] == t].sum()) for t in sorted(set(d["type"].tolist()))})
    if pr is not None:
        p, r = pr
        freeze, inside, known = p + r < 0, np.abs(p - B) <= r, np.isfinite(p)     # comparisons with nan are False
        out.update(freeze=int(freeze.sum()), abstain=int((known & ~adapt & ~freeze).sum()), no_decision=int((~known).sum()),
                   included=int(inside.sum()), inclusion_pct=pct(int(inside.sum()), n),
                   inclusion_by_type_pct={t: pct(int(inside[d["type"] == t].sum()), int((d["type"] == t).sum()))
                                          for t in sorted(set(d["type"].tolist()))},
                   mean_radius_pp=float(100 * r[known].mean()) if known.any() else None,
                   mean_radius_by_type_pp={t: float(100 * r[known & (d["type"] == t)].mean())
                                           for t in sorted(set(d["type"].tolist())) if (known & (d["type"] == t)).any()})
        if known.all():
            q = s7.kga_score(d, p, r)
            assert (q["adapt"], q["freeze"], q["abstain"], q["false_adapt"]) == tuple(out[k] for k in ("adapt", "freeze", "abstain", "false_adapt"))
            assert abs(q["regret_pp"] - out["regret_pp"]) < 1e-9 and abs(q["inclusion_pct"] - out["inclusion_pct"]) < 1e-9
    return out


def sign(x):
    return 1 if x > TOL else -1 if x < -TOL else 0


def interval_entry(panel, contrast, diff, typ, by, value, ci, definition):
    sizes = {t: int((typ == t).sum()) for t in by}
    q = s10.record("imagenet_r", panel, contrast, "rendition type", by, value, ci, "this study", sizes=sizes, definition=definition)
    loo = {t: float(diff[typ != t].mean()) for t in by}
    side = lambda c: s10.side(c) or "includes zero"  # noqa: E731
    return dict(gap_pp=q["gap"], bootstrap95=q["bootstrap95"], t95=q["t95"], bootstrap_side=side(q["bootstrap95"]), t_side=side(q["t95"]),
                both_exclude_zero=q["verdict"] == "both_exclude_zero", types=q["k"], types_positive=q["clusters_positive"],
                types_negative=q["clusters_negative"], leave_one_type_out_range=[min(loo.values()), max(loo.values())],
                sign_changes_without=[t for t, v in loo.items() if sign(v) != sign(q["gap"])], by_type=q["cluster_gaps"])


def regret_gap(d, other, base, panel, contrast):
    g = s7.gap(d, other, base)
    diff = 100 * (s7.regret_cells(d["B"], other) - s7.regret_cells(d["B"], base))
    return interval_entry(panel, contrast, diff, d["type"], g["by_type"], g["gap_pp"], g["types"]["ci95"],
                          "regret of the other rule minus regret of KGA; positive favours KGA")


def loss_gap(d, other, base, w, panel, contrast):
    diff = s8.loss(d["B"], s8.binary(other), w) - s8.loss(d["B"], s8.binary(base), w)
    by = {t: float(diff[d["type"] == t].mean()) for t in sorted(set(d["type"].tolist()))}
    return interval_entry(panel, contrast, diff, d["type"], by, float(diff.mean()), s7.cluster_ci(diff, d["type"])["ci95"],
                          f"loss at harm weight {w} of the other rule minus that of KGA; positive favours KGA")


def all_gaps(d, act, panel):
    out = {}
    for g in GATES:
        base = act[f"KGA_{g}"]
        out[g] = dict(
            regret={k: regret_gap(d, act[k], base, panel, f"{k} minus KGA_{g}") for k in RULES if k != f"KGA_{g}"},
            weighted_loss={f"cost_weighted_w{w}": loss_gap(d, act[f"cost_weighted_w{w}"], base, w, panel, f"cost_weighted_w{w} minus KGA_{g}")
                           for w in HARM_WEIGHTS},
            within_strength={s: {k: regret_gap(take(d, d["strength"] == s), act[k][d["strength"] == s], base[d["strength"] == s],
                                               f"{panel}, {s}", f"{k} minus KGA_{g}") for k in ("always_adapt", "always_freeze")}
                             for s in STRENGTHS if (d["strength"] == s).any()})
    return out


# ---------------------------------------------------------------- outcomes fixed in advance (7)
def least(share, n):
    """Smallest whole number of cells that is at least this per cent of n."""
    return -(-share * n // 100)


def mixed_benchmark(d):
    n, B = len(d["B"]), d["B"]
    sides = {"helpful": (B > 0, d["clear_helpful"]), "harmful": (B < 0, d["clear_harmful"])}
    need = dict(sign=least(SHARE_SIGN, n), clear=least(SHARE_CLEAR, n), types=MIN_TYPES)
    counts = {k: dict(cells=int(s.sum()), clear=int(c.sum()), types_with_clear=sorted(set(d["type"][c].tolist()))) for k, (s, c) in sides.items()}
    failed = []
    for k, c in counts.items():
        word = "B > 0" if k == "helpful" else "B < 0"
        if c["cells"] < need["sign"]:
            failed.append(f"(i) {c['cells']} of {n} cells have {word}, {need['sign'] - c['cells']} fewer than the {need['sign']} required")
        if c["clear"] < need["clear"]:
            failed.append(f"(ii) {c['clear']} cells are clearly {k}, {need['clear'] - c['clear']} fewer than the {need['clear']} required")
        if len(c["types_with_clear"]) < MIN_TYPES:
            failed.append(f"(iii) the clearly {k} cells come from {len(c['types_with_clear'])} types, {MIN_TYPES} are required")
    return dict(mixed=not failed, cells=n, required=need, counts=counts, zero=int((B == 0).sum()), failed=failed)


def verdict(mixed, kga, regrets, gaps):
    """7.3. kga: measures of one gate; regrets: of the two fixed policies; gaps: entries against the two fixed policies."""
    n = kga["cells"]
    best = min(regrets.values())
    better = [k for k in ("always_adapt", "always_freeze") if regrets[k] - best <= TOL]
    primary = min(gaps[k]["gap_pp"] for k in better)
    a = all(gaps[k]["gap_pp"] > TOL and gaps[k]["bootstrap_side"] == gaps[k]["t_side"] == "above" for k in regrets)
    enough, few_false = kga["adapt"] >= least(SHARE_ADAPT, n), kga["adapt"] > 0 and 100 * kga["false_adapt"] <= MAX_FALSE * kga["adapt"]
    b, c = enough and few_false, 100 * kga["included"] >= MIN_INCLUSION * n
    failed = []
    if not b:
        why = [] if enough else [f"ADAPT on {kga['adapt']} cells, {least(SHARE_ADAPT, n)} required"]
        if not few_false:
            why.append("share of false decisions undefined, KGA never chose ADAPT" if not kga["adapt"] else
                       f"{kga['false_adapt']} of {kga['adapt']} ADAPT decisions are false, at most {MAX_FALSE}% allowed")
        failed.append("(b): " + "; ".join(why))
    if not c:
        failed.append(f"(c): inclusion {kga['inclusion_pct']:.1f}%, {MIN_INCLUSION}% required")
    if not mixed["mixed"]:
        name = "NOT INFORMATIVE"
    elif a and b and c:
        name = "STRONG SUCCESS"
    elif a:
        name = "PARTIAL SUCCESS"
    elif primary > TOL:
        name = "INCONCLUSIVE"
    else:
        name = "FAILURE"
    label = name + (f" (fails {'; and '.join(failed)})" if name == "PARTIAL SUCCESS" else "")
    worse = [k for k in better if gaps[k]["bootstrap_side"] == gaps[k]["t_side"] == "below"]
    return dict(verdict=name, label=label, better_fixed_policy=better, primary_gap_pp=primary, a=a, b=b, c=c, b_c_failed=failed,
                KGA_worse_than=worse if name == "FAILURE" else [],
                intervals_wider_than_needed=100 * kga["included"] > 95 * n, never_adapts=kga["adapt"] == 0)


# ---------------------------------------------------------------- descriptive tables (6.11)
def describe(d):
    def row(m):
        B, diff, n = d["B"][m], (d["n10"] - d["n01"])[m], int(m.sum())
        return dict(cells=n, helpful=int((diff > 0).sum()), zero=int((diff == 0).sum()), harmful=int((diff < 0).sum()),
                    clearly_helpful=int(d["clear_helpful"][m].sum()), clearly_harmful=int(d["clear_harmful"][m].sum()),
                    above_2_points=int((np.abs(diff) > LARGE).sum()), mean_B_pp=float(100 * B.mean()),
                    statistics_part_pp=float(100 * (d["abn"] - d["a0"])[m].mean()), update_part_pp=float(100 * (d["aa"] - d["abn"])[m].mean()),
                    update_norm_zero=int((d["Z"][m][:, 10] == 0).sum()), non_finite_feature=int((~d["finite"][m]).sum()))
    out = {"all": {"all": row(np.ones(len(d["B"]), bool))}}
    for factor in ("type", "batch", "composition", "strength"):
        out[factor] = {str(v): row(d[factor] == v) for v in sorted(set(d[factor].tolist()))}
    return out


def pool_overlap(records):
    pools = {}
    for r in records:
        pools.setdefault(r["group"], {})[r["condition"]] = set(r["pool_ids"])
    return {t: float(np.mean([100 * len(a & b) / POOL for a, b in combinations(q.values(), 2)])) for t, q in sorted(pools.items()) if len(q) > 1}


# ---------------------------------------------------------------- the analysis
def analyse(records, wanted):
    order = {c: i for i, c in enumerate(wanted)}
    records = sorted(records, key=lambda r: (METHODS.index(r["method"]), order[r["condition"]]))
    check_counts(records)
    parts, acts, prs, out = [], [], [], {}
    for m in METHODS:
        d = arrays([r for r in records if r["method"] == m])
        act, pr, fitted = all_rules(d, m)
        parts.append(d)
        acts.append(act)
        prs.append(pr)
        out[m] = panel_results(d, act, pr, NAME[m]) | dict(fitted=fitted, mixed_benchmark=mixed_benchmark(d))
        q = out[m]
        for g in GATES:
            q["verdicts"][g] = verdict(q["mixed_benchmark"], q["rules"][f"KGA_{g}"],
                                       {k: q["rules"][k]["regret_pp"] for k in ("always_adapt", "always_freeze")}, q["gaps"][g]["regret"])
        q["rounding_check"] = rounding_check(d, m, act, pr, q["mixed_benchmark"],
                                             {k: q["rules"][k]["regret_pp"] for k in ("always_adapt", "always_freeze")})
        print(f"{NAME[m]} done", flush=True)
    pooled = panel_results(stack(parts), stack(acts), {k: tuple(np.concatenate([p[k][i] for p in prs]) for i in (0, 1)) for k in prs[0]}, "pooled")
    pooled["note"] = "the gates stay separate per candidate; no verdict is defined for the pooled cells"
    del pooled["verdicts"]
    return out, pooled, pool_overlap(records)


def panel_results(d, act, pr, name):
    rules = {k: measures(d, act[k], pr[k[4:]] if k.startswith("KGA_") else None) for k in RULES}
    p, r = pr["DS_constant"]
    return dict(rules=rules, disclosure_constant_radius_of_the_DS_fit=measures(d, p - r > 0, (p, r)), gaps=all_gaps(d, act, name), verdicts={},
                accuracy_pct={"always freeze": rules["always_freeze"]["accuracy_pct"], "always adapt": rules["always_adapt"]["accuracy_pct"],
                              "KGA (D2)": rules["KGA_D2"]["accuracy_pct"], "KGA (D3)": rules["KGA_D3"]["accuracy_pct"],
                              "KGA (DS)": rules["KGA_DS"]["accuracy_pct"], "statistics replacement alone": float(100 * d["abn"].mean())},
                descriptive=describe(d))


# ---------------------------------------------------------------- statements (7.4 to 7.8, 8.1)
def lower_rules(q, gate="D2"):
    """Rules of 6.7 with lower regret than this KGA gate, with their false ADAPT counts."""
    ref = q["rules"][f"KGA_{gate}"]["regret_pp"]
    return [f"{RULES[k][1]} ({r['regret_pp']:.3f} points, {r['false_adapt']} false ADAPT)" for k, r in q["rules"].items() if r["regret_pp"] < ref - TOL]


def candidate_statements(m, q):
    v, s = q["verdicts"], []
    p, kga, name = v["D2"], q["rules"]["KGA_D2"], NAME[m]
    text = f"{name}: {p['label']} with the primary gate (D2)"
    differ = [f"{v[g]['label']} with {g} (secondary)" for g in ("D3", "DS") if v[g]["label"] != p["label"]]
    if differ:
        text += ", " + " and ".join(differ)
    any_success = any("SUCCESS" in v[g]["verdict"] for g in GATES)
    if any_success:
        text += "; this is one of three candidates, without adjustment for multiplicity"
        for g in GATES:
            if "SUCCESS" in v[g]["verdict"]:
                gap = q["gaps"][g]["regret"]["fixed_per_setting"]["gap_pp"]
                if gap <= TOL:
                    text += f"; the regret of KGA ({g}) is not below that of the fixed policy per setting (gap {gap:+.3f} points)"
                low = lower_rules(q, g)
                text += f"; rules with lower regret than KGA ({g}, {q['rules'][f'KGA_{g}']['regret_pp']:.3f} points, " \
                        f"{q['rules'][f'KGA_{g}']['false_adapt']} false ADAPT): {', '.join(low) if low else 'none'}"
    s.append(text + ".")
    if p["verdict"] == "NOT INFORMATIVE":
        s.append(f"{name}: no claim about selection is made, whatever the regret, because the benchmark is not mixed: "
                 + "; ".join(q["mixed_benchmark"]["failed"]) + ".")
    s.append(f"{name}: the better fixed policy on these cells is {' and '.join(RULES[k][1] for k in p['better_fixed_policy'])}; the primary "
             f"gap is {p['primary_gap_pp']:+.3f} points; the gap against the fixed policy per setting is "
             f"{q['gaps']['D2']['regret']['fixed_per_setting']['gap_pp']:+.3f} points.")
    for k in p["KGA_worse_than"]:
        s.append(f"{name}: KGA is worse than the fixed policy '{RULES[k][1]}': both intervals lie below zero.")
    if p["never_adapts"]:
        s.append(f"{name}: KGA never chose ADAPT, so its regret equals that of always freeze and the share of false decisions is undefined.")
    if p["intervals_wider_than_needed"]:
        s.append(f"{name}: inclusion is {kga['inclusion_pct']:.1f}%; the intervals are wider than needed.")
    elif not p["c"]:
        known = kga["cells"] - kga["no_decision"]          # 3.12: a cell without an interval counts as not included
        text = f"{name}: inclusion is {kga['inclusion_pct']:.1f}%, below the accepted band of 85% to 100%."
        if kga["no_decision"]:
            text += f" {kga['no_decision']} cells with a non-finite feature count as not included"
            text += f"; on the other {known} cells it is {pct(kga['included'], known):.1f}%." if known else "; no other cell exists."
        if 100 * kga["included"] < MIN_INCLUSION * known:
            text += " The paper had already found that the usual radius covers too little on unseen shift types; this confirms the known limit."
        s.append(text)
    acc = q["accuracy_pct"]
    text = f"{name}: mean accuracy of always freeze {acc['always freeze']:.2f}%, always adapt {acc['always adapt']:.2f}%, KGA {acc['KGA (D2)']:.2f}%, " \
           f"statistics replacement alone {acc['statistics replacement alone']:.2f}%"
    if acc["statistics replacement alone"] >= acc["KGA (D2)"] - TOL:
        text += "; statistics replacement alone, without any gradient step, is at least as accurate as KGA"
    s.append(text + ".")
    for k, label in (("always_adapt", "always adapt"), ("always_freeze", "always freeze"), ("fixed_per_setting", "the fixed policy per setting")):
        t = q["gaps"]["D2"]["regret"][k]["sign_changes_without"]
        if t:
            s.append(f"{name}: the gap against {label} changes its sign when one of these types is left out: {', '.join(t)}.")
    return s


FIXED_STATEMENTS = [
    "The three candidates share streams and pools, so agreement between them is not independent confirmation.",
    "The learning rate was chosen to obtain both helpful and harmful cells; the share of helpful cells is a property of the design and does not "
    "estimate how often adaptation helps on ImageNet-R or in use.",
    "Fixed in advance according to our records, not pre-registered; earlier use of ImageNet-R in this project is disclosed in protocol 1.6.",
    "Intervals treat the rendition type as the unit, hold decisions fixed, are not adjusted for multiplicity, and with 12 types can cover less than 95%.",
    "No prospective guarantee: exchangeability between calibration and scored cells is not established for an unseen rendition type.",
    "One source model, one dataset, three adapters; natural images with constructed streams, a stress test and not a deployment.",
]


def study_statement(out):
    v = {m: out[m]["verdicts"]["D2"]["verdict"] for m in METHODS}
    allowed = sum(x == "STRONG SUCCESS" for x in v.values()) >= 2 and "FAILURE" not in v.values()
    three = "; ".join(f"{NAME[m]}: {q['D2']['label']}" + "".join(f", {q[g]['label']} with {g} (secondary)" for g in ("D3", "DS")
                                                                  if g in q and q[g]["label"] != q["D2"]["label"])      # 7.8
                      for m in METHODS for q in [out[m]["verdicts"]])
    text = [f"Verdicts of the primary gate (D2): {three}."]
    if allowed:
        text.append("The sentence 'KGA selected useful updates on ImageNet-R' may be written, together with the per-candidate sentences below.")
    else:
        text.append("The sentence 'KGA selected useful updates on ImageNet-R' may NOT be written; the paper gives the three verdicts by name and makes no "
                    "general statement.")
    if all(x == "NOT INFORMATIVE" for x in v.values()):
        text.append("All three candidates are NOT INFORMATIVE: the reviewer's request for a mixed natural benchmark remains unmet, and the paper says so.")
    return dict(general_statement_allowed=allowed, verdicts=v, text=text)


# ---------------------------------------------------------------- report
def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def num(x, k=3):
    return "n/a" if x is None else f"{x:.{k}f}"


def ci(x):
    return f"[{x[0]:+.3f}, {x[1]:+.3f}]"


def gap_rows(gaps, names):
    return [[names[k], f"{g['gap_pp']:+.3f}", ci(g["bootstrap95"]), ci(g["t95"]), "yes" if g["both_exclude_zero"] else "no",
             f"{g['types_positive']}/{g['types']}", ci(g["leave_one_type_out_range"]), ", ".join(g["sign_changes_without"]) or "none"] for k, g in gaps.items()]


GAP_HEAD = ["Other rule", "Gap (points)", "95% bootstrap", "95% Student t", "Both exclude 0", "Types with positive gap", "One type left out, range",
            "Sign changes without"]


def panel_markdown(title, q):
    names = {k: f"{no}. {name}" for k, (no, name) in RULES.items()}
    L = [f"## {title}", ""]
    if q.get("note"):
        L += [f"Note: {q['note']}.", ""]
    L += ["### Rules", ""]
    rows = [[names.get(k, k), num(r["regret_pp"]), f"{r['adapt']} ({r['adapt_share_pct']:.1f}%)", r["false_adapt"],
             num(r["false_adapt_share_of_adapt_pct"], 1) if r["adapt"] else "undefined", num(r["false_adapt_share_of_cells_pct"], 1),
             r["false_adapt_clearly_harmful"], num(r["weighted_loss_pp"]["5"]), num(r["weighted_loss_pp"]["20"]), num(r["accuracy_pct"], 2)]
            for k, r in (q["rules"] | {"Disclosure only: constant radius of the DS fit": q["disclosure_constant_radius_of_the_DS_fit"]}).items()]
    L += table(["Rule", "Regret (points)", "ADAPT", "False ADAPT", "% of ADAPT", "% of cells", "Clearly harmful", "Loss, w = 5", "Loss, w = 20",
                "Accuracy (%)"], rows)
    L += ["### KGA gates", ""]
    kg = {**{GATES[g]: q["rules"][f"KGA_{g}"] for g in GATES}, "Disclosure only: constant radius of the DS fit": q["disclosure_constant_radius_of_the_DS_fit"]}
    L += table(["Gate", "ADAPT", "FREEZE", "ABSTAIN", "No decision", "Inclusion (%)", "Inclusion by type, range (%)", "Mean radius (points)"],
               [[k, r["adapt"], r["freeze"], r["abstain"], r["no_decision"], num(r["inclusion_pct"], 1),
                 f"{min(r['inclusion_by_type_pct'].values()):.1f} to {max(r['inclusion_by_type_pct'].values()):.1f}", num(r["mean_radius_pp"], 2)] for k, r in kg.items()])
    if "fitted" in q:
        for g, by in q["fitted"]["calibration"].items():
            sets = sorted({(i["fitting_cells"], i["residuals"], i["rank"]) for i in by.values()})
            L.append(f"{g}, fitting cells / residuals / rank used, over the scored types: " + "; ".join(f"{a} / {b} / {c}" for a, b, c in sets) + ".")
        L.append("")
    for g in GATES:
        L += [f"### Gaps: other rule minus {GATES[g]} (positive favours KGA)", ""]
        L += table(GAP_HEAD, gap_rows(q["gaps"][g]["regret"], names))
        L += ["Weighted loss of the cost-weighted gate minus that of KGA, at the gate's own weight:", ""]
        L += table(GAP_HEAD, gap_rows(q["gaps"][g]["weighted_loss"], names))
        L += ["Against the two fixed policies within each strength:", ""]
        L += table(GAP_HEAD, [[f"{s}: {r[0]}", *r[1:]] for s, x in q["gaps"][g]["within_strength"].items() for r in gap_rows(x, names)])
    L += ["### Results by rendition type (D2)", ""]
    k2, D = q["rules"]["KGA_D2"], q["descriptive"]["type"]
    L += table(["Type", "Helpful / zero / harmful", "Regret KGA", "Regret always adapt", "Regret always freeze", "Regret per-setting policy", "ADAPT", "False ADAPT",
                "Inclusion (%)", "Mean radius"],
               [[t, f"{D[t]['helpful']} / {D[t]['zero']} / {D[t]['harmful']}", *[num(q["rules"][k]["regret_by_type_pp"][t]) for k in
                 ("KGA_D2", "always_adapt", "always_freeze", "fixed_per_setting")], k2["adapt_by_type"][t], k2["false_adapt_by_type"][t],
                 num(k2["inclusion_by_type_pct"][t], 1), num(k2["mean_radius_by_type_pp"].get(t), 2)] for t in D])
    L += ["### Descriptive table (no test)", ""]
    share = lambda k, n: f"{k} ({100 * k / n:.0f}%)"  # noqa: E731
    L += table(["Factor", "Level", "Cells", "B > 0", "B = 0", "B < 0", "Clearly helpful", "Clearly harmful", "abs(B) > 2 points", "Mean B", "Statistics part (a_bn - a0)",
                "Update part (aA - a_bn)", "update_norm = 0", "Non-finite feature"],
               [[f, lv, r["cells"], *[share(r[k], r["cells"]) for k in ("helpful", "zero", "harmful", "clearly_helpful", "clearly_harmful", "above_2_points")],
                 *[f"{r[k]:+.2f}" for k in ("mean_B_pp", "statistics_part_pp", "update_part_pp")], r["update_norm_zero"], r["non_finite_feature"]]
                for f, x in q["descriptive"].items() for lv, r in x.items()])
    return L


def markdown(R):
    L = ["# ImageNet-R study of the K-Bound gate: analysis", ""]
    if R["dry_run"]:
        L += ["**DRY RUN ON INVENTED DATA. NOT EVIDENCE. No number below describes ImageNet-R or any model.**", ""]
    if R["fallback_r0"]:
        L += ["**Fallback of protocol 9.5: replicate r0 only, 144 cells per candidate. This is a deviation and must be listed.**", ""]
    if R["form_problems"]:
        L += [f"Dry run only: {len(R['form_problems'])} problems of coverage or form were passed over.", ""]
    C = R["candidates"]
    L += ["All quantities follow PROTOCOL_v1.md, sections 6 to 8. Points are percentage points of accuracy.", "", "## Verdicts", ""]
    L += [f"- {t}" for t in R["study"]["text"]] + [""]
    L += table(["Candidate", "Gate", "Verdict", "Better fixed policy", "Primary gap", "(a)", "(b)", "(c)"],
               [[NAME[m], GATES[g] + ("" if g == "D2" else ", secondary"), v["label"], " and ".join(RULES[k][1] for k in v["better_fixed_policy"]),
                 f"{v['primary_gap_pp']:+.3f}", *["holds" if v[k] else "fails" for k in "abc"]] for m in METHODS for g, v in C[m]["verdicts"].items()])
    L += ["### Accuracy on the same cells (%)", ""]
    cols = list(C["tent"]["accuracy_pct"])
    L += table(["Candidate", *cols], [[NAME[m], *[num(C[m]["accuracy_pct"][k], 2) for k in cols]] for m in METHODS])
    L += ["### Is the benchmark mixed? (7.2, decided first)", ""]
    L += table(["Candidate", "Mixed", "B > 0", "B = 0", "B < 0", "Clearly helpful (types)", "Clearly harmful (types)", "What failed"],
               [[NAME[m], "yes" if x["mixed"] else "no", x["counts"]["helpful"]["cells"], x["zero"], x["counts"]["harmful"]["cells"],
                 *[f"{x['counts'][k]['clear']} ({len(x['counts'][k]['types_with_clear'])})" for k in ("helpful", "harmful")], "; ".join(x["failed"]) or "nothing"]
                for m in METHODS for x in [C[m]["mixed_benchmark"]]])
    L += ["The share of helpful cells is a property of the chosen design (5.3), not an estimate of how often adaptation helps.", ""]
    L += ["### Rounding check (disclosure only, changes no verdict)", "",
          "The gates fitted again on the stored single-precision values instead of whole image counts:", ""]
    L += table(["Candidate", "Gate", "ADAPT decisions that differ", "ADAPT", "False ADAPT", "Regret (points)", "Inclusion (%)", "Verdict it would give",
                "Verdict above"],
               [[NAME[m], g, x["adapt_decisions_that_differ"], x["adapt"], x["false_adapt"], num(x["regret_pp"]), num(x["inclusion_pct"], 1), x["verdict"],
                 C[m]["verdicts"][g]["label"]] for m in METHODS for g, x in C[m]["rounding_check"].items()])
    L += ["## Statements that must accompany the results", ""]
    L += [f"- {t}" for m in METHODS for t in R["statements"][m]] + [f"- {t}" for t in FIXED_STATEMENTS] + [""]
    L += ["## Cells with a non-finite feature (3.12)", "", f"{len(R['non_finite_cells'])} cells" + (": " + "; ".join(R["non_finite_cells"]) if R["non_finite_cells"] else "") + ".", ""]
    if R["pilot"] is not None:
        L += ["## Pilot shares for S1 and S2 (from LOCK part 1)", "", "```", json.dumps(R["pilot"], indent=1), "```", ""]
    for m in METHODS:
        L += panel_markdown(NAME[m], C[m])
    L += panel_markdown("Pooled over the three candidates", R["pooled"])
    L += ["## Overlap of the evaluation pools (mean over pairs, %)", ""] + table(list(R["pool_overlap_pct"]), [[f"{v:.0f}" for v in R["pool_overlap_pct"].values()]])
    L += ["## Choices the protocol left open", ""] + [f"- {c}" for c in CHOICES] + [""]
    L += ["## Software and files", "", "Versions: " + ", ".join(f"{k} {v}" for k, v in R["versions"].items()) + ".", f"Records: SHA-256 {R['records_sha256']}, variant {R['variant']}.", ""]
    L += [f"- `{f}` {h}" for f, h in R["code_sha256"].items()]
    return "\n".join(L) + "\n"


def clean(x):
    """Plain JSON values; no nan; an unbounded value becomes the word infinite."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return "infinite" if x > 0 else "minus infinite" if x < 0 else "undefined"
    return x


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--records")
    ap.add_argument("--out-dir")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--r0-fallback", action="store_true")
    ap.add_argument("--print-lock-part2", action="store_true")
    a = ap.parse_args(argv)
    if a.print_lock_part2:
        print(json.dumps(lock_part2_content(), indent=1))
        return 0
    if not a.records:
        sys.exit("--records is required")
    t0, part1, part2 = time.time(), None, None
    out_dir = Path(a.out_dir) if a.out_dir else RESULTS_DIR
    if a.dry_run:
        if not a.out_dir or out_dir.resolve() == RESULTS_DIR.resolve():
            sys.exit("refused: --dry-run needs its own --out-dir, outside results/")
    else:
        if a.out_dir:
            sys.exit("refused: --out-dir is for --dry-run only; the real analysis is written to results/")
        part1, part2 = check_lock()                      # before the records file is opened
        if (out_dir / "analysis.json").exists():
            sys.exit("refused: an analysis exists already; the records are analysed once (6.1, 9.4)")
        if a.r0_fallback:
            if datetime.datetime.now().astimezone() < deadline(part1):
                sys.exit("refused: the deadline of LOCK.json has not passed")
            if not (PROTOCOL_DIR / "DEVIATIONS.md").exists():
                sys.exit("refused: the fallback is a deviation and protocol/DEVIATIONS.md does not exist")
    records = read_records(a.records, a.dry_run)
    variant = part1["variant"] if part1 else None
    wanted = plan(REPLICATES)
    if a.r0_fallback:
        if {(c, m) for c in wanted for m in METHODS} <= {(r["condition"], r["method"]) for r in records}:
            sys.exit("refused: all 288 conditions are complete, so the fallback does not apply")
        wanted = plan([0])
        records = [r for r in records if r["replicate"] == 0]
    problems = check_records(records, wanted, variant)
    if problems and not a.dry_run:
        sys.exit("refused: the records are not complete and as planned:\n  " + "\n  ".join(problems[:20]))
    for p in problems[:20]:
        print("dry run, passed over:", p)
    out, pooled, overlap = analyse(records, wanted)
    if part2:
        check_code(part2)                                # nothing was loaded meanwhile that the lock does not name
    R = dict(
        study_name="K-Bound gate on ImageNet-R", evidence=not a.dry_run, dry_run=a.dry_run,
        status="DRY RUN ON INVENTED DATA, NOT EVIDENCE" if a.dry_run else "confirmatory analysis", fallback_r0=a.r0_fallback, form_problems=problems,
        time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), versions=versions(), records_sha256=sha256_file(a.records),
        variant=variant or sorted({r["variant"] for r in records}),
        lock=dict(part1_sha256=sha256_file(PROTOCOL_DIR / "LOCK.json"), part2_sha256=sha256_file(PROTOCOL_DIR / "LOCK_PART2.json")) if part1 else None,
        pilot=part1.get("pilot") if part1 else None, code_sha256=repository_files(), choices=CHOICES,
        generator_versions=sorted({json.dumps(r["versions"], sort_keys=True) for r in records}), largest_gradient_guard=max(r["gradient_guard"] for r in records),
        non_finite_cells=[f"{r['condition']} ({NAME[r['method']]})" for r in records if not np.isfinite(np.array(r["Z"], float)).all()],
        study=study_statement(out), candidates=out, pooled=pooled, pool_overlap_pct=overlap)
    R["statements"] = {m: candidate_statements(m, out[m]) for m in METHODS}
    R["fixed_statements"] = FIXED_STATEMENTS
    R = clean(R)
    text, md = json.dumps(R, indent=1, allow_nan=False) + "\n", markdown(R)
    for home in (str(REPO), str(Path.home())):
        assert home not in text and home not in md, "an absolute path would be written"
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = "w" if a.dry_run else "x"
    for name, content in (("analysis.json", text), ("analysis.md", md)):
        with open(out_dir / name, mode) as f:
            f.write(content)
    print(f"written: analysis.json, analysis.md ({time.time() - t0:.0f} s){' -- INVENTED DATA, NOT EVIDENCE' if a.dry_run else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
