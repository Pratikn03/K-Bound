#!/usr/bin/env python3
"""Analysis of the comparison with published label-free accuracy estimators on the main CIFAR-10-C panel.

    python3.11 analysis/analyze_baselines.py --results ZIP_OR_FOLDER --out FOLDER

The rules are those of PLAN.md (sections 4 and 5), fixed before the run. The choices that PLAN.md leaves open are listed
in its last section, "Entry of 28 December 2026: analysis script". Written before any result of the run was available.

Order of the work: the zip is verified against its manifest, then every planned cell and every score is looked for, and
only then anything is analysed. The script stops with a message if something is missing. --allow-incomplete analyses the
stream seeds that have all 1,296 cells and marks every output as INCOMPLETE.

The gate, its folds, the regret in whole images and the intervals are the functions of the replication analysis
(replication_cifar10c_sources/analysis/analyze_replication.py); the threshold search is drift_tau of
revision_r4_rule_comparison/rule_comparison.py. They are imported and not changed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
KB = STUDY.parent


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


sys.path.insert(0, str(KB / "replication_cifar10c_sources/analysis"))     # by name, so that its worker processes find it too
import analyze_replication as AR  # noqa: E402

PUB = _module("pub_scores", STUDY / "colab/pub_scores.py")            # only its lists of names are used
import numpy as np  # noqa: E402

K, R4 = AR.K, AR.R4
BUNDLE = STUDY / "colab/colab_bundle_baselines.zip"
BUNDLE_SHA256 = "1a6ac28050ba132b08290d31bc8d5acb109ce7ac472b15866cbde4f4cb63c760"          # REVIEW.md
REPLICATION = KB / "replication_cifar10c_sources/colab_results/kbound_replication_results.zip"
SEEDS, ADAPTERS, NAME, CONDITIONS = AR.SEEDS, AR.ADAPTERS, AR.NAME, AR.CONDITIONS
N_JOB = len(CONDITIONS) * len(ADAPTERS)
PRIMARY = list(PUB.PRIMARY)
SECONDARY = [k for k in PUB.KEYS if k not in PRIMARY]
METHOD = {"ac": "AC", "doc": "DoC", "atc_mc": "ATC-MC", "atc_ne": "ATC-NE", "cot": "COT", "nuc": "Nuclear norm", "aetta": "AETTA"}
RULES = {"native": "native", "calibrated_type_left_out": "calibrated, type left out", "calibrated_kga_folds": "calibrated, KGA folds"}
SHORT = {"": "", "native": "native", "calibrated, type left out": "calibrated (a)", "calibrated, KGA folds": "calibrated (b)"}      # LaTeX tables
BASE = {"kga": "KGA", "point_rule": "Point rule", "always_adapt": "Always adapt", "always_freeze": "Always freeze"}
assert R4.ALPHA == AR.ALPHA == 0.10 and AR.N_BOOT == 20_000


def label(key):
    for tail, words in (("_ts", ", fitted $T$"), ("_t04", ", $T{=}0.4$")):
        if key.endswith(tail):
            return METHOD[key[:-len(tail)]] + words
    return METHOD[key]


def plain(key):
    return label(key).replace("$T{=}0.4$", "T=0.4").replace("$T$", "T")


# ================================================================ input
def bundle_reference():
    """Hashes and draw hashes from the uploaded bundle, whose own hash is written in REVIEW.md."""
    if AR.sha256_file(BUNDLE) != BUNDLE_SHA256:
        sys.exit("refused: colab_bundle_baselines.zip is not the bundle that was uploaded")
    with zipfile.ZipFile(BUNDLE) as z:
        sums = json.loads(z.read("reference/checksums.json"))["bundle"]
        draws, plan = z.read("reference/draw_hashes.json"), z.read("PLAN.md")
    if AR.sha256(draws) != sums["reference/draw_hashes.json"] or AR.sha256(plan) != sums["PLAN.md"]:
        sys.exit("refused: the bundle does not hold the files that its checksums name")
    if not (STUDY / "PLAN.md").read_bytes().startswith(plan):
        sys.exit("refused: the sections of PLAN.md that were fixed before the run have been changed")
    if AR.sha256_file(STUDY / "colab/pub_scores.py") != sums["pub_scores.py"]:
        sys.exit("refused: colab/pub_scores.py is not the file of the bundle")
    fixed = dict(checkpoint_sha256=sums[K.CHECKPOINTS["original"]], generator_sha256=sums[K.GENERATOR], runner_sha256=sums["run_baselines.py"],
                 methods=K.METHODS, pub_scores_sha256=sums["pub_scores.py"], aetta_passes=10, plan_sha256=sums["PLAN.md"],
                 eval_pool=AR.EVAL_IMAGES, eval_chunk=512, stream_batches_require_gradient=True, float32_shortcuts_tf32=False)
    return json.loads(draws)["draws"], fixed


def open_results(path):
    if not Path(path).exists():
        sys.exit("refused: --results does not exist")
    src = AR.Source(path)                                              # compares the list of files with the manifest
    if src.zip and len(src.zip.namelist()) != len(set(src.zip.namelist())):
        sys.exit("refused: the zip holds a file name twice")
    for n in src.sums:
        if n not in src.names:
            sys.exit(f"refused: {n} is named in MANIFEST.json and is not there")
        src.read(n)                                                    # compares its hash
    return src


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def check_job(records, manifest, seed, draws, fixed):
    """Problems of one stream seed: (cells not usable or missing, everything else that is wrong, scores finite in no record)."""
    want = {(c, m) for c in CONDITIONS for m in ADAPTERS}
    seen, bad, alive = set(), [], set()
    for r in records:
        key = (r.get("condition"), r.get("method"))
        name = "|".join(map(str, key))
        if key in seen:
            bad.append(f"{name}: present twice")
        seen.add(key)
        if key not in want:
            bad.append(f"{name}: not planned")
            continue
        absent = [k for k in ("B", "a0", "a_adapted", "Z", "Z_names", "draw_sha", "scores", "device", "checkpoint", "stream_seed", "seed", "benchmark") if k not in r]
        if absent:
            bad.append(f"{name}: field absent: {', '.join(absent)}")
            continue
        acc = [r["a0"], r["a_adapted"], r["B"]]
        if (r["benchmark"], r["checkpoint"], r["stream_seed"], r["seed"]) != ("cifar10c", "original", seed, seed):
            bad.append(f"{name}: wrong benchmark, checkpoint or stream seed")
        if r["device"] != "cuda":
            bad.append(f"{name}: not computed on an NVIDIA GPU")
        if draws[str(seed)].get(r["condition"]) != r["draw_sha"]:
            bad.append(f"{name}: wrong stream")
        if r["Z_names"] != K.Z_NAMES or len(r["Z"]) != len(K.Z_NAMES):
            bad.append(f"{name}: wrong features")
        if not all(map(K.finite, acc)):
            bad.append(f"{name}: benefit or accuracy not finite")
        elif not all(0 <= a <= 1 and abs(a - round(AR.EVAL_IMAGES * a) / AR.EVAL_IMAGES) <= 1e-6 for a in acc[:2]) or abs(acc[2] - (acc[1] - acc[0])) >= 1e-9:
            bad.append(f"{name}: accuracies are not whole numbers of the 2,000 images, or B is not their difference")
        lost = [f"{m}.{k}" for m in ("f0", "fa") for k in PUB.KEYS if not is_number((r["scores"].get(m) or {}).get(k))]
        if lost:
            bad.append(f"{name}: score absent: {', '.join(lost)}")
        alive |= {f"{m}.{k}" for m in ("f0", "fa") for k in PUB.KEYS if f"{m}.{k}" not in lost and math.isfinite(r["scores"][m][k])}
    got = (manifest or {}).get("fixed", {})
    if records:
        bad += [f"manifest.json: {k} is not that of the bundle" for k, v in fixed.items() if got.get(k) != v]
    never = [f"{m}.{k}" for m in ("f0", "fa") for k in PUB.KEYS if f"{m}.{k}" not in alive] if records else []
    return len(want - seen), bad, never


def load(path, allow_incomplete=False, invented=False):
    """All records of the complete stream seeds, after all checks."""
    draws, fixed = bundle_reference()
    src = open_results(path)
    if src.invented != invented:
        sys.exit("refused: the results are marked as invented data; use --invented for a rehearsal" if src.invented else
                 "refused: --invented takes results marked as invented only")
    records, manifests, missing, bad, never = [], {}, {}, [], {}
    for s in SEEDS:
        rec = AR.read_block(src, "M0", s, invented)
        manifests["M0", s] = src.json(AR.block_path("M0", s, "manifest.json"))
        n, b, v = check_job(rec, manifests["M0", s], s, draws, fixed)
        missing[s], never[s] = n, v
        bad += [f"stream seed {s}: {x}" for x in b]
        if n == 0:
            records += rec
        if rec and not invented and not (manifests["M0", s] or {}).get("sessions"):
            bad.append(f"stream seed {s}: manifest.json: no session")
    # the launcher also packs the few test cells of its own checks (self_test/, timing_test/); they are never analysed
    others = [n for n in src.names if n.startswith("records/") and n.endswith("cells.jsonl") and n not in {AR.block_path("M0", s) for s in SEEDS}]
    bad += [f"{n}: a record file that was not planned" for n in others]
    if bad:
        sys.exit(f"refused: {len(bad)} problem(s) in the records. The first ones:\n  " + "\n  ".join(bad[:10]))
    found = N_JOB * len(SEEDS) - sum(missing.values())
    text = [f"stream seed {s}: {n} of {N_JOB} cells missing" for s, n in missing.items() if n]
    text += [f"stream seed {s}: finite in no record: {', '.join(v)}" for s, v in never.items() if v and not missing[s]]
    if src.manifest and src.manifest.get("status") != "COMPLETE":
        text.append(f"MANIFEST.json says {src.manifest.get('status')}")
    if src.manifest and src.manifest.get("records") != found:
        text.append(f"MANIFEST.json counts {src.manifest.get('records')} records, {found} were found")
    if text and not allow_incomplete:
        sys.exit(f"refused: the run is INCOMPLETE ({found} of {N_JOB * len(SEEDS)} cells).\n  " + "\n  ".join(text)
                 + "\nNothing was analysed. --allow-incomplete analyses the complete stream seeds and marks the outputs.")
    seeds = [s for s in SEEDS if not missing[s]]
    if not seeds:
        sys.exit("refused: no stream seed has all 1,296 cells")
    hardware = {}
    for r in records:
        e = f"{r.get('device_name')}, torch {r.get('torch')}"
        hardware[e] = hardware.get(e, 0) + 1
    info = dict(status="INCOMPLETE" if text else "COMPLETE", notes=text, cells_found=found, cells_planned=N_JOB * len(SEEDS), stream_seeds=seeds, invented=invented,
                results_sha256=AR.sha256_file(path) if src.zip else None, files_verified_against_manifest=len(src.sums), hardware=hardware,
                bad_cells=AR.bad_cells({"M0": records}), sessions_without_a_passed_gradient_check=AR.gate_reports(src, manifests)["sessions_without_a_passed_gradient_check"],
                bundle_check_against_saved=(src.json("reports/check_against_saved.json") or {}).get("verdict"))
    return records, info


# ================================================================ the rules of PLAN.md, section 4
def difference(d, records_by_id, key):
    """D_s = s(fa) - s(f0) in the order of the panel; NaN where it is not finite."""
    s = [records_by_id[i]["scores"] for i in d["ids"].tolist()]
    with np.errstate(invalid="ignore"):
        D = np.array([x["fa"][key] for x in s], float) - np.array([x["f0"][key] for x in s], float)
    return np.where(np.isfinite(D), D, np.nan)


def native(D):
    """Rule 1: ADAPT if D > 0. NaN compares as false, so it is FREEZE."""
    with np.errstate(invalid="ignore"):
        return D > 0


def threshold(D, B):
    """The smallest tau, among the values of D on the calibration cells, for which at most 10% of the cells with D >= tau
    have B < 0. drift_tau accepts small values, so it is given -D. inf = no such value: never adapt."""
    ok = np.isfinite(D)
    return -float(R4.drift_tau(-D[ok], B[ok]))


def calibrated(D, B, folds):
    """Rule 2: ADAPT if D >= tau. folds = [(scored cells, calibration cells)]."""
    adapt, scored, taus = np.zeros(len(D), bool), np.zeros(len(D), int), []
    for te, dv in folds:
        assert not (te & dv).any()
        tau = threshold(D[dv], B[dv])
        taus.append(tau)
        with np.errstate(invalid="ignore"):
            adapt[te] = np.isfinite(D[te]) & (D[te] >= tau)
        scored += te
    assert (scored == 1).all(), "every cell is scored once"
    return adapt, taus


def type_folds(d):
    return [(d["type"] == t, d["type"] != t) for t in sorted(set(d["type"].tolist()))]


def kga_folds(d, stored):
    """The score folds of the cross-fit and their complements within the stream seed, checked against the hashes that the
    cross-fit reports. A cell with a feature that is not finite is in no KGA fold: it calibrates nothing and is scored by
    fold (position modulo 5)."""
    out, stored = [], list(stored)
    for s in sorted(set(d["seed"].tolist())):
        fin, odd = np.flatnonzero((d["seed"] == s) & d["finite"]), np.flatnonzero((d["seed"] == s) & ~d["finite"])
        order = fin[AR._stable_order(d["ids"][fin].tolist(), salt="score-fold", random_state=0)]
        for j in range(5):
            te, dv = np.zeros(len(d["B"]), bool), np.zeros(len(d["B"]), bool)
            te[order[j::5]] = True
            text = json.dumps(sorted(d["ids"][te].tolist()), sort_keys=True, separators=(",", ":"))
            if hashlib.sha256(text.encode()).hexdigest() != stored.pop(0):
                raise RuntimeError("the folds are not those of the cross-fit")
            dv[fin] = True
            dv[te] = False
            te[odd[j::5]] = True
            out.append((te, dv))
    assert not stored
    return out


def judge(d, adapt, kga_regret, seed):
    k = AR.benefit_images(d)
    reg = AR.regret(k, adapt)
    total = int(reg.sum())
    iv = AR.gap_interval(d, reg - kga_regret, seed)
    return dict(regret_pp=AR.points(total, len(k)), regret_images=total, adapt=int(adapt.sum()), freeze=int((~adapt).sum()),
                wrong_adapt=int((adapt & (k <= 0)).sum()), minus_kga=interval(iv))


def interval(iv):
    """Rule minus KGA. Resolved, as in the paper: the bootstrap interval and the t interval over the types both exclude zero."""
    resolved = bool(iv["resolved"] and iv["t_interval_agrees"])
    lo, _ = iv["bootstrap95_pp"]
    return dict(pp=iv["mean_of_type_means_pp"], bootstrap95_pp=iv["bootstrap95_pp"], t95_pp=iv["t95_pp"], bootstrap_seed=iv["bootstrap_seed"],
                bootstrap_excludes_zero=bool(iv["resolved"]), resolved=resolved, by_type_pp=iv["by_type_pp"],
                verdict="not resolved" if not resolved else "KGA has lower regret" if lo > 0 else "KGA has higher regret")


def analyse_adapter(records, adapter, seeds, pool):
    d = AR.panel(records, adapter, seeds)
    n = len(d["B"])
    p, r, hashes = np.full(n, np.nan), np.full(n, np.nan), []
    jobs, where = [], []
    for s in seeds:                                                    # the gate, refitted as in the replication analysis
        i = np.flatnonzero(d["finite"] & (d["seed"] == s))
        jobs.append(("job_primary", {k: d[k][i] for k in ("Z", "B", "ids")}, 0))
        where.append(i)
    for i, (a, b, h) in zip(where, pool.map(jobs), strict=True):
        p[i], r[i] = a, b
        hashes += h
    m = AR.measure(d, p, r, adapter)
    k, act = AR.benefit_images(d), AR.actions(p, r)
    kga_regret = AR.regret(k, act == "ADAPT")
    with np.errstate(invalid="ignore"):
        point = np.isfinite(p) & np.isfinite(r) & (p > 0)
    seed = AR.BOOT_SEED[adapter]
    base = dict(
        kga=dict(regret_pp=m["regret_pp"]["kga"], regret_images=m["regret_images"]["kga"], adapt=m["adapt"], freeze=m["freeze"], abstain=m["abstain"], wrong_adapt=m["false_adapt"]),
        point_rule=judge(d, point, kga_regret, seed), always_adapt=judge(d, np.ones(n, bool), kga_regret, seed), always_freeze=judge(d, np.zeros(n, bool), kga_regret, seed))
    assert base["always_adapt"]["minus_kga"]["bootstrap95_pp"] == m["intervals"]["always_adapt"]["bootstrap95_pp"]
    assert all(base[c]["regret_images"] == m["regret_images"][c] for c in base)
    by_id = {f"{adapter}|seed={q['stream_seed']}|condition={q['condition']}": q for q in records if q["method"] == adapter}
    folds = dict(calibrated_type_left_out=type_folds(d), calibrated_kga_folds=kga_folds(d, hashes))
    whole = k / AR.EVAL_IMAGES
    est = {}
    for key in PRIMARY + SECONDARY:
        D = difference(d, by_id, key)
        e = dict(primary=key in PRIMARY, cells_not_finite=int(np.isnan(D).sum()), cells_with_equal_scores=int((D == 0).sum()), native=judge(d, native(D), kga_regret, seed))
        for scheme, f in folds.items():
            adapt, taus = calibrated(D, d["B"], f)
            other, _ = calibrated(D, whole, f)
            e[scheme] = dict(judge(d, adapt, kga_regret, seed), thresholds=[t if math.isfinite(t) else None for t in taus],
                             folds_without_a_threshold=sum(not math.isfinite(t) for t in taus), decisions_changed_if_B_in_whole_images=int((adapt != other).sum()))
        est[key] = e
    return dict(cells=n, cells_B_not_positive=m["cells_B_not_positive"], cells_feature_not_finite=int((~d["finite"]).sum()),
                kga_inclusion_pct=m["inclusion_pct"], intervals_with_the_seeds_of_the_main_panel=m["intervals"], baselines=base, estimators=est)


def count(R, keys, rule):
    """Over the pairs of estimator and adapter: how many have lower or higher regret than KGA, and how many are resolved."""
    v = [R["adapters"][a]["estimators"][k][rule]["minus_kga"] for a in ADAPTERS for k in keys]
    img = [R["adapters"][a]["estimators"][k][rule]["regret_images"] - R["adapters"][a]["baselines"]["kga"]["regret_images"] for a in ADAPTERS for k in keys]
    return dict(pairs=len(v), kga_lower=sum(x > 0 for x in img), kga_higher=sum(x < 0 for x in img), equal=sum(x == 0 for x in img),
                kga_lower_resolved=sum(x["verdict"] == "KGA has lower regret" for x in v), kga_higher_resolved=sum(x["verdict"] == "KGA has higher regret" for x in v))


def agreement(records, reference):
    """Agreement of a0, a_adapted and Z with other records of the same cells, by adapter and stream seed."""
    q = AR.compare_cells(records, reference)
    q.pop("by_environment")
    return q


def analyse(records, info, workers, replication=REPLICATION):
    with AR.Pool(workers) as pool:
        R = dict(info, adapters={a: analyse_adapter(records, a, info["stream_seeds"], pool) for a in ADAPTERS})
    R["summary"] = {group: {rule: count(R, keys, rule) for rule in RULES} for group, keys in (("primary", PRIMARY), ("secondary", SECONDARY))}
    R["agreement"] = dict(original_records=agreement(records, AR.load_saved()))
    if replication and Path(replication).exists():
        src = AR.Source(replication)
        ref = [r for s in SEEDS for r in AR.read_block(src, "M0", s, False)]
        if len(ref) == N_JOB * len(SEEDS):
            R["agreement"]["replication_run"] = dict(agreement(records, ref), results_sha256=AR.sha256_file(replication))
    R.update(primary=PRIMARY, secondary=SECONDARY, versions=AR.versions(), code_sha256=dict(AR.repository_files(), **{Path(__file__).resolve().relative_to(AR.REPO).as_posix(): AR.sha256_file(__file__)}),
             bootstrap=dict(replicates=AR.N_BOOT, seeds=AR.BOOT_SEED, unit="corruption type"), units="regret and differences in percentage points, summed in whole images of 2,000")
    return R


# ================================================================ output
def f3(x, sign=False):
    return f"{x:+.3f}" if sign else f"{x:.3f}"


def mark(R):
    return (["INVENTED DATA, NOT EVIDENCE"] if R["invented"] else []) + ([f"INCOMPLETE RUN, stream seeds {R['stream_seeds']} only"] if R["status"] != "COMPLETE" else [])


def rows_of(R, keys, with_base):
    """(label for LaTeX, label for text, rule, function adapter -> result, first row of its group)."""
    if with_base:
        for b, name in BASE.items():
            yield name, name, "", lambda a, b=b: R["adapters"][a]["baselines"][b], b == "kga"
    for k in keys:
        for rule, words in RULES.items():
            yield label(k), plain(k), words, lambda a, k=k, rule=rule: R["adapters"][a]["estimators"][k][rule], rule == "native"


def tables(R):
    out = {}
    for name, keys, base in (("primary", PRIMARY, True), ("other_forms", SECONDARY, True)):
        for kind in ("regret", "gaps"):
            step = 2 if kind == "regret" else 1
            width = 2 + 3 * step
            L = [r"\begin{tabular}{@{}ll" + ("rr" if kind == "regret" else "r") * 3 + "@{}}", r"\toprule"]
            L += [rf"\multicolumn{{{width}}}{{l}}{{\textbf{{{t}}}}} \\" for t in mark(R)]
            if kind == "regret":
                L += [" & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{NAME[a]}}}" for a in ADAPTERS) + r" \\",
                      r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}", "Estimator & Rule" + r" & Regret & ADAPT / wrong" * 3 + r" \\"]
            else:
                L += ["Estimator & Rule & " + " & ".join(NAME[a] for a in ADAPTERS) + r" \\"]
            for i, (tex, _, rule, get, first) in enumerate(q for q in rows_of(R, keys, base) if not (kind == "gaps" and q[0] == "KGA")):
                if i == 0 or (first and rule):
                    L.append(r"\midrule")
                cells = []
                for a in ADAPTERS:
                    x = get(a)
                    if kind == "regret":
                        cells += [f3(x["regret_pp"]), f"{x['adapt']:,} / {x['wrong_adapt']:,}"]
                    else:
                        g = x["minus_kga"]
                        star = r"$^{\dagger}$" if g["bootstrap_excludes_zero"] and not g["resolved"] else ""
                        cells.append(f"${f3(g['pp'], True)}$ [${f3(g['bootstrap95_pp'][0], True)}$, ${f3(g['bootstrap95_pp'][1], True)}$]{star}")
                L.append(f"{tex if first or not rule else ''} & {SHORT[rule]} & " + " & ".join(cells) + r" \\")
            out[f"tab_{name}_{kind}.tex"] = "\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n"
    return out


CAPTION_REGRET = ("Published label-free accuracy estimators as adaptation rules on the main CIFAR-10-C panel{what}. Regret in percentage points against the per-cell oracle; "
                  "number of ADAPT decisions and of wrong ones (benefit at or below zero), of {cells:,} cells per adapter. All rows, KGA included, use the records of the same run. "
                  "KGA keeps the frozen model when it abstains. Threshold calibrated on (a) the other corruption types, (b) the folds of KGA, in which the scored type is present. The AETTA estimate favours the adapted model in this use; the native rule for the nuclear norm is our heuristic.")
CAPTION_GAPS = ("Regret of each rule minus the regret of KGA, in percentage points, with the 95\\% percentile bootstrap interval over the six corruption types{what}. Positive values favour KGA. Threshold calibrated on (a) the other corruption types, (b) the folds of KGA, in which the scored type is present. "
                "A dagger marks a bootstrap interval that excludes zero while the $t$ interval over the types does not; such a difference is not called resolved. The intervals are pointwise and not adjusted.")


def span(R, keys, rule, a, field):
    v = [(R["adapters"][a]["estimators"][k][rule][field], k) for k in keys]
    return min(v, key=lambda x: x[0]), max(v, key=lambda x: x[0])


def number(n, noun="pair"):
    return f"{n} {noun}{'' if n == 1 else 's'}"


def sentences(R):
    """The sentences for the paper. The wording is the same whatever the outcome; only the numbers come from the data."""
    A, S = R["adapters"], R["summary"]["primary"]
    listed = lambda f: ", ".join(f"{f(a)} ({NAME[a]})" for a in ADAPTERS)  # noqa: E731
    cells = sum(A[a]["cells"] for a in ADAPTERS)
    out = [f"All rules were evaluated on the same {cells:,} recomputed cells, and KGA was refitted on them. The seven estimators are six methods, ATC being used with two scores.",
           f"On these cells KGA has a regret of {listed(lambda a: f3(A[a]['baselines']['kga']['regret_pp']))} percentage points, with "
           f"{listed(lambda a: A[a]['baselines']['kga']['wrong_adapt'])} wrong ADAPT decisions; the point rule has a regret of {listed(lambda a: f3(A[a]['baselines']['point_rule']['regret_pp']))}, "
           f"with {listed(lambda a: A[a]['baselines']['point_rule']['wrong_adapt'])} wrong ones."]
    intro = {"native": "Under the native rule, which uses no labelled shifted data,",
             "calibrated_type_left_out": "With a threshold calibrated on labelled cells of the other five corruption types, a harder test than the one KGA faces here,",
             "calibrated_kga_folds": "With a threshold calibrated in the folds of KGA, so that the scored type is present in calibration,"}
    for rule in RULES:
        c = S[rule]
        def part(a, rule=rule):
            (lo, kl), (hi, kh) = span(R, PRIMARY, rule, a, "regret_pp")
            return f"{f3(lo)} ({label(kl)}) to {f3(hi)} ({label(kh)}) for {NAME[a]}"
        wrong = lambda a, rule=rule: "{} to {}".format(*(x[0] for x in span(R, PRIMARY, rule, a, "wrong_adapt")))  # noqa: E731
        out.append(f"{intro[rule]} the regret of the seven estimators ranges from " + "; ".join(part(a) for a in ADAPTERS) + f", and the number of wrong ADAPT decisions is {listed(wrong)}. "
                   f"Of the {c['pairs']} pairs of estimator and adapter, KGA has the lower regret in {c['kga_lower']} (resolved in {c['kga_lower_resolved']}) and the higher regret in "
                   f"{c['kga_higher']} (resolved in {c['kga_higher_resolved']})" + (f"; {number(c['equal'])} tied." if c["equal"] else "."))
    odd = {k: sum(A[a]["estimators"][k]["cells_not_finite"] for a in ADAPTERS) for k in PRIMARY}
    out.append("No estimate of a primary form was missing." if not any(odd.values()) else
               "A cell without a finite estimate is decided FREEZE; this concerns " + ", ".join(f"{n} cells for {label(k)}" for k, n in odd.items() if n) + ".")
    out.append("The AETTA estimate favours the adapted model in this use, because the two models normalize differently under dropout, and the native rule for the nuclear norm is our heuristic. "
               "The comparison covers one architecture, one source checkpoint and one benchmark, contains no natural shift, and uses our implementations of the published definitions.")
    t = [S[r] for r in RULES]
    main = (f"Against seven published label-free accuracy estimators used as adaptation rules on the CIFAR-10-C panel, KGA has the lower regret in {t[0]['kga_lower']} of {t[0]['pairs']} "
            f"estimator--adapter pairs under the native rule, which uses no labelled shifted data ({t[0]['kga_lower_resolved']} resolved, {t[0]['kga_higher_resolved']} resolved against KGA), in {t[1]['kga_lower']} with a threshold "
            f"calibrated on other corruption types ({t[1]['kga_lower_resolved']} and {t[1]['kga_higher_resolved']}), and in {t[2]['kga_lower']} with a threshold calibrated in KGA's own folds "
            f"({t[2]['kga_lower_resolved']} and {t[2]['kga_higher_resolved']}) (Supplementary Section~\\ref{{sec:pubbase}}).")
    return main, out


def paragraph(R):
    main, supp = sentences(R)
    head = [f"% {t}" for t in mark(R)] + ["% Written by analyze_baselines.py; all numbers are in analysis.json. Check the wording against the tables before use."]
    what = "" if R["status"] == "COMPLETE" else f" (incomplete run: {len(R['stream_seeds'])} of 5 stream seeds)"
    n = R["adapters"]["tent"]["cells"]
    return "\n".join(head + ["", "% --- main text, one sentence", rf"\rev{{{main}}}", "", "% --- supplement, section sec:pubbase", rf"\rev{{{' '.join(supp)}}}", "",
                             "% --- captions", "% tab_primary_regret:", "% " + CAPTION_REGRET.format(what=what, cells=n), "% tab_primary_gaps:", "% " + CAPTION_GAPS.format(what=what),
                             "% tab_other_forms_regret, tab_other_forms_gaps: the same, for the forms that are not primary (sensitivity check).", ""])


def results_markdown(R):
    A, L = R["adapters"], ["# Comparison with published label-free accuracy estimators", ""]
    L += [f"**{t}**\n" for t in mark(R)]
    L += [f"Status: {R['status']}. {R['cells_found']:,} of {R['cells_planned']:,} cells found; stream seeds analysed: {R['stream_seeds']}. "
          + (f"{R['files_verified_against_manifest']} files agree with MANIFEST.json." if R["files_verified_against_manifest"] else "No MANIFEST.json: the files could not be verified."), ""]
    L += [f"- {t}" for t in R["notes"]] + [f"- {k}: {v:,} cells" for k, v in sorted(R["hardware"].items())]
    b = R["bad_cells"]
    L += [f"- Cells with a feature that is not finite: {len(b['not_finite'])}. Conditions in which a0 differs between adapters: {b['conditions_where_a0_differs_between_adapters']}. "
          f"Sessions without a passed gradient check: {len(R['sessions_without_a_passed_gradient_check'])}. Last check of the bundle against the original study: {R['bundle_check_against_saved']}.", ""]
    L += ["Rules: PLAN.md, section 4. Regret in percentage points against the per-cell oracle. Wrong = ADAPT with benefit at or below zero. Difference = rule minus KGA; positive favours KGA; "
          "95% percentile bootstrap over the corruption types, pointwise, not adjusted. A difference is resolved if the t interval over the types excludes zero too.", ""]
    for title, keys, base in (("Primary forms", PRIMARY, True), ("Other forms (sensitivity check)", SECONDARY, False)):
        L += [f"## {title}", ""]
        for a in ADAPTERS:
            k = A[a]["baselines"]["kga"]
            L += [f"### {NAME[a]} ({A[a]['cells']:,} cells, benefit at or below zero in {A[a]['cells_B_not_positive']:,})", "", "| Estimator | Rule | Regret | ADAPT | FREEZE | Wrong ADAPT | Difference to KGA | 95% bootstrap | 95% t | Reading |",
                  "|---|---|---:|---:|---:|---:|---:|---|---|---|"]
            for _, name, rule, get, _ in rows_of(R, keys, base):
                x = get(a)
                row = f"| {name} | {rule} | {f3(x['regret_pp'])} | {x['adapt']:,} | {x['freeze']:,}" + (f" (and {k['abstain']:,} ABSTAIN)" if name == "KGA" else "") + f" | {x['wrong_adapt']:,} | "
                g = x.get("minus_kga")
                ci = lambda v: f"[{f3(v[0], True)}, {f3(v[1], True)}]"  # noqa: E731
                L.append(row + ("- | - | - | - |" if g is None else f"{f3(g['pp'], True)} | {ci(g['bootstrap95_pp'])} | {ci(g['t95_pp'])} | {g['verdict']} |"))
            L.append("")
    L += ["AETTA rows: the estimate favours the adapted model in this use (PLAN.md, section 6). Nuclear norm: the native rule is our heuristic. KGA itself is calibrated with the scored type present, as in scheme (b); leaving the type out, scheme (a), is the harder test.", "",
          "## Counts over estimator-adapter pairs", "", "| Forms | Rule | Pairs | KGA lower regret (resolved) | KGA higher regret (resolved) | Equal |", "|---|---|---:|---:|---:|---:|"]
    for g, by in R["summary"].items():
        L += [f"| {g} | {RULES[r]} | {c['pairs']} | {c['kga_lower']} ({c['kga_lower_resolved']}) | {c['kga_higher']} ({c['kga_higher_resolved']}) | {c['equal']} |" for r, c in by.items()]
    L += ["", "## Cells without a finite estimate (FREEZE), and folds without a threshold (never ADAPT)", "", "| Adapter | Estimator | Not finite | Equal scores | Folds without threshold, type left out (of 6) | same, KGA folds | Decisions changed if B is taken in whole images |", "|---|---|---:|---:|---:|---:|---:|"]
    for a in ADAPTERS:
        for k, e in A[a]["estimators"].items():
            x, y = e["calibrated_type_left_out"], e["calibrated_kga_folds"]
            L.append(f"| {NAME[a]} | {plain(k)} | {e['cells_not_finite']} | {e['cells_with_equal_scores']} | {x['folds_without_a_threshold']} | {y['folds_without_a_threshold']} (of {len(y['thresholds'])}) | "
                     f"{x['decisions_changed_if_B_in_whole_images']} / {y['decisions_changed_if_B_in_whole_images']} |")
    for name, title in (("original_records", "saved records of the original study"), ("replication_run", "records of the replication run, same checkpoint")):
        q = R["agreement"].get(name)
        L += ["", f"## Agreement with the {title}", ""]
        if q is None:
            L.append("Not available.")
            continue
        L += ["| Adapter | Stream seed | Cells | Same a0 | Same B | Mean abs. difference of B (pp) | Largest | Sign changes | Largest difference of a feature (without update norm) | of the update norm |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for a, by in q["by_adapter_and_seed"].items():
            for s, x in by.items():
                z = [v for n, v in x["largest_difference_of_each_feature"].items() if n != "update_norm" and v is not None]
                norm = x["largest_difference_update_norm"]
                old = "*" if name == "original_records" and x["made_under_the_defect"] else ""
                L.append(f"| {NAME[a]} | {s}{old} | {x['cells']} | {100 * x['share_same_accuracy_before_adaptation']:.1f}% | {100 * x['share_identical_B']:.1f}% | {x['abs_difference_in_points']['mean']:.3f} | "
                         f"{x['abs_difference_in_points']['largest']:.3f} | {x['sign_changes']} | {max(z, default=math.nan):.2g} | {math.nan if norm is None else norm:.2g} |")
        if name == "original_records":
            L += ["", "\\* The saved records of these cells were made with a software version that computes one gradient wrongly; differences are expected."]
    return "\n".join(L) + "\n"


def write(out, R):
    texts = {"analysis.json": json.dumps(AR.clean(R), indent=1, sort_keys=True, allow_nan=False) + "\n", "RESULTS.md": results_markdown(R), "paper_sentences.tex": paragraph(R)}
    texts.update({f"tables/{k}": v for k, v in tables(R).items()})
    for name, t in texts.items():
        AR.refuse_local_path(t, name)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    for name, t in texts.items():
        with open(out / name, "x") as f:
            f.write(t)
    return sorted(texts)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=2, choices=[0, 1, 2])
    p.add_argument("--allow-incomplete", action="store_true", help="analyse the complete stream seeds of an incomplete run; the outputs are marked")
    p.add_argument("--invented", action="store_true", help="rehearsal on results marked as invented; the outputs are marked")
    a = p.parse_args(argv)
    out = Path(a.out)
    if (out / "analysis.json").exists():
        sys.exit("refused: an analysis exists already in this folder; nothing is overwritten")
    AR.check_versions()
    records, info = load(a.results, a.allow_incomplete, a.invented)
    AR.say(f"{info['status']}: {info['cells_found']:,} of {info['cells_planned']:,} cells; analysing stream seeds {info['stream_seeds']}")
    AR.say("written: " + ", ".join(write(out, analyse(records, info, a.workers))))


if __name__ == "__main__":
    main()
