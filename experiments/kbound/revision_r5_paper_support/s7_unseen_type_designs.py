#!/usr/bin/env python3
"""S7 - three ways of computing KGA's radius when the scored corruption type is unseen.

STATUS. Retrospective. Added in revision, after the primary results were known AND after an
exploratory scratch computation of the same quantities (designs D1, D2, D3 on P1; D1, D2 and one
division of D3b on P2) had been seen. Nothing here is a prospective test. Everything is conditional on
ONE source checkpoint per benchmark: the five seeds are stream seeds, not trained models. This docstring
was written, and the design fixed, before this script was first run. Every candidate is reported.

QUESTION. The paper reports that KGA's interval under-covers when the scored corruption type is absent
from calibration (inclusion 50-61% against a nominal 90%). Does a radius taken from corruption types held
out of the fit restore inclusion on an unseen type, and what does it cost in regret?

PANELS (Tent, EATA and SAR in each; B = adapted - frozen accuracy; Z = 11 label-free features)
  P1  canonical CIFAR-10-C grid: 6 corruption types, 5 stream seeds x 432 conditions = 2,160 cells per
      candidate (results/reconciled_panels_v1/source/cifar10c).
  P2  15-type CIFAR-10-C grid: 15 types, 5 x 270 = 1,350 cells per candidate
      (results/win_hunt_v5/cifar10c_aggr), one harsher adapter setting (learning rate, steps and batch
      size are read from the run manifests into the results file). P2 was run as part of an exploratory
      campaign over several datasets in which results favourable to the method were being sought, at an
      operating point chosen by the project. The results file lists every folder of that campaign and the
      datasets its protocol names; the other datasets are NOT analysed here.

PREDICTOR. GradientBoostingRegressor(n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8,
random_state=0) on Z (setting "A" of revision_r1/e1_coverage_factorial.py; the default of kga/crossfit.py).
RADIUS. The ceil(0.9 (n+1))-th smallest of n absolute residuals (alpha = 0.10; kga exact_radius).
ACTION. ADAPT if prediction - radius > 0, FREEZE if prediction + radius < 0, else ABSTAIN (keeps frozen).

DESIGNS. Each is computed separately for every candidate and stream seed, then pooled over seeds.
  D1  random cells. P1: the stored canonical predictions, radii and actions (no refit). P2: the canonical
      kga.crossfit.controlled_grid_crossfit, called as scripts/reconcile_result_panels.py calls it. The
      scored corruption type IS represented in fitting and calibration.
  D2  type held out, radius from seen types. For scored type t all its cells are absent from fitting and
      calibration. The other types' cells are split by condition group (condition without the repeat tag):
      groups in SHA-256 order, the first ceil(30%) calibrate, the rest fit. The 30% share and the hash
      order are those of e1/e11; e1's per-seed variant splits by cell, the split here is by group.
      Reproduction check (P1 only): e1's own functions are called for its two held-out-type variants,
      "primary/family/A" (per seed; used by e11) and "shared/family/B" (five seeds pooled, groups
      50/25/25, 100 trees; the source of the published 50-61%), and compared with the stored results.
  D3  type held out, radius from held-out types (primary new design). For scored type t and every other
      type u: fit on all cells of types other than t and u, take absolute residuals on the cells of u; pool
      over u; the radius is their exact-rank quantile. The final predictor is fitted on all cells of types
      other than t. This is leave-one-type-out cross-validation. It does NOT carry the exact finite-sample
      guarantee of split conformal prediction: the residuals come from different models than the final
      one, cells within a type are dependent, and types are not established to be exchangeable.
  D3b disjoint type split (secondary). The types other than t are divided at random into fitting and
      calibration types (P1: 3 and 2; P2: 9 and 5); fit on the former, radius from the latter. 20 divisions
      k = 0..19; the division for (k, t) is drawn with numpy default_rng([20261227, k, index of t]) and is
      shared by candidates and seeds. Panel-level metrics are computed per division; mean, min, max shown.
      P1 has only 10 possible divisions per t, so some repeat for a given t.

METRICS. Regret = mean of max(B,0) - B*[ADAPT], in percentage points (pp). Counts of ADAPT / FREEZE /
ABSTAIN. False ADAPT = ADAPT with B <= 0. False FREEZE = FREEZE with B >= 0. Inclusion = share of scored
cells with |prediction - B| <= radius, pooled, and by scored type (min, max). Mean radius over cells.
Point rule = ADAPT iff prediction > 0, else FREEZE, with the design's own final predictor. It is KGA's
predictor without the interval, an ablation and not an outside method.

COMPARATORS, on the same cells
  always adapt; always freeze.
  Four external gates, imported from revision_r4_rule_comparison/rule_comparison.py: confidence sign gate,
  entropy sign gate, drift/KL gate (threshold from the OTHER types), ATC-style gate (isotonic map from the
  OTHER types). The last two use measured outcomes of the other types, all seeds.
  Tuned one-feature thresholds, for disclosure: confidence drop (pre_conf - post_conf), entropy_drop,
  marginal_KL, pbal_drop. ADAPT iff s*feature > threshold. For each scored type, s in {+1,-1} and the
  threshold (-inf, midpoints between consecutive distinct values, +inf) minimise regret over the cells of
  the OTHER types, all seeds; ties take s=+1 first, then the smallest threshold. These four features were
  chosen with knowledge of earlier results. The tuning pools five seeds; KGA uses one seed at a time.

PAIRED GAPS. Comparator regret - KGA regret, pp; positive favours KGA. For every comparator and the point
rule, under D1, D2, D3. Also comparator regret - point-rule regret (positive favours the point rule);
the D3 predictor is the main one, D1 and D2 are also saved. 95% percentile bootstrap, 10,000 replicates, seed
20261227, actions held fixed: (a) resampling whole corruption types (6 or 15); (b) resampling whole
conditions pooled over the five stream seeds (432 or 270 clusters of 5 cells); (c) saved only: condition
groups, which also keep repeats together. "Excludes zero" is strict. The number of types with a positive
gap (> 1e-12) is given. Intervals are pointwise, unadjusted for multiplicity, and with 6 types coarse.

OUTPUT. results/s7_unseen_type_designs.json and a printed table. No other file is written.
Run from anywhere: python3.11 s7_unseen_type_designs.py [--workers N]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import GradientBoostingRegressor  # noqa: E402

HERE = Path(__file__).resolve().parent
KB = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from kga.calibration_value import exact_radius, semantic_group  # noqa: E402
from kga.crossfit import _stable_order, controlled_grid_crossfit  # noqa: E402


def _module(path):
    """Import a repository script by path. Both scripts used here only define things when imported."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = m
    spec.loader.exec_module(m)
    return m


R4 = _module(KB / "revision_r4_rule_comparison/rule_comparison.py")
E1 = _module(KB / "revision_r1/e1_coverage_factorial.py")

ALPHA, SEED, N_BOOT, N_DIV, CAL_SHARE, TOL = 0.10, 20261227, 10_000, 20, 0.30, 1e-12
CANDS = ("tent", "eata", "sar")
N_CAL_TYPES = {"P1": 2, "P2": 5}
CAMPAIGN = KB / "results/win_hunt_v5"
P2_DIR = CAMPAIGN / "cifar10c_aggr"
PROTOCOL = ROOT / ("docs/research/kbound/archive/superseded_empirical_authorities_2026-09-02/tree/research_lock/"
                   "WIN_HUNT_v5_PROTOCOL_SHELL.yaml")
OUT = HERE / "results/s7_unseen_type_designs.json"
EXTERNAL = ["confidence_gate", "entropy_gate", "drift_kl_gate", "atc_style_gate"]
FIXED = ["always_adapt", "always_freeze"]
FEATURES = {  # name: (Z column(s), 0-based, how it is computed)
    "confidence_drop": ("pre_conf - post_conf; Z columns 1 and 4 (0-based)", lambda Z: Z[:, 1] - Z[:, 4]),
    "entropy_drop": ("entropy_drop; Z column 7 (0-based)", lambda Z: Z[:, 7]),
    "marginal_KL": ("marginal_KL; Z column 9 (0-based)", lambda Z: Z[:, 9]),
    "pbal_drop": ("pbal_drop; Z column 6 (0-based)", lambda Z: Z[:, 6]),
}


def load(panel, cand):
    if panel == "P1":
        d, _ = R4.load("cifar10c", cand, json.loads((R4.CANON / "canonical_panel_results.json").read_text()))
    else:
        recs = []
        for s in range(5):
            r = json.loads((P2_DIR / f"seed{s}/per_condition_cifar10c_{cand}_seed{s}.json").read_text())["records"]
            assert len(r) == 270 and all(q["Z_names"] == R4.NAMES and q["seed"] == s for q in r)
            recs += r
        d = dict(B=np.array([r["B"] for r in recs]), a0=np.array([r["a0"] for r in recs]),
                 aa=np.array([r["a_adapted"] for r in recs]), Z=np.array([r["Z"] for r in recs], float),
                 seed=np.array([r["seed"] for r in recs]), cond=np.array([r["condition"] for r in recs]),
                 ids=np.array([f"{cand}|seed={r['seed']}|condition={r['condition']}" for r in recs]))
        assert np.isfinite(d["Z"]).all() and np.abs(d["B"] - (d["aa"] - d["a0"])).max() < 1e-9
        d["type"] = np.array([c.split("|")[0] for c in d["cond"]])
    d["group"] = np.array([semantic_group(c) for c in d["cond"]])
    return d


def fit(Z, B):
    return GradientBoostingRegressor(**E1.GBRT["A"]).fit(Z, B)


def division(panel, k, types, t):
    others = [u for u in types if u != t]
    pick = np.random.default_rng([SEED, k, types.index(t)]).permutation(len(others))[:N_CAL_TYPES[panel]]
    return sorted(others[i] for i in pick)


def held_out(job):
    """All held-out-type fits for one panel, candidate, stream seed and scored type."""
    panel, cand, s, t = job
    d = load(panel, cand)
    Z, B, typ, grp = d["Z"], d["B"], d["type"], d["group"]
    types = sorted(set(typ.tolist()))
    te = np.flatnonzero((d["seed"] == s) & (typ == t))
    rest = np.flatnonzero((d["seed"] == s) & (typ != t))
    res = lambda m, i: np.abs(m.predict(Z[i]) - B[i])  # noqa: E731
    out = {}
    # D2
    groups = sorted(set(grp[rest].tolist()))
    order = [groups[i] for i in _stable_order(groups, salt=f"calibration-groups:{cand}|seed={s}|type={t}", random_state=0)]
    cal_groups = order[:int(np.ceil(CAL_SHARE * len(order)))]
    is_cal = np.isin(grp[rest], cal_groups)
    m = fit(Z[rest[~is_cal]], B[rest[~is_cal]])
    out["D2"] = (m.predict(Z[te]), exact_radius(res(m, rest[is_cal]), ALPHA), [int((~is_cal).sum()), int(is_cal.sum())])
    # D3
    pooled = []
    for u in types:
        if u != t:
            f, c = rest[typ[rest] != u], rest[typ[rest] == u]
            pooled.append(res(fit(Z[f], B[f]), c))
    pooled = np.concatenate(pooled)
    out["D3"] = (fit(Z[rest], B[rest]).predict(Z[te]), exact_radius(pooled, ALPHA), [len(rest), len(pooled)])
    # D3b
    for k in range(N_DIV):
        c = np.isin(typ[rest], division(panel, k, types, t))
        m = fit(Z[rest[~c]], B[rest[~c]])
        out[f"D3b:{k}"] = (m.predict(Z[te]), exact_radius(res(m, rest[c]), ALPHA), [int((~c).sum()), int(c.sum())])
    return job, te, out


def regret_cells(B, adapt):
    return np.maximum(B, 0) - B * adapt


def tuned_threshold(x, B):
    """Sign and threshold minimising regret of ADAPT iff s*x > threshold (see docstring for ties)."""
    best = None
    for s in (1, -1):
        v = s * x
        o = np.argsort(v, kind="stable")
        vs, cum = v[o], np.concatenate([[0.0], np.cumsum(B[o])])
        cut = np.flatnonzero(np.diff(vs) > 0) + 1  # number of rejected cells at each midpoint
        n_rej = np.concatenate([[0], cut, [len(v)]])
        thr = np.concatenate([[-np.inf], (vs[cut - 1] + vs[cut]) / 2, [np.inf]])
        r = np.round((np.maximum(B, 0).sum() - (cum[-1] - cum[n_rej])) / len(B), 12)
        i = int(np.argmin(r))
        if best is None or r[i] < best[0]:
            best = (float(r[i]), s, float(thr[i]))
    return best


def comparators(d):
    Z, B, typ = d["Z"], d["B"], d["type"]
    types = sorted(set(typ.tolist()))
    drift, atc, taus = R4.tuned_gates(d, [(typ == t, typ != t) for t in types])
    a = {"always_adapt": np.ones(len(B), bool), "always_freeze": np.zeros(len(B), bool),
         "confidence_gate": Z[:, R4.POST_CONF] > Z[:, R4.PRE_CONF], "entropy_gate": Z[:, R4.ENT_DROP] > 0,
         "drift_kl_gate": drift == "ADAPT", "atc_style_gate": atc == "ADAPT"}
    tuned = {}
    for name, (_, f) in FEATURES.items():
        x, act, tuned[name] = f(Z), np.zeros(len(B), bool), {}
        for t in types:
            _, s, thr = tuned_threshold(x[typ != t], B[typ != t])
            act[typ == t] = s * x[typ == t] > thr
            tuned[name][t] = dict(sign=s, threshold=thr if np.isfinite(thr) else str(thr))
        a[f"tuned_{name}"] = act
    return a, dict(drift_kl_tau=dict(zip(types, taus)), one_feature=tuned)


def rule_score(B, adapt):
    return dict(regret_pp=float(100 * regret_cells(B, adapt).mean()), adapt=int(adapt.sum()),
                false_adapt=int((adapt & (B <= 0)).sum()), false_freeze=int((~adapt & (B >= 0)).sum()))


def kga_score(d, p, r):
    B, typ = d["B"], d["type"]
    ad, fr, inc = p - r > 0, p + r < 0, np.abs(p - B) <= r
    by = {t: float(100 * inc[typ == t].mean()) for t in sorted(set(typ.tolist()))}
    return dict(regret_pp=float(100 * regret_cells(B, ad).mean()), adapt=int(ad.sum()), freeze=int(fr.sum()),
                abstain=int((~ad & ~fr).sum()), false_adapt=int((ad & (B <= 0)).sum()),
                false_freeze=int((fr & (B >= 0)).sum()), inclusion_pct=float(100 * inc.mean()),
                inclusion_type_min=min(by.values()), inclusion_type_max=max(by.values()), inclusion_by_type=by,
                mean_radius=float(r.mean()), point_rule=rule_score(B, p > 0))


def cluster_ci(diff, unit):
    u, i = np.unique(unit, return_inverse=True)
    s, n = np.bincount(i, diff), np.bincount(i)
    w = np.random.default_rng(SEED).integers(0, len(u), (N_BOOT, len(u)))
    lo, hi = np.percentile(s[w].sum(1) / n[w].sum(1), [2.5, 97.5])
    return dict(ci95=[float(lo), float(hi)], excludes_zero=bool(lo > 0 or hi < 0), n_units=len(u))


def gap(d, other, base):
    """regret(other) - regret(base) in pp."""
    diff = 100 * (regret_cells(d["B"], other) - regret_cells(d["B"], base))
    by = {t: float(diff[d["type"] == t].mean()) for t in sorted(set(d["type"].tolist()))}
    return dict(gap_pp=float(diff.mean()), types=cluster_ci(diff, d["type"]), conditions=cluster_ci(diff, d["cond"]),
                condition_groups=cluster_ci(diff, d["group"]), n_types_positive=sum(v > TOL for v in by.values()),
                n_types_negative=sum(v < -TOL for v in by.values()), n_types=len(by), by_type=by)


def verdict(gaps, names):
    return dict(lower_regret_than_each=all(gaps[n]["gap_pp"] > TOL for n in names),
                type_interval_above_zero=[n for n in names if gaps[n]["types"]["ci95"][0] > 0],
                condition_interval_above_zero=[n for n in names if gaps[n]["conditions"]["ci95"][0] > 0],
                type_interval_below_zero=[n for n in names if gaps[n]["types"]["ci95"][1] < 0],
                condition_interval_below_zero=[n for n in names if gaps[n]["conditions"]["ci95"][1] < 0])


def campaign():
    cfg = []
    for s in range(5):
        m = json.loads((P2_DIR / f"seed{s}/result_manifest.json").read_text())
        o = m["win_hunt_v5_override"]
        assert o["batch_regimes"] == ["small"] and o["aggressiveness"] == ["aggressive"]
        cfg.append(dict(learning_rate=o["adapt_lr"], steps=m["grid"]["aggressiveness"]["aggressive"]["steps"],
                        batch_size=m["grid"]["batch_regimes"]["small"], severities=m["grid"]["severities"],
                        compositions=m["grid"]["compositions"], repeats=m["grid"]["n_repeats"], finished=m["finished"]))
    assert all({**c, "finished": 0} == {**cfg[0], "finished": 0} for c in cfg)
    declared = None
    if PROTOCOL.exists():
        text = PROTOCOL.read_text()
        declared = " ".join(text.split("datasets: [", 1)[1].split("]", 1)[0].split()).split(", ")
    return dict(
        operating_point=cfg[0], finished_by_seed=[c["finished"] for c in cfg],
        folders_under_win_hunt_v5=sorted(p.name for p in CAMPAIGN.iterdir() if p.is_dir()),
        files_under_win_hunt_v5=sorted(p.name for p in CAMPAIGN.iterdir() if p.is_file() and not p.name.startswith(".")),
        sibling_campaign_folders=sorted(p.name for p in CAMPAIGN.parent.glob("win_hunt_v5_*") if p.is_dir()),
        datasets_named_by_protocol=declared, protocol_file=str(PROTOCOL.relative_to(ROOT)),
        note="exploratory campaign in which results favourable to the method were sought; only cifar10c_aggr is analysed here")


def reproduction(ex):
    stored = json.loads((E1.OUT / "e1_coverage_factorial.json").read_text())
    keys = ("inclusion", "mean_radius", "adapt", "freeze", "abstain", "regret")
    jobs = [(c, p, "family", g, 0) for c in CANDS for p, g in (("primary", "A"), ("shared", "B"))]
    out = []
    for j, r in zip(jobs, ex.map(E1.run, jobs)):
        q = next(x for x in stored["rows"] if (x["candidate"], x["pipeline"], x["holdout"], x["gbrt"], x["split_salt"]) == j)
        out.append(dict(candidate=j[0], variant=f"{j[1]}/family/{j[3]}", here={k: r[k] for k in keys}, stored={k: q[k] for k in keys}))
    return dict(stored_versions=stored["versions"], rows=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    t0, n_workers = time.time(), ap.parse_args().workers
    data = {(P, c): load(P, c) for P in ("P1", "P2") for c in CANDS}
    raw = {}
    with ProcessPoolExecutor(n_workers) as ex:
        repro = reproduction(ex)
        print(f"reproduction check done {time.time() - t0:.0f} s", flush=True)
        jobs = [(P, c, s, t) for (P, c), d in data.items() for s in range(5) for t in sorted(set(d["type"].tolist()))]
        for n, f in enumerate(as_completed([ex.submit(held_out, j) for j in jobs]), 1):
            (P, c, _, _), te, out = f.result()
            for name, (p, r, sizes) in out.items():
                a = raw.setdefault((P, c, name), dict(p=np.full(len(data[P, c]["B"]), np.nan), r=np.full(len(data[P, c]["B"]), np.nan), n=[]))
                a["p"][te], a["r"][te] = p, r
                a["n"].append(sizes)
            if n % 30 == 0:
                print(f"{n}/{len(jobs)} held-out-type jobs {time.time() - t0:.0f} s", flush=True)

    panels = {}
    for (P, c), d in data.items():
        B = d["B"]
        if P == "P2":
            d["p"], d["r"] = np.empty(len(B)), np.empty(len(B))
            for s in range(5):
                i = d["seed"] == s
                q = controlled_grid_crossfit(d["Z"][i], B[i], sample_ids=d["ids"][i].tolist(), alpha=ALPHA)
                assert q.protocol["status"] == "ok"
                d["p"][i], d["r"][i] = q.prediction, q.radius
        comp, fitted = comparators(d)
        designs, gaps, point_gaps, verdicts = {}, {}, {}, {}
        for D in ("D1", "D2", "D3"):
            p, r = (d["p"], d["r"]) if D == "D1" else (raw[P, c, D]["p"], raw[P, c, D]["r"])
            assert np.isfinite(p).all() and np.isfinite(r).all()
            designs[D] = kga_score(d, p, r)
            if D != "D1":
                nn = np.array(raw[P, c, D]["n"])
                designs[D]["n_fit_range"], designs[D]["n_residual_range"] = ([int(nn[:, j].min()), int(nn[:, j].max())] for j in (0, 1))
            gaps[D] = {k: gap(d, a, p - r > 0) for k, a in {**comp, "point_rule": p > 0}.items()}
            point_gaps[D] = {k: gap(d, a, p > 0) for k, a in comp.items()}
            tuned = [k for k in comp if k.startswith("tuned_")]
            verdicts[D] = {who: dict(fixed=verdict(g, FIXED), external=verdict(g, EXTERNAL), tuned_one_feature=verdict(g, tuned))
                           for who, g in (("kga", gaps[D]), ("point_rule", point_gaps[D]))}
        per = [kga_score(d, raw[P, c, f"D3b:{k}"]["p"], raw[P, c, f"D3b:{k}"]["r"]) for k in range(N_DIV)]
        flat = [{**{k: v for k, v in x.items() if not isinstance(v, dict)},
                 "point_rule_regret_pp": x["point_rule"]["regret_pp"], "point_rule_false_adapt": x["point_rule"]["false_adapt"]} for x in per]
        scores = {k: rule_score(B, a) for k, a in comp.items()}
        designs["D3b"] = dict(n_divisions=N_DIV, summary={k: dict(mean=float(np.mean([x[k] for x in flat])), min=float(min(x[k] for x in flat)),
                                                                  max=float(max(x[k] for x in flat))) for k in flat[0]},
                              n_divisions_regret_below={k: sum(x["regret_pp"] < scores[k]["regret_pp"] - 1e-10 for x in flat) for k in scores},
                              per_division=flat)
        panels[f"{P}/{c}"] = dict(n_cells=len(B), n_types=len(set(d["type"].tolist())), n_nonbeneficial=int((B <= 0).sum()), designs=designs,
                                  comparators=scores, fitted=fitted, gap_comparator_minus_kga=gaps, gap_comparator_minus_point_rule=point_gaps, verdicts=verdicts)

    r4 = json.loads((KB / "revision_r4_rule_comparison/rule_comparison.json").read_text())["panels"]
    names = dict(zip(FIXED + EXTERNAL, ["Always Adapt", "Always Freeze", *R4.EXTERNAL]))
    r4_diff = max(abs(100 * r4[f"cifar10c/{c}"]["rules"][v]["regret"] - panels[f"P1/{c}"]["comparators"][k]["regret_pp"]) for c in CANDS for k, v in names.items())
    result = dict(
        analysis="s7_unseen_type_designs",
        status="retrospective; added in revision after the primary results and an exploratory computation of the same quantities were known; one source checkpoint",
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__,
                         system=platform.system(), machine=platform.machine()),
        config=dict(alpha=ALPHA, gbrt=E1.GBRT["A"], calibration_share_D2=CAL_SHARE, n_calibration_types_D3b=N_CAL_TYPES, n_divisions_D3b=N_DIV,
                    n_boot=N_BOOT, seed=SEED, one_feature_columns={k: v[0] for k, v in FEATURES.items()}),
        P2_provenance=campaign(), reproduction_check_P1=repro,
        max_abs_difference_from_r4_rule_regrets_pp=r4_diff, panels=panels)
    OUT.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    show(result)
    print(f"\nrun time {time.time() - t0:.0f} s")


def show(o):
    print("\nP2:", json.dumps(o["P2_provenance"]))
    print(f"max |regret - r4 stored| for fixed policies and external gates on P1: {o['max_abs_difference_from_r4_rule_regrets_pp']:.2e} pp")
    for r in o["reproduction_check_P1"]["rows"]:
        h, s = r["here"], r["stored"]
        print(f"check {r['candidate']:4} {r['variant']:16} inclusion here {100 * h['inclusion']:.2f} stored {100 * s['inclusion']:.2f} | "
              f"A/F/U {h['adapt']}/{h['freeze']}/{h['abstain']} vs {s['adapt']}/{s['freeze']}/{s['abstain']} | regret pp {100 * h['regret']:.4f} vs {100 * s['regret']:.4f}")
    for name, q in o["panels"].items():
        print(f"\n## {name}: {q['n_cells']} cells, {q['n_types']} types, {q['n_nonbeneficial']} with B<=0")
        for D in ("D1", "D2", "D3"):
            x = q["designs"][D]
            print(f"  KGA {D:3} regret {x['regret_pp']:.3f} A/F/U {x['adapt']}/{x['freeze']}/{x['abstain']} fA {x['false_adapt']} fF {x['false_freeze']} "
                  f"incl {x['inclusion_pct']:.1f} [{x['inclusion_type_min']:.1f},{x['inclusion_type_max']:.1f}] radius {x['mean_radius']:.4f} | "
                  f"point regret {x['point_rule']['regret_pp']:.3f} fA {x['point_rule']['false_adapt']}")
        b = q["designs"]["D3b"]
        print("  KGA D3b " + "; ".join(f"{k} {v['mean']:.3f} [{v['min']:.3f},{v['max']:.3f}]" for k, v in b["summary"].items()))
        print("      divisions of 20 with KGA regret below: " + json.dumps(b["n_divisions_regret_below"]))
        for k, s in q["comparators"].items():
            print(f"  {k:22} regret {s['regret_pp']:7.3f} A {s['adapt']:4} fA {s['false_adapt']:4}")
        for who, G in (("KGA", q["gap_comparator_minus_kga"]), ("point rule", q["gap_comparator_minus_point_rule"])):
            for D in ("D1", "D2", "D3"):
                print(f"  gaps, comparator - {who}, {D} (types CI | conditions CI | types positive)")
                for k, g in G[D].items():
                    t, c = g["types"], g["conditions"]
                    print(f"    {k:22} {g['gap_pp']:+7.3f} [{t['ci95'][0]:+.3f},{t['ci95'][1]:+.3f}]{'*' if t['excludes_zero'] else ' '} | "
                          f"[{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}]{'*' if c['excludes_zero'] else ' '} | {g['n_types_positive']}/{g['n_types']} (neg {g['n_types_negative']})")


if __name__ == "__main__":
    main()
