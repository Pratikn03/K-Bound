"""Tests of analyze.py and pilot_choice.py on invented data. No record of the study is opened, no model is run.

    OMP_NUM_THREADS=2 python tests/test_analysis.py          (prints one line per test; about 200 s of processor time)
"""
import copy
import hashlib
import io
import json
import math
import random
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import analyze as A  # noqa: E402
import invent  # noqa: E402
import numpy as np  # noqa: E402
import pilot_choice as P  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.ensemble import GradientBoostingRegressor  # noqa: E402

gen = invent.gen
CTX = {}


def stops(f, *words):
    try:
        with redirect_stdout(io.StringIO()):
            f()
    except SystemExit as e:
        assert all(w in str(e) for w in words), f"stopped with another message: {e}"
        return True
    raise AssertionError(f"did not stop; expected: {words}")


def test_design_equals_the_runner():
    assert A.TYPES == gen.CONFIRMATORY and A.METHODS == gen.METHODS and A.POOL == gen.POOL
    assert A.MILD == (gen.MILD["steps"], gen.MILD["lr"])
    assert A.AGGRESSIVE == {v: (gen.AGGRESSIVE_STEPS, lr) for v, lr in gen.AGGRESSIVE_LR.items()}
    assert A.plan([0, 1]) == [gen.condition_name(*c) for c in gen.plan_conditions("confirmatory")] and len(A.plan([0, 1])) == 288
    runner = {(gen.condition_name(*c), v, m) for c in gen.plan_conditions("pilot") for v in (("shared",) if c[3] == "mild" else ("S1", "S2")) for m in gen.METHODS}
    assert set(P.expected()) == runner and len(runner) == 81
    return "types, candidates, learning rates, plan order (288) and pilot plan (81 cells) agree"


def test_limits_and_ranks():
    assert (A.least(15, 288), A.least(10, 288), A.least(15, 144), A.least(10, 144)) == (44, 29, 22, 15)
    assert (A.rank(80), A.rank(264), A.rank(66)) == (73, 239, 61)
    assert abs(stats.t.ppf(.975, 11) - 2.201) < 5e-4
    return "44/29 of 288, 22/15 of 144; ranks 73 of 80, 239 of 264, 61 of 66; t factor 2.201"


def test_dry_run():
    recs = invent.invented_records(non_finite=True)
    CTX["records"], tmp = recs, Path(CTX["tmp"])
    shuffled = recs[:]
    random.Random(1).shuffle(shuffled)
    invent.write(shuffled, tmp / "shuffled.jsonl")
    A.main(["--dry-run", "--records", str(tmp / "shuffled.jsonl"), "--out-dir", str(tmp / "out")])
    R = CTX["R"] = json.loads((tmp / "out/analysis.json").read_text())
    md = (tmp / "out/analysis.md").read_text()
    assert R["evidence"] is False and "NOT EVIDENCE" in R["status"] and "NOT EVIDENCE" in md
    assert not R["form_problems"]
    for m in A.METHODS:
        for g in A.GATES:
            G = R["candidates"][m]["gaps"][g]
            assert set(G["regret"]) == set(A.RULES) - {f"KGA_{g}"} and len(G["weighted_loss"]) == 2 and len(G["within_strength"]) == 2
    return "; ".join(f"{m}: {R['candidates'][m]['verdicts']['D2']['verdict']}" for m in A.METHODS) + " (invented)"


def test_order_of_the_file_does_not_matter():
    with redirect_stdout(io.StringIO()):
        out, pooled, _ = A.analyse(CTX["records"], A.plan([0, 1]))
    CTX["out"] = out
    assert json.loads(json.dumps(A.clean(out))) == CTX["R"]["candidates"] and json.loads(json.dumps(A.clean(pooled))) == CTX["R"]["pooled"]
    return "the plan-ordered and the shuffled file give identical results"


def plain(m):
    """Independent rebuild of the arrays, in plan order."""
    pos = {c: i for i, c in enumerate(A.plan([0, 1]))}
    r = sorted((r for r in CTX["records"] if r["method"] == m), key=lambda r: pos[r["condition"]])
    return r, np.array([(q["n10"] - q["n01"]) / 400 for q in r]), np.array([q["Z"] for q in r]), np.array([q["group"] for q in r])


def test_gates_recomputed_independently():
    gbr = lambda X, y: GradientBoostingRegressor(n_estimators=250, max_depth=2, learning_rate=.05, subsample=.8, random_state=0).fit(X, y)  # noqa: E731
    worst, ranks = 0.0, set()
    for m in ("tent", "sar"):
        r, B, Z, typ = plain(m)
        fin = np.isfinite(Z).all(1)
        q = CTX["out"][m]
        for t in ("embroidery", "sticker", "videogame"):
            rest = np.flatnonzero(fin & (typ != t))
            te = np.flatnonzero(fin & (typ == t))
            grp = np.array([x["condition"].rsplit("|", 1)[0] for x in r])
            order = sorted(set(grp[rest]))
            order.sort(key=lambda g: hashlib.sha256(f"0|calibration-groups:{m}|seed=0|type={t}|{g}".encode()).hexdigest())
            cal = np.isin(grp[rest], order[:40])
            f, c = rest[~cal], rest[cal]
            model = gbr(Z[f], B[f])
            res = np.sort(np.abs(model.predict(Z[c]) - B[c]))
            k = math.ceil((len(res) + 1) * .9)
            ranks.add((m, t, len(f), len(c), k))
            rad = res[k - 1]
            p = model.predict(Z[te])
            i = q["fitted"]["calibration"]["D2"][t]
            assert (i["fitting_cells"], i["residuals"], i["rank"]) == (len(f), len(c), k)
            worst = max(worst, abs(i["radius_pp"] / 100 - rad))
            k2 = q["rules"]["KGA_D2"]
            assert k2["adapt_by_type"][t] == int((p > rad).sum())
            assert abs(k2["inclusion_by_type_pct"][t] - 100 * (np.abs(p - B[te]) <= rad).sum() / 24) < 1e-9
            pool = np.sort(np.concatenate([np.abs(gbr(Z[g], B[g]).predict(Z[h]) - B[h]) for u in sorted(set(typ) - {t})
                                           for g, h in [(rest[typ[rest] != u], rest[typ[rest] == u])]]))
            i = q["fitted"]["calibration"]["D3"][t]
            worst = max(worst, abs(i["radius_pp"] / 100 - pool[math.ceil((len(pool) + 1) * .9) - 1]))
    assert worst < 1e-12
    full = [x for x in ranks if x[0] == "tent"]
    assert all(x[2:] == (184, 80, 73) for x in full)
    return f"D2 and D3 for two candidates and three types; largest difference of a radius {worst:.1e}; sizes with the non-finite cell {sorted(x[1:] for x in ranks if x[0] == 'sar')}"


def test_scaled_radius_recomputed_independently():
    dig = lambda v: hashlib.sha256(json.dumps(v, sort_keys=True, separators=(",", ":")).encode()).hexdigest()  # noqa: E731
    gbr = lambda X, y: GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=.05, subsample=1.0, random_state=20260921).fit(X, y)  # noqa: E731
    worst = 0.0
    for m in ("tent", "sar"):
        r, B, Z, typ = plain(m)
        fin = np.isfinite(Z).all(1)
        k0 = np.array([round(400 * x["a0"]) for x in r])
        y = (k0 + np.rint(400 * B)) / 400 - k0 / 400      # the function takes a difference of accuracies; its last bits decide tied splits
        grp = np.array([x["condition"].rsplit("|", 1)[0] for x in r])
        for t in ("graffiti", "toy"):
            rest, te = np.flatnonzero(fin & (typ != t)), np.flatnonzero(fin & (typ == t))
            salt = f"environment:{t}:all:all"
            g = sorted(set(grp[rest]), key=lambda x: dig([salt, x]))
            cal, fit = rest[np.isin(grp[rest], g[:33])], rest[np.isin(grp[rest], g[66:])]
            model = gbr(Z[fit], y[fit])
            fold = {x: i % 3 for i, x in enumerate(sorted(set(grp[fit]), key=lambda x: dig(["scale", x])))}
            f = np.array([fold[x] for x in grp[fit]])
            oof = np.empty(len(fit))
            for j in range(3):
                oof[f == j] = gbr(Z[fit[f != j]], y[fit[f != j]]).predict(Z[fit[f == j]])
            scale = gbr(Z[fit], np.log(np.maximum(np.abs(y[fit] - oof), .001)))
            s = lambda i: np.clip(np.exp(scale.predict(Z[i])), .001, 1)  # noqa: E731, B023
            v = np.sort(np.abs(y[cal] - model.predict(Z[cal])) / s(cal))
            k = math.ceil((len(v) + 1) * .9)
            info = CTX["out"][m]["fitted"]["calibration"]["DS"][t]
            assert info["rank"] == k and info["residuals"] == len(cal) and info["fitting_cells"] == len(fit)
            if m == "tent":
                assert (len(fit), len(cal), k) == (132, 66, 61)
            worst = max(worst, abs(info["factor_q"] - v[k - 1]) / v[k - 1])
            rad = v[k - 1] * s(te)
            q = CTX["out"][m]["rules"]["KGA_DS"]
            assert q["adapt_by_type"][t] == int((model.predict(Z[te]) > rad).sum())
            assert abs(q["mean_radius_by_type_pp"][t] - 100 * rad.mean()) < 1e-6
    assert worst < 1e-9
    return f"factor q, sizes 132/66, rank 61, radii and ADAPT counts agree; largest relative difference of q {worst:.1e}"


def test_simple_rules_measures_and_intervals_recomputed():
    for m in A.METHODS:
        r, B, Z, typ = plain(m)
        fin, q = np.isfinite(Z).all(1), CTX["out"][m]
        strength, batch = np.array([x["strength"] for x in r]), np.array([x["batch"] for x in r])
        act = {"always_adapt": np.ones(288, bool), "always_freeze": np.zeros(288, bool)}
        act["confidence_gate"] = fin & (Z[:, 4] > Z[:, 1])
        act["entropy_gate"] = fin & (Z[:, 7] > 0)
        act["fixed_per_candidate"] = np.array([B[fin & (typ != t)].mean() > 1e-12 for t in typ])
        act["fixed_per_setting"] = np.array([B[fin & (typ != t) & (strength == s) & (batch == b)].mean() > 1e-12 for t, s, b in zip(typ, strength, batch)])
        reg = {k: np.maximum(B, 0) - B * a for k, a in act.items()}
        for k, a in act.items():
            x = q["rules"][k]
            assert abs(x["regret_pp"] - 100 * reg[k].mean()) < 1e-9 and x["adapt"] == a.sum() and x["false_adapt"] == (a & (B <= 0)).sum()
            for w in (5, 20):
                assert abs(x["weighted_loss_pp"][str(w)] - 100 * np.where(a, w * np.maximum(-B, 0), np.maximum(B, 0)).mean()) < 1e-9
        g = q["gaps"]["D2"]["regret"]
        a, b = g["always_adapt"], g["always_freeze"]        # their difference is free of the gate
        types = sorted(set(typ))
        d = np.array([100 * (reg["always_adapt"] - reg["always_freeze"])[typ == t].mean() for t in types])
        assert np.abs(d - np.array([a["by_type"][t] - b["by_type"][t] for t in types])).max() < 1e-9
        v = np.array(list(a["by_type"].values()))
        half = stats.t.ppf(.975, 11) * v.std(ddof=1) / math.sqrt(12)
        boot = np.percentile(v[np.random.default_rng(20261227).integers(0, 12, (10000, 12))].mean(1), [2.5, 97.5])
        assert np.abs(np.array(a["t95"]) - [v.mean() - half, v.mean() + half]).max() < 1e-9 and np.abs(boot - a["bootstrap95"]).max() < 1e-9
        loo = [(v.sum() - x) / 11 for x in v]
        assert np.abs(np.array(a["leave_one_type_out_range"]) - [min(loo), max(loo)]).max() < 1e-9
        n10, n01 = np.array([x["n10"] for x in r]), np.array([x["n01"] for x in r])
        assert q["mixed_benchmark"]["counts"]["helpful"]["clear"] == int((stats.binom.sf(n10 - 1, n10 + n01, .5) <= .05).sum())
        for w in (5, 20):
            assert q["rules"][f"cost_weighted_w{w}"]["adapt"] >= q["rules"]["KGA_D2"]["adapt"]
        assert q["rules"]["cost_weighted_w20"]["adapt"] <= q["rules"]["cost_weighted_w5"]["adapt"] <= q["rules"]["point_D2"]["adapt"]
    return "fixed policies, two sign gates, losses, binomial test, both intervals and the leave-one-out range agree"


def test_non_finite_cell():
    r, B, Z, typ = plain("sar")
    i = [x["condition"] for x in r].index(invent.NON_FINITE[0])
    d = A.arrays(r)
    act, pr, info = A.all_rules(d, "sar")
    acts_on = {k for k, a in act.items() if a[i]}
    assert acts_on <= {"always_adapt", "fixed_per_candidate", "fixed_per_setting"} and "always_adapt" in acts_on
    assert all(np.isnan(p[i]) and np.isnan(q[i]) for p, q in pr.values())
    for g in ("D2", "D3", "DS"):
        q = CTX["out"]["sar"]["rules"][f"KGA_{g}"]
        assert q["no_decision"] == 1 and q["adapt"] + q["freeze"] + q["abstain"] + 1 == 288
        assert abs(q["inclusion_pct"] * 288 / 100 - q["included"]) < 1e-9
    # the outcome of that cell must not touch any fit: change it and compare all other decisions
    e = {k: v.copy() for k, v in d.items()}
    e["n10"][i], e["n01"][i] = 100, 0
    e["B"][i], e["aa"][i] = 0.25, e["a0"][i] + 0.25
    act2, pr2, _ = A.all_rules(e, "sar")
    assert all((act[k] == act2[k]).all() for k in act) and all(np.array_equal(pr[k][j], pr2[k][j], equal_nan=True) for k in pr for j in (0, 1))
    assert CTX["R"]["non_finite_cells"] == [f"{invent.NON_FINITE[0]} (SAR)"]
    n = info["calibration"]["D3"]["toy"]
    assert (n["residuals"], n["rank"]) == (263, 238)
    return "frozen by every gate and simple rule, not included, B kept for the fixed policies, in no fit; D3 uses rank 238 of 263"


def test_rounding_check():
    text = []
    for m in A.METHODS:
        r, B, Z, typ = plain(m)
        for g, x in CTX["out"][m]["rounding_check"].items():
            text.append(f"{m} {g} {x['adapt_decisions_that_differ']}")
            assert x["adapt"] >= x["false_adapt"] and abs(x["adapt"] - CTX["out"][m]["rules"][f"KGA_{g}"]["adapt"]) <= x["adapt_decisions_that_differ"]
    return "ADAPT decisions of 288 that change when only the rounding of the inputs changes (invented data): " + ", ".join(text)


def test_descriptive_tables():
    q = CTX["out"]["sar"]["descriptive"]
    assert q["type"]["toy"]["update_norm_zero"] == 4 and q["all"]["all"]["non_finite_feature"] == 1
    for f in ("type", "batch", "composition", "strength"):
        for k in ("cells", "helpful", "zero", "harmful", "clearly_helpful", "clearly_harmful", "above_2_points"):
            assert sum(x[k] for x in q[f].values()) == q["all"]["all"][k]
    x = q["all"]["all"]
    assert abs(x["statistics_part_pp"] + x["update_part_pp"] - x["mean_B_pp"]) < 1e-9
    protocol = dict(sticker=79, origami=73, graphic=63, embroidery=56, graffiti=43, sculpture=34, videogame=30, toy=26, tattoo=21, painting=14, sketch=9, misc=7)
    got = {t: round(v) for t, v in CTX["R"]["pool_overlap_pct"].items()}
    assert max(abs(got[t] - v) for t, v in protocol.items()) <= 1, got
    return f"totals agree over every factor; pool overlaps from the image lists {got} (protocol 6.11: {protocol})"


def entry(gap, boot, t):
    return dict(gap_pp=gap, bootstrap_side=boot, t_side=t)


def test_verdict_table():
    mixed, no = dict(mixed=True), dict(mixed=False)
    kga = lambda adapt=100, false=5, included=260: dict(cells=288, adapt=adapt, false_adapt=false, included=included, inclusion_pct=included / 2.88)  # noqa: E731
    reg = dict(always_adapt=2.0, always_freeze=3.0)
    up = dict(always_adapt=entry(1., "above", "above"), always_freeze=entry(2., "above", "above"))
    v = lambda *a: A.verdict(*a)["verdict"]  # noqa: E731
    assert v(no, kga(), reg, up) == "NOT INFORMATIVE"
    assert v(mixed, kga(), reg, up) == "STRONG SUCCESS"
    assert v(mixed, kga(29, 2, 245), reg, up) == "STRONG SUCCESS"                      # 85% of 288 is 244.8
    for bad, word in ((kga(28, 0), "(b)"), (kga(29, 3), "(b)"), (kga(100, 11), "(b)"), (kga(100, 10, 244), "(c)")):
        x = A.verdict(mixed, bad, reg, up)
        assert x["verdict"] == "PARTIAL SUCCESS" and word in x["label"]
    one = dict(up, always_freeze=entry(2., "above", None))
    assert v(mixed, kga(), reg, one) == "INCONCLUSIVE"
    x = A.verdict(mixed, kga(), reg, dict(up, always_adapt=entry(-1., "below", "below")))
    assert x["verdict"] == "FAILURE" and x["KGA_worse_than"] == ["always_adapt"]
    x = A.verdict(mixed, kga(0, 0), dict(always_adapt=3., always_freeze=2.), dict(up, always_freeze=entry(0., "includes zero", "includes zero")))
    assert x["verdict"] == "FAILURE" and x["never_adapts"] and "undefined" in x["b_c_failed"][0] and x["KGA_worse_than"] == []
    d = dict(B=np.zeros(288), clear_helpful=np.zeros(288, bool), clear_harmful=np.zeros(288, bool), type=np.repeat(A.TYPES, 24))
    d["B"][:44], d["B"][-44:] = .01, -.01
    d["clear_helpful"][:73:2], d["clear_harmful"][-29:] = True, True                    # 4 types; 2 types
    x = A.mixed_benchmark(d)
    assert not x["mixed"] and len(x["failed"]) == 1 and "(iii) the clearly harmful" in x["failed"][0]
    d["clear_harmful"][[200, 170]] = True
    assert A.mixed_benchmark(d)["mixed"]
    d["B"][0] = 0
    assert "(i) 43 of 288 cells have B > 0, 1 fewer" in A.mixed_benchmark(d)["failed"][0]
    return "all five verdicts, the limits 29 cells / 10% / 85%, 7.5, and the three parts of 7.2"


def test_study_statement():
    def s(*v):
        return A.study_statement({m: dict(verdicts=dict(D2=dict(verdict=x, label=x))) for m, x in zip(A.METHODS, v)})
    assert s("STRONG SUCCESS", "STRONG SUCCESS", "NOT INFORMATIVE")["general_statement_allowed"]
    assert not s("STRONG SUCCESS", "STRONG SUCCESS", "FAILURE")["general_statement_allowed"]
    assert not s("STRONG SUCCESS", "PARTIAL SUCCESS", "PARTIAL SUCCESS")["general_statement_allowed"]
    assert "remains unmet" in " ".join(s(*["NOT INFORMATIVE"] * 3)["text"])
    q = copy.deepcopy(CTX["out"]["tent"])
    q["verdicts"]["D2"].update(verdict="PARTIAL SUCCESS", label="PARTIAL SUCCESS (fails (c): x)")
    q["verdicts"]["DS"].update(verdict="FAILURE", label="FAILURE")
    q["gaps"]["D2"]["regret"]["fixed_per_setting"]["gap_pp"] = -0.5
    q["rules"]["point_D2"].update(regret_pp=-1.0, false_adapt=77)
    first = A.candidate_statements("tent", q)[0]
    assert all(w in first for w in ("fails (c)", "FAILURE with DS (secondary)", "not below that of the fixed policy per setting", "77 false ADAPT", "one of three")), first
    study = A.study_statement({m: q if m == "tent" else CTX["out"][m] for m in A.METHODS})
    line = study["text"][0]
    assert "Tent: PARTIAL SUCCESS (fails (c): x)" in line and line.index("PARTIAL SUCCESS (fails (c): x)") < line.index("FAILURE with DS (secondary)") < line.index("EATA:"), line
    q["verdicts"]["D3"]["label"] = q["verdicts"]["DS"]["label"] = q["verdicts"]["D2"]["label"]
    assert "secondary" not in A.study_statement({m: q for m in A.METHODS})["text"][0]
    return "7.7 and 7.8: when the general sentence is allowed, and what a sentence that reports a success must also say"


def test_low_inclusion_statement():
    def said(included, no_decision):
        q = copy.deepcopy(CTX["out"]["sar"])
        q["rules"]["KGA_D2"].update(included=included, no_decision=no_decision, inclusion_pct=included / 2.88)
        q["verdicts"]["D2"].update(c=100 * included >= 85 * 288, intervals_wider_than_needed=False)
        return " ".join(x for x in A.candidate_statements("sar", q) if "inclusion is" in x)
    x = said(223, 36)                                        # 77.4% of 288, 88.5% of the 252 cells with an interval
    assert "77.4%" in x and "36 cells with a non-finite feature" in x and "other 252 cells it is 88.5%" in x and "known limit" not in x, x
    x = said(200, 36)                                        # 79.4% of 252: both causes
    assert "79.4%" in x and "known limit" in x, x
    x = said(223, 0)
    assert "non-finite" not in x and "known limit" in x, x
    assert "known limit" not in said(0, 288) and said(260, 0) == ""
    return "the known limit of the radius is named only if inclusion is below 85% on the cells that have an interval"


def test_refusals():
    d = A.deadline(dict(deadline_of_9_5="2026-12-28T12:00 local time", written_at="2026-12-27T12:17:50-0600"))
    assert d.isoformat() == "2026-12-28T12:00:00-06:00" and A.deadline(dict(deadline_of_9_5="2026-12-28T18:00:00+00:00")) == d
    tmp = Path(CTX["tmp"]) / "lock"
    (tmp / "protocol").mkdir(parents=True)
    keep = A.PROTOCOL_DIR, A.RESULTS_DIR, A.analyse, A.VERSIONS
    A.PROTOCOL_DIR, A.RESULTS_DIR, A.VERSIONS = tmp / "protocol", tmp / "results", A.versions()

    def reached(*_):
        raise KeyError("analysis reached")
    A.analyse = reached
    real = [{k: v for k, v in r.items() if k != "invented"} for r in CTX["records"]]
    f, lock = tmp / "r.jsonl", tmp / "protocol/LOCK.json"
    run = lambda *x: (lambda: A.main(["--records", str(f), *x]))  # noqa: E731
    try:
        stops(run(), "LOCK.json does not exist")                 # r.jsonl does not exist yet: the lock is checked before it is opened
        one = dict(variant="S2", sha256=dict(protocol=A.sha256_file(A.HERE / "protocol/PROTOCOL_v1.md"), runner=A.sha256_file(A.HERE / "gen_cells.py"),
                                             kept_images=A.sha256_file(A.HERE / "kept_images.json"), weights=A.WEIGHTS_SHA256,
                                             generator=A.sha256_file(A.REPO / "docs/research/kbound/scripts/cifar_tent_mps_v2.py"),
                                             class_index=A.sha256_file(A.HERE / "dataset_counts.json"), prepare_images=A.sha256_file(A.HERE / "prepare_images.py")),
                   pilot=dict(variant="S2", share_of_cells_with_B_above_0=dict(S1={}, S2={})), deadline_of_9_5="2020-01-01T12:00 local time", written_at="2019-12-31T12:00:00-0600")
        lock.write_text(json.dumps(one))
        stops(run(), "LOCK_PART2.json does not exist")
        for key in one["sha256"]:
            lock.write_text(json.dumps(dict(one, sha256={k: v for k, v in one["sha256"].items() if k != key})))
            (tmp / "protocol/LOCK_PART2.json").write_text(json.dumps(A.lock_part2_content()))
            stops(run(), "other weights" if key == "weights" else f"key sha256.{key}")
        for change in (dict(pilot=None), dict(pilot=dict(one["pilot"], variant="S1")), dict(pilot=dict(variant="S2")), dict(deadline_of_9_5=None), dict(deadline_of_9_5="2020-01-01T12:00"), dict(written_at=None), dict(variant="S1")):
            lock.write_text(json.dumps(dict(one, **change)))
            (tmp / "protocol/LOCK_PART2.json").write_text(json.dumps(A.lock_part2_content()))
            stops(run(), "pilot result")
        lock.write_text(json.dumps(one))
        two = A.lock_part2_content()
        names = "\n".join(two["sha256"])
        assert all(w in names for w in ("natural_imagenet_r/analyze.py", "s7_unseen", "s8_other", "s10_few", "s11_cost", "rule_comparison.py", "kga/calibration_value.py",
                                        "kga/crossfit.py", "calibration_value_protocol.json"))
        p2 = tmp / "protocol/LOCK_PART2.json"
        for name in two["sha256"]:
            x = copy.deepcopy(two)
            x["sha256"][name] = "0" * 64
            p2.write_text(json.dumps(x))
            stops(run(), "current hash of " + name)
        p2.write_text(json.dumps(dict(two, lock_part1_sha256="0")))
        stops(run(), "hash of LOCK.json")
        p2.write_text(json.dumps(two))
        A.VERSIONS = dict(A.VERSIONS, scikit_learn="1.8.0")
        stops(run(), "software versions")
        A.VERSIONS = A.versions()
        invent.write(CTX["records"], f)
        stops(run(), "marked as invented")
        invent.write(real[:-1], f)
        stops(run(), "1 of 864 cells are missing")
        invent.write([*real, real[0]], f)
        stops(run(), "present twice")
        invent.write([dict(real[1], lr=1.), *real[:1], *real[2:]], f)
        stops(run(), "learning rate")
        invent.write(real, f)
        stops(run("--out-dir", str(tmp / "x")), "--out-dir is for --dry-run only")
        try:
            run()()
            raise AssertionError("the analysis was not reached")
        except KeyError as e:
            assert "analysis reached" in str(e)
        # fallback
        lock.write_text(json.dumps(one))
        p2.write_text(json.dumps(A.lock_part2_content()))
        stops(run("--r0-fallback"), "DEVIATIONS.md")
        (tmp / "protocol/DEVIATIONS.md").write_text("x")
        stops(run("--r0-fallback"), "all 288 conditions are complete")
        i = next(i for i, r in enumerate(real) if r["replicate"] == 1)
        invent.write([*real[:i], dict(real[i], lr=1.), *real[i + 1:]], f)                    # every cell present, one r1 record malformed
        stops(run("--r0-fallback"), "all 288 conditions are complete")
        invent.write([*real, real[i]], f)                                                    # the same with one r1 record doubled
        stops(run("--r0-fallback"), "all 288 conditions are complete")
        r0 = [r for r in real if r["replicate"] == 0]
        invent.write(r0[:-1] + [r for r in real if r["replicate"] == 1][:50], f)
        stops(run("--r0-fallback"), "1 of 432 cells are missing")
        invent.write([*r0, *[r for r in real if r["replicate"] == 1][:50]], f)                # the proper case still runs
        try:
            run("--r0-fallback")()
            raise AssertionError("the fallback was not reached")
        except KeyError as e:
            assert "analysis reached" in str(e)
        lock.write_text(json.dumps(dict(one, deadline_of_9_5="2999-01-01T12:00 local time")))
        p2.write_text(json.dumps(A.lock_part2_content()))
        stops(run("--r0-fallback"), "deadline")
        (tmp / "results").mkdir()
        (tmp / "results/analysis.json").write_text("{}")
        stops(run(), "an analysis exists already")
        # dry run
        invent.write(real, f)
        stops(run("--dry-run", "--out-dir", str(tmp / "o")), "invented data only")
        stops(run("--dry-run"), "--out-dir")
    finally:
        A.PROTOCOL_DIR, A.RESULTS_DIR, A.analyse, A.VERSIONS = keep
    bad = copy.deepcopy(CTX["records"][:3])
    bad[1]["n10"] += 1
    stops(lambda: A.check_counts(bad), "do not agree", bad[1]["condition"])
    return f"lock (every one of {len(two['sha256'])} files), versions, completeness, doubles, plan, B against the counts, second run, fallback, dry run on unmarked records"


def test_pilot_choice():
    def pilot(helpful):
        """helpful[variant or 'shared'][method] = number of its 9 cells with B > 0"""
        out, used = [], {}
        for (c, v, m), (steps, lr) in P.expected().items():
            k = used[v, m] = used.get((v, m), 0) + 1
            n10, n01 = (12, 2) if k <= helpful[v][m] else (3, 3) if k == 9 else (2, 12)
            out.append(dict(condition=c, variant=v, method=m, steps=steps, lr=lr, n10=n10, n01=n01, B=(n10 - n01) / 400 + 1e-8 * (n10 != n01)))
        return out
    h = lambda a, b, c: dict(tent=a, eata=b, sar=c)  # noqa: E731
    x = P.choose(pilot(dict(shared=h(9, 9, 9), S1=h(9, 9, 5), S2=h(2, 6, 0))))
    assert x["variant"] == "S2" and x["share_of_cells_with_B_above_0"] == dict(S1=dict(tent="18/18", eata="18/18", sar="14/18"), S2=dict(tent="11/18", eata="15/18", sar="9/18"))
    assert abs(x["average_distance_from_one_half"]["S2"] - (2 + 6 + 0) / 54) < 1e-12
    x = P.choose(pilot(dict(shared=h(5, 5, 5), S1=h(6, 4, 4), S2=h(4, 2, 4))))              # distances 2,0,0 and 0,2,0
    assert x["variant"] == "S1" and x["averages_equal"]
    assert P.choose(pilot(dict(shared=h(5, 5, 5), S1=h(4, 4, 4), S2=h(9, 9, 9))))["variant"] == "S1"
    full = pilot(dict(shared=h(5, 5, 5), S1=h(4, 4, 4), S2=h(9, 9, 9)))
    stops(lambda: P.choose(full[:-1]), "incomplete, 80 of 81")
    stops(lambda: P.choose(full + full[:1]), "present twice")
    stops(lambda: P.choose([dict(full[0], B=.5), *full[1:]]), "B differs")
    return "shares, averages, choice of S2, choice of S1, exact tie gives S1, refusals"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        CTX["tmp"] = tmp
        for name, f in [(k, v) for k, v in globals().items() if k.startswith("test_")]:
            print(f"PASS {name}: {f()}", flush=True)
    print("versions", A.versions())
