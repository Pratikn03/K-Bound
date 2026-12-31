"""Wall-clock cost of three policies on CIFAR-10-C: always freeze, always adapt, and the KGA gate.

  python -B run_timing.py --device mps

Timings only. No accuracy is computed for a report and none is saved. The generator is imported by path
and is not changed. The adapters, the features, the radius and the interval test are its own functions.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GENERATOR = "docs/research/kbound/scripts/cifar_tent_mps_v2.py"
CHECKPOINT = "experiments/kbound/cifar/resnet18_cifar.pt"
DATA = "experiments/kbound/cifar"
RECORDS = "experiments/kbound/results/reconciled_panels_v1/source/cifar10c"
METHODS = ["tent", "eata", "sar"]
CONDITIONS = ["gaussian_noise|5|iid", "fog|5|iid"]
GBRT = dict(n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)
ALPHA = 0.10
GUARD_LIMIT = 0.02
clock = time.perf_counter


def say(*a):
    print(datetime.datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_generator():
    spec = importlib.util.spec_from_file_location("cifar_tent_mps_v2", ROOT / GENERATOR)
    G = importlib.util.module_from_spec(spec)
    sys.modules["cifar_tent_mps_v2"] = G
    spec.loader.exec_module(G)
    assert G.EVAL_POOL == 2000 and G.EVAL_CHUNK == 512 and G.SAR_LR is None and not G.SAR_FREEZE_LAYER4
    return G


def load_model(G, dev):
    """The generator's own loader trains a model if the file is missing, so it is not used."""
    m = G.make_cifar_resnet(10).to(dev)
    m.load_state_dict(G.torch.load(ROOT / CHECKPOINT, map_location=dev, weights_only=True))
    return m.eval()


def with_gradient(stream):
    """Without this, torch before 2.9 gives wrong BatchNorm gradients on an Apple GPU."""
    return [b.detach().clone().requires_grad_(True) for b in stream]


def gradient_guard(G, dev, batch):
    """Entropy gradient on the device against the CPU in 64-bit, all adapted parameters together."""
    torch = G.torch

    def grads(where, double):
        model, x = load_model(G, where), batch.detach().clone().to(where)
        if double:
            model, x = model.double(), x.double()
        m, ps, _ = G._clone_for_tta(model)
        G._entropy(m(x.requires_grad_(True)).softmax(1)).mean().backward()
        return torch.cat([p.grad.detach().cpu().double().flatten() for p in ps])

    ref, got = grads("cpu", True), grads(dev, False)
    diff = ((got - ref).norm() / ref.norm()).item()
    ok = diff <= GUARD_LIMIT                              # also False for NaN
    say(f"gradient check: difference {diff:.6%}, limit {GUARD_LIMIT:.0%}")
    if not ok:
        raise SystemExit("STOPPED: the gradients on this device do not agree with the CPU. Nothing was timed.")
    return {"passed": True, "relative_difference": diff, "limit": GUARD_LIMIT, "images": len(batch),
            "reference": "CPU, 64-bit"}


def load_records(method):
    import numpy as np
    recs = json.loads((ROOT / RECORDS / f"per_condition_cifar10c_{method}_seed0.json").read_text())["records"]
    ids = [f"{method}|seed={r['seed']}|condition={r['condition']}" for r in recs]
    return np.array([r["Z"] for r in recs], float), np.array([r["B"] for r in recs], float), ids


def calibrate(G, Z, B):
    """The one-time work before deployment: one fit on 70% of the records, one radius on the other 30%."""
    import numpy as np
    from sklearn.ensemble import GradientBoostingRegressor
    order = np.random.default_rng(0).permutation(len(B))
    n = int(np.ceil(0.30 * len(B)))
    cal, fit = order[:n], order[n:]
    reg = GradientBoostingRegressor(**GBRT).fit(Z[fit], B[fit])
    return reg, G._kb.conformal_radius(np.abs(reg.predict(Z[cal]) - B[cal]), ALPHA)


def time_calibration(G, a):
    sys.path.insert(0, str(ROOT))
    from kga.crossfit import controlled_grid_crossfit
    gates, readings, count = {}, [], {}
    for m in METHODS:
        Z, B, ids = load_records(m)
        count[m] = len(B)
        calibrate(G, Z, B)                                # warm-up
        for k in range(a.repeats):
            t = clock()
            gates[m] = calibrate(G, Z, B)
            readings.append(dict(what="one_fit_and_radius", method=m, repeat=k, seconds=clock() - t))
            t = clock()
            r = controlled_grid_crossfit(Z, B, sample_ids=ids, alpha=ALPHA)
            readings.append(dict(what="paper_five_fold_crossfit", method=m, repeat=k, seconds=clock() - t))
            assert r.protocol["status"] == "ok"
    if not a.skip_loo:
        Z, B, _ = load_records("tent")
        t = clock()
        G.decide_kga(Z, B, alpha=ALPHA, seed=0)
        readings.append(dict(what="generator_leave_one_out", method="tent", repeat=0, seconds=clock() - t))
    say("calibration timed")
    return gates, readings, count


def machine(G, dev):
    import numpy
    import sklearn
    torch = G.torch

    def sysctl(k):
        try:
            return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    mem = sysctl("hw.memsize")
    return {"device": dev, "chip": sysctl("machdep.cpu.brand_string") or platform.processor() or platform.machine(),
            "memory_gib": round(int(mem) / 2**30) if mem else None, "cpu_cores": os.cpu_count(),
            "cpu_threads_torch": torch.get_num_threads(), "system": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(), "torch": torch.__version__,
            "torchvision": G.tv.__version__, "numpy": numpy.__version__, "scikit_learn": sklearn.__version__}


def run(a):
    import numpy as np
    G = load_generator()
    torch, dev = G.torch, a.device
    if dev == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("STOPPED: no Apple GPU is available.")
    sync = torch.mps.synchronize if dev == "mps" else torch.cuda.synchronize if dev == "cuda" else (lambda: None)

    def timed(f):
        sync()
        t = clock()
        out = f()
        sync()
        return out, clock() - t

    G.set_global_seed(0)
    out = {"date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "complete": False,
           "machine": machine(G, dev), "load_average_start": os.getloadavg(),
           "settings": {"batches": {b: G.BATCH_REGIMES[b] for b in a.batches},
                        "strengths": {s: G.AGGRESSIVENESS[s] for s in a.strengths},
                        "conditions": a.conditions, "methods": METHODS, "repeats": a.repeats,
                        "pool_images": G.EVAL_POOL, "gbrt": GBRT, "alpha": ALPHA, "checkpoint": CHECKPOINT,
                        "checkpoint_sha256": sha256(ROOT / CHECKPOINT), "generator": GENERATOR,
                        "generator_sha256": sha256(ROOT / GENERATOR), "runner_sha256": sha256(__file__)}}

    data = {}
    for cond in a.conditions:
        corr, sev, comp = cond.split("|")
        X, y = G.load_cifar_c(str(ROOT / DATA), "10", corr)
        X, y = G.cifar_c_severity(X, y, int(sev))
        for b in a.batches:
            data[cond, b] = G.build_stream_and_eval(None, None, X, y, comp, G.BATCH_REGIMES[b], 10,
                                                    np.random.default_rng(0), dev)
        del X, y
    first = data[a.conditions[0], a.batches[0]]
    out["gradient_guard"] = gradient_guard(G, dev, first[1][:64].cpu())
    gates, out["calibration_readings"], out["calibration_records"] = time_calibration(G, a)
    model = load_model(G, dev)

    def adapt(method, stream, strength):
        kw = dict(G.AGGRESSIVENESS[strength])
        if method in ("eata", "sar"):
            kw["num_classes"] = 10
        if method == "sar":
            kw.update(sar_lr=G.SAR_LR, freeze_layer4=G.SAR_FREEZE_LAYER4)
        return G.TTA_METHODS[method](model, stream, **kw)

    def gate(method, Z):
        reg, radius = gates[method]
        return G._kb.decide([float(reg.predict(np.asarray([Z], float))[0])], [radius], alpha=ALPHA)[0]

    def one_setting(cond, b, strength):
        stream, ex, ey = data[cond, b]
        _, frozen = timed(lambda: G.acc_on(model, ex, ey, train_mode=False))
        for m in METHODS:
            fresh = with_gradient(stream)
            (adapted, norm), t_adapt = timed(lambda: adapt(m, fresh, strength))
            _, t_pred = timed(lambda: G.acc_on(adapted, ex, ey, train_mode=True))
            Z, t_feat = timed(lambda: G.evidence_vector(model, adapted, ex, 10, norm))
            finite = bool(np.isfinite(Z).all())
            _, t_gate = timed(lambda: gate(m, Z)) if finite else (None, float("nan"))
            yield dict(condition=cond, batch=b, strength=strength, method=m, stream_images=sum(map(len, stream)),
                       frozen_predict=frozen, adapt=t_adapt, adapted_predict=t_pred, features=t_feat,
                       gate_decision=t_gate, features_finite=finite, update_norm=norm)
            del adapted, fresh

    t0 = clock()
    for cond in a.conditions:                             # warm-up, thrown away
        for b in a.batches:
            for _ in one_setting(cond, b, a.strengths[0]):
                pass
    say(f"warm-up done in {clock() - t0:.0f} s")

    out["readings"] = []
    for k in range(a.repeats):
        for cond in a.conditions:
            for b in a.batches:
                for s in a.strengths:
                    out["readings"] += [dict(repeat=k, **r) for r in one_setting(cond, b, s)]
        out["load_average_end"] = os.getloadavg()
        out["complete"] = k + 1 == a.repeats
        write(a.out / "timing.json", json.dumps(out, indent=1))
        say(f"repeat {k + 1} of {a.repeats} done, {clock() - t0:.0f} s since the start of the warm-up")
    return out


def write(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def fmt(x):
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}" if x >= 10 else f"{x:.2f}" if x >= 0.1 else f"{x:.4f}"


def cell(v, scale=1.0):
    v = [x * scale for x in v]
    return f"{fmt(statistics.median(v))} ({fmt(min(v))} to {fmt(max(v))})"


def report(o):
    """One table and short notes, from the saved readings only."""
    med, R, M, S = statistics.median, o["readings"], o["machine"], o["settings"]
    pool = S["pool_images"]
    dev = {"mps": "GPU, through PyTorch MPS", "cpu": "CPU", "cuda": "NVIDIA GPU"}[M["device"]]
    L = ["# Computational cost of the three policies on CIFAR-10-C", ""]
    if not o["complete"] or S["repeats"] < 5 or M["device"] == "cpu":
        L += ["**Test output. Not for the paper.**", ""]
    L += [f"Hardware: {M['chip']}, {M['memory_gib']} GiB memory, {M['cpu_cores']} CPU cores. Networks ran on the {dev}. "
          "The regressor ran on the CPU.",
          f"Software: Python {M['python']}, PyTorch {M['torch']}, scikit-learn {M['scikit_learn']}. "
          f"Date: {o['date'][:10]}.", "",
          f"One cell is one adaptation stream and one pool of {pool} images to predict. Times are seconds per cell: "
          "median (smallest to largest). "
          f"Each entry has {S['repeats']} repeats on each of {len(S['conditions'])} conditions "
          f"({', '.join(c.replace('|', ' severity ', 1).replace('|', ' ') for c in S['conditions'])}). "
          "The last three columns are medians in milliseconds per predicted image.", "",
          "| Batch size | Strength | Adapter | Always freeze (a) | Always adapt (b) | Gate extra (c) | KGA (b + c) "
          "| KGA / adapt | Freeze, ms per image | Adapt, ms per image | KGA, ms per image |",
          "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    record_cost, share, decision = dict.fromkeys(S["methods"], 0.0), [], []
    n_settings = len(S["batches"]) * len(S["strengths"])
    for b, size in S["batches"].items():
        for s in S["strengths"]:
            rows = [r for r in R if r["batch"] == b and r["strength"] == s]
            fr = [r["frozen_predict"] for r in rows if r["method"] == S["methods"][0]]
            for m in S["methods"]:
                q = [r for r in rows if r["method"] == m]
                if not all(r["features_finite"] for r in q):
                    raise SystemExit(f"STOPPED: features not finite for {b}, {s}, {m}. See timing.json.")
                ad = [r["adapt"] + r["adapted_predict"] for r in q]
                c = [r["features"] + r["gate_decision"] for r in q]
                kg = [x + y for x, y in zip(ad, c)]
                decision += [r["gate_decision"] for r in q]
                ratio = med(y / x for x, y in zip(ad, kg))
                share.append(ratio)
                record_cost[m] += med(fr) + med(kg)
                L.append(f"| {size} | {s} | {m.upper() if m != 'tent' else 'Tent'} | {cell(fr)} | {cell(ad)} | {cell(c)} "
                         f"| {cell(kg)} | {ratio:.2f} | {fmt(med(fr) * 1e3 / pool)} | {fmt(med(ad) * 1e3 / pool)} "
                         f"| {fmt(med(kg) * 1e3 / pool)} |")
    cal = lambda what: [r["seconds"] for r in o["calibration_readings"] if r["what"] == what]  # noqa: E731
    n = o["calibration_records"]["tent"]
    streams = ", ".join(f"{next(r['stream_images'] for r in R if r['batch'] == b)} for batch size {v}"
                        for b, v in S["batches"].items())
    L += ["", "## One-time cost (d), once for each adapter", "",
          f"- Fit the regressor and the radius on {n} saved records (one stream seed, 70% for the fit, 30% for the "
          f"radius): {cell(cal('one_fit_and_radius'))} s, on the CPU.",
          f"- The five-fold evaluation used for the paper's panel, on the same {n} records: "
          f"{cell(cal('paper_five_fold_crossfit'))} s. It is an evaluation step, not a deployment step."]
    if cal("generator_leave_one_out"):
        L += [f"- The older leave-one-out evaluation in the generator ({n} fits): "
              f"{fmt(cal('generator_leave_one_out')[0])} s, one reading, Tent."]
    if n_settings == 6:
        L += [f"- Making the {n} labelled records takes longer than the fit. Each record needs a, b and the features. "
              "An estimate from the medians above, with the same number of records in each of the six settings, is "
              + ", ".join(f"{fmt(record_cost[m] / 6 * n / 60)} min for {'Tent' if m == 'tent' else m.upper()}"
                          for m in S["methods"])
              + ". This is a calculation, not a measurement. The cost of the labels is not included."]
    L += ["", "## How to read the table", "",
          "- Always freeze costs a for every cell. Always adapt costs b. KGA costs b + c for every cell, plus d once.",
          "- The gate needs the adapted model. Five of the 11 features describe the adapted model or its update, and three "
          "more compare it with the frozen model. So KGA adapts first and decides afterwards. "
          "It saves no adaptation time when it decides to freeze or to abstain.",
          "- The gate's extra cost c is one pass of the frozen model and one pass of the adapted model over the pool, "
          f"then one regressor prediction and the interval test. The last two take {cell(decision, 1e3)} ms.",
          f"- KGA costs {min(share):.2f} to {max(share):.2f} times always adapt in these settings (median ratio of each row).",
          "- If the answer is freeze or abstain, the frozen predictions are needed. The frozen pass inside c already "
          "computes them, but the present code keeps only the features. Without that reuse, add a for those cells.",
          f"- The stream has {streams}. The per-image columns divide by the {pool} predicted images, "
          "not by the stream images. A larger pool for one adaptation gives a smaller cost per image.",
          "", "## Limits", "",
          "- One machine, one architecture (ResNet-18), one checkpoint, 32 x 32 images. "
          "These are timings, not accuracy.",
          "- Reading files and moving the images to the device are not timed. Their cost is the same for all three policies.",
          "- One warm-up pass was made and thrown away. The device was synchronized before every reading of the clock.",
          "- EATA and SAR skip some samples, so their time depends on the images.",
          "- The code was not optimized for speed.",
          f"- Average system load (1 minute) was {o['load_average_start'][0]:.1f} at the start and "
          f"{o['load_average_end'][0]:.1f} at the end, on {M['cpu_cores']} CPU cores. "
          "Other programs on the machine can lengthen the times.", ""]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--conditions", nargs="+", default=CONDITIONS, help="corruption|severity|composition")
    p.add_argument("--batches", nargs="+", default=["large_iid", "small", "tiny"])
    p.add_argument("--strengths", nargs="+", default=["mild", "aggressive"])
    p.add_argument("--skip-loo", action="store_true", help="tests only")
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    write(a.out / "timing.md", report(run(a)))
    say("FINISHED")


if __name__ == "__main__":
    main()
