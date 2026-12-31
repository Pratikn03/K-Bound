#!/usr/bin/env python3
"""End-to-end cost of four policies, each timed as its own complete run on one machine (CIFAR-10-C). Added on 30 December 2026.

The earlier measurement (timing_cost_v1) timed stages and added them up. Here every policy is run from the unlabeled stream to the
served predictions of the 2,000 pool images, and the memory that the framework holds on the GPU at the end of the run is recorded.

    freeze   the frozen model predicts the pool
    adapt    the adapter runs on the stream; the adapted model predicts the pool
    kga      the adapter runs; the 11 features, one regressor prediction and the interval test; the pool is then predicted
             with the adapted model after ADAPT and with the frozen model after FREEZE or ABSTAIN
    aetta    the adapter runs; one AETTA estimate for the frozen and one for the adapted model (our implementation of the estimator);
             the pool is predicted with the model that has the higher estimate

These are timings, not accuracy. The generator, the checkpoint, the streams and the settings are those of timing_cost_v1.

    python -B run_end_to_end.py --device mps
"""
import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent / "timing_cost_v1"), str(HERE.parent / "cifar100c_second_benchmark" / "colab")]
import run_timing as V1  # noqa: E402

POLICIES = ["freeze", "adapt", "kga", "aetta"]
clock = time.perf_counter


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--conditions", nargs="+", default=V1.CONDITIONS)
    p.add_argument("--batches", nargs="+", default=["large_iid", "small", "tiny"])
    p.add_argument("--strengths", nargs="+", default=["mild", "aggressive"])
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    import numpy as np
    import pub_scores as P
    G = V1.load_generator()
    torch, dev = G.torch, a.device
    sync = torch.mps.synchronize if dev == "mps" else torch.cuda.synchronize if dev == "cuda" else (lambda: None)

    def held():
        """Bytes that the framework holds on the GPU; after empty() it grows to the largest need of the run."""
        return int(torch.mps.driver_allocated_memory()) if dev == "mps" else int(torch.cuda.max_memory_allocated()) if dev == "cuda" else 0

    def empty():
        if dev == "mps":
            torch.mps.empty_cache()
        elif dev == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    G.set_global_seed(0)
    data = {}
    for cond in a.conditions:
        corr, sev, comp = cond.split("|")
        X, y = G.load_cifar_c(str(ROOT / V1.DATA), "10", corr)
        X, y = G.cifar_c_severity(X, y, int(sev))
        for b in a.batches:
            data[cond, b] = G.build_stream_and_eval(None, None, X, y, comp, G.BATCH_REGIMES[b], 10, np.random.default_rng(0), dev)
        del X, y
    first = data[a.conditions[0], a.batches[0]]
    guard = V1.gradient_guard(G, dev, first[1][:64].cpu())
    gates = {m: V1.calibrate(G, *V1.load_records(m)[:2]) for m in V1.METHODS}
    model = V1.load_model(G, dev)

    def adapt(method, stream, strength):
        kw = dict(G.AGGRESSIVENESS[strength])
        if method in ("eata", "sar"):
            kw["num_classes"] = 10
        if method == "sar":
            kw.update(sar_lr=G.SAR_LR, freeze_layer4=G.SAR_FREEZE_LAYER4)
        return G.TTA_METHODS[method](model, V1.with_gradient(stream), **kw)

    def run(policy, method, cond, b, strength, k):
        stream, ex, ey = data[cond, b]
        info = {}
        if policy == "freeze":
            G.acc_on(model, ex, ey, train_mode=False)
            return info
        adapted, norm = adapt(method, stream, strength)
        if policy == "adapt":
            G.acc_on(adapted, ex, ey, train_mode=True)
        elif policy == "kga":
            Z = G.evidence_vector(model, adapted, ex, 10, norm)
            reg, radius = gates[method]
            ok = bool(np.isfinite(Z).all())
            action = G._kb.decide([float(reg.predict(np.asarray([Z], float))[0])], [radius], alpha=V1.ALPHA)[0] if ok else "ABSTAIN"
            info["action"] = str(action)
            if "ADAPT" in str(action).upper():
                G.acc_on(adapted, ex, ey, train_mode=True)
            else:
                G.acc_on(model, ex, ey, train_mode=False)
        else:
            e0 = P.aetta(G, model, ex, 10, 1000 + k, train_mode=False)
            ea = P.aetta(G, adapted, ex, 10, 2000 + k, train_mode=True)
            info["chose_adapted"] = bool(ea > e0)
            if ea > e0:
                G.acc_on(adapted, ex, ey, train_mode=True)
            else:
                G.acc_on(model, ex, ey, train_mode=False)
        return info

    def measured(*args):
        empty()
        sync()
        base, t = held(), clock()
        info = run(*args)
        sync()
        return dict(seconds=clock() - t, gpu_bytes_before=base, gpu_bytes_after=held(), **info)

    out = {"date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "complete": False, "machine": V1.machine(G, dev),
           "load_average_start": os.getloadavg(), "gradient_guard": guard,
           "settings": {"policies": POLICIES, "conditions": a.conditions, "batches": {b: G.BATCH_REGIMES[b] for b in a.batches},
                        "strengths": {s: G.AGGRESSIVENESS[s] for s in a.strengths}, "methods": V1.METHODS, "repeats": a.repeats,
                        "pool_images": G.EVAL_POOL, "checkpoint_sha256": V1.sha256(ROOT / V1.CHECKPOINT),
                        "generator_sha256": V1.sha256(ROOT / V1.GENERATOR), "runner_sha256": V1.sha256(__file__)}, "readings": []}
    t0 = clock()
    for b in a.batches:                                   # warm-up, thrown away
        for pol in POLICIES:
            measured(pol, "tent", a.conditions[0], b, a.strengths[0], 0)
    V1.say(f"warm-up done in {clock() - t0:.0f} s")
    a.out.mkdir(parents=True, exist_ok=True)
    for k in range(a.repeats):
        for cond in a.conditions:
            for b in a.batches:
                for s in a.strengths:
                    out["readings"].append(dict(repeat=k, condition=cond, batch=b, strength=s, policy="freeze", method=None,
                                                **measured("freeze", None, cond, b, s, k)))
                    for m in V1.METHODS:
                        for pol in POLICIES[1:]:
                            out["readings"].append(dict(repeat=k, condition=cond, batch=b, strength=s, policy=pol, method=m,
                                                        **measured(pol, m, cond, b, s, k)))
        out["load_average_end"], out["complete"] = os.getloadavg(), k + 1 == a.repeats
        (a.out / "end_to_end.json").write_text(json.dumps(out, indent=1))
        V1.say(f"repeat {k + 1} of {a.repeats} done, {clock() - t0:.0f} s since the start")
    V1.say("FINISHED")


if __name__ == "__main__":
    main()
