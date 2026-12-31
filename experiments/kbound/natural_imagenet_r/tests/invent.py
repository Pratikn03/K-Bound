"""Invented records with the shape of gen_cells.py's, for testing analyze.py. No model, no image, no outcome of the study.

The streams and pools are drawn by the runner's own build_condition from the kept-image list (labels and file names
only), so that conditions, seeds, image ids and overlaps have the real form. Every accuracy, count and feature is
drawn from a random generator. Every record carries "invented": true, which analyze.py requires for a dry run and
refuses otherwise.

    python tests/invent.py --out FILE [--non-finite] [--seed N]
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.dont_write_bytecode = True
STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))
import gen_cells as gen  # noqa: E402  (needs torch to import; nothing of it is run on a device)

NAMES = ["pre_entropy", "pre_conf", "pre_pbal", "post_entropy", "post_conf", "post_pbal", "pbal_drop",
         "entropy_drop", "frac_highconf", "marginal_KL", "update_norm"]
NON_FINITE = ("sticker|b8|single_class|aggressive|r1", "sar")


def true_benefit(world, strength, comp, b, rng):
    """Invented mean benefit in images of 400."""
    if world == "predictable":      # gains and losses, visible in the features with noise
        return {"mild": 14, "aggressive": 24}[strength] if comp != "single_class" else {"mild": -10, "aggressive": -60}[strength]
    if world == "one_sided":
        return 35
    return rng.choice([-25, 25])     # "hidden": not visible in the features


def invented_records(seed=0, non_finite=False, worlds=("predictable", "one_sided", "hidden"), variant="S2", replicates=(0, 1)):
    images = {}
    for r in json.loads((STUDY / "kept_images.json").read_text())["images"]:
        images.setdefault(r["type"], []).append((r["id"], r["label"]))
    images = {t: sorted(v) for t, v in images.items()}
    rng = np.random.default_rng([seed, 4711])
    out = []
    for t, b, comp, strength, rep in gen.plan_conditions("confirmatory"):
        if rep not in replicates:
            continue
        name = gen.condition_name(t, b, comp, strength, rep)
        im = SimpleNamespace(ids=[i for i, _ in images[t]], labels=np.array([k for _, k in images[t]]))
        stream, pool, dominant = gen.build_condition(im, b, comp, name)
        k0 = int(rng.integers(110, 170))
        for m, world in zip(gen.METHODS, worlds):
            mean = true_benefit(world, strength, comp, b, rng)
            shown = mean if world != "hidden" else 0
            diff = int(np.clip(round(mean + rng.normal(0, 8)), -k0, 400 - k0))
            both = int(rng.integers(5, 25))
            n10, n01 = max(diff, 0) + both, max(-diff, 0) + both
            if n01 > k0:
                n10, n01 = n10 - both, n01 - both
            z = rng.normal(0, 1, 11)
            z[1], z[4], z[7], z[9], z[6] = 0.5, 0.5 + shown / 400 + rng.normal(0, .02), shown / 100 + rng.normal(0, .15), abs(rng.normal(1 - shown / 80, .2)), -shown / 300
            z = [float(v) for v in z]
            if m == "sar" and rep == 0 and t == "toy" and comp == "iid":
                z[10] = 0.0
            if non_finite and (name, m) == NON_FINITE:
                z[3] = float("nan")
            f32 = lambda k: float(np.float32(k / 400))  # noqa: E731  (the runner's accuracies are single precision)
            steps, lr = (gen.MILD["steps"], gen.MILD["lr"]) if strength == "mild" else (gen.AGGRESSIVE_STEPS, gen.AGGRESSIVE_LR[variant])
            k_bn = int(np.clip(k0 + 8, 0, 400))
            out.append(dict(
                benchmark="imagenet_r", method=m, group=t, batch=b, composition=comp, strength=strength, replicate=rep, condition=name,
                variant="shared" if strength == "mild" else variant, seed=0, rng_seed=gen.condition_seed(name),
                B=f32(k0 + n10 - n01) - f32(k0), a0=f32(k0), a_adapted=f32(k0 + n10 - n01), a_bn=f32(k_bn), n10=n10, n01=n01, Z=z, Z_names=NAMES,
                dominant_class=dominant, n_distinct_stream_images=len(set(stream.tolist())), stream_ids=[im.ids[i] for i in stream],
                pool_ids=[im.ids[i] for i in pool], steps=steps, lr=lr, n_updates_nominal=4 * steps, seconds=1.0, gradient_guard=0.002,
                versions=dict(python="invented", torch="invented", torchvision="invented", numpy="invented"), invented=True))
    return out


def write(records, path):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in records))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--non-finite", action="store_true")
    a = ap.parse_args()
    write(invented_records(a.seed, a.non_finite), a.out)
