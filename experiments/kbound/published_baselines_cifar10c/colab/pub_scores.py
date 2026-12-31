"""Published label-free accuracy estimators, computed from softmax outputs.

Formulas, sources and deviations: METHODS.md, one folder up.
Needs numpy and scipy only. torch is reached through the generator module (G.torch).
"""
import copy
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax, xlogy

STATUS = "final"
KEYS = ["ac", "doc", "atc_mc", "atc_ne", "cot", "nuc", "aetta",
        "ac_ts", "doc_ts", "atc_mc_ts", "atc_ne_ts", "cot_ts", "nuc_ts", "nuc_t04"]
PRIMARY = ["ac", "doc", "atc_mc_ts", "atc_ne_ts", "cot_ts", "nuc_t04", "aetta"]

T_BOUNDS = (0.05, 20.0)                 # range of the fitted temperature
NUC_TEMPERATURE = 0.4                   # fixed temperature of the nuclear-norm paper
AETTA_DROPOUT = {10: 0.4, 100: 0.3, 200: 0.3, 1000: 0.2}   # rates of the authors' code, by classes
AETTA_PASSES = 10
AETTA_ALPHA = 3


# ---------------------------------------------------------------- model outputs
def _refuse_running_statistics(model, train_mode, who):
    """Training mode would change the running statistics of a frozen model, so it is refused."""
    if train_mode and any(getattr(m, "running_mean", None) is not None for m in model.modules()):
        raise ValueError(f"{who}: a model with running statistics must be in evaluation mode")


def probabilities(G, model, x, train_mode):
    """Softmax outputs [N, K], float64, from the same forward passes as G.acc_on.

    The softmax is taken in float64 on the CPU, so two different float32 logits do not
    become equal by rounding and argmax over the result is the argmax over the logits.
    """
    _refuse_running_statistics(model, train_mode, "probabilities")
    model.train() if train_mode else model.eval()
    out = []
    with G.torch.no_grad():
        for i in range(0, len(x), G.EVAL_CHUNK):
            out.append(model(x[i:i + G.EVAL_CHUNK]).cpu().double().softmax(1).numpy())
    return np.concatenate(out)


def _labels(y):
    if hasattr(y, "detach"):
        y = y.detach().cpu().numpy()
    return np.asarray(y).astype(np.int64).ravel()


def accuracy(p, y):
    y = _labels(y)
    if len(y) != len(p):
        raise ValueError("p and y have different lengths")
    return float(np.mean(np.argmax(p, axis=1) == y))


# ---------------------------------------------------------------- scores
def _max_confidence(p):
    return p.max(axis=1)


def _negative_entropy(p):
    return xlogy(p, p).sum(axis=1)          # 0 log 0 = 0


def _atc_threshold(scores, n_errors):
    """t = the (n_errors + 1)-th smallest source score, so n_errors points lie below t.

    Ties at t: fewer points lie below t; tied points count as correct.
    No errors: t is the smallest source score. All errors: t is the next float64 number
    above the largest source score, so every source point lies below t and t is finite.
    """
    s = np.sort(scores)
    return float(s[n_errors] if n_errors < len(s) else np.nextafter(s[-1], np.inf))


def _log(p):
    return np.log(np.maximum(p, np.finfo(np.float64).tiny))      # finite also where p = 0


def _at_temperature(p, temperature):
    """softmax(logits / T), from p = softmax(logits): log p and the logits differ by a row constant."""
    return softmax(_log(p) / temperature, axis=1)


def _fit_temperature(p, y):
    """T in T_BOUNDS with the smallest negative log-likelihood of the labels y.

    The likelihood is convex in b = 1/T. Its slope in b is
    mean(E_b[z] - z_y) with z = log p; the root of the slope is found by Brent's method.
    If the slope has no root inside the bounds, the better bound is returned.
    """
    z = _log(p)
    target = z[np.arange(len(y)), y].mean()

    def slope(b):
        return float((softmax(b * z, axis=1) * z).sum(axis=1).mean() - target)

    lo, hi = 1.0 / T_BOUNDS[1], 1.0 / T_BOUNDS[0]
    if slope(lo) >= 0:
        return T_BOUNDS[1]
    if slope(hi) <= 0:
        return T_BOUNDS[0]
    return float(1.0 / brentq(slope, lo, hi, xtol=1e-12, rtol=1e-12))


def _source_values(p, wrong):
    conf = _max_confidence(p)
    return float(conf.mean()), _atc_threshold(conf, wrong), _atc_threshold(_negative_entropy(p), wrong)


def source_reference(p_src, y_src):
    """What estimates() needs from labelled source data. Not-finite outputs give NaN, never an error."""
    p = np.asarray(p_src, dtype=np.float64)
    y = _labels(y_src)
    ref = {"acc": accuracy(p, y),
           "class_counts": [int(c) for c in np.bincount(y, minlength=p.shape[1])],
           "n": int(len(y))}
    names = ["ac", "t_mc", "t_ne", "T", "ac_ts", "t_mc_ts", "t_ne_ts"]
    if not np.isfinite(p).all():
        ref.update({k: math.nan for k in ["acc"] + names})
        return ref
    wrong = int(np.sum(np.argmax(p, axis=1) != y))
    temperature = _fit_temperature(p, y)
    values = [*_source_values(p, wrong), temperature,
              *_source_values(_at_temperature(p, temperature), wrong)]
    ref.update(zip(names, values))
    return ref


def _scores(p, acc, ac_src, t_mc, t_ne, counts):
    conf = _max_confidence(p)
    ac = float(conf.mean())
    return {"ac": ac,
            "doc": float(acc - (ac_src - ac)),
            "atc_mc": float(np.mean(conf >= t_mc)),
            "atc_ne": float(np.mean(_negative_entropy(p) >= t_ne)),
            "cot": float(1.0 - _cot_cost(p, counts)),
            "nuc": _nuclear_norm(p)}


def estimates(p_tgt, ref):
    """Every key of KEYS except aetta. NaN for all of them if any input is not finite."""
    p = np.asarray(p_tgt, dtype=np.float64)
    if not (np.isfinite(p).all() and math.isfinite(ref["ac"])):
        return {k: math.nan for k in KEYS if k != "aetta"}
    raw = _scores(p, ref["acc"], ref["ac"], ref["t_mc"], ref["t_ne"], ref["class_counts"])
    cal = _scores(_at_temperature(p, ref["T"]), ref["acc"], ref["ac_ts"], ref["t_mc_ts"], ref["t_ne_ts"],
                ref["class_counts"])
    raw.update({k + "_ts": v for k, v in cal.items()})
    raw["nuc_t04"] = _nuclear_norm(_at_temperature(p, NUC_TEMPERATURE))
    return raw


def _nuclear_norm(p):
    n, k = p.shape
    return float(np.linalg.svd(p, compute_uv=False).sum() / math.sqrt(min(n, k) * n))


# ---------------------------------------------------------------- optimal transport
def _cot_cost(p, class_counts):
    """Exact optimal-transport cost between the rows of p and one-hot labels.

    For a probability vector p_i and the one-hot vector e_j the cost is
    ||p_i - e_j||_inf = 1 - p_ij, so the problem is to give every row one class, with fixed
    class totals, at the largest total p_ij. If the two samples have different sizes, rows
    are repeated until the class totals are whole numbers; this leaves the cost unchanged.
    """
    counts = np.asarray(class_counts, dtype=np.int64)
    n_rows, n_src = len(p), int(counts.sum())
    if len(counts) != p.shape[1] or n_src == 0 or counts.min() < 0:
        raise ValueError("class_counts does not fit the predictions")
    g = math.gcd(n_rows, n_src)
    if n_src // g > 1:
        p = np.repeat(p, n_src // g, axis=0)
    assign, _ = _transport(p, counts * (n_rows // g))
    # sum over j != assigned class = 1 - p_ij for rows that sum to one
    return float(np.mean(1.0 - p[np.arange(len(p)), assign]))


def _transport(p, cap):
    """Row classes that maximise sum p[i, class_i] with exactly cap[j] rows in class j.

    1. Class prices v from a few coordinate sweeps; every row takes argmax_j p_ij - v_j.
       Such an assignment is optimal for the class totals that it happens to have.
    2. While totals are wrong, one row is moved along each edge of a cheapest path from an
       overfull to an underfull class (successive shortest paths). Optimality is kept at
       each step, so the final assignment is optimal, not approximate.
    Deterministic: ties go to the lowest index. Returns (classes, number of paths).
    """
    n, k = p.shape
    cap = np.asarray(cap, dtype=np.int64)
    if cap.sum() != n:
        raise ValueError("class totals do not sum to the number of rows")
    if k == 1:
        return np.zeros(n, dtype=np.int64), 0

    v = np.zeros(k)
    for _ in range(6):
        for j in range(k):
            q = p - v
            q[:, j] = -np.inf
            gain = p[:, j] - q.max(axis=1)              # row takes j if gain > v_j
            c = int(cap[j])
            if c == 0:
                v[j] = gain.max() + 1.0
            elif c == n:
                v[j] = gain.min() - 1.0
            else:
                part = np.partition(gain, (n - c - 1, n - c))
                v[j] = 0.5 * (part[n - c - 1] + part[n - c])
    assign = np.argmax(p - v, axis=1)
    excess = np.bincount(assign, minlength=k) - cap

    # cost[a, b]: smallest loss from moving one row of class a to class b; row[a, b]: that row
    cost = np.full((k, k), np.inf)
    row = np.zeros((k, k), dtype=np.int64)

    def refresh(a):
        idx = np.flatnonzero(assign == a)
        if len(idx) == 0:
            cost[a] = np.inf
            return
        loss = p[idx, a][:, None] - p[idx]
        best = loss.argmin(axis=0)
        cost[a] = loss[best, np.arange(k)]
        row[a] = idx[best]
        cost[a, a] = np.inf

    for a in range(k):
        refresh(a)
    paths = 0
    while excess.any():
        dist = np.where(excess > 0, 0.0, np.inf)
        prev = np.full(k, -1)
        for _ in range(k):                              # Bellman-Ford over the classes
            through = dist[:, None] + cost
            a = through.argmin(axis=0)
            new = through[a, np.arange(k)]
            better = new < dist - 1e-13                 # ignore rounding noise
            if not better.any():
                break
            dist[better] = new[better]
            prev[better] = a[better]
        b = int(np.argmin(np.where(excess < 0, dist, np.inf)))
        path = [b]
        while prev[path[-1]] >= 0:
            path.append(int(prev[path[-1]]))
            if len(path) > k:
                raise RuntimeError("transport solver: cycle found")
        path.reverse()
        if len(path) < 2 or excess[path[0]] <= 0:
            raise RuntimeError("transport solver: no path found")
        moves = [(row[s, t], t) for s, t in zip(path[:-1], path[1:])]
        for i, t in moves:
            assign[i] = t
        excess[path[0]] -= 1
        excess[b] += 1
        for a in path:
            refresh(a)
        paths += 1
    return assign, paths


# ---------------------------------------------------------------- AETTA
def _aetta_block_error(pred, drop):
    """Corrected error of one block. pred: [B] classes without dropout; drop: [passes, B, K] softmax."""
    k = drop.shape[2]
    disagreement = float(np.mean(drop.argmax(axis=2) != pred[None]))
    mean = drop.mean(axis=(0, 1))
    entropy = float(-(mean * np.log(mean + 1e-6)).sum())
    ratio = max(entropy / math.log(k), 1e-6)       # the entropy of a one-class block is about -1e-6
    return min(max(disagreement / ratio ** AETTA_ALPHA, 0.0), 1.0 - 1.0 / k)


def aetta(G, model, x, num_classes, seed, train_mode=None):
    """AETTA estimate of the accuracy of one fixed model on the pool x.

    Blocks and mode are those of probabilities(), so the predictions without dropout are the
    measured ones. train_mode None: the mode the model is in. Works on a deep copy. The torch
    random state is seeded with `seed` for the call and restored afterwards.
    """
    torch = G.torch
    train_mode = bool(model.training if train_mode is None else train_mode)
    net = copy.deepcopy(model)
    _refuse_running_statistics(net, train_mode, "aetta")
    rate, active = AETTA_DROPOUT[int(num_classes)], [False]

    def drop(module, inputs, output):
        return torch.nn.functional.dropout(output, p=rate, training=True) if active[0] else None

    for stage in (net.layer1, net.layer2, net.layer3, net.layer4):
        stage.register_forward_hook(drop)

    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    on_mps = getattr(getattr(x, "device", None), "type", "") == "mps"
    mps = torch.mps.get_rng_state() if on_mps else None
    try:
        torch.manual_seed(int(seed))
        total = 0.0
        for i in range(0, len(x), G.EVAL_CHUNK):
            xb = x[i:i + G.EVAL_CHUNK]
            active[0] = False
            p = probabilities(G, net, xb, train_mode)
            active[0] = True
            d = np.stack([probabilities(G, net, xb, train_mode) for _ in range(AETTA_PASSES)])
            if not (np.isfinite(p).all() and np.isfinite(d).all()):
                return math.nan
            total += len(xb) * _aetta_block_error(p.argmax(axis=1), d)
        return float(1.0 - total / len(x))
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        if mps is not None:
            torch.mps.set_rng_state(mps)
