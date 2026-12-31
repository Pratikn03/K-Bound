"""POEM (protected online entropy matching), our own implementation of the published rules (METHODS.md, 3.2).

Bar, Shaer, Romano: Protected Test-Time Adaptation via Online Entropy Matching, NeurIPS 2024. No author code was
copied or run. The monitor works sample by sample in 64-bit on the processor and never sees a label.

  loss "full"    only samples with an entropy below LAMBDA; mean over the KEPT samples of
                 0.5 (Z - target)^2 exp(2 (LAMBDA - Z))
  loss "basic"   mean over the whole batch of 0.5 (Z - target)^2
Target and weight are constants in the gradient. One pass over the stream is the published way ("poem");
several passes ("replay") are ours.
"""
import math

import numpy as np

CLIP = 1.8                                   # D
GAMMA = 1.0 / (8.0 * math.sqrt(3.0))
DELAY = 100                                  # samples before the first model step
ALARM = 100.0                                # wealth at which the monitor would raise an alarm (reported only)
LAMBDA = 0.40 * math.log(1000.0)
MOMENTUM = 0.9


class SourceEntropies:
    """F and its inverse: linear interpolation through (distinct sorted source entropy, share at or below it)."""

    def __init__(self, entropies):
        e = np.asarray(entropies, np.float64)
        if not len(e) or not np.isfinite(e).all():
            raise ValueError("the source entropies must be finite numbers")
        self.q, counts = np.unique(e, return_counts=True)
        self.p = np.cumsum(counts) / len(e)

    def share(self, z):
        return np.interp(z, self.q, self.p)              # below q_1: p_1; above the largest: 1

    def entropy(self, v):
        return np.interp(v, self.p, self.q)              # below p_1: q_1


def adjusted(u, eps):
    """Q(u): the distribution function whose density on [0, 1] is the bet 1 + eps (u - 0.5)."""
    return 0.5 * eps * u * u + (1.0 - 0.5 * eps) * u


class Monitor:
    """The betting variable eps and the logarithm of the wealth, updated after every sample."""

    def __init__(self):
        self.eps = self.log_wealth = self.sum_squares = 0.0
        self.seen = 0

    def bet(self, u):
        """One sample. Returns the eps that was used for it. A u that is not a number changes nothing."""
        eps, first = self.eps, self.seen == 0
        self.seen += 1
        if not math.isfinite(u):
            return eps
        v = u - 0.5
        self.log_wealth += math.log1p(eps * v)
        if first:
            return eps                                   # the very first sample makes no update
        if eps * v > 0 and abs(eps) > CLIP:
            return eps                                   # gradient zero
        g = -v / (1.0 + eps * v)
        if g != 0.0:
            self.sum_squares += g * g
            self.eps = eps - GAMMA * g / math.sqrt(self.sum_squares)
        return eps


def watch_batch(monitor, source, z):
    """The monitor on one batch, in stream order. Returns (u, eps used, log wealth after, target entropy)."""
    u = np.asarray(source.share(z), np.float64)
    eps, wealth = np.empty(len(u)), np.empty(len(u))
    for j, uj in enumerate(u.tolist()):
        eps[j] = monitor.bet(uj)
        wealth[j] = monitor.log_wealth
    # with eps = 0 the target is the entropy itself inside the range of the source entropies
    target = np.where(eps == 0.0, np.clip(z, source.q[0], source.q[-1]), source.entropy(adjusted(u, eps)))
    return u, eps, wealth, target


def matching_loss(torch, z, target, loss):
    """(loss, number of samples used); the loss is None if the filter keeps no sample. z carries the gradient."""
    if loss == "basic":
        return (0.5 * (z - target) ** 2).mean(), len(z)
    if loss != "full":
        raise ValueError(loss)
    keep = z.detach() < LAMBDA
    n = int(keep.sum())
    if n == 0:
        return None, 0
    z, target = z[keep], target[keep]
    return (0.5 * (z - target) ** 2 * torch.exp(2.0 * (LAMBDA - z.detach()))).mean(), n


def entropy_of(torch, logits):
    """Entropy of each sample in 64-bit, with a gradient back to the 32-bit logits."""
    logp = torch.log_softmax(logits.double(), dim=1)
    return -(logp.exp() * logp).sum(1)


def poem_adapt(G, base, stream, lr, source, loss="full", passes=1):
    """Adapt a copy of `base` (made by the generator's own function). Returns (model, update norm, report)."""
    torch = G.torch
    m, ps, init = G._clone_for_tta(base)
    opt = torch.optim.SGD(ps, lr=lr, momentum=MOMENTUM)
    monitor = Monitor()
    rep = {"loss": loss, "steps": 0, "skipped_steps": 0, "samples_kept": 0, "samples_before_first_step": None,
           "eps_end": 0.0, "log_wealth_max": 0.0, "first_alarm": None, "loss_not_finite": False}
    all_u, all_eps, all_wealth, eps_by_pass, wealth_by_pass = [], [], [], [], []
    for _ in range(passes):
        for xb in stream:
            step = monitor.seen + len(xb) >= DELAY       # the batch that brings the count to 100 is used
            with torch.set_grad_enabled(step):
                z = entropy_of(torch, m(xb.contiguous()))
            u, eps, wealth, target = watch_batch(monitor, source, z.detach().cpu().numpy())
            all_u.append(u)
            all_eps.append(eps)
            all_wealth.append(wealth)
            if not step:
                continue
            value, kept = matching_loss(torch, z, torch.as_tensor(target, device=z.device), loss)
            if value is None:
                rep["skipped_steps"] += 1
                continue
            if not math.isfinite(value.item()):
                rep["loss_not_finite"] = True            # no step is made with such a loss
                continue
            opt.zero_grad()
            value.backward()
            opt.step()
            if rep["steps"] == 0:
                rep["samples_before_first_step"] = monitor.seen
            rep["steps"] += 1
            rep["samples_kept"] += kept
        eps_by_pass.append(monitor.eps)
        wealth_by_pass.append(monitor.log_wealth)
    arrays = {"u": np.concatenate(all_u), "eps": np.concatenate(all_eps), "log_wealth": np.concatenate(all_wealth)}
    alarm = np.flatnonzero(arrays["log_wealth"] >= math.log(ALARM))
    rep.update(eps_end=monitor.eps, log_wealth_max=float(arrays["log_wealth"].max()),
               first_alarm=int(alarm[0]) + 1 if len(alarm) else None)
    return m, G._upd_norm(ps, init), dict(record=rep, arrays=arrays, eps_by_pass=eps_by_pass,
                                          log_wealth_by_pass=wealth_by_pass)
