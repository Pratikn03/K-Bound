"""Label-free feasibility check of the MORPHEUS-style features described in notes/morpheus.md, section 5.

    python morpheus_feasibility_check.py --ckpt FOLDER/resnet18_cifar.pt --data-root FOLDER_WITH_CIFAR

It runs on the CPU and takes about a minute. It answers three questions only:
  1. Can the embedding in front of the last layer be read from the frozen model without changing the model?
  2. Are the candidate features finite on image sets of the sizes and compositions of the grid?
  3. Which candidate definitions carry almost no information on this model?

It measures no accuracy and no benefit, and it adapts nothing. Labels are used for two things only: to build the image
sets as the grid does (a class-balanced pool, a one-class stream), and for the class means of clean source images.
The image sets are drawn here with their own random numbers. They are not cells of the grid.

The formulas are our reading of the sources named in notes/morpheus.md. This file is a check, not the implementation
of the run.
"""
import argparse
import os
import sys
import time

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

P_DIM, CLASSES = 512, 10
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


def make_model(torch, tv, path):
    """The CIFAR ResNet-18 of the study: torchvision's ResNet-18 with a 3x3 first convolution and no max-pooling."""
    m = tv.models.resnet18(num_classes=CLASSES)
    m.conv1 = torch.nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = torch.nn.Identity()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()


def forward(torch, model, images):
    """Logits and the input of the last layer, for uint8 images [N, 32, 32, 3]. Evaluation mode, blocks of 512."""
    kept = []
    hook = model.fc.register_forward_pre_hook(lambda mod, inp: kept.append(inp[0].detach().double().numpy()))
    mean, std = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)
    out = []
    try:
        with torch.no_grad():
            for i in range(0, len(images), 512):
                x = torch.tensor(images[i:i + 512]).permute(0, 3, 1, 2).float() / 255.0
                out.append(model((x - mean) / std).double().numpy())
    finally:
        hook.remove()
    return np.concatenate(out), np.concatenate(kept)


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def features(Z, H, W, source_means):
    """Candidate features of one image set. Z: logits [N, 10]. H: embeddings [N, 512]. NaN where not defined."""
    nan = float("nan")
    n = len(Z)
    z = Z - Z.max(1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    f = {"entropy": float(-(p * np.log(np.clip(p, 1e-300, None))).sum(1).mean())}
    pseudo = Z.argmax(1)
    counts = np.bincount(pseudo, minlength=CLASSES)
    present = np.flatnonzero(counts)
    k = len(present)
    f.update(images=n, classes_present=k, classes_with_one_image=int((counts == 1).sum()),
             smallest_class=int(counts[present].min()))
    mu_g = H.mean(0)
    mu = np.stack([H[pseudo == c].mean(0) for c in present])
    M = (mu - mu_g).T                                           # 512 x k
    norms = np.linalg.norm(M, axis=0)
    f["nc1_text_mean_l1_norm"] = float(np.abs(H).sum(1).mean())
    f["mean_l2_norm"] = float(np.linalg.norm(H, axis=1).mean())
    f["mean_l1_distance_to_set_mean"] = float(np.abs(H - mu_g).sum(1).mean())
    # NC1, appendix reading: trace(Sigma_W pinv(Sigma_B)) / classes. Only the span of the centred class means matters.
    within = H - mu[np.searchsorted(present, pseudo)]
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    rank = int((S > S[0] * 1e-10).sum()) if k > 1 and S[0] > 0 else 0
    if rank:
        A = within @ U[:, :rank]                                # [N, rank]
        f["nc1_appendix"] = float((A * A).sum(0).dot(1.0 / S[:rank] ** 2) / n)   # = tr(Sigma_W pinv(Sigma_B)) / k
    else:
        f["nc1_appendix"] = nan
    f["within_class_variance_trace"] = float((within * within).sum() / n)
    # NC2: equal norms, and equal angles
    f["nc2_equinorm"] = float(norms.std() / norms.mean()) if k > 1 and norms.mean() > 0 else nan
    if k > 2 and norms.min() > 0:
        G = (M / norms).T @ (M / norms)
        off = G[~np.eye(k, dtype=bool)]
        f["nc2_equiangular"] = float(np.abs(off + 1.0 / (k - 1)).mean())
    else:
        f["nc2_equiangular"] = nan
    # NC3: class means against the weights of the last layer
    Wp = W[present].T                                           # 512 x k
    if k > 1 and np.linalg.norm(M) > 0:
        f["nc3"] = float(np.linalg.norm(Wp / np.linalg.norm(Wp) - M / np.linalg.norm(M)))
    else:
        f["nc3"] = nan
    # NC4: does the nearest class mean give the class that the network predicts?
    d = ((H[:, None, :] - mu[None, :, :]) ** 2).sum(2)
    f["nc4_agreement"] = float((present[d.argmin(1)] == pseudo).mean())
    # NC5 (NECO): mean absolute cosine between class means and the mean of the shifted set, means not centred
    f["nc5_source_means"] = float(np.mean([abs(cosine(m, mu_g)) for m in source_means]))
    f["nc5_same_set"] = float(np.mean([abs(cosine(m, mu_g)) for m in mu]))
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--corruption", default="gaussian_noise")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import torch
    import torchvision as tv
    torch.set_num_threads(a.threads)
    t_start = time.time()
    rng = np.random.default_rng(20261228)
    model = make_model(torch, tv, a.ckpt)
    W, b = model.fc.weight.detach().double().numpy(), model.fc.bias.detach().double().numpy()

    clean = tv.datasets.CIFAR10(a.data_root, train=False, download=False)
    xc, yc = clean.data, np.array(clean.targets)
    pick = np.concatenate([rng.choice(np.flatnonzero(yc == c), 200, replace=False) for c in range(CLASSES)])
    Zs, Hs = forward(torch, model, xc[pick])
    print(f"torch {torch.__version__}, CPU, {a.threads} threads; corruption type {a.corruption}")
    print(f"embedding: {Hs.shape[1]} numbers per image, smallest value {Hs.min():.3g} (not negative: {bool(Hs.min() >= 0)})")
    print(f"logits rebuilt from the embedding and the last layer: largest difference {np.abs(Hs @ W.T + b - Zs).max():.2e}")
    source_means = np.stack([Hs[yc[pick] == c].mean(0) for c in range(CLASSES)])      # true labels of clean images

    X = np.load(os.path.join(a.data_root, "CIFAR-10-C", f"{a.corruption}.npy"), mmap_mode="r")
    Y = np.load(os.path.join(a.data_root, "CIFAR-10-C", "labels.npy")).astype(int)
    sets = [("clean pool, 2000, balanced", xc[pick])]
    for sev in (1, 5):
        x, y = np.asarray(X[(sev - 1) * 10000:sev * 10000]), Y[(sev - 1) * 10000:sev * 10000]
        pool = np.concatenate([rng.choice(np.flatnonzero(y == c), 200, replace=False) for c in range(CLASSES)])
        rest = np.setdiff1d(np.arange(10000), pool)
        sets.append((f"severity {sev}: pool, 2000, balanced", x[pool]))
        for size in (800, 64, 32):
            sets.append((f"severity {sev}: stream, {size}, mixed classes", x[rng.choice(rest, size, replace=False)]))
            major = int(rng.integers(CLASSES))
            maj, oth = rest[y[rest] == major], rest[y[rest] != major]
            big = int(size * 0.85)
            mix = np.concatenate([rng.choice(maj, min(big, len(maj)), replace=True),
                                  rng.choice(oth, size - min(big, len(maj)), replace=True)])
            sets.append((f"severity {sev}: stream, {size}, 85% one class", x[mix]))
            sets.append((f"severity {sev}: stream, {size}, one class", x[rng.choice(maj, size, replace=True)]))
    rows = []
    for name, images in sets:
        t = time.time()
        Z, H = forward(torch, model, images)
        t_model = time.time() - t
        t = time.time()
        f = features(Z, H, W, source_means)
        rows.append((name, f, t_model, time.time() - t))
    keys = [k for k in rows[0][1]]
    for name, f, t_model, t_feat in rows:
        print(f"\n{name}   (model {t_model:.2f} s, features {t_feat:.3f} s)")
        for k in keys:
            v = f[k]
            print(f"  {k:32s} {v:.5g}" if isinstance(v, float) else f"  {k:32s} {v}")
    bad = sorted({k for _, f, _, _ in rows for k in keys if isinstance(f[k], float) and not np.isfinite(f[k])})
    print("\nfeatures that are not defined on at least one set:", ", ".join(bad) if bad else "none")
    for k in ("nc5_same_set", "nc5_source_means", "nc4_agreement"):
        v = [f[k] for _, f, _, _ in rows]
        print(f"range of {k} over the {len(rows)} sets: {min(v):.4f} to {max(v):.4f}")
    print(f"total time: {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
