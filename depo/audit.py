"""Support-dependent self-exclusion audit; no test data used in the diagnostic."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .config import ROOT, default_device, load_config, write_json
from .encoder import embed, leave_one_out_mean, training_profiles
from .inference import FrozenDirectionalEncoder
from .openset_data import load_data
from .rejector import calibrate, fit_bank, knn_distance, sample_bank
from .training import load_model


def score_bound(z, other, embedding_bound, epsilon=1e-12):
    a = np.maximum(np.linalg.norm(z, axis=1), np.linalg.norm(other, axis=1))
    return 2. * embedding_bound / (a + epsilon)


def summarize_bin(mask, **values):
    n = int(mask.sum())
    result = {"n": n}
    if n:
        for key, value in values.items():
            subset = np.asarray(value)[mask]
            result[key + "_mean"] = float(subset.mean())
            result[key + "_max"] = float(subset.max())
    return result


def select_probes(train, context, per_bin, seed):
    """Sample without removing the last reference candidate of any known class."""
    edge = train["edge_index"].numpy()
    deg_in, deg_out = (d.cpu().numpy() for d in context[1])
    support = np.minimum(deg_out[edge[0]], deg_in[edge[1]])
    labels = train["y"].numpy()
    protected = np.unique(labels, return_index=True)[1]
    allowed = np.ones(len(labels), bool)
    allowed[protected] = False
    rng = np.random.default_rng(seed)
    chunks = []
    for lo, hi in ((1, 1), (2, 10), (11, 100), (101, np.inf)):
        pool = np.flatnonzero(allowed & (support >= lo) & (support <= hi))
        if len(pool):
            chunks.append(rng.choice(pool, min(per_bin, len(pool)), replace=False))
    if not chunks:
        raise ValueError("No training probes available")
    probes = np.sort(np.concatenate(chunks))
    allowed[:] = True
    allowed[probes] = False
    return probes, np.flatnonzero(allowed), support[probes]


@torch.no_grad()
def audit(dataset, seed, per_bin=2000, device=None, root=ROOT):
    device = device or default_device()
    config = load_config(dataset)
    graphs, metadata = load_data(dataset, root)
    train, cal = graphs["train"], graphs["val_thr"]
    net, _, _ = load_model(dataset, "depo", seed, metadata, root, device)
    context = training_profiles(train, device)
    probes, candidates, support = select_probes(train, context, per_bin, seed)
    settings = config["rejection"]
    batch, k = config["training"]["batch_size"], settings["k"]
    bank_rows = candidates[sample_bank(train["y"].numpy()[candidates], settings["bank_size"], seed)]
    # Exclude audit probes from the bank to avoid trivial self-neighbors.
    bank = fit_bank(embed(net, train, context, batch, device, bank_rows, True),
                    "cpu" if str(device) == "cpu" else None)
    val_scores = knn_distance(bank, embed(net, cal, context, batch, device), (k,))[:, 0]
    tau = calibrate(val_scores, cal["y"].numpy(), metadata["K"], metadata["benign_id"],
                    settings["frr"])["tau"]
    mean_in, mean_out = context[0]
    deg_in, deg_out = context[1]
    width = net.n_features
    ws, _, wd = net.fc_edge.weight.detach().split(width, dim=1)
    op = lambda w: float(torch.linalg.matrix_norm(w.detach().cpu().double(), ord=2))
    ls, ld = op(ws) * op(net.fc_out.weight), op(wd) * op(net.fc_in.weight)
    edge = train["edge_index"][:, probes].to(device)
    x = train["edge_attr"][probes].to(device)
    src, dst = edge
    full_s, full_d = mean_out[src], mean_in[dst]
    loo_s = leave_one_out_mean(mean_out, deg_out, src, x)
    loo_d = leave_one_out_mean(mean_in, deg_in, dst, x)
    arr = lambda v: v.detach().cpu().numpy().astype(np.float64)
    norm = lambda v: arr(torch.linalg.vector_norm(v.double(), dim=1))
    ds, dd = norm(full_s - loo_s), norm(full_d - loo_d)
    ns, nd = arr(deg_out[src]), arr(deg_in[dst])
    profile_bound = lambda n: np.where(n == 1, 10., 20. / np.maximum(n, 1)) * np.sqrt(width)
    bound_s, bound_d = profile_bound(ns), profile_bound(nd)
    z = net(*context[0], edge, x, context[1], False).cpu().numpy()
    loo = net(*context[0], edge, x, context[1], True).cpu().numpy()
    cached = FrozenDirectionalEncoder(net, context).encode(src, dst, x).cpu().numpy()
    d = ls * ds + ld * dd
    embedding_delta = np.linalg.norm(z.astype(np.float64) - loo.astype(np.float64), axis=1)
    bound = score_bound(z.astype(np.float64), loo.astype(np.float64), d)
    r, r_loo = (knn_distance(bank, v, (k,))[:, 0] for v in (z, loo))
    score_delta = np.abs(r - r_loo)
    # Finite precision is monitored, not treated as exact arithmetic.
    tolerance = 1e-3
    certified = np.abs(r - tau) > bound + tolerance
    flips = (r > tau) != (r_loo > tau)
    role_asymmetry = (norm(mean_out[src] - mean_in[src]) + norm(mean_out[dst] - mean_in[dst])) / 2.
    rows = {}
    for label, mask in (("1", support == 1), ("2-10", (support >= 2) & (support <= 10)),
                        ("11-100", (support >= 11) & (support <= 100)), ("101+", support >= 101)):
        rows[label] = summarize_bin(
            mask, profile_delta_src=ds, profile_delta_dst=dd, role_asymmetry=role_asymmetry,
            profile_bound_excess=np.maximum(ds-bound_s, dd-bound_d),
            embedding_delta=embedding_delta, embedding_bound_excess=embedding_delta-d,
            score_delta=score_delta, score_bound=bound, score_bound_excess=score_delta-bound,
            certified=certified, rejection_flip=flips, certified_flip=certified & flips,
            cache_error=np.linalg.norm(cached.astype(np.float64)-z.astype(np.float64), axis=1))
    result = dict(dataset=config["dataset"], seed=seed, fit_fingerprint=metadata["fit_fingerprint"],
                  probes=len(probes), bank_actual=len(bank_rows), k=k, alpha=settings["frr"], tau=tau,
                  l_out=ls, l_in=ld, numerical_margin_tolerance=tolerance, bins=rows)
    path = Path(root) / "outputs" / config["dataset"] / "depo" / "audit" / f"seed_{seed}.json"
    write_json(path, result)
    print(path)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--per-bin", type=int, default=2000)
    parser.add_argument("--device", default=None)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.per_bin < 1:
        parser.error("--per-bin must be positive")
    audit(args.dataset, args.seed, args.per_bin, args.device, args.root)
