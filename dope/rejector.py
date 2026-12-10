# The rejector: reference bank, k-NN distance, threshold on val_thr and the K+1 decision, plus the MSP and
# energy scores of the head used for comparison.
import numpy as np
import torch

THRESHOLD_RULES = ("global", "per_class", "benign_attack", "class_balanced")


# Reference bank

def sample_bank(y, max_n, seed):
    # Training rows of the bank: proportional allocation by largest remainder, at least one row per class.
    y = np.asarray(y)
    max_n = int(max_n)
    if max_n <= 0:
        raise ValueError("Bank size must be positive")
    if len(y) <= max_n:
        return np.arange(len(y), dtype=np.int64)
    classes, counts = np.unique(y, return_counts=True)
    if max_n < len(classes):
        raise ValueError("Bank size must cover every class")
    quota = max_n * counts.astype(np.float64) / counts.sum()
    alloc = np.minimum(counts, np.maximum(1, np.floor(quota).astype(np.int64)))
    while alloc.sum() < max_n:
        eligible = np.flatnonzero(alloc < counts)
        alloc[eligible[np.argmax(quota[eligible] - alloc[eligible])]] += 1
    while alloc.sum() > max_n:
        eligible = np.flatnonzero(alloc > 1)
        alloc[eligible[np.argmax(alloc[eligible] - quota[eligible])]] -= 1
    rng, chunks = np.random.default_rng(int(seed)), []
    for c, n_take in zip(classes, alloc):
        rows = np.flatnonzero(y == c)
        chunks.append(rows if n_take == len(rows) else rng.choice(rows, int(n_take), replace=False))
    idx = np.sort(np.concatenate(chunks)).astype(np.int64, copy=False)
    assert len(idx) == max_n and len(np.unique(y[idx])) == len(classes)
    return idx


def build_index(bank, backend=None):
    # Exact flat L2 index, on the GPU when one is available (the cost is queries x bank, so a small bank searched by
    # millions of flows is slow on the CPU too).
    import faiss
    gpus = faiss.get_num_gpus() if hasattr(faiss, "get_num_gpus") else 0
    use_gpu = backend == "gpu" or (backend is None and gpus > 0)
    if use_gpu and not gpus:
        raise RuntimeError("FAISS GPU backend is unavailable")
    if use_gpu:
        resources = faiss.StandardGpuResources()
        resources.setTempMemory(512 * 1024 * 1024)
        index = faiss.index_cpu_to_gpu(resources, 0, faiss.IndexFlatL2(bank.shape[1]))
    else:
        index, resources = faiss.IndexFlatL2(bank.shape[1]), None
    index.add(bank)
    return index, resources, "gpu" if use_gpu else "cpu"


def normalize(z):
    z = np.asarray(z, dtype=np.float32)
    return np.ascontiguousarray(z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12), dtype=np.float32)


def fit_bank(z, backend=None):
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return build_index(normalize(np.ascontiguousarray(np.asarray(z, dtype=np.float32))), backend)


def knn_distance(bank, z, ks=(1,)):
    # Euclidean distance to the k-th nearest normalized bank vector (FAISS returns squares).
    if not ks or min(ks) < 1 or max(ks) > bank[0].ntotal:
        raise ValueError("Require 1 <= k <= actual reference bank size")
    q = normalize(z)
    out = np.empty((len(q), len(ks)), np.float64)
    columns = np.array(ks) - 1
    for start in range(0, len(q), 50_000):
        d2, _ = bank[0].search(q[start:start + 50_000], max(ks))
        out[start:start + 50_000] = np.sqrt(np.maximum(d2[:, columns], 0.)).astype(np.float64)
    return out


# Threshold and decision

def calibrate(scores, labels, K, benign_id, frr=.01, rule="global", *, predictions=None):
    # Use the same predicted groups at calibration and inference; class_balanced uses true labels.
    # per_class falls back to the pooled value below 100 flows.
    if not 0 < frr < 1:
        raise ValueError("frr must lie in (0, 1)")
    scores, labels = np.asarray(scores), np.asarray(labels)
    if scores.ndim != 1 or labels.shape != scores.shape or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Calibration requires finite one-dimensional scores and aligned labels")
    if rule in ("per_class", "benign_attack"):
        predictions = np.asarray(predictions)
        if predictions.shape != scores.shape or not np.isin(predictions, np.arange(K)).all():
            raise ValueError("Predicted calibration groups required for group-specific thresholds")
    pooled = float(np.quantile(scores, 1 - frr))
    tau, fallback = np.full(K, pooled), []
    if rule == "per_class":
        for c in range(K):
            selected = scores[predictions == c]
            if len(selected) >= 100:
                tau[c] = float(np.quantile(selected, 1 - frr))
            else:
                fallback.append(c)
    elif rule == "benign_attack":
        for is_benign in (True, False):
            selected = scores[(predictions == benign_id) == is_benign]
            value = float(np.quantile(selected, 1 - frr)) if len(selected) else pooled
            tau[(np.arange(K) == benign_id) == is_benign] = value
    elif rule == "class_balanced":
        # Smallest score whose class-averaged tail mass is at most frr.
        _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
        weight = 1. / (len(counts) * counts[inverse.ravel()])
        order = np.argsort(scores, kind="stable")
        j = min(int(np.searchsorted(np.cumsum(weight[order]), 1 - frr - 1e-12)), len(order) - 1)
        pooled = float(scores[order[j]])
        tau[:] = pooled
    elif rule != "global":
        raise ValueError(f"Unknown threshold rule {rule!r}")
    return dict(tau=pooled, by_class=tau, fallback_classes=fallback, rule=rule)


def decide(scores, predictions, threshold, K):
    # Reject only when the score exceeds the threshold; ties are accepted.
    if threshold["rule"] in ("per_class", "benign_attack"):
        tau = threshold["by_class"][predictions]
    else:
        tau = threshold["tau"]
    return np.where(scores > tau, K, predictions).astype(np.int64)


# Scores from the head's logits

def logit_ood_scores(logits):
    # Higher means more unknown: MSP = 1 - max softmax, energy = -logsumexp (T = 1).
    logits = np.asarray(logits, dtype=np.float64)
    top = logits.max(axis=1, keepdims=True)
    logsumexp = top.squeeze(1) + np.log(np.exp(logits - top).sum(axis=1))
    probability = np.exp(logits - logsumexp[:, None])
    return dict(msp=1. - probability.max(axis=1), energy=-logsumexp)
