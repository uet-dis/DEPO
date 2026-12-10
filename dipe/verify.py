"""Check prepared data integrity and record exact evaluation provenance."""
import argparse
import hashlib
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch

from .config import ROOT, load_config, write_json
from .openset_data import load_data


def validate(graphs, meta):
    """Reject row reuse, invalid endpoints and unknown-label contamination."""
    seen = np.empty(0, dtype=np.int64)
    K, unseen = meta["K"], meta["unseen_node"]
    if sorted(meta["node_map"].values()) != list(range(unseen)) or meta["num_nodes"] != unseen + 1:
        raise ValueError("Invalid frozen endpoint map")
    result = {}
    train = graphs["train"]["edge_index"].numpy()
    degree_out = np.bincount(train[0], minlength=unseen + 1)
    degree_in = np.bincount(train[1], minlength=unseen + 1)
    for name, graph in graphs.items():
        ids = graph["row_id"].numpy()
        if len(np.unique(ids)) != len(ids) or np.intersect1d(seen, ids).size:
            raise ValueError(f"Duplicate or shared row IDs: {name}")
        seen = np.union1d(seen, ids)
        edge = graph["edge_index"].numpy()
        y = graph["y"].numpy()
        if not len(y) or (edge < 0).any() or (edge > unseen).any():
            raise ValueError(f"Empty or invalid split: {name}")
        if name == "train" and (edge == unseen).any():
            raise ValueError("Unseen sentinel in training")
        if name == "test_unknown":
            if not (y == K).all():
                raise ValueError("Invalid unknown labels")
        elif (y < 0).any() or (y >= K).any() or len(np.unique(y)) != K:
            raise ValueError(f"Known class coverage failure: {name}")
        x = graph["edge_attr"]
        if not torch.isfinite(x).all() or (x < meta["clip"][0]).any() or (x > meta["clip"][1]).any():
            raise ValueError(f"Invalid preprocessed features: {name}")
        covered = (degree_out[edge[0]] > 0).astype(int) + (degree_in[edge[1]] > 0).astype(int)
        digest = hashlib.sha256()
        for key in ("row_id", "edge_index", "edge_attr", "y", "y_unknown_id"):
            a = graph[key].contiguous().numpy()
            digest.update(f"{key}:{a.dtype}:{a.shape}".encode())
            digest.update(memoryview(a).cast("B"))
        result[name] = dict(n=len(y), sha256=digest.hexdigest(), class_counts=np.bincount(y,minlength=K+1),
                            coverage_counts=np.bincount(covered,minlength=3))
    return result


def verify(dataset, root=ROOT):
    graphs, meta = load_data(dataset, root)
    config = load_config(dataset)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    import pandas, sklearn, faiss
    report = dict(dataset=config["dataset"], commit=commit, dirty=dirty, config=config,
                  fit_fingerprint=meta["fit_fingerprint"], environment=dict(python=platform.python_version(),
                  numpy=np.__version__, torch=torch.__version__, pandas=pandas.__version__,
                  sklearn=sklearn.__version__, faiss=getattr(faiss,"__version__","unknown")),
                  splits=validate(graphs,meta))
    path = Path(root)/"outputs"/config["dataset"]/"data"/"verification.json"
    write_json(path,report)
    print(path)
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True)
    p.add_argument("--root",type=Path,default=ROOT)
    a=p.parse_args()
    verify(a.dataset,a.root)
