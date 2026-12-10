"""Raw baseline and predeclared missing-profile fallback, on fixed prepared splits.

No selection from test metrics. Fallback uses flow-only when either directional
profile is absent; route-specific known validation scores calibrate the thresholds.
A route with fewer than 100 calibration flows uses that model's pooled threshold.
"""
import argparse
from pathlib import Path

import numpy as np

from .classifier import classify, fit_extra_trees
from .config import ROOT, default_device, load_config, write_json
import torch
from .evaluation import EVAL_SPLITS, build_bank, evaluation_state, metrics
from .openset_data import load_data
from .rejector import calibrate, decide, fit_bank, knn_distance, sample_bank


def raw_outputs(graphs, metadata, seed, settings, backend):
    train = graphs["train"]
    x, y = train["edge_attr"].numpy(), train["y"].numpy()
    model = fit_extra_trees(x, y, metadata["K"], seed)
    indices = sample_bank(y, settings["bank_size"], seed)
    bank = fit_bank(x[indices], backend)
    scores, preds = {}, {}
    for name in EVAL_SPLITS:
        z = graphs[name]["edge_attr"].numpy()
        scores[name] = knn_distance(bank, z, (settings["k"],))[:, 0]
        preds[name] = classify(model, z)
    return scores, preds


def encoded_outputs(dataset, encoder, seed, root, device, data, settings):
    state = evaluation_state(dataset, encoder, seed, root, device, data)
    bank, _ = build_bank(state, settings["bank_size"], "cpu" if str(device) == "cpu" else None)
    scores = {name: knn_distance(bank, z, (settings["k"],))[:, 0] for name, z in state["z"].items()}
    return scores, state["predictions"]


def coverage_routes(graphs):
    train = graphs["train"]
    src, dst = train["edge_index"]
    deg_in = torch.bincount(dst, minlength=train["num_nodes"])
    deg_out = torch.bincount(src, minlength=train["num_nodes"])
    result = {}
    for name in EVAL_SPLITS:
        src, dst = graphs[name]["edge_index"]
        result[name] = ((deg_out[src] > 0) & (deg_in[dst] > 0)).numpy()
    return result


def route_threshold(scores, mask, alpha, minimum=100):
    chosen = scores[mask] if mask.sum() >= minimum else scores
    if not len(chosen):
        raise ValueError("Missing calibration scores")
    return float(np.quantile(chosen, 1-alpha)), bool(mask.sum() < minimum)


def route_outputs(context, flow, routes, alpha):
    # Each score is centered at its own calibrated threshold; reject if positive.
    cs, cp = context
    fs, fp = flow
    t1, b1 = route_threshold(cs["val_thr"], routes["val_thr"], alpha)
    t0, b0 = route_threshold(fs["val_thr"], ~routes["val_thr"], alpha)
    scores = {n: np.where(routes[n], cs[n]-t1, fs[n]-t0) for n in EVAL_SPLITS}
    preds = {n: np.where(routes[n], cp[n], fp[n]) for n in EVAL_SPLITS}
    return scores,preds,dict(context_tau=t1,flow_tau=t0,context_pooled=b1,flow_pooled=b0,
                            context_calibration_n=int(routes["val_thr"].sum()),
                            flow_calibration_n=int((~routes["val_thr"]).sum()))


def run(dataset, seed, method, root=ROOT, device=None):
    device = device or default_device()
    config = load_config(dataset)
    graphs, metadata = data = load_data(dataset, root)
    settings = config["rejection"]
    route_info = None
    if method == "raw":
        scores, preds = raw_outputs(graphs, metadata, seed, settings, "cpu" if str(device) == "cpu" else None)
    elif method == "fallback":
        ctx = encoded_outputs(dataset, "dipe", seed, root, device, data, settings)
        flo = encoded_outputs(dataset, "flow-only", seed, root, device, data, settings)
        routes = coverage_routes(graphs)
        scores, preds, route_info = route_outputs(ctx, flo, routes, settings["frr"])
    else:
        raise ValueError(method)
    K = metadata["K"]
    if method == "fallback":
        threshold = dict(tau=0., by_class=np.zeros(K), fallback_classes=[], rule="global")
    else:
        threshold = calibrate(scores["val_thr"], graphs["val_thr"]["y"].numpy(), K,
                              metadata["benign_id"], settings["frr"])
    result = metrics(scores["test_known"], scores["test_unknown"], preds["test_known"], preds["test_unknown"],
                     graphs["test_known"]["y"].numpy(), threshold, metadata)
    result.update(dataset=config["dataset"], seed=seed, method=method, fit_fingerprint=metadata["fit_fingerprint"],
                  settings=settings, calibration_frr=float((decide(scores["val_thr"],preds["val_thr"],threshold,K)==K).mean()),
                  route_info=route_info)
    if route_info is not None:
        result["context_coverage"] = {n:float(routes[n].mean()) for n in EVAL_SPLITS}
    path = Path(root)/"outputs"/config["dataset"]/"comparison"/method/f"seed_{seed}.json"
    write_json(path,result)
    print(path)
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True)
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--method",choices=["raw","fallback"],required=True)
    p.add_argument("--device",default=None)
    p.add_argument("--root",type=Path,default=ROOT)
    a=p.parse_args()
    run(a.dataset,a.seed,a.method,a.root,a.device)
