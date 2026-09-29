# Rejector analysis on trained models, without retraining: k, alpha, threshold rules, bank size and
# allocation, and MSP/energy; the tables of the paper and the points of Fig. 4. `python main.py analyze`.
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from .config import DATASETS, ROOT, dataset_name, load_config
from .encoder import embed
from .evaluation import evaluation_state, print_table, ranking_metrics
from .rejector import calibrate, decide, fit_bank, knn_distance, logit_ood_scores, sample_bank

def analysis_metrics(scores, source, state, frr, rule, ranking):
    metadata, graphs, predictions = state["metadata"], state["graphs"], state["predictions"]
    K, benign_id = metadata["K"], metadata["benign_id"]
    threshold = calibrate(scores[source], graphs[source]["y"].numpy(), K, benign_id, frr, rule)
    known = decide(scores["test_known"], predictions["test_known"], threshold, K)
    unknown = decide(scores["test_unknown"], predictions["test_unknown"], threshold, K)
    known_y = graphs["test_known"]["y"].numpy()
    truth, prediction = np.r_[known_y, np.full(len(unknown), K)], np.r_[known, unknown]
    cm = np.bincount(truth * (K + 1) + prediction, minlength=(K + 1) ** 2).reshape(K + 1, K + 1)
    tp = np.diag(cm).astype(np.float64)
    denominator = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
    precision = (unknown == K).sum() / max(1, int((prediction == K).sum()))
    recall = float((unknown == K).mean())
    attack, rejected = known_y != benign_id, known == K
    source_final = decide(scores[source], predictions[source], threshold, K)
    return dict(
        tau=threshold["tau"], kp1_all=float(f1.mean()),
        closed_known_macro_f1=state["closed_known_macro_f1"],
        unk_precision=float(precision), unk_recall=recall,
        unk_f1=2 * precision * recall / (precision + recall) if precision + recall else 0.,
        known_fr=float(rejected.mean()),
        benign_frr=float(rejected[~attack].mean()) if (~attack).any() else None,
        known_attack_frr=float(rejected[attack].mean()) if attack.any() else None,
        assigned_unknown_rate=float((prediction == K).mean()),
        val_frr_actual=float((source_final == K).mean()),
        fallback_classes=",".join(map(str, threshold["fallback_classes"])), **ranking)


def analyze_seed(dataset, encoder, seed, root=ROOT, state=None, data=None, context=None):
    # Full DIPE sweeps all bank sizes and both allocations; the other encoders use the default bank.
    state = state or evaluation_state(dataset, encoder, seed, root, data=data, context=context)
    config, metadata, graphs = state["config"], state["metadata"], state["graphs"]
    grid, default_bank = config["analysis"], config["rejection"]["bank_size"]
    known_y = graphs["test_known"]["y"].numpy()
    state["closed_known_macro_f1"] = float(f1_score(known_y, state["predictions"]["test_known"],
                                                    labels=list(range(metadata["K"])), average="macro",
                                                    zero_division=0))
    sizes = tuple(grid["bank_sizes"]) if encoder == "dipe" else (default_bank,)
    allocations = ("proportional", "equal") if encoder == "dipe" else ("proportional",)
    ks = tuple(grid["k_values"])
    y = graphs["train"]["y"].numpy()
    banks = {(size, allocation): sample_bank(y, size, allocation, seed)
             for size in sizes for allocation in allocations}
    if min(map(len, banks.values())) < max(ks):
        raise ValueError("The neighbor grid exceeds the bank size")
    # Embed the union of all bank rows once; one search with max(k) serves every k.
    union = np.unique(np.concatenate(list(banks.values())))
    z_union = embed(state["encoder"], graphs["train"], state["context"], config["training"]["batch_size"],
                    state["device"], union, state["encoder"].leave_one_out)
    base = dict(dataset=dataset_name(dataset), encoder=encoder, seed=seed)
    sweep, composition, source_rows = [], [], []
    for (size, allocation), indices in banks.items():
        backend = "gpu" if torch.cuda.is_available() else None
        bank = fit_bank(z_union[np.searchsorted(union, indices)], backend)
        columns = {n: knn_distance(bank, z, ks) for n, z in state["z"].items()}
        composition += [dict(base, bank_requested=size, bank_actual=len(indices), allocation=allocation,
                             class_name=name, n=int((y[indices] == c).sum()))
                        for c, name in enumerate(metadata["classes"])]
        for column, k in enumerate(ks):
            scores = {n: v[:, column] for n, v in columns.items()}
            ranking = ranking_metrics(scores["test_known"], scores["test_unknown"], known_y,
                                      metadata["benign_id"])
            for frr in grid["frr_values"]:
                for rule in grid["threshold_rules"]:
                    sweep.append(dict(base, method="knn", bank_requested=size, bank_actual=len(indices),
                                      allocation=allocation, k=k, frr_nominal=frr, tau_mode=rule,
                                      **analysis_metrics(scores, "val_thr", state, frr, rule, ranking)))
                if size == default_bank and allocation == "proportional":
                    # Threshold set on E_sel instead of E_thr, for the protocol check.
                    for source in ("val_sel", "val_thr"):
                        source_rows.append(dict(base, tau_source=source, k=k, frr_nominal=frr,
                                                **analysis_metrics(scores, source, state, frr, "global",
                                                                   ranking)))
        del bank
    logit_rows = []
    for method in ("msp", "energy"):
        scores = {n: logit_ood_scores(v)[method] for n, v in state["logits"].items()}
        ranking = ranking_metrics(scores["test_known"], scores["test_unknown"], known_y, metadata["benign_id"])
        for frr in grid["frr_values"]:
            for rule in grid["threshold_rules"]:
                logit_rows.append(dict(base, method=method, frr_nominal=frr, tau_mode=rule,
                                       **analysis_metrics(scores, "val_thr", state, frr, rule, ranking)))
    folder = Path(root) / "outputs" / dataset_name(dataset) / encoder / "analysis" / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    tables = dict(sweep=sweep, logit_rejectors=logit_rows, threshold_source=source_rows,
                  bank_composition=composition)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False, encoding="utf-8")
    return {name: pd.DataFrame(rows) for name, rows in tables.items()}


# Tables over seeds

ANALYSIS_TITLES = dict(neighbors="Neighbor count k (default alpha and bank)",
                       rejection_target="Rejection target alpha (k = 1)",
                       bank="Bank size and allocation (k = 1)",
                       threshold_rules="Threshold rules (k = 1)",
                       matched="1-NN distance against MSP and energy of the head",
                       threshold_source="Threshold set on val_sel or val_thr (k = 1)")


def select_analysis(sweep, logits, sources, config):
    # Keep the operating points behind the paper tables and Fig. 4; `panel` names the Fig. 4 panel.
    frr, bank_size = config["rejection"]["frr"], config["rejection"]["bank_size"]
    records = {}
    rows = sweep[sweep.tau_mode == "global"]
    default_bank = (rows.bank_requested == bank_size) & (rows.allocation == "proportional")
    fields = ["dataset", "encoder", "seed", "bank_requested", "bank_actual", "allocation", "k", "frr_nominal",
              "kp1_all", "unk_recall"]
    panels = dict(neighbors=default_bank & (rows.frr_nominal == frr), rejection_target=default_bank & (rows.k == 1),
                  bank=(rows.k == 1) & (rows.frr_nominal == frr))
    records["sensitivity"] = pd.concat([rows[mask][fields].assign(panel=name) for name, mask in panels.items()],
                                       ignore_index=True)
    default = sweep[(sweep.bank_requested == bank_size) & (sweep.allocation == "proportional") & (sweep.k == 1)
                    & (sweep.frr_nominal == frr)]
    records["threshold_rules"] = default[["dataset", "encoder", "seed", "tau_mode", "known_attack_frr",
                                          "benign_frr", "unk_recall", "kp1_all", "assigned_unknown_rate"]]
    matched_fields = ["dataset", "encoder", "method", "seed", "kp1_all", "unk_recall", "auroc_allknown",
                      "known_fr"]
    parts = [default[default.tau_mode == "global"][matched_fields]]
    if not logits.empty:
        parts.append(logits[(logits.frr_nominal == frr) & (logits.tau_mode == "global")][matched_fields])
    records["matched"] = pd.concat(parts, ignore_index=True)
    if not sources.empty:
        chosen = sources[(sources.k == 1) & (sources.frr_nominal == frr)]
        records["threshold_source"] = chosen[["dataset", "encoder", "seed", "tau_source", "known_fr",
                                              "unk_recall", "kp1_all"]]
    return records


def summarize(frame, keys, metrics):
    # Mean and sample standard deviation (ddof=1) over seeds.
    rows = []
    for group, part in frame.groupby(keys, sort=False):
        row = dict(zip(keys, group if isinstance(group, tuple) else (group,)), seeds=part.seed.nunique())
        for metric in metrics:
            row[f"{metric}_mean"] = part[metric].mean()
            row[f"{metric}_sd"] = part[metric].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def analysis_tables(dataset, analyses):
    # Mean and SD over seeds (one block per encoder) at the operating points of Fig. 4 and the
    # rejector tables, from the results of analyze_seed.
    frames = {n: pd.concat([a[n] for a in analyses], ignore_index=True)
              for n in ("sweep", "logit_rejectors", "threshold_source")}
    records = select_analysis(frames["sweep"], frames["logit_rejectors"], frames["threshold_source"],
                              load_config(dataset))
    grid = records["sensitivity"]
    return dict(
        neighbors=summarize(grid[grid.panel == "neighbors"], ["encoder", "k"], ["kp1_all", "unk_recall"]),
        rejection_target=summarize(grid[grid.panel == "rejection_target"], ["encoder", "frr_nominal"],
                                   ["kp1_all", "unk_recall"]),
        bank=summarize(grid[grid.panel == "bank"], ["encoder", "allocation", "bank_requested"],
                       ["bank_actual", "kp1_all", "unk_recall"]),
        threshold_rules=summarize(records["threshold_rules"], ["encoder", "tau_mode"],
                                  ["known_attack_frr", "benign_frr", "unk_recall", "kp1_all",
                                   "assigned_unknown_rate"]),
        matched=summarize(records["matched"], ["encoder", "method"],
                          ["kp1_all", "unk_recall", "auroc_allknown", "known_fr"]),
        threshold_source=summarize(records["threshold_source"], ["encoder", "tau_source"],
                                   ["known_fr", "unk_recall", "kp1_all"]))


def summarize_analysis(dataset, encoder, analyses, root=ROOT):
    # Printed and saved as analysis/summary.csv; the full grids stay in the seed folders.
    tables = analysis_tables(dataset, analyses)
    folder = Path(root) / "outputs" / dataset_name(dataset) / encoder / "analysis"
    pd.concat(tables, names=["table"]).reset_index(level=0).to_csv(folder / "summary.csv", index=False,
                                                                     encoding="utf-8")
    print(f"\n{dataset_name(dataset)} {encoder}, mean over {len(analyses)} seed{'s' * (len(analyses) > 1)}")
    for name, table in tables.items():
        print_table(ANALYSIS_TITLES[name], table)
    print(f"\nSaved in {folder.relative_to(Path(root)).as_posix()}/: seed folders, summary.csv")
    return tables


def sensitivity_points(root=ROOT):
    # The Fig. 4 points of every full-DIPE analysis in outputs/, over all datasets analyzed so far.
    parts = []
    for name in DATASETS:
        folder = Path(root) / "outputs" / name / "dipe" / "analysis"
        sweeps = [pd.read_csv(p) for p in sorted(folder.glob("seed_*/sweep.csv"))]
        if sweeps:
            parts.append(select_analysis(pd.concat(sweeps, ignore_index=True), pd.DataFrame(), pd.DataFrame(),
                                         load_config(name))["sensitivity"])
    return pd.concat(parts, ignore_index=True)
