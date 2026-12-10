# Evaluation with the settings of the config: metrics, per-seed results and the summary over seeds.
# `python main.py evaluate`.
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from . import figures
from .classifier import classifier_path, classify, encoder_fingerprint, load_classifier
from .config import ROOT, dataset_name, default_device, load_config, write_json
from .encoder import embed, head_logits, training_profiles
from .openset_data import load_data
from .rejector import calibrate, decide, fit_bank, knn_distance, sample_bank
from .training import load_model

EVAL_SPLITS = ("val_sel", "val_thr", "test_known", "test_unknown")


# The headline metrics of the paper, and how metrics and settings are named when printed.

HEADLINE = ["kp1_all", "unk_recall", "unk_precision", "auroc_allknown", "known_fr"]
SUMMARY_METRICS = HEADLINE + ["closed_known_macro_f1"]
LABELS = dict(kp1_all="K+1 macro-F1", unk_recall="unknown recall", unk_precision="unknown precision",
              auroc_allknown="AUROC", auprc="AUPRC",
              known_fr="known FRR", closed_known_macro_f1="closed-set macro-F1", benign_frr="Benign FRR",
              known_attack_frr="known-attack FRR", assigned_unknown_rate="assigned Unknown",
              bank_actual="bank flows", bank_requested="bank size", frr_nominal="alpha",
              tau_mode="threshold rule", tau_source="threshold set on")


def mean_sd(mean, sd):
    if pd.isna(mean):
        return "-"
    if abs(mean) >= 100:
        return f"{mean:,.0f}"
    return f"{mean:.4f}" if pd.isna(sd) else f"{mean:.4f} +/- {sd:.4f}"


def format_table(table, drop_constant=True):
    # A summarize() table for reading: every metric as "mean +/- SD" over seeds, readable column names;
    # with drop_constant, dataset, encoder and seeds are kept only when they differ between rows.
    constant = [c for c in ("dataset", "encoder", "seeds") if c in table and table[c].nunique() < 2]
    out = table.drop(columns=constant if drop_constant else [])
    for metric in [c[:-5] for c in table if c.endswith("_mean")]:
        out[metric] = [mean_sd(m, s) for m, s in zip(out.pop(f"{metric}_mean"), out.pop(f"{metric}_sd"))]
    return out.rename(columns=LABELS)


def print_table(title, table):
    print(f"\n{title}\n{format_table(table).to_string(index=False)}")


# Metrics

def ranking_metrics(known, unknown, known_y, benign_id):
    truth = np.r_[np.zeros(len(known)), np.ones(len(unknown))]
    scores = np.r_[known, unknown]
    attack = known_y != benign_id
    auroc_attack = None
    if attack.any():
        auroc_attack = float(roc_auc_score(np.r_[np.zeros(attack.sum()), np.ones(len(unknown))],
                                           np.r_[known[attack], unknown]))
    return dict(auroc_allknown=float(roc_auc_score(truth, scores)),
                auprc=float(average_precision_score(truth, scores)), auroc_katk=auroc_attack)


def metrics(known_scores, unknown_scores, known_pred, unknown_pred, known_y, threshold, metadata):
    K, benign_id = metadata["K"], metadata["benign_id"]
    known_final = decide(known_scores, known_pred, threshold, K)
    unknown_final = decide(unknown_scores, unknown_pred, threshold, K)
    truth = np.r_[known_y, np.full(len(unknown_final), K)]
    prediction = np.r_[known_final, unknown_final]
    labels = list(range(K + 1))
    precision, recall, f1, support = precision_recall_fscore_support(truth, prediction, labels=labels,
                                                                     zero_division=0)
    rejected = known_final == K
    attack = known_y != benign_id
    return dict(
        kp1_all=float(f1.mean()),
        kp1_weighted=float(f1_score(truth, prediction, average="weighted", labels=labels, zero_division=0)),
        closed_known_macro_f1=float(f1_score(known_y, known_pred, average="macro",
                                             labels=list(range(K)), zero_division=0)),
        unk_precision=float(precision[-1]), unk_recall=float((unknown_final == K).mean()),
        unk_f1=float(f1[-1]), known_fr=float(rejected.mean()),
        benign_frr=float(rejected[~attack].mean()) if (~attack).any() else None,
        known_attack_frr=float(rejected[attack].mean()) if attack.any() else None,
        assigned_unknown_rate=float((prediction == K).mean()), tau=threshold["tau"],
        tau_by_class=threshold["by_class"], fallback_classes=threshold["fallback_classes"],
        **ranking_metrics(known_scores, unknown_scores, known_y, benign_id),
        confusion=confusion_matrix(truth, prediction, labels=labels),
        per_class=[dict(class_id=i, class_name=name, precision=float(precision[i]),
                        recall=float(recall[i]), f1=float(f1[i]), support=int(support[i]))
                   for i, name in enumerate(metadata["classes"] + ["Unknown"])])


# Evaluation

def evaluation_state(dataset, encoder, seed, root=ROOT, device=None, data=None, context=None):
    # Load one model and embed every evaluation split once.
    device = device or default_device()
    config = load_config(dataset)
    graphs, metadata = data or load_data(dataset, root)
    net, head, checkpoint = load_model(dataset, encoder, seed, metadata, root, device)
    if context is None:
        context = training_profiles(graphs["train"], device, net.undirected, net.squares)
    batch = config["training"]["batch_size"]
    z = {n: embed(net, graphs[n], context, batch, device) for n in EVAL_SPLITS}
    # The extra-trees label of an accepted flow; the head logits serve MSP and energy only.
    logits = {n: head_logits(head, value, batch, device) for n, value in z.items()}
    path = classifier_path(dataset, encoder, seed, root)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python main.py train` (it fits the label)")
    model = load_classifier(path, encoder_fingerprint(checkpoint))
    predictions = {n: classify(model, value) for n, value in z.items()}
    del model
    return dict(config=config, graphs=graphs, metadata=metadata, encoder=net, head=head, checkpoint=checkpoint,
                context=context, device=device, seed=seed, z=z, logits=logits, predictions=predictions)


def build_bank(state, size, backend=None):
    # The bank is re-sampled per seed from the training flows, embedded with self-excluded profiles.
    train = state["graphs"]["train"]
    indices = sample_bank(train["y"].numpy(), size, state["seed"])
    z = embed(state["encoder"], train, state["context"], state["config"]["training"]["batch_size"],
              state["device"], indices, state["encoder"].leave_one_out)
    return fit_bank(z, backend), indices


def evaluation_folder(dataset, encoder, settings, checkpoint, root=ROOT):
    # `default` = the settings of the config file; any other setting gets its own folder.
    config = load_config(dataset)
    budget = tuple(checkpoint["config"]["training"][k] for k in ("epochs", "patience"))
    default = settings == {k: config["rejection"][k] for k in settings} and budget == tuple(
        config["training"][k] for k in ("epochs", "patience"))
    label = "default"
    if not default:
        label = (f"k{settings['k']}-frr{settings['frr']:g}-bank{settings['bank_size']}"
                 f"-{settings['threshold_rule']}-epochs{budget[0]}-patience{budget[1]}")
    return Path(root) / "outputs" / dataset_name(dataset) / encoder / "eval" / label


def evaluate_seed(dataset, encoder, seed, root=ROOT, k=None, frr=None, bank_size=None, threshold_rule=None,
                  state=None):
    state = state or evaluation_state(dataset, encoder, seed, root)
    given = dict(k=k, frr=frr, bank_size=bank_size, threshold_rule=threshold_rule)
    settings = {n: state["config"]["rejection"][n] if v is None else v for n, v in given.items()}
    if settings["k"] < 1 or settings["bank_size"] < settings["k"]:
        raise ValueError("Require 1 <= k <= bank size")
    bank, indices = build_bank(state, settings["bank_size"], "cpu" if str(state["device"]) == "cpu" else None)
    scores = {n: knn_distance(bank, z, (settings["k"],))[:, 0] for n, z in state["z"].items()}
    graphs, metadata, predictions = state["graphs"], state["metadata"], state["predictions"]
    threshold = calibrate(scores["val_thr"], graphs["val_thr"]["y"].numpy(), metadata["K"],
                          metadata["benign_id"], settings["frr"], settings["threshold_rule"],
                          predictions=predictions["val_thr"])
    result = metrics(scores["test_known"], scores["test_unknown"], predictions["test_known"],
                     predictions["test_unknown"], graphs["test_known"]["y"].numpy(), threshold, metadata)
    unknown_final = decide(scores["test_unknown"], predictions["test_unknown"], threshold, metadata["K"])
    unknown_id = graphs["test_unknown"]["y_unknown_id"].numpy()
    bank_counts = np.bincount(graphs["train"]["y"][indices].numpy(), minlength=metadata["K"])
    result.update(
        dataset=dataset_name(dataset), encoder=encoder, seed=seed, settings=settings,
        model=state["checkpoint"]["source"], backend=bank[2], bank_actual=len(indices),
        fit_fingerprint=metadata.get("fit_fingerprint"),
        calibration_frr=float((decide(scores["val_thr"], predictions["val_thr"], threshold, metadata["K"]) == metadata["K"]).mean()),
        bank_counts=dict(zip(metadata["classes"], bank_counts.tolist())),
        held_out_recall=[dict(class_name=name, support=int((unknown_id == i).sum()),
                              recall=float((unknown_final[unknown_id == i] == metadata["K"]).mean()))
                         for i, name in enumerate(metadata["unknown_classes"])])
    folder = evaluation_folder(dataset, encoder, settings, state["checkpoint"], root)
    write_json(folder / f"seed_{seed}.json", result)
    print(f"{dataset_name(dataset)} {encoder} seed {seed}: "
          + ", ".join(f"{LABELS[m]} {result[m]:.4f}" for m in HEADLINE))
    return dict(result, folder=folder)


def mean_confusion(dataset, results):
    # Row-normalized confusion averaged over seeds; counts come from the class support.
    labels = [row["class_name"] for row in results[0]["per_class"]]
    support = [row["support"] for row in results[0]["per_class"]]
    rates = []
    for r in results:
        cm = np.asarray(r["confusion"], dtype=np.float64)
        total = cm.sum(1, keepdims=True)
        rates.append(np.divide(cm, total, out=np.zeros_like(cm), where=total > 0))
    mean = np.mean(rates, axis=0)
    return pd.DataFrame([dict(dataset=dataset_name(dataset), true_class=t, predicted_class=p, rate=mean[i, j],
                              support=support[i]) for i, t in enumerate(labels) for j, p in enumerate(labels)])


def summarize_evaluation(dataset, encoder, results, root=ROOT):
    # Mean and SD over the seeds just evaluated: printed, saved as summary.csv next to the seed files,
    # with the mean confusion matrix.
    if len({result["folder"] for result in results}) != 1:
        raise ValueError("Cannot summarize seeds evaluated with different settings or training budgets")
    folder = results[0]["folder"]
    runs = pd.DataFrame([{m: r[m] for m in ["seed"] + SUMMARY_METRICS} for r in results]).set_index("seed")
    table = pd.concat([runs, runs.agg(["mean", "std"])])
    table.to_csv(folder / "summary.csv", encoding="utf-8")
    figures.confusion(dataset_name(dataset), mean_confusion(dataset, results), folder)
    print(f"{dataset_name(dataset)} {encoder}, mean over {len(runs)} seed{'s' * (len(runs) > 1)}: "
          + ", ".join(f"{LABELS[m]} {mean_sd(table.loc['mean', m], table.loc['std', m])}" for m in HEADLINE))
    print(f"Saved in {folder.relative_to(Path(root)).as_posix()}/: seed files, summary.csv, confusion matrix")
    return table
