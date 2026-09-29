# DIPE: directional inductive profile encoding for open-set flow classification.
# Command line and self-test: `python main.py --help`. The computation lives in dipe/ (config.py, openset_data.py,
# encoder.py, training.py, rejector.py, evaluation.py, analysis.py); equation numbers refer to the paper.
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dipe import figures
from dipe.analysis import analyze_seed, sensitivity_points, summarize_analysis
from dipe.config import DATASETS, ROOT, dataset_name, default_device, load_config
from dipe.encoder import ENCODERS, Encoder, embed, leave_one_out_mean, training_profiles
from dipe.evaluation import HEADLINE, evaluate_seed, evaluation_state, print_table, summarize_evaluation
from dipe.openset_data import download_dataset, load_data, prepare
from dipe.rejector import THRESHOLD_RULES, calibrate, decide, fit_bank, knn_distance, logit_ood_scores, sample_bank
from dipe.training import download_models, set_seed, train_pair, train_seed

# Self-test on a toy graph (no data needed)

def selftest():
    torch.set_num_threads(1)
    set_seed(42)
    config = load_config(DATASETS[1])
    edge = torch.tensor([[0, 0, 1, 2, 3, 3], [0, 1, 2, 1, 2, 0]])
    for F in (41, 80):
        graph = dict(edge_index=edge, edge_attr=torch.randn(6, F), y=torch.tensor([0, 1, 0, 1, 0, 1]),
                     row_id=torch.arange(6), num_nodes=4)
        for name in ENCODERS:
            encoder = Encoder(F, name, config["model"])
            context = training_profiles(graph, "cpu", encoder.undirected)
            assert embed(encoder, graph, context, 8192, self_exclusion=encoder.leave_one_out).shape == (6, 64)
            assert list(encoder.state_dict())[-2:] == ["fc_edge.weight", "fc_edge.bias"]
        # Undirected self-loop 0->0 is removed twice from node 0's profile.
        means, degrees = training_profiles(graph, undirected=True)
        value = leave_one_out_mean(means[0], degrees[0], torch.tensor([0]), graph["edge_attr"][:1], 2)
        torch.testing.assert_close(value, graph["edge_attr"][[1, 5]].mean(0, keepdim=True))
        encoder, head, info = train_pair(graph, graph, 2, F, 1, "dipe", config, epochs=2, patience=1)
        assert info["stop_epoch"] == 2
        Encoder(F, "dipe", config["model"]).load_state_dict(encoder.state_dict(), strict=True)
    for name in DATASETS:
        assert load_config(name)["dataset"] == name
    labels = np.repeat(np.arange(3), [7, 20, 30])
    for allocation in ("proportional", "equal"):
        idx = sample_bank(labels, 24, allocation, 1)
        assert len(idx) == len(np.unique(idx)) == 24 and len(np.unique(labels[idx])) == 3
    assert 1 - config["rejection"]["frr"] == .99
    scores = np.array([0., 1., 2., 3.])
    threshold = calibrate(scores, np.array([0, 0, 1, 1]), 2, 0, .5)
    assert decide(np.array([threshold["tau"]]), np.array([0]), threshold, 2)[0] == 0
    assert calibrate(scores, np.array([0, 0, 1, 1]), 2, 0, .5, "class_balanced")["tau"] == 1.
    assert np.isfinite(logit_ood_scores(np.array([[0., 0.], [1000., 999.]]))["energy"]).all()
    bank = fit_bank(np.array([[1., 0.], [0., 1.]], np.float32), "cpu")
    assert knn_distance(bank, np.array([[1., 0.]], np.float32))[0, 0] == 0.
    print("Selftest passed: 6 encoders x 2 feature sizes, training, configs, bank sampling, thresholds, "
          "MSP/energy, FAISS")


# Command line

def main():
    parser = argparse.ArgumentParser(
        description="DIPE pipeline: download -> prepare -> train (or download --models) -> evaluate; "
                    "analyze is optional. Settings come from configs/<dataset>.yaml; the options "
                    "below override them. See README.md.")
    parser.add_argument("step", choices=("selftest", "download", "prepare", "train", "evaluate", "analyze"))
    parser.add_argument("--dataset", help=f"one of {', '.join(DATASETS)}, or 'all'")
    parser.add_argument("--encoder", nargs="+", default=["dipe"],
                        help=f"default: dipe; the ablation adds {', '.join(ENCODERS[1:])}; 'all' = all six")
    parser.add_argument("--seeds", nargs="+", type=int, help="default: the seeds of the config")
    parser.add_argument("--models", action="store_true", help="download: the paper's trained models")
    parser.add_argument("--force", action="store_true", help="prepare/train: replace existing outputs")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--k", type=int)
    parser.add_argument("--frr", type=float, help="rejection target alpha")
    parser.add_argument("--bank-size", type=int)
    parser.add_argument("--bank-allocation", choices=("proportional", "equal"))
    parser.add_argument("--threshold-rule", choices=THRESHOLD_RULES)
    parser.add_argument("--save-scores", action="store_true", help="evaluate: also save per-flow scores")
    parser.add_argument("--device", help="cpu or cuda (default: cuda if available)")
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.step == "selftest":
        return selftest()
    if args.step == "download" and args.models:
        return download_models(args.root)
    if not args.dataset:
        parser.error(f"{args.step} needs --dataset (a dataset name or 'all')")
    try:
        datasets = list(DATASETS) if args.dataset == "all" else [dataset_name(args.dataset)]
    except ValueError as error:
        parser.error(str(error))
    encoders = list(ENCODERS) if "all" in args.encoder else args.encoder
    unknown = set(encoders) - set(ENCODERS)
    if unknown:
        parser.error(f"unknown encoder(s) {sorted(unknown)}; choose from {', '.join(ENCODERS)} or 'all'")
    if args.step == "download":
        for name in datasets:
            download_dataset(name, args.root)
        return
    if args.step == "prepare":
        for name in datasets:
            prepare(name, args.root, args.force)
        return
    device = args.device or default_device()
    settings = dict(k=args.k, frr=args.frr, bank_size=args.bank_size, bank_allocation=args.bank_allocation,
                    threshold_rule=args.threshold_rule)
    summaries = []
    for name in datasets:
        # Data and training profiles are loaded once per dataset and shared by all seeds.
        data = load_data(name, args.root)
        seeds = args.seeds or load_config(name)["training"]["seeds"]
        contexts = {}
        for encoder in encoders:
            undirected = encoder == "undirected-shared"
            if undirected not in contexts:
                contexts[undirected] = training_profiles(data[0]["train"], device, undirected)
            context = contexts[undirected]
            done = []
            for seed in seeds:
                if args.step == "train":
                    train_seed(name, encoder, seed, args.root, args.epochs, args.patience, args.force,
                               args.log_every, device, context, data=data)
                    continue
                state = evaluation_state(name, encoder, seed, args.root, device, data, context)
                if args.step == "evaluate":
                    done.append(evaluate_seed(name, encoder, seed, args.root, save_scores=args.save_scores,
                                              state=state, **settings))
                else:
                    done.append(analyze_seed(name, encoder, seed, args.root, state=state))
                del state
            if args.step == "evaluate":
                summaries.append((name, encoder, summarize_evaluation(name, encoder, done, args.root)))
            elif args.step == "analyze":
                summarize_analysis(name, encoder, done, args.root)
    if len(summaries) > 1:
        # One row per dataset and encoder, from the summaries printed above (nothing is recomputed).
        rows = [dict(dataset=name, encoder=encoder, **{f"{m}_{s}": table.loc[i, m] for m in HEADLINE
                                                       for s, i in (("mean", "mean"), ("sd", "std"))})
                for name, encoder, table in summaries]
        print_table(f"All runs ({', '.join(encoders)}), mean +/- SD over seeds", pd.DataFrame(rows))
    if args.step == "analyze" and "dipe" in encoders:
        points = sensitivity_points(args.root)
        figures.sensitivity(points, Path(args.root) / "outputs" / "figures")
        print(f"\nFigure 4 ({', '.join(points.dataset.unique())}) saved in outputs/figures/sensitivity.pdf")


if __name__ == "__main__":
    main()
