# DIPE: directional inductive profile encoding for open-set flow classification.
# Command line and self-test: `python main.py --help`. The computation lives in dipe/ (config.py, openset_data.py,
# encoder.py, training.py, classifier.py, rejector.py, evaluation.py, analysis.py, figures.py).
import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dipe import figures
from dipe.analysis import analyze_seed, sensitivity_points, summarize_analysis
from dipe.classifier import class_probabilities, classify, fit_classifier, fit_extra_trees, load_classifier, \
    save_classifier
from dipe.config import DATASETS, ROOT, dataset_name, default_device, load_config
from dipe.encoder import ENCODERS, VARIANTS, Encoder, embed, leave_one_out_mean, profile_key, split_name, \
    training_profiles
from dipe.evaluation import HEADLINE, evaluate_seed, evaluation_state, print_table, summarize_evaluation
from dipe.openset_data import download_dataset, drop_conflicts, host_split, load_data, multilabel_rows, prepare, \
    sample_classes, split
from dipe.rejector import THRESHOLD_RULES, calibrate, decide, fit_bank, knn_distance, logit_ood_scores, sample_bank
from dipe.training import download_models, model_config, same_settings, set_seed, train_pair, train_seed

# Self-test on toy data (no dataset needed)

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
        # Sharing removes one projection; the matched flow-only encoder has DIPE's parameter count and ignores the
        # graph (other endpoints, same embedding).
        size = lambda name: sum(p.numel() for p in Encoder(F, name, config["model"]).parameters())
        assert size("flow-only-matched") == size("undirected-separate") == size("dipe") > size("directional-shared")
        assert size("directional-shared") == size("undirected-shared")
        matched = Encoder(F, "flow-only-matched", config["model"])
        moved = dict(graph, edge_index=edge.flip(0))
        assert np.array_equal(embed(matched, graph, training_profiles(graph), 8192),
                              embed(matched, moved, training_profiles(moved), 8192))
        # Undirected self-loop 0->0 is removed twice from node 0's profile.
        means, degrees = training_profiles(graph, undirected=True)
        value = leave_one_out_mean(means[0], degrees[0], torch.tensor([0]), graph["edge_attr"][:1], 2)
        torch.testing.assert_close(value, graph["edge_attr"][[1, 5]].mean(0, keepdim=True))
        encoder, head, info = train_pair(graph, graph, 2, F, 1, "dipe", config, epochs=2, patience=1)
        assert info["stop_epoch"] == 2
        Encoder(F, "dipe", config["model"]).load_state_dict(encoder.state_dict(), strict=True)
        # profile-dropout: DIPE's layers; queries keep their profiles; a draw of 0.05 drops the source profile,
        # 0.1 the destination, 0.19 both, 0.5 none; the training-flow draw is fixed by the seed.
        drop = Encoder(F, "profile-dropout", config["model"])
        drop.load_state_dict(encoder.state_dict(), strict=True)
        drop.eval()
        context = training_profiles(graph)
        assert np.array_equal(embed(drop, graph, context, 8192), embed(encoder, graph, context, 8192))
        means, degrees = context
        x = graph["edge_attr"]
        with torch.no_grad():
            src = leave_one_out_mean(means[1], degrees[1], edge[0], x)
            dst = leave_one_out_mean(means[0], degrees[0], edge[1], x)
            src[[0, 2]], dst[[1, 2]] = 0., 0.
            expected = drop.fc_edge(torch.cat([drop.relu(drop.fc_out(src)), x, drop.relu(drop.fc_in(dst))], 1))
            got = drop(*means, edge, x, degrees, True, torch.tensor([.05, .1, .19, .5, .5, .5]))
            torch.testing.assert_close(got, expected)
        drop.drop_seed = 7                      # the same draw per flow whatever the batches
        np.testing.assert_allclose(embed(drop, graph, context, 8192, self_exclusion=True),
                                   embed(drop, graph, context, 2, self_exclusion=True), rtol=1e-5, atol=1e-6)
        drop.drop_seed = None
        assert np.array_equal(embed(drop, graph, context, 8192, self_exclusion=True),
                              embed(encoder, graph, context, 8192, self_exclusion=True))
        # +std+deg: per flow, [mean, std] of the other out-flows of its source (in-flows of its destination) and
        # log(1 + their number) / log(1 + the largest count); queries use every training flow.
        rich = Encoder(F, "dipe+std+deg", config["model"]).eval()
        rich_context = training_profiles(graph, squares=True)
        out_deg, in_deg = (np.bincount(edge[0].numpy(), minlength=4), np.bincount(edge[1].numpy(), minlength=4))
        scale = np.log1p(max(out_deg.max(), in_deg.max()))
        xs = graph["edge_attr"].double().numpy()

        def role(rows):
            if not len(rows):
                return np.zeros(2 * F + 1)
            return np.r_[xs[rows].mean(0), xs[rows].std(0), np.log1p(len(rows)) / scale]

        for loo in (True, False):
            with torch.no_grad():
                means, degrees = rich_context
                src = edge[0]
                own = torch.cat([graph["edge_attr"], graph["edge_attr"] ** 2], 1)
                count = 1 if loo else 0
                p_src = leave_one_out_mean(means[1], degrees[1], src, own, 1) if loo else means[1][src]
                got = rich.statistics(p_src, degrees[1][src], count, torch.tensor(float(scale)))
            for i in range(6):
                rows = [j for j in range(6) if edge[0, j] == edge[0, i] and (j != i or not loo)]
                np.testing.assert_allclose(got[i].numpy(), role(rows), atol=3e-3)   # float32 E[x^2] - E[x]^2
        assert embed(rich, graph, rich_context, 8192, self_exclusion=True).shape == (6, 64)
        try:
            split_name("flow-only+std")
            raise AssertionError("flow-only+std accepted")
        except ValueError:
            pass

    # Configs and partitions: a partition replaces data settings of its dataset only.
    for name in DATASETS:
        main = load_config(name)
        assert main["dataset"] == name and "host_seed" not in main["data"]
        for partition, change in main.get("partitions", {}).items():
            config = load_config(f"{name}/{partition}")
            assert config["dataset"] == dataset_name(f"{name.lower()}/{partition}") == f"{name}/{partition}"
            assert config["data"] == dict(main["data"], **change) and config["split"] == main["split"]
    assert [len(load_config(name)["partitions"]) for name in DATASETS] == [6, 6, 7, 7]  # duplicate, host (BoT), temporal (CIC)

    # Records under more than one label: rows 0, 1 are one record under A and B; rows 6, 7, 8 one record under
    # B, A and Benign; rows 3, 4 repeat under one label and stay; row 2 differs by its port.
    raw = pd.DataFrame(dict(IPV4_SRC_ADDR=["a", "a", "a", "b", "b", "c", "d", "d", "d"], IPV4_DST_ADDR=["x"] * 9,
                            L4_SRC_PORT=[1, 1, 2, 1, 1, 1, 7, 7, 7], IN_BYTES=[5., 5., 5., 5., 5., np.nan, 1., 1., 1.],
                            Label=[1, 1, 1, 1, 1, 0, 1, 1, 0],
                            Attack=["A", "B", "A", "A", "A", "Benign", "B", "A", "Benign"], row_id=np.arange(9)))
    assert np.flatnonzero(multilabel_rows(raw)).tolist() == [0, 1, 6, 7, 8]
    assert not multilabel_rows(raw.iloc[2:6].reset_index(drop=True)).any()
    assert drop_conflicts(raw).row_id.tolist() == [2, 3, 4, 5]

    # Per-class sample: the same share of every class, in file order, the same rows for the same seed.
    toy = pd.DataFrame(dict(Attack=np.repeat(["Benign", "A", "B"], [100, 40, 8]), row_id=np.arange(148)))
    picked = sample_classes(toy, .25, 42)
    assert picked.Attack.value_counts().to_dict() == {"Benign": 25, "A": 10, "B": 2}
    assert picked.row_id.is_monotonic_increasing and picked.equals(sample_classes(toy, .25, 42))

    # Conflicts are removed from the training part only: one record under the known labels A and Benign (50 copies)
    # leaves training, while its copies in validation and test stay.
    rng = np.random.default_rng(1)
    n = 1000
    raw = pd.DataFrame(dict(IPV4_SRC_ADDR=["s"] * n, IPV4_DST_ADDR=["d"] * n, L4_SRC_PORT=rng.permutation(n) + 1,
                            Attack=rng.choice(["Benign", "A", "B"], n), row_id=np.arange(n)))
    raw.loc[:49, "L4_SRC_PORT"], raw.loc[:49, "Attack"] = 0, ["A", "Benign"] * 25
    parts = split(raw, dict(dataset="toy", data=dict(held_out=["B"]), split=config["split"]))
    assert not (parts["train"].L4_SRC_PORT == 0).any() and not multilabel_rows(parts["train"]).any()
    assert sum(int((parts[p].L4_SRC_PORT == 0).sum()) for p in ("val", "test_known")) > 0
    assert len(parts["train"]) == int(.8 * int((raw.Attack != "B").sum())) - (50 - sum(
        int((parts[p].L4_SRC_PORT == 0).sum()) for p in ("val", "test_known")))

    # Host split: the hosts of train, validation and test are disjoint; held-out flows only in the test part.
    rng = np.random.default_rng(0)
    hosts = np.array([f"10.0.0.{i}" for i in range(40)])
    raw = pd.DataFrame(dict(IPV4_SRC_ADDR=rng.choice(hosts, 4000), IPV4_DST_ADDR=rng.choice(hosts, 4000),
                            Attack=rng.choice(["Benign", "A", "B"], 4000)))
    parts = host_split(raw, dict(data=dict(held_out=["B"], host_seed=1), split=config["split"]))
    seen = {n: set(p.IPV4_SRC_ADDR) | set(p.IPV4_DST_ADDR) for n, p in parts.items()}
    test = seen["test_known"] | seen["test_unknown"]
    assert not (seen["train"] & seen["val"]) and not (seen["train"] & test) and not (seen["val"] & test)
    assert min(map(len, parts.values())) > 0
    assert set(parts["test_unknown"].Attack) == {"B"} and "B" not in set(parts["train"].Attack)

    # Bank, thresholds, scores, FAISS.
    labels = np.repeat(np.arange(3), [7, 20, 30])
    idx = sample_bank(labels, 24, 1)
    assert len(idx) == len(np.unique(idx)) == 24 and np.bincount(labels[idx]).tolist() == [3, 8, 13]
    assert 1 - config["rejection"]["frr"] == .99
    scores = np.array([0., 1., 2., 3.])
    threshold = calibrate(scores, np.array([0, 0, 1, 1]), 2, 0, .5)
    assert decide(np.array([threshold["tau"]]), np.array([0]), threshold, 2)[0] == 0
    assert calibrate(scores, np.array([0, 0, 1, 1]), 2, 0, .5, "class_balanced")["tau"] == 1.
    assert np.isfinite(logit_ood_scores(np.array([[0., 0.], [1000., 999.]]))["energy"]).all()
    bank = fit_bank(np.array([[1., 0.], [0., 1.]], np.float32), "cpu")
    assert knn_distance(bank, np.array([[1., 0.]], np.float32))[0, 0] == 0.

    # Extra-trees label: three separable classes; the same after saving and loading; a forest fitted on another
    # encoder is refused.
    y = np.repeat(np.arange(3), [80, 30, 10])
    z = (rng.normal(size=(120, 4)) + 3 * y[:, None]).astype(np.float32)
    model = fit_extra_trees(z, y, 3, 1)
    assert (classify(model, z) == y).all()
    reference = model.set_params(n_jobs=1).predict_proba(z).astype(np.float32)
    assert np.array_equal(class_probabilities(model, z), reference)
    assert np.array_equal(class_probabilities(model, z, batch=7), reference)
    model.dipe_["encoder"] = "a"
    with tempfile.TemporaryDirectory() as tmp:
        save_classifier(model, Path(tmp) / "label.joblib")
        assert (classify(load_classifier(Path(tmp) / "label.joblib", "a"), z) == y).all()
        try:
            load_classifier(Path(tmp) / "label.joblib", "b")
            raise AssertionError("a forest fitted on another encoder was accepted")
        except ValueError:
            pass

    # A checkpoint keeps matching its config when only the list of seeds changes.
    metadata = dict(F=4, K=3, classes=["a", "b", "c"])
    stored = model_config(dict(config, training=dict(config["training"], seeds=[1, 2, 3, 42])), "dipe", 1, metadata)
    assert same_settings(stored, model_config(config, "dipe", 1, metadata))
    assert not same_settings(stored, model_config(config, "dipe", 1, metadata, epochs=7))
    print(f"Selftest passed: {len(ENCODERS)} encoders x 2 feature sizes, training, configs and partitions, records "
          f"under more than one label, host split, bank sampling, thresholds, MSP/energy, FAISS, extra-trees label, "
          f"checkpoint settings")


# Command line

def main():
    parser = argparse.ArgumentParser(
        description="DIPE pipeline: download -> prepare -> train (or download --models) -> evaluate; "
                    "analyze is optional. Settings come from configs/<dataset>.yaml; the options "
                    "below override them. See README.md.")
    parser.add_argument("step", choices=("selftest", "download", "prepare", "train", "evaluate", "analyze"))
    parser.add_argument("--dataset", help=f"one of {', '.join(DATASETS)}, or 'all'")
    parser.add_argument("--partition", nargs="+",
                        help="other held-out partitions listed in the config (P1 ... P5, host) or 'all'; "
                             "default: the main split")
    parser.add_argument("--encoder", nargs="+", default=["dipe"],
                        help=f"default: dipe; the ablation adds {', '.join(ENCODERS[1:])}; 'all' = all {len(ENCODERS)}")
    parser.add_argument("--seeds", nargs="+", type=int, help="default: the seeds of the config")
    parser.add_argument("--models", action="store_true", help="download: the paper's trained models")
    parser.add_argument("--force", action="store_true", help="prepare/train: replace existing outputs")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--k", type=int)
    parser.add_argument("--frr", type=float, help="rejection target alpha")
    parser.add_argument("--bank-size", type=int)
    parser.add_argument("--threshold-rule", choices=THRESHOLD_RULES)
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
    for encoder in encoders:
        try:
            split_name(encoder)
        except ValueError as error:
            parser.error(str(error))
    if args.step == "download":
        for name in datasets:
            download_dataset(name, args.root)
        return
    if args.partition:
        # "<dataset>/<partition>" names the partition everywhere (config, prepared data, checkpoints, outputs).
        names = []
        for name in datasets:
            available = list(load_config(name).get("partitions", {}))
            chosen = available if "all" in args.partition else args.partition
            missing = set(chosen) - set(available)
            if missing:
                parser.error(f"{name} has no partition {sorted(missing)}; choose from {', '.join(available) or 'none'}")
            names += [f"{name}/{partition}" for partition in chosen]
        datasets = names
    if args.step == "prepare":
        for name in datasets:
            prepare(name, args.root, args.force)
        return
    device = args.device or default_device()
    settings = dict(k=args.k, frr=args.frr, bank_size=args.bank_size, threshold_rule=args.threshold_rule)
    summaries = []
    for name in datasets:
        # Data and training profiles are loaded once per dataset and shared by all seeds.
        data = load_data(name, args.root)
        seeds = args.seeds or load_config(name)["training"]["seeds"]
        contexts = {}
        for encoder in encoders:
            key = profile_key(encoder)
            if key not in contexts:
                contexts[key] = training_profiles(data[0]["train"], device, *key)
            context = contexts[key]
            done = []
            for seed in seeds:
                if args.step == "train":
                    train_seed(name, encoder, seed, args.root, args.epochs, args.patience, args.force,
                               args.log_every, device, context, data=data)
                    fit_classifier(name, encoder, seed, args.root, device, data, context, args.force)
                    continue
                state = evaluation_state(name, encoder, seed, args.root, device, data, context)
                if args.step == "evaluate":
                    done.append(evaluate_seed(name, encoder, seed, args.root, state=state, **settings))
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
    if args.step == "analyze" and "dipe" in encoders and not args.partition:
        points = sensitivity_points(args.root)
        figures.sensitivity(points, Path(args.root) / "outputs" / "figures")
        print(f"\nSensitivity figure ({', '.join(points.dataset.unique())}) saved in outputs/figures/sensitivity.pdf")


if __name__ == "__main__":
    main()
