# Known-class label of an accepted flow: extra trees (scikit-learn defaults: 100 trees, unlimited depth, sqrt of the
# features per split, no bootstrap, no class weights) fitted on the embeddings of every training flow (self-excluded
# profiles, as the bank flows) after the encoder and its head are trained. The head only trains the encoder.
# `python main.py train` fits the trees and saves them next to the checkpoint.
import hashlib
import os
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

from .config import ROOT, load_config, read_json, write_json
from .encoder import embed, training_profiles
from .openset_data import load_data
from .training import load_model, model_path

# CPU threads for the trees; the fitted forest is the same for any count (scikit-learn draws every tree's seed first).
CPU_THREADS = int(os.environ.get("DIPE_THREADS", 16))


def classifier_path(dataset, encoder, seed, root=ROOT):
    return model_path(dataset, encoder, seed, root).with_name(f"seed_{seed}_extra_trees.joblib")


def encoder_fingerprint(checkpoint):
    # Identifies the encoder weights the trees were fitted on (a retrained encoder needs new trees).
    digest = hashlib.sha256()
    digest.update(str(checkpoint["config"].get("fit_fingerprint")).encode())
    for name in sorted(checkpoint["encoder"]):
        digest.update(name.encode())
        digest.update(checkpoint["encoder"][name].cpu().numpy().tobytes())
    return digest.hexdigest()[:16]


def info_path(path):
    return Path(path).with_suffix(".json")          # what the trees were fitted with, readable without loading them


def fit_extra_trees(z, y, K, seed):
    y = np.asarray(y, np.int64)
    if set(np.unique(y)) != set(range(K)):
        raise ValueError("every known class needs training rows")
    started = time.perf_counter()
    model = ExtraTreesClassifier(n_jobs=CPU_THREADS, random_state=seed).fit(z, y)
    model.dipe_ = dict(fit_rows=len(y), seconds=time.perf_counter() - started, sklearn=sklearn_version)
    return model


def class_probabilities(model, z, batch=500_000):
    # Rows x K; the classes are 0..K-1 in order (fit_extra_trees requires every class). The forest's predict_proba
    # computed directly: each tree's leaf class fractions, added in tree order in float64, divided by the tree count.
    # This skips the per-call input checks and thread dispatch (about 5 ms per call, even for one flow); the values
    # equal predict_proba with n_jobs=1 bit for bit (self-test), whatever the machine's thread count.
    z = np.ascontiguousarray(z, np.float32)
    K = len(model.classes_)
    out = np.empty((len(z), K), np.float32)
    for start in range(0, len(z), batch):
        total = np.zeros((min(batch, len(z) - start), K))
        for tree in model.estimators_:
            total += tree.tree_.predict(z[start:start + batch])[:, :K]
        out[start:start + batch] = total / len(model.estimators_)
    return out


def classify(model, z):
    return class_probabilities(model, z).argmax(1).astype(np.int64)


def save_classifier(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump(model, temporary, compress=3)
    temporary.replace(path)                 # a run killed while writing leaves no half file under the real name
    write_json(info_path(path), dict(model.dipe_, bytes=path.stat().st_size))


def load_classifier(path, fingerprint=None):
    # fingerprint None: the encoder is not checked (the self-test).
    model = joblib.load(path)
    if fingerprint is not None and model.dipe_.get("encoder") != fingerprint:
        raise ValueError(f"{path}: fitted on another encoder checkpoint; run `python main.py train` (it refits the "
                         f"trees, the encoder is kept)")
    return model


def fit_classifier(dataset, encoder, seed, root=ROOT, device="cpu", data=None, context=None, force=False):
    # One forest per trained model, fitted on every training flow of the prepared data; kept while it matches the
    # checkpoint's encoder, refitted otherwise (the encoder itself is never retrained here).
    config = load_config(dataset)
    path = classifier_path(dataset, encoder, seed, root)
    graphs, metadata = data or load_data(dataset, root)
    net, _, checkpoint = load_model(dataset, encoder, seed, metadata, root, device)
    fingerprint = encoder_fingerprint(checkpoint)
    if path.exists() and info_path(path).exists() and not force:
        if read_json(info_path(path)).get("encoder") == fingerprint:
            return path
        print(f"{config['dataset']} {encoder} seed {seed}: saved trees fitted on another encoder, refitting", flush=True)
    context = context if context is not None else training_profiles(graphs["train"], device, net.undirected,
                                                                     net.squares)
    batch = config["training"]["batch_size"]
    z = embed(net, graphs["train"], context, batch, device, None, net.leave_one_out)
    print(f"{config['dataset']} {encoder} seed {seed}: fitting the extra-trees label on {len(z):,} training flows "
          f"({CPU_THREADS} threads)", flush=True)
    model = fit_extra_trees(z, graphs["train"]["y"].numpy(), metadata["K"], seed)
    model.dipe_["encoder"] = fingerprint
    del z
    y_sel = graphs["val_sel"]["y"].numpy()
    model.dipe_["sel_macro_f1"] = float(f1_score(y_sel, classify(model, embed(net, graphs["val_sel"], context,
                                                                                 batch, device)),
                                                 labels=list(range(metadata["K"])), average="macro",
                                                 zero_division=0))
    save_classifier(model, path)
    print(f"  {model.dipe_['seconds']:.0f} s, E_sel macro-F1 {model.dipe_['sel_macro_f1']:.4f}, "
          f"{path.stat().st_size / 2 ** 20:,.0f} MB saved", flush=True)
    return path
