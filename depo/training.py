# Joint training of the encoder and the head, checkpoints, and the paper's trained models.
# `python main.py train` and `python main.py download --models`.
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from .config import DATASETS, ROOT, dataset_name, default_device, load_config
from .encoder import ENCODERS, Encoder, Head, training_profiles
from .openset_data import fetch, load_data

MODELS_URL = "https://github.com/uet-dis/DOPE/releases/latest/download/models.zip"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def inverse_freq_weights(labels, num_classes, cap):
    counts = torch.zeros(num_classes, dtype=torch.float64)
    for c in range(num_classes):
        counts[c] = float((labels == c).sum().item())
    weight = 1. / counts.clamp(min=1.)
    weight = weight / weight.sum() * num_classes
    return weight.clamp(max=cap).to(torch.float32)


def initialize_model(F, K, seed, name, model, device="cpu"):
    set_seed(seed)
    encoder = Encoder(F, name, model).to(device)
    return encoder, Head(K, model).to(device)


def train_pair(train, val, K, F, seed, name, config, epochs=None, patience=None, device="cpu",
               log_every=10, context=None, models=None):
    # Joint weighted cross-entropy; the pair from the epoch with the best E_sel macro-F1 is kept.
    cfg = config["training"]
    epochs, patience = epochs or cfg["epochs"], patience or cfg["patience"]
    if min(epochs, patience, log_every) < 1:
        raise ValueError("epochs, patience and log_every must be positive")
    encoder, head = models if models is not None else initialize_model(F, K, seed, name, config["model"], device)
    params = list(encoder.parameters()) + list(head.parameters())
    weight = inverse_freq_weights(train["y"], K, cfg["class_weight_cap"]).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    means, degrees = context if context is not None else training_profiles(train, device, encoder.undirected,
                                                                            encoder.squares)
    batch, n_train, n_val = cfg["batch_size"], len(train["y"]), len(val["y"])
    best_f1, best_epoch, stale, best, history = -1., 0, 0, None, []
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        encoder.train()
        head.train()
        losses = []
        order = np.arange(n_train, dtype=np.int64)
        np.random.default_rng(seed * 10_000 + epoch).shuffle(order)
        for start in range(0, n_train, batch):
            idx = torch.as_tensor(order[start:start + batch], dtype=torch.long)
            edge = train["edge_index"][:, idx].to(device)
            x = train["edge_attr"][idx].to(device).float()
            z = encoder(*means, edge, x, degrees, encoder.leave_one_out)
            loss = loss_fn(head(z), train["y"][idx].to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            optimizer.step()
            losses.append(float(loss.item()))
        # Selection flows use the full training profiles (no self-exclusion).
        encoder.eval()
        head.eval()
        predictions = []
        with torch.no_grad():
            for start in range(0, n_val, batch):
                idx = slice(start, min(start + batch, n_val))
                edge = val["edge_index"][:, idx].to(device)
                z = encoder(*means, edge, val["edge_attr"][idx].to(device).float(), degrees)
                predictions.append(head(z).argmax(1).cpu())
        val_f1 = float(f1_score(val["y"].numpy(), torch.cat(predictions).numpy(), average="macro",
                                labels=list(range(K)), zero_division=0))
        if val_f1 > best_f1:
            best_f1, best_epoch, stale = val_f1, epoch, 0
            best = [{k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for m in (encoder, head)]
        else:
            stale += 1
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), val_macro_f1=val_f1,
                            seconds=time.perf_counter() - started))
        if epoch % log_every == 0:
            print(f"  seed {seed} epoch {epoch}: loss {np.mean(losses):.3f}, E_sel macro-F1 {val_f1:.4f}",
                  flush=True)
        if epoch >= cfg["min_epochs"] and stale >= patience:
            break
    encoder.load_state_dict(best[0])
    head.load_state_dict(best[1])
    encoder.eval()
    head.eval()
    print(f"  seed {seed}: best epoch {best_epoch}, stopped at {epoch}, E_sel macro-F1 {best_f1:.4f}",
          flush=True)
    return encoder, head, dict(history=history, best_epoch=best_epoch, stop_epoch=epoch,
                               best_val_macro_f1=best_f1)


# Checkpoints

def model_path(dataset, encoder, seed, root=ROOT):
    # Trained and downloaded checkpoints share one place, apart from the results in outputs/.
    return Path(root) / "checkpoints" / dataset_name(dataset) / encoder / f"seed_{seed}.pt"


def model_config(config, encoder, seed, metadata, epochs=None, patience=None):
    # Everything a checkpoint was trained with; stored inside the checkpoint.
    training = dict(config["training"], epochs=epochs or config["training"]["epochs"],
                    patience=patience or config["training"]["patience"])
    return dict(dataset=config["dataset"], encoder=encoder, seed=seed, F=metadata["F"], K=metadata["K"],
                classes=metadata["classes"], model=config["model"], training=training,
                fit_fingerprint=metadata.get("fit_fingerprint"))


def same_settings(stored, current):
    # The list of seeds a config runs is not a training setting: a model keeps matching when the list grows.
    strip = lambda c: dict(c, training={k: v for k, v in c["training"].items() if k != "seeds"})
    return strip(stored) == strip(current)


def train_seed(dataset, encoder, seed, root=ROOT, epochs=None, patience=None, force=False, log_every=10,
               device=None, context=None, models=None, data=None):
    config = load_config(dataset)
    graphs, metadata = data or load_data(dataset, root)
    stored = model_config(config, encoder, seed, metadata, epochs, patience)
    path = model_path(dataset, encoder, seed, root)
    label = f"{config['dataset']} {encoder} seed {seed}"
    if path.exists() and not force:
        existing = torch.load(path, map_location="cpu", weights_only=True)
        if not same_settings(existing["config"], stored):
            raise ValueError(f"{path} was trained with other settings; use --force to replace it")
        print(f"{label}: model already present ({existing['source']})")
        return existing
    print(f"{label}: training")
    trained, head, info = train_pair(graphs["train"], graphs["val_sel"], metadata["K"], metadata["F"], seed,
                                     encoder, config, stored["training"]["epochs"],
                                     stored["training"]["patience"], device or default_device(), log_every,
                                     context, models)
    checkpoint = dict(encoder={k: v.cpu() for k, v in trained.state_dict().items()},
                      head={k: v.cpu() for k, v in head.state_dict().items()},
                      config=stored, source="trained", **info)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return checkpoint


def load_model(dataset, encoder, seed, metadata, root=ROOT, device="cpu"):
    path = model_path(dataset, encoder, seed, root)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; train it or run `python main.py download --models`")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(dataset=dataset_name(dataset), encoder=encoder, seed=seed, F=metadata["F"],
                    K=metadata["K"], classes=metadata["classes"],
                    fit_fingerprint=metadata.get("fit_fingerprint"))
    for key, value in expected.items():
        if checkpoint["config"].get(key) != value:
            raise ValueError(f"{path} does not match the prepared data ({key})")
    model = checkpoint["config"]["model"]
    net = Encoder(metadata["F"], encoder, model).to(device)
    head = Head(metadata["K"], model).to(device)
    net.load_state_dict(checkpoint["encoder"], strict=True)
    head.load_state_dict(checkpoint["head"], strict=True)
    net.drop_seed = seed
    net.eval()
    head.eval()
    return net, head, checkpoint


def download_models(root=ROOT):
    # The paper's trained encoder/head pairs for every dataset, encoder and seed.
    root = Path(root)
    expected = {model_path(d, e, s, root).relative_to(root).as_posix()
                for d in DATASETS for e in ENCODERS for s in load_config(d)["training"]["seeds"]}
    if all((root / path).exists() for path in expected):
        print("Paper models: already present")
        return
    target = root / "data" / "models.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        print("Paper models: downloading")
        fetch(MODELS_URL, target)
    with zipfile.ZipFile(target) as archive:
        members = [item for item in archive.infolist() if not item.is_dir()]
        if any(item.filename not in expected for item in members):
            raise ValueError("Unexpected file in models.zip")
        for item in members:
            if not (root / item.filename).exists():
                archive.extract(item, root)
    print(f"Paper models: {len(members)} files in checkpoints/")
