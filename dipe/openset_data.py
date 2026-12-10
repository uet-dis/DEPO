# Open-set data: download, raw flows (a per-class sample of the two largest datasets), open-set split (held-out
# classes in the test set only; or the host split; records under more than one label removed from the training part
# only), validation halves, scaling fitted on Benign training flows, and the IP graph. `python main.py download|prepare`.
import json
import hashlib
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from .config import ROOT, dataset_name, load_config, read_json, write_json

UQ_API = "https://api.rdm.uq.edu.au/datasets/{}/download"
NON_FEATURES = {"IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Label", "Attack", "Label_15class", "row_id", "Timestamp"}
SPLITS = ("train", "val_sel", "val_thr", "test_known", "test_unknown")


# Download

def fetch(url, target):
    partial = target.with_name(target.name + ".partial")
    try:
        urllib.request.urlretrieve(url, partial)
        partial.replace(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def download_dataset(dataset, root=ROOT):
    config = load_config(dataset)
    name, data = config["dataset"], config["data"]
    raw = Path(root) / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if data["uq_id"] is None:
        # The UNB release sits behind a registration form.
        if any(raw.rglob("GeneratedLabelledFlows.zip")) or cicids2017_csvs(raw):
            print(f"{name}: found in data/raw")
            return
        print(f"{name} must be downloaded manually:")
        print(f"  1. Open {data['page']}, fill in the form and download GeneratedLabelledFlows.zip")
        print("     (not MachineLearningCSV.zip, which has no IP columns).")
        print("  2. Put the zip file, unextracted, in data/raw/.")
        return
    target = raw / f"{name}.zip"
    if target.exists() or find_csv(raw, data["csv"]):
        print(f"{name}: found in data/raw")
        return
    with urllib.request.urlopen(UQ_API.format(data["uq_id"]), timeout=60) as response:
        url = json.load(response).get("url")
    if not isinstance(url, str) or not url.startswith("https://"):
        raise RuntimeError(f"UQ did not return a download link; download {name} from {data['page']} "
                           f"into data/raw/")
    print(f"{name}: downloading to data/raw/{target.name}")
    fetch(url, target)
    print(f"{name}: done ({target.stat().st_size / 1e6:.0f} MB)")


# Raw data

def find_csv(raw, names):
    for name in names:
        found = sorted(raw.rglob(name))
        if found:
            return found[0]
    return None


def cicids2017_csvs(raw):
    # Extracted daily files; only the header is read to find the IP columns.
    files = []
    for path in sorted(raw.rglob("*.csv"), key=lambda p: p.name):
        header = pd.read_csv(path, nrows=0, encoding="latin-1").columns
        if "Source IP" in [c.strip() for c in header]:
            files.append(path)
    return files


def read_cicids2017(raw, retain_timestamp=False):
    parts = []
    archives = sorted(raw.rglob("GeneratedLabelledFlows.zip"))
    if archives:
        with zipfile.ZipFile(archives[0]) as archive:
            members = [m for m in archive.namelist() if m.lower().endswith(".csv")]
            for member in sorted(members, key=lambda m: Path(m).name):
                with archive.open(member) as source:
                    parts.append(pd.read_csv(source, encoding="latin-1", low_memory=False))
    else:
        parts = [pd.read_csv(p, encoding="latin-1", low_memory=False) for p in cicids2017_csvs(raw)]
    if not parts:
        raise FileNotFoundError("CICIDS2017: put GeneratedLabelledFlows.zip in data/raw/")
    for part in parts:
        part.columns = [c.strip() for c in part.columns]
    raw = pd.concat(parts, ignore_index=True)
    raw = raw.rename(columns={"Source IP": "IPV4_SRC_ADDR", "Destination IP": "IPV4_DST_ADDR",
                              "Label": "Attack"})
    raw = raw.drop(columns=[c for c in (("Flow ID",) if retain_timestamp else ("Flow ID", "Timestamp")) if c in raw.columns])
    raw = raw[~(raw.IPV4_SRC_ADDR.isna() | raw.IPV4_DST_ADDR.isna())].copy()
    labels = raw.Attack.astype(str).str.replace("\x96", "-", regex=False)
    labels = labels.str.replace(r"\s+", " ", regex=True).str.strip()
    raw["Attack"] = labels.replace({"BENIGN": "Benign"})
    raw["Label"] = (raw.Attack != "Benign").astype(np.int64)
    identifiers = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack", "Label"]
    if retain_timestamp:
        if "Timestamp" not in raw:
            raise ValueError("Temporal protocol requires original CIC timestamps")
        identifiers.append("Timestamp")
    features = [c for c in raw.columns if c not in identifiers]
    raw[features] = raw[features].apply(pd.to_numeric, errors="coerce")
    raw[features] = raw[features].replace([np.inf, -np.inf], np.nan)
    return raw.dropna(subset=features, how="any").copy()[identifiers + features]


def load_raw(dataset, root=ROOT):
    config = load_config(dataset)
    name, data = config["dataset"], config["data"]
    raw_dir = Path(root) / "data" / "raw"
    if data["reader"] == "cicids2017":
        temporal = data.get("protocol") == "temporal"
        interim = Path(root) / "data" / "interim" / ("CICIDS2017-temporal.csv" if temporal else "CICIDS2017.csv")
        if not interim.exists():
            interim.parent.mkdir(parents=True, exist_ok=True)
            # Preserve the paper run's CSV round-trip so float parsing matches its prepared data.
            read_cicids2017(raw_dir, retain_timestamp=temporal).to_csv(interim, index=False, encoding="utf-8")
        raw = pd.read_csv(interim, low_memory=False, encoding="utf-8")
    else:
        def read(source):
            if data["reader"] == "chunked":
                chunks = pd.read_csv(source, chunksize=2_000_000, low_memory=False, encoding="utf-8")
                return pd.concat(list(chunks), ignore_index=True).reset_index(drop=True)
            return pd.read_csv(source, low_memory=False, encoding="utf-8")

        raw = None
        path = find_csv(raw_dir, data["csv"])
        if path:
            raw = read(path)
        else:
            # Read the CSV straight from the downloaded zip, whatever the zip is called.
            for archive_path in sorted(raw_dir.rglob("*.zip")):
                with zipfile.ZipFile(archive_path) as archive:
                    member = next((m for m in archive.namelist() if Path(m).name in data["csv"]), None)
                    if member:
                        with archive.open(member) as source:
                            raw = read(source)
                        break
        if raw is None:
            raise FileNotFoundError(f"{name}: run `python main.py download --dataset {name}` "
                                    f"or put the UQ zip in data/raw/")
    # Row ids index the file order before any filtering; the split files refer to them.
    raw["row_id"] = np.arange(len(raw), dtype=np.int64)
    if data["reader"] == "chunked":
        # Chunked reading exposes repeated header lines and infinite rates; drop both.
        raw = raw[raw.Attack.astype(str).str.strip().str.lower() != "attack"].copy()
        numeric = [c for c in raw.columns if c not in ("Attack", "row_id") and raw[c].dtype != "object"]
        raw[numeric] = raw[numeric].replace([np.inf, -np.inf], np.nan)
        raw = raw.dropna(how="any").copy()
    raw = raw[~raw.Attack.astype(str).isin(data["drop"])].copy()
    if len(raw) != data["rows"]:
        raise ValueError(f"{name}: expected {data['rows']:,} flows after cleaning, got {len(raw):,}; "
                         f"check that data/raw holds the official release")
    if data.get("fraction"):
        raw = sample_classes(raw, data["fraction"], config["split"]["seed"])
        print(f"{name}: kept a {data['fraction']:g} random sample of every class, {len(raw):,} flows")
    return raw


def sample_classes(raw, fraction, seed):
    # The same share of every class, drawn at random inside the class, kept in file order (row ids).
    if not 0 < fraction < 1:
        raise ValueError("fraction must lie in (0, 1)")
    sample = raw.groupby(raw.Attack.astype(str), sort=True).sample(frac=fraction, random_state=seed)
    return sample.sort_values("row_id").copy()


def drop_conflicts(train, name=""):
    # Training records (both addresses and every flow attribute) seen under more than one label inside the training
    # part are removed from it; only training labels are read. Validation and test flows are kept as they are.
    multi = multilabel_rows(train)
    if multi.any():
        print(f"{name}: removed {multi.sum():,} training flows whose record also appears under another training label")
    return train[~multi].copy()


def multilabel_rows(raw):
    # Rows whose record (both addresses and every flow attribute) appears under more than one label; every copy
    # goes. Records are grouped by a 64-bit row hash, and the exact column values confirm each candidate.
    columns = [c for c in raw.columns if c not in ("Label", "Attack", "Label_15class", "row_id", "Timestamp")]
    label = pd.factorize(raw.Attack.astype(str))[0]
    key = np.concatenate([pd.util.hash_pandas_object(raw.iloc[i:i + 2_000_000][columns], index=False).to_numpy()
                          for i in range(0, len(raw), 2_000_000)])
    order = np.argsort(key, kind="stable")
    start = np.r_[0, np.flatnonzero(key[order][1:] != key[order][:-1]) + 1]
    mixed = np.minimum.reduceat(label[order], start) != np.maximum.reduceat(label[order], start)
    candidates = np.sort(order[np.repeat(mixed, np.diff(np.r_[start, len(order)]))])
    record = raw.iloc[candidates][columns].groupby(columns, dropna=False, sort=False).ngroup().to_numpy()
    exact = pd.Series(label[candidates]).groupby(record).transform("nunique").to_numpy() > 1
    out = np.zeros(len(raw), bool)
    out[candidates[exact]] = True
    return out


# Open-set split, scaling and graphs

def feature_columns(raw):
    return [c for c in raw.columns if c not in NON_FEATURES]


def split(raw, config):
    # Held-out classes go to test only; known flows are split train/validation/test, stratified.
    held_out, cfg = config["data"]["held_out"], config["split"]
    missing = set(held_out) - set(raw.Attack.astype(str))
    if missing:
        raise ValueError(f"Held-out classes not found: {sorted(missing)}")
    if "host_seed" in config["data"]:
        return host_split(raw, config)
    is_unknown = raw.Attack.astype(str).isin(held_out)
    known, unknown = raw[~is_unknown].copy(), raw[is_unknown].copy()
    train, rest = train_test_split(known, train_size=cfg["train"], random_state=cfg["seed"],
                                   stratify=known.Attack.astype(str), shuffle=True)
    val, test = train_test_split(rest, train_size=cfg["validation"] / (cfg["validation"] + cfg["test"]),
                                 random_state=cfg["seed"], stratify=rest.Attack.astype(str), shuffle=True)
    train = drop_conflicts(train, config.get("dataset", ""))
    parts = dict(train=train, val=val, test_known=test, test_unknown=unknown)
    return {name: part.reset_index(drop=True) for name, part in parts.items()}


def host_split(raw, config):
    # Each host (IP address) goes to train, validation or test with the split's shares; a flow is kept only when
    # both endpoints fall in the same part, and held-out flows only in the test part.
    cfg = config["split"]
    src, dst = raw.IPV4_SRC_ADDR.astype(str).to_numpy(), raw.IPV4_DST_ADDR.astype(str).to_numpy()
    hosts = pd.Index(sorted(pd.unique(np.concatenate([src, dst]))))
    draws = np.random.default_rng(config["data"]["host_seed"]).random(len(hosts))
    part = np.searchsorted(np.cumsum([cfg["train"], cfg["validation"], cfg["test"]]), draws, side="right")
    s, d = part[hosts.get_indexer(src)], part[hosts.get_indexer(dst)]
    held = raw.Attack.astype(str).isin(config["data"]["held_out"]).to_numpy()
    pick = lambda mask: raw[(s == d) & mask].reset_index(drop=True)
    return dict(train=drop_conflicts(pick(~held & (s == 0)), config.get("dataset", "")).reset_index(drop=True),
                val=pick(~held & (s == 1)), test_known=pick(~held & (s == 2)), test_unknown=pick(held & (s == 2)))


def validation_halves(parts, config):
    # E_sel selects the checkpoint, E_thr sets the threshold; both keep the validation order.
    cfg = config["split"]
    index = np.arange(len(parts["val"]), dtype=np.int64)
    sel, thr = train_test_split(index, train_size=cfg["selection_share"], random_state=cfg["seed"],
                                stratify=parts["val"].Attack.astype(str))
    halves = dict(val_sel=parts["val"].iloc[np.sort(sel)], val_thr=parts["val"].iloc[np.sort(thr)])
    out = {name: part for name, part in parts.items() if name != "val"}
    out.update({name: part.reset_index(drop=True) for name, part in halves.items()})
    return out


def safe_cast(values):
    bound = float(np.finfo(np.float32).max) * .5
    x = np.asarray(values, dtype=np.float64)
    x = np.where(np.isfinite(x), np.clip(x, -bound, bound), x)
    return np.nan_to_num(x, nan=0., posinf=bound, neginf=-bound).astype(np.float32)


def fit_scaler(train, features):
    # Min-max scaling fitted on Benign training flows only.
    benign = train.loc[train.Attack.astype(str) == "Benign", features].to_numpy(np.float64)
    x = safe_cast(benign)
    low = x.min(0)
    scale = x.max(0) - low
    scale[scale < 1e-12] = 1.
    return dict(min=low.astype(np.float64), range=scale.astype(np.float64))


def apply_scaler(values, scaler, clip):
    x = (np.asarray(values).astype(np.float64) - scaler["min"]) / scaler["range"]
    return np.clip(x, *clip).astype(np.float32)


def build_graphs(parts, scaler, features, clip):
    # Nodes are IP addresses, edges are flows; known labels are sorted, Unknown = K.
    train = parts["train"]
    ips = np.concatenate([train.IPV4_SRC_ADDR.astype(str).values,
                          train.IPV4_DST_ADDR.astype(str).values])
    nodes = {ip: i for i, ip in enumerate(sorted(pd.unique(ips)))}
    unseen = len(nodes)  # reserved zero-profile row, never used by training flows
    classes = sorted(parts["train"].Attack.astype(str).unique().tolist())
    unknown_classes = sorted(parts["test_unknown"].Attack.astype(str).unique().tolist())
    class_id = {c: i for i, c in enumerate(classes)}
    unknown_id = {c: i for i, c in enumerate(unknown_classes)}
    graphs = {}
    for name, part in parts.items():
        src = part.IPV4_SRC_ADDR.astype(str).map(nodes).fillna(unseen).astype(np.int64).values
        dst = part.IPV4_DST_ADDR.astype(str).map(nodes).fillna(unseen).astype(np.int64).values
        labels = part.Attack.astype(str).values
        n = len(part)
        if name == "test_unknown":
            y = np.full(n, len(classes), np.int64)
            y_unknown = np.array([unknown_id[a] for a in labels], np.int64)
        else:
            y = np.array([class_id[a] for a in labels], np.int64)
            y_unknown = np.full(n, -1, np.int64)
        x = apply_scaler(safe_cast(part[features].to_numpy(np.float64)), scaler, clip)
        graphs[name] = dict(edge_index=torch.from_numpy(np.stack([src, dst])),
                            edge_attr=torch.from_numpy(x), y=torch.from_numpy(y),
                            y_unknown_id=torch.from_numpy(y_unknown),
                            row_id=torch.from_numpy(part.row_id.values.astype(np.int64)),
                            num_nodes=len(nodes) + 1)
    metadata = dict(
        classes=classes, unknown_classes=unknown_classes, K=len(classes), F=len(features),
        benign_id=class_id["Benign"], num_nodes=len(nodes) + 1, features=features, scaler=scaler,
        node_map=nodes, unseen_node=unseen, schema_version=2, clip=list(clip),
        split_counts={n: len(p) for n, p in parts.items()},
        class_counts={n: p.Attack.astype(str).value_counts().sort_index().to_dict()
                      for n, p in parts.items()})
    metadata["fit_fingerprint"] = fit_fingerprint(graphs, metadata)
    return graphs, metadata


def fit_fingerprint(graphs, metadata):
    """Bind fitted artifacts to training/selection data, not to test traffic."""
    digest = hashlib.sha256()
    header = {k: metadata[k] for k in ("node_map", "features", "classes", "clip", "schema_version")}
    header["scaler"] = {k: np.asarray(v).tolist() for k, v in metadata["scaler"].items()}
    digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode())
    for split_name in ("train", "val_sel"):
        for key in ("edge_index", "edge_attr", "y", "row_id"):
            a = graphs[split_name][key].cpu().contiguous().numpy()
            digest.update(f"{split_name}:{key}:{a.dtype}:{a.shape}".encode())
            digest.update(memoryview(a).cast("B"))
    return digest.hexdigest()


# Prepared data on disk

def data_folder(dataset, root=ROOT):
    return Path(root) / "outputs" / dataset_name(dataset) / "data"


def save_data(dataset, graphs, metadata, root=ROOT):
    folder = data_folder(dataset, root)
    folder.mkdir(parents=True, exist_ok=True)
    for name, graph in graphs.items():
        torch.save(graph, folder / f"{name}.pt")
    np.savez_compressed(folder / "row_ids.npz", **{n: g["row_id"].numpy() for n, g in graphs.items()})
    write_json(folder / "dataset.json", {**metadata, "dataset": dataset_name(dataset)})


def prepare(dataset, root=ROOT, force=False):
    config = load_config(dataset)
    name = config["dataset"]
    if not force and (data_folder(name, root) / "dataset.json").exists():
        print(f"{name}: prepared data already present")
        return load_data(name, root)
    started = time.perf_counter()
    raw = load_raw(name, root)
    features = feature_columns(raw)
    protocol = config["data"].get("protocol", "primary")
    if protocol in ("duplicate", "temporal"):
        from .protocols import grouped_split, temporal_split
        parts = (grouped_split(raw, config, features) if protocol == "duplicate" else temporal_split(raw, config))
    elif protocol == "primary":
        parts = validation_halves(split(raw, config), config)
    else:
        raise ValueError(f"Unknown split protocol: {protocol}")
    graphs, metadata = build_graphs(parts, fit_scaler(parts["train"], features), features,
                                    config["split"]["clip"])
    metadata["protocol"] = protocol
    metadata["raw_rows"] = len(raw)          # flows before the split (after the per-class sample, if any)
    save_data(name, graphs, metadata, root)
    print(f"{name}: prepared {len(raw):,} flows, {metadata['num_nodes']:,} nodes, "
          f"K={metadata['K']}, F={metadata['F']} ({time.perf_counter() - started:.0f} s)")
    return graphs, dict(dataset=name, **metadata)


def load_data(dataset, root=ROOT):
    folder = data_folder(dataset, root)
    if not (folder / "dataset.json").exists():
        raise FileNotFoundError(f"Run `python main.py prepare --dataset {dataset_name(dataset)}` first")
    metadata = read_json(folder / "dataset.json")
    if metadata.get("schema_version") != 2:
        raise ValueError("Legacy prepared data: rerun prepare --force, then train --force")
    graphs = {n: torch.load(folder / f"{n}.pt", map_location="cpu", weights_only=True) for n in SPLITS}
    for name, graph in graphs.items():
        n = len(graph["y"])
        if graph["edge_index"].shape != (2, n) or graph["edge_attr"].shape != (n, metadata["F"]):
            raise ValueError(f"Prepared tensors have unexpected shapes: {name}")
        known = (graph["y"] >= 0) & (graph["y"] < metadata["K"])
        if name == "test_unknown" and not bool((graph["y"] == metadata["K"]).all()):
            raise ValueError("test_unknown must carry the Unknown label only")
        if name != "test_unknown" and not bool(known.all()):
            raise ValueError(f"Unknown labels found in {name}")
    if fit_fingerprint(graphs, metadata) != metadata.get("fit_fingerprint"):
        raise ValueError("Prepared training/selection data do not match the manifest")
    return graphs, metadata
