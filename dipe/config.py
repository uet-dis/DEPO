# Paths, dataset names and the settings files in configs/, shared by every module.
import json
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
# Datasets in the order of the paper; each has configs/<name>.yaml.
DATASETS = ("NF-CSE-CIC-IDS2018-v2", "NF-UNSW-NB15-v2", "NF-BoT-IoT-v2", "CICIDS2017")


def dataset_name(value):
    # A dataset, or "<dataset>/<partition>" for a partition listed in the dataset's config (outputs and checkpoints
    # of a partition sit in a folder of that name).
    base, _, partition = value.partition("/")
    for name in DATASETS:
        if base.casefold() == name.casefold():
            return f"{name}/{partition}" if partition else name
    raise ValueError(f"Unknown dataset {value!r}; choose from {', '.join(DATASETS)}")


def load_config(dataset):
    name = dataset_name(dataset)
    base, _, partition = name.partition("/")
    config = yaml.safe_load((CONFIGS / f"{base}.yaml").read_text(encoding="utf-8"))
    if partition:
        # A partition replaces data settings of the main split: held_out, or host_seed for the host split.
        partitions = config.get("partitions", {})
        if partition not in partitions:
            raise ValueError(f"{base} has no partition {partition!r}; choose from {', '.join(partitions) or 'none'}")
        config["data"] = dict(config["data"], **partitions[partition])
    return dict(config, dataset=name)


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def write_json(path, value):
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, default=convert, indent=2, allow_nan=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
