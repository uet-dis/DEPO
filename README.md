# DIPE: Directional Inductive Profile Encoding for Open-Set Network Intrusion Detection

This repository provides the official code and pretrained models for our paper.

DIPE classifies each network flow into one of the known classes or rejects it as Unknown. It encodes a flow
together with the outgoing profile of its source and the incoming profile of its destination, both computed
from training flows only. A flow is rejected when its distance to the nearest training flow exceeds a
threshold set on known validation flows.

## Structure

```text
DIPE/
├── main.py                 command line (python main.py <step> --dataset <name>) and self-test
├── pyproject.toml          Python packages
├── configs/                settings of each dataset
└── dipe/
    ├── config.py           paths and settings
    ├── openset_data.py     download, open-set split, scaling, IP graph
    ├── encoder.py          DIPE encoder, known-class head, ablation encoders
    ├── training.py         training and checkpoints
    ├── rejector.py         reference bank, k-NN distance, threshold
    ├── evaluation.py       metrics
    ├── analysis.py         sensitivity analysis
    └── figures.py          figures
```

## Installation

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/uet-dis/DIPE.git
cd DIPE
uv sync
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python main.py selftest
```

On Linux, `uv sync` installs PyTorch for CUDA 12.6 and FAISS for the GPU; on Windows, the CPU versions.
Without uv, run `pip install -e .` in a Python 3.12 virtual environment; on Linux, first run
`pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126`.

## Datasets

| `--dataset` | Source |
|---|---|
| `NF-CSE-CIC-IDS2018-v2` | [UQ](https://rdm.uq.edu.au/files/ce5161d0-ef9c-11ed-827d-e762de186848) |
| `NF-UNSW-NB15-v2` | [UQ](https://rdm.uq.edu.au/files/8c6e2a00-ef9c-11ed-827d-e762de186848) |
| `NF-BoT-IoT-v2` | [UQ](https://rdm.uq.edu.au/files/b97fa3c0-ef9c-11ed-8007-832d3bc76ba8) |
| `CICIDS2017` | [UNB](https://www.unb.ca/cic/datasets/ids-2017.html) |

The `download` step fetches the three NF-v2 datasets into `data/raw/`. For CICIDS2017, register on the UNB
page, download `GeneratedLabelledFlows.zip` (not `MachineLearningCSV.zip`, which has no IP columns),
and put it in `data/raw/`.

## Training and evaluation

### NF-CSE-CIC-IDS2018-v2

```bash
python main.py download --dataset NF-CSE-CIC-IDS2018-v2
python main.py prepare  --dataset NF-CSE-CIC-IDS2018-v2
python main.py train    --dataset NF-CSE-CIC-IDS2018-v2
python main.py evaluate --dataset NF-CSE-CIC-IDS2018-v2
```

### NF-UNSW-NB15-v2

```bash
python main.py download --dataset NF-UNSW-NB15-v2
python main.py prepare  --dataset NF-UNSW-NB15-v2
python main.py train    --dataset NF-UNSW-NB15-v2
python main.py evaluate --dataset NF-UNSW-NB15-v2
```

### NF-BoT-IoT-v2

```bash
python main.py download --dataset NF-BoT-IoT-v2
python main.py prepare  --dataset NF-BoT-IoT-v2
python main.py train    --dataset NF-BoT-IoT-v2
python main.py evaluate --dataset NF-BoT-IoT-v2
```

### CICIDS2017

```bash
python main.py prepare  --dataset CICIDS2017     # GeneratedLabelledFlows.zip must be in data/raw/
python main.py train    --dataset CICIDS2017
python main.py evaluate --dataset CICIDS2017
```

### All four datasets

```bash
python main.py download --dataset all
python main.py prepare  --dataset all
python main.py train    --dataset all
python main.py evaluate --dataset all
```

## Pretrained models

`python main.py download --models` downloads the pretrained models into `checkpoints/`. Alternatively,
download `models.zip` from the [release page](https://github.com/uet-dis/DIPE/releases/latest) and unzip it
in the repository folder. The pretrained models need the prepared datasets: run `download` and `prepare` as
above, then:

```bash
python main.py evaluate --dataset NF-CSE-CIC-IDS2018-v2
python main.py evaluate --dataset NF-UNSW-NB15-v2
python main.py evaluate --dataset NF-BoT-IoT-v2
python main.py evaluate --dataset CICIDS2017
python main.py evaluate --dataset all              # the four datasets
```

## Ablation and sensitivity

```bash
python main.py train    --dataset all --encoder all      # DIPE and the five ablation encoders
python main.py evaluate --dataset all --encoder all
python main.py analyze  --dataset all --encoder all      # other k, alpha, banks and threshold rules; MSP, energy
```

`all` can be replaced by one dataset name. Settings are in `configs/<dataset>.yaml`; `python main.py --help`
lists the command-line options. Results are written to `outputs/`.

## Citation

The citation will be added on publication.
