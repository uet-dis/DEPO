# DEPO: Directional Endpoint Profiling for Query-Independent Open-Set Network Intrusion Detection

This repository provides the reference implementation for our paper.

DEPO classifies each network flow into one of the known classes or rejects it as Unknown. It encodes a flow
together with the outgoing profile of its source and the incoming profile of its destination, both computed
from training flows only. An extra-trees classifier gives the known class, and a flow is rejected when its
distance to the nearest training flow in the reference bank exceeds a threshold set on known validation flows.

## Structure

```text
DOPE/
├── main.py                 command line (python main.py <step> --dataset <name>) and self-test
├── pyproject.toml          Python packages
├── configs/                settings of each dataset, with its held-out partitions
└── dope/
    ├── config.py           paths, settings and partitions
    ├── openset_data.py     download, cleaning, open-set split, scaling, IP graph
    ├── encoder.py          DOPE encoder, training head, ablation encoders
    ├── training.py         training and checkpoints
    ├── classifier.py       extra-trees known-class classifier
    ├── rejector.py         reference bank, k-NN distance, threshold
    ├── evaluation.py       metrics
    ├── analysis.py         sensitivity analysis
    └── figures.py          figures
```

## Installation

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/uet-dis/DOPE.git
cd DOPE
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

`train` trains the encoder with its head and then fits the extra-trees classifier; `evaluate` builds the
reference bank, sets the threshold and scores the test flows.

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

## Prepared data and checkpoint migration

The internal encoder identifier is `dope`. The package, CLI identifier, checkpoint/output paths, and classifier metadata now use the DOPE naming convention. Retrain from the prepared data; artifacts saved under earlier encoder names are not compatible and must not be silently renamed or reused. Schema v2 uses a training-only IP map with one reserved unknown endpoint, and checkpoints and classifiers are bound to the training/selection fingerprint. Old prepared data and legacy model bundles must not be silently reused: run `prepare --force` followed by `train --force` for each dataset/partition. Reproduce the manuscript's metrics on the new schema before claiming equivalence. Group-specific thresholds now use predicted groups on the calibration split, matching inference; old group-specific results must be rerun.

## Independent inference

After preparation and training, instantiate `FrozenDEPO.from_dataset(name, seed=1)` from `dope.inference`. It loads the training, selection (for fingerprint verification), and calibration tensors, never the test tensors, constructs the exact reference index and freezes a training-only IP map and projected profile cache. Call `predict_one(src, dst, features)` or `predict_batch(srcs, dsts, features)` with raw feature values in the saved feature order. The result contains numeric labels (K means Unknown) and rejection scores. Never supply raw IPs as numerical features. For GPU FAISS use a separate instance per worker or serialize calls. The API supports the main mean-profile encoder and global threshold only; it is not a network collector. Benchmark and verify agreement near the threshold before deployment.

## Ablation and sensitivity

```bash
python main.py train    --dataset all --encoder all      # DOPE and the eight ablation encoders
python main.py evaluate --dataset all --encoder all
python main.py analyze  --dataset all --encoder all      # other k, alpha, banks and threshold rules; MSP, energy
```

## Held-out partitions

The config of each dataset lists five other held-out class sets (`P1` ... `P5`); the config of NF-BoT-IoT-v2 also
lists the host split (`host`). Each partition is prepared, trained and evaluated on its own:

```bash
python main.py prepare  --dataset NF-UNSW-NB15-v2 --partition P1
python main.py train    --dataset NF-UNSW-NB15-v2 --partition P1
python main.py evaluate --dataset NF-UNSW-NB15-v2 --partition P1
python main.py evaluate --dataset CICIDS2017      --partition all     # after prepare and train
python main.py evaluate --dataset NF-BoT-IoT-v2   --partition host
```

`all` can be replaced by one dataset name. Settings are in `configs/<dataset>.yaml`; `python main.py --help`
lists the command-line options. Results are written to `outputs/`.

## Audit directional support and LOEO

```bash
python -m dope.audit --dataset NF-UNSW-NB15-v2 --seed 1 --device cpu
```

The audit samples training probes across minimum directional-support bins, excludes them from the reference bank, recalibrates on known validation flows, and holds the encoder/bank/threshold fixed. It reports role asymmetry, profile and embedding perturbations, rejection-score bounds, certified margins, observed rejection flips, and cache agreement. This is a diagnostic, not a new model or a held-out performance estimate. Audit JSON is saved under `outputs/<dataset>/dope/audit/`. Run on all four datasets and all five seeds for the paper.

## Citation

The citation will be added on publication.

## Additional protocol checks

Run `python -m dope.verify --dataset NF-UNSW-NB15-v2` after preparation; the report records split row/feature digests, coverage, class counts, versions and commit. This is an integrity check, not proof of historical test-independent tuning. The `duplicate` partition assigns feature-identical groups intact across all four known splits; held-out-containing groups go to test. The CIC `temporal` partition retains timestamps for the within-class split only, holds ties together, and excludes timestamps from features/conflict matching. Verify date interpretation against the original capture before using its results. These stricter implementations may differ from the legacy manuscript's protocols; report achieved counts and rerun.

```bash
python main.py prepare --dataset CICIDS2017 --partition duplicate temporal --force
python main.py train --dataset CICIDS2017 --partition duplicate temporal --force
python main.py evaluate --dataset CICIDS2017 --partition duplicate temporal
python -m dope.verify --dataset CICIDS2017/temporal
```

## Raw baseline, cold-start fallback and benchmark

```bash
python -m dope.compare --dataset NF-UNSW-NB15-v2 --method raw --seed 1
python main.py train --dataset NF-UNSW-NB15-v2 --encoder flow-only --force
python -m dope.compare --dataset NF-UNSW-NB15-v2 --method fallback --seed 1
python -m dope.benchmark --dataset NF-UNSW-NB15-v2 --seed 1 --device cpu --n 1000
```

The fallback is an experimental variant, not the main DEPO model: route to flow-only when either required profile is absent; calibrate each route on known calibration data (pooled model-specific threshold if fewer than 100 rows). Report route coverage and FRRs; do not promote the variant based on test metrics. Centered scores are used for the pooled ranking metrics and should not be interpreted as calibrated probabilities. The benchmark reports prepared-input-to-label timing and tests batch/permutation agreement. It does not reproduce the manuscript's raw-to-label timings or measure memory; those measurements still require a hardware-specific script and original artifacts.

CPU CI includes a synthetic integration test covering model fitting, evaluation, the raw baseline, support-aware fallback, and standalone inference after removal of test tensors. The prepared-flow benchmark also compares cached and uncached encodings with a common bank and threshold. These are implementation checks, not evidence of detection performance on the four benchmark datasets.
