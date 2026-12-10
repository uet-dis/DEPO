"""Additional evaluation splits, with distinct selection and calibration sets."""
import numpy as np
import pandas as pd

from .openset_data import drop_conflicts

PARTS = ("train", "val_sel", "val_thr", "test_known", "test_unknown")


def shares(config):
    s = config["split"]
    v = s["validation"]
    return np.array([s["train"], v * s["selection_share"], v * (1-s["selection_share"]), s["test"]])


def finish(raw, assignment, held, config):
    result = {name: raw[assignment == i].reset_index(drop=True) for i, name in enumerate(PARTS)}
    result["train"] = drop_conflicts(result["train"], config["dataset"]).reset_index(drop=True)
    known = set(raw.loc[~held, "Attack"].astype(str))
    for name in PARTS[:-1]:
        missing = known - set(result[name].Attack.astype(str))
        if missing:
            raise ValueError(f"{name} lacks known classes {sorted(missing)}; report infeasible split")
    if not len(result["test_unknown"]):
        raise ValueError("No held-out flows retained")
    return result


def grouped_split(raw, config, features):
    """Group by raw features (no IPs). Hash collisions conservatively keep rows together.
    Assign whole groups, including selection/calibration. Mixed held-out groups go to test.
    Shares are approximate; group-size imbalance may make a class-incomplete split infeasible.
    """
    if not features:
        raise ValueError("No feature columns")
    key = pd.util.hash_pandas_object(raw[features], index=False).to_numpy()
    _, group = np.unique(key, return_inverse=True)
    held = raw.Attack.astype(str).isin(config["data"]["held_out"]).to_numpy()
    n = int(group.max()) + 1
    is_test = np.zeros(n, bool)
    is_test[group[held]] = True
    rng = np.random.default_rng(config["split"]["seed"])
    # Greedy size-balanced assignment within homogeneous-label groups.
    labels = pd.factorize(raw.Attack.astype(str))[0]
    lo = np.full(n, len(raw), dtype=np.int64)
    hi = np.full(n, -1, dtype=np.int64)
    np.minimum.at(lo, group, labels)
    np.maximum.at(hi, group, labels)
    size = np.bincount(group, minlength=n)
    assignment = np.full(n, 3, dtype=np.int8)
    targets = np.cumsum(shares(config))
    for label in np.unique(lo[~is_test]):
        ids = np.flatnonzero((lo == label) & (hi == label) & ~is_test)
        ids = rng.permutation(ids)
        if len(ids):
            weights = size[ids]
            midpoint = (np.cumsum(weights) - weights / 2) / weights.sum()
            assignment[ids] = np.searchsorted(targets, midpoint, side="right").clip(0,3)
    # Mixed known-label groups are still kept intact; no class-stratification guarantee.
    mixed = np.flatnonzero((lo != hi) & ~is_test)
    assignment[mixed] = rng.choice(4, size=len(mixed), p=shares(config))
    rows = assignment[group]
    rows[held] = 4
    return finish(raw, rows, held, config)


def temporal_split(raw, config):
    """Within each known class, assign contiguous time-ordered blocks to four sets.
    Timestamps are excluded from features and conflict matching. Ties remain together.
    This is not a globally chronological deployment split.
    """
    if "Timestamp" not in raw:
        raise ValueError("Timestamp missing")
    dayfirst = config["data"].get("timestamp_dayfirst")
    if not isinstance(dayfirst, bool):
        raise ValueError("Explicit timestamp_dayfirst is required; verify the dataset format")
    times = pd.to_datetime(raw.Timestamp, format="mixed", dayfirst=dayfirst, errors="raise")
    if times.isna().any():
        raise ValueError("Missing timestamps")
    afternoon = config["data"].get("timestamp_afternoon_below")
    if afternoon is not None:
        # CICIDS2017 GeneratedLabelledFlows writes a 12-hour clock without AM/PM: 1:00 is 13:00. Captures run from
        # about 8:00 to 18:00, so an hour below `afternoon` is moved by 12 h; every hour must then lie in 8:00-17:59.
        times = times.where(times.dt.hour >= afternoon, times + pd.Timedelta(hours=12))
        if ((times.dt.hour < afternoon) | (times.dt.hour >= afternoon + 10)).any():
            raise ValueError("Timestamps outside the 12-hour capture window; verify the clock format")
    held = raw.Attack.astype(str).isin(config["data"]["held_out"]).to_numpy()
    assignment = np.full(len(raw), 4, dtype=np.int8)
    for label in sorted(set(raw.loc[~held, "Attack"].astype(str))):
        ids = np.flatnonzero((raw.Attack.astype(str).to_numpy() == label) & ~held)
        ts = times.iloc[ids].to_numpy()
        order = np.argsort(ts, kind="stable")
        ids, ts = ids[order], ts[order]
        _, start, counts = np.unique(ts, return_index=True, return_counts=True)
        mid = (start + counts / 2) / len(ids)
        groups = np.searchsorted(np.cumsum(shares(config)), mid, side="right").clip(0,3)
        assignment[ids] = np.repeat(groups, counts)
    return finish(raw, assignment, held, config)
