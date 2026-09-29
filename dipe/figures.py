# Paper figures from per-seed records: Fig. 3 (confusion) and Fig. 4 (sensitivity).
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import DATASETS

COLORS = dict(zip(DATASETS, ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd")))


def save(fig, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, bbox_inches="tight", facecolor="white")
    fig.savefig(target.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def confusion(dataset, frame, out):
    # Row-normalized rates averaged over seeds; counts are rate x class support.
    labels = list(dict.fromkeys(frame.true_class))
    matrix = frame.pivot(index="true_class", columns="predicted_class", values="rate")
    matrix = matrix.loc[labels, labels].values
    support = frame.groupby("true_class", sort=False).support.first().loc[labels].values
    n = len(labels)
    size = max(6.5, .62 * n + 2.2)
    tick, cell = (9, 8) if n <= 8 else (8, 6)
    fig, ax = plt.subplots(figsize=(size, size * .9))
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="equal")
    ax.set_title(dataset, fontsize=13)
    ax.set_xlabel("Predicted label", fontsize=11)
    ax.set_ylabel("True label", fontsize=11)
    ax.set_xticks(range(n), labels, rotation=45, ha="right", fontsize=tick)
    ax.set_yticks(range(n), labels, fontsize=tick)
    for i in range(n):
        if not support[i]:
            continue
        for j in range(n):
            rate = matrix[i, j]
            count = int(round(rate * float(support[i])))
            text = f"{rate:.2f}" if count == 0 else f"{rate:.2f}\n({count:,})"
            ax.text(j, i, text, ha="center", va="center", fontsize=cell,
                    color="white" if rate > .5 else "black")
    plt.colorbar(image, ax=ax, fraction=.046, pad=.04, label="Row-normalized recall")
    fig.tight_layout()
    return save(fig, Path(out) / f"confusion_{dataset}.pdf")


def curve(rows, x_field):
    # Mean and sample SD over seeds at each x; None if the seed sets differ between points.
    groups = rows.groupby(x_field)
    if rows.empty or groups.seed.apply(frozenset).nunique() != 1:
        return None
    stats = groups.agg(f1=("kp1_all", "mean"), sd=("kp1_all", "std"), recall=("unk_recall", "mean"),
                       actual=("bank_actual", "mean"))
    return stats.fillna({"sd": 0.})


def sensitivity(frame, out):
    # (a) neighbor count, (b) rejection target, (c, d) bank size for both allocations; full DIPE only.
    frame = frame[frame.encoder == "dipe"]
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.8))
    axes = axes.ravel()
    k_values, frr_values = sorted(frame[frame.panel == "neighbors"].k.unique()), []
    for dataset in DATASETS:
        rows = frame[frame.dataset == dataset]
        panels = [(axes[0], rows[rows.panel == "neighbors"], "k", lambda s: s.index),
                  (axes[1], rows[rows.panel == "rejection_target"], "frr_nominal", lambda s: s.index * 100)]
        for ax, allocation in zip(axes[2:], ("proportional", "equal")):
            bank = rows[(rows.panel == "bank") & (rows.allocation == allocation)]
            panels.append((ax, bank, "bank_requested", lambda s: s.actual / 1e6))
        for index, (ax, part, x_field, x_of) in enumerate(panels):
            stats = curve(part, x_field)
            if stats is None:
                continue
            color = COLORS[dataset]
            ax.errorbar(x_of(stats), stats.f1, yerr=stats.sd, marker="o", color=color, capsize=3,
                        label=dataset if index == 0 else None)
            ax.plot(x_of(stats), stats.recall, linestyle="--", marker="x", color=color, alpha=.75)
        frr_values = sorted(set(frr_values) | set(rows[rows.panel == "neighbors"].frr_nominal))
    axes[0].set(xscale="log", xlabel="Number of neighbors, k", ylabel="Score", title="(a) Number of neighbors")
    axes[0].set_xticks(k_values, k_values)
    axes[1].set_xscale("log")
    axes[1].invert_xaxis()
    axes[1].set(xlabel="Nominal false-reject rate (%)", ylabel="Score", title="(b) Rejection target")
    for ax, title in zip(axes[2:], ("(c) Bank: proportional allocation", "(d) Bank: equal allocation")):
        ax.set(xscale="log", xlabel="Actual bank size (million)", ylabel="Score", title=title)
        ax.set_xticks([.1, .5, 1, 2], ["0.1", "0.5", "1", "2"])
    limits = (min(ax.get_ylim()[0] for ax in axes[2:]), max(ax.get_ylim()[1] for ax in axes[2:]))
    for ax in axes[2:]:
        ax.set_ylim(limits)
    for ax in axes:
        ax.grid(alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .055), ncol=2, frameon=False)
    frr = ", ".join(f"{v * 100:g}%" for v in frr_values)
    fig.text(.5, .005, "Solid: K+1 macro-F1 (mean +/- SD); dashed: unknown recall.\n"
                       f"(a,c,d): FRR {frr}; (b,c,d): k=1.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .16, 1, 1))
    return save(fig, Path(out) / "sensitivity.pdf")
