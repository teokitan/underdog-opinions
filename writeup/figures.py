"""Build plot PDFs and TeX table bodies from the saved experiment results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {"unseeded": "No seeds", "random": "Random", "degree": "Degree",
          "pagerank": "PageRank", "greedy": "Greedy", "singles_swaps": "Singles + swaps",
          "pairs_swaps": "Pairs + swaps"}
TEAL = "#08796e"
INK = "#183243"
GRAY = "#668398"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.edgecolor": "#b3c4ca", "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                     "pdf.fonttype": 42})


def load(root, name):
    return json.loads((root / (name + ".json")).read_text())


def method_figure(result, path):
    fig, ax = plt.subplots(figsize=(5.4, 3.1), layout="constrained")
    for row, (name, label) in enumerate(LABELS.items()):
        stats = result["methods"][name]
        mean = 100 * stats["mean_tail_share"]
        low, high = 100 * np.array(stats["share_ci95"])
        color = TEAL if name == "pairs_swaps" else GRAY
        ax.hlines(row, low, high, color=color, linewidth=2)
        ax.scatter(mean, row, color=color, s=45, zorder=3)
        ax.annotate(f"{mean:.1f}%", (high, row), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=10)
    ax.set_yticks(range(len(LABELS)), LABELS.values())
    ax.invert_yaxis()
    ax.margins(y=.13)
    ax.set_xlim(0, max(v["share_ci95"][1] for v in result["methods"].values()) * 128)
    window = result["dynamics"]["window"]
    ax.set_xlabel(f"Mean B share over the last {window} updates (%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", alpha=.19)
    fig.savefig(path)
    plt.close(fig)


def method_rows(result):
    rows = []
    for name, label in LABELS.items():
        m = result["methods"][name]
        lo, hi = 100 * np.array(m["share_ci95"])
        hit = sum(x is not None for x in m["first_takeover_by_trial"])
        rows.append(f'{label} & {100*m["mean_tail_share"]:.2f} & {lo:.2f}--{hi:.2f} & '
                    f'{hit}/{result["design"]["test"]} & {m["training_scores"]} & '
                    f'{m["selection_seconds"]:.3f}')
    return rows


def save_rows(path, rows):
    path.write_text("".join(row + r" \\" + "\n" for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ["reference", "facebook"]:
        result = load(args.results, name)
        method_figure(result, args.out / (name + ".pdf"))
        save_rows(args.out / (name + "_table.tex"), method_rows(result))
    labels = {"reference": "Reference", "a60": "A initially 60\\%", "a80": "A initially 80\\%",
              "k2": "2 seeds", "k8": "8 seeds", "memory0": "Memory 0", "memory85": "Memory 0.85",
              "threshold50": "Threshold 0.50", "threshold75": "Threshold 0.75",
              "mix05": "Mixing 0.05", "mix50": "Mixing 0.50",
              "replicate2": "Replicate 2", "replicate3": "Replicate 3"}
    rows = []
    for name, label in labels.items():
        methods = load(args.results, name)["methods"]
        ours = methods["pairs_swaps"]
        values = [100 * methods[k]["mean_tail_share"] for k in
                  ("degree", "greedy", "singles_swaps", "pairs_swaps")]
        times = ours["mean_time_if_takeover"]
        rows.append(" & ".join([label, *[f"{v:.1f}" for v in values],
                                f'{sum(x is not None for x in ours["first_takeover_by_trial"])}/{len(ours["first_takeover_by_trial"])}',
                                "--" if times is None else f"{times:.1f}"]))
    save_rows(args.out / "sensitivity.tex", rows)


if __name__ == "__main__":
    main()
