"""Draw results/retrieval_comparison.png from results/experiments.csv (for the README and app).

Usage:
    python scripts/plot_results.py                 # uses the latest "baseline" run
    python scripts/plot_results.py --note "k=8"    # or any other note
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["recall@1", "recall@5", "recall@10", "mrr@10"]
LABELS = {"recall@1": "Recall@1", "recall@5": "Recall@5", "recall@10": "Recall@10", "mrr@10": "MRR@10"}
# Categorical slots 1-3 of a colorblind-checked palette; hybrid gets the strongest hue.
MODES = [("bm25", "Keyword (BM25)", "#f47230", "s"),
         ("vector", "Vector (bge-small)", "#00b894", "D"),
         ("hybrid", "Hybrid (RRF)", "#257de0", "o")]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="baseline")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "retrieval_comparison.png")
    args = ap.parse_args()

    df = pd.read_csv(ROOT / "results" / "experiments.csv")
    df = df[df["note"] == args.note]
    if df.empty:
        raise SystemExit(f'No rows with note "{args.note}" in results/experiments.csv')
    latest = df[df["timestamp"] == df["timestamp"].max()].set_index("mode")
    n_q, n_chunks = int(latest["n_questions"].iloc[0]), int(latest["n_chunks"].iloc[0])

    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=200)
    rows = list(range(len(METRICS)))[::-1]  # first metric on top
    lo = min(latest.loc[m, METRICS].min() for m, *_ in MODES if m in latest.index)
    for y, metric in zip(rows, METRICS):
        vals = [latest.loc[m, metric] for m, *_ in MODES if m in latest.index]
        ax.plot([min(vals), max(vals)], [y, y], color=GRID, lw=2, zorder=1)  # range connector
        if max(vals) - min(vals) < 1e-9:  # identical scores would hide each other
            ax.annotate("all three tied", (vals[0], y), xytext=(10, -3), textcoords="offset points",
                        fontsize=8, color=MUTED, va="center")
    for mode, label, color, marker in MODES:
        if mode not in latest.index:
            continue
        xs = [latest.loc[mode, m] for m in METRICS]
        ax.scatter(xs, rows, s=70, color=color, marker=marker, label=label, zorder=3,
                   edgecolors="white", linewidths=1.5)
        if mode == "hybrid":  # direct-label the winner only
            for x, y in zip(xs, rows):
                ax.annotate(f"{x:.3f}", (x, y), xytext=(0, 9), textcoords="offset points",
                            ha="center", fontsize=8, color=TEXT)

    ax.set_yticks(rows, [LABELS[m] for m in METRICS], color=TEXT, fontsize=9)
    ax.set_xlim(max(0.0, round(lo - 0.05, 1)), 1.0)
    ax.set_ylim(-0.6, len(METRICS) - 0.4)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"Retrieval quality on {n_q} questions over {n_chunks:,} chunks (higher is better)",
                 loc="left", fontsize=10, color=TEXT, pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8,
              labelcolor=TEXT, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor="white")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
