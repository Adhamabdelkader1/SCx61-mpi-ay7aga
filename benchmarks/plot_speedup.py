"""E4 - draw docs/speedup.png from benchmarks/results.csv.

Speedup = T(1 worker) / T(N workers), efficiency = speedup / N, both computed
from the MEDIAN of the repetitions per worker count (a median, not a mean: one
slow run should not move the result).

If results.csv has no data rows yet, this writes a labelled placeholder so the
repo structure is complete and nobody mistakes an empty chart for a result.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CSV_PATH = REPO / "benchmarks" / "results.csv"
OUT = REPO / "docs" / "speedup.png"


def placeholder(text):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axis("off")
    ax.text(0.5, 0.55, "PLACEHOLDER", ha="center", va="center", fontsize=28, weight="bold")
    ax.text(0.5, 0.35, text, ha="center", va="center", fontsize=12)
    fig.savefig(OUT, dpi=130, bbox_inches="tight")
    print("wrote placeholder", OUT)


def main(argv=None):
    global CSV_PATH, OUT
    ap = argparse.ArgumentParser(description="draw docs/speedup.png from a results.csv")
    ap.add_argument("--csv", default=str(CSV_PATH), help="input CSV (default: benchmarks/results.csv)")
    ap.add_argument("--out", default=str(OUT), help="output PNG (default: docs/speedup.png)")
    a = ap.parse_args(argv)
    CSV_PATH = Path(a.csv)
    OUT = Path(a.out)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists():
        placeholder("benchmarks/results.csv not found.\nRun: make bench")
        return 0

    rows = list(csv.DictReader(CSV_PATH.open()))
    if not rows:
        placeholder("No measurements yet.\nRun: make bench  (then: make plot)")
        return 0

    by_workers = {}
    for r in rows:
        by_workers.setdefault(int(r["workers"]), []).append(float(r["seconds"]))
    workers = sorted(by_workers)
    medians = [statistics.median(by_workers[w]) for w in workers]
    base = medians[workers.index(min(workers))]
    speedups = [base / m for m in medians]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(workers, speedups, "o-", color="#1f77b4", label="measured")
    ax.plot(workers, [w / min(workers) for w in workers], "--", color="#999999",
            label="ideal (linear)")
    for w, s, m in zip(workers, speedups, medians):
        ax.annotate(f"{s:.2f}x\n{m:.1f}s", (w, s), textcoords="offset points",
                    xytext=(8, -14), fontsize=9)
    ax.set_xlabel("client workers")
    ax.set_ylabel("speedup vs 1 worker")
    ax.set_title("FedAvg on MNIST over MPI: speedup vs number of workers")
    ax.set_xticks(workers)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT, dpi=130)
    print("wrote", OUT)
    print(f"{'workers':>8} {'median s':>10} {'speedup':>9} {'efficiency':>11}")
    for w, m, s in zip(workers, medians, speedups):
        print(f"{w:>8} {m:>10.3f} {s:>9.2f} {s / w:>11.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
