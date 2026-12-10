"""Draw docs/extension_noniid.png - accuracy and rounds-to-90% versus alpha.

Two series, one chart, one shared x axis (alpha, log scale) and two y axes,
which is what the TA asked for:

  left  y: final test accuracy (%)   -> falls as alpha falls
  right y: rounds to reach 90%       -> climbs as alpha falls

The arms are drawn in order from the most skewed split to the IID reference
(the explicit IID run is the last point, labelled IID), so the chart reads left
to right as "more skew -> no skew".

An arm that never reaches 90% inside the round budget has no honest point on
the right axis; it is drawn at the top of the axis and labelled "not reached"
so the chart cannot be misread as "it got there quickly".
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CSV_PATH = REPO / "benchmarks" / "extension_results.csv"
OUT = REPO / "docs" / "extension_noniid.png"
TARGET = 0.90


def load():
    if not CSV_PATH.exists():
        raise SystemExit(f"{CSV_PATH} not found. Run: python3 benchmarks/run_extension.py")
    raw = [r for r in csv.DictReader(CSV_PATH.open()) if r.get("accuracy")]
    # keep the last row per (partition, alpha, mu): a re-run replaces an arm
    latest = {}
    for r in raw:
        latest[(r.get("partition"), r.get("alpha", ""), r.get("mu", "0"))] = r
    rows = list(latest.values())
    if not rows:
        raise SystemExit("extension_results.csv has no data rows. Run the sweep first.")
    fedavg = [r for r in rows if float(r.get("mu") or 0) == 0]
    fedprox = [r for r in rows if float(r.get("mu") or 0) > 0]
    def key(r):
        if (r.get("partition") or "dirichlet") == "iid":
            return (1, 0.0)          # the IID arm goes last, on the right
        return (0, float(r.get("alpha") or 0))
    return sorted(fedavg, key=key), sorted(fedprox, key=key)


def arm_label(r):
    if (r.get("partition") or "dirichlet") == "iid":
        return "IID"
    return f"{float(r['alpha']):g}"


def main():
    rows, prox = load()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    xs = list(range(len(rows)))
    labels = [arm_label(r) for r in rows]
    acc = [float(r["accuracy"]) * 100 for r in rows]
    f1 = [float(r["f1_macro"]) * 100 if r.get("f1_macro") else None for r in rows]
    rounds = [int(r["rounds_to_90"]) if r["rounds_to_90"] else None for r in rows]
    budget = max(int(r["rounds_run"]) for r in rows)
    top = budget + 8                     # where "not reached" is drawn
    iid_x = next((x for x, r in zip(xs, rows)
                  if (r.get("partition") or "dirichlet") == "iid"), None)

    fig, ax1 = plt.subplots(figsize=(10.6, 6.4))
    ax2 = ax1.twinx()

    # ---- left axis: accuracy -------------------------------------------
    l1, = ax1.plot(xs, acc, "o-", color="#1f77b4", linewidth=2.2,
                   markersize=7, label="final accuracy (%)")
    for x, y in zip(xs, acc):
        ax1.annotate(f"{y:.1f}%", (x, y), textcoords="offset points",
                     xytext=(0, 11), ha="center", fontsize=9.5,
                     color="#1f77b4", fontweight="bold")

    # macro F1 on the same 0-100 scale as accuracy, so the gap between the two
    # is visible: F1 sits lower wherever the model gave up on whole digits.
    lf = None
    if any(v is not None for v in f1):
        pts = [(x, v) for x, v in zip(xs, f1) if v is not None]
        lf, = ax1.plot([p[0] for p in pts], [p[1] for p in pts], "D--",
                       color="#17becf", linewidth=1.6, markersize=5,
                       label="macro F1 (%)")
        for x, v in pts:
            ax1.annotate(f"{v:.1f}", (x, v), textcoords="offset points",
                         xytext=(0, -16), ha="center", fontsize=8.5,
                         color="#17becf")

    # ---- right axis: rounds to 90% (reached arms only, connected) ------
    reached = [(x, r) for x, r in zip(xs, rounds) if r is not None]
    if reached:
        l2, = ax2.plot([x for x, _ in reached], [r for _, r in reached], "s--",
                       color="#d62728", linewidth=2, markersize=7,
                       label="rounds to reach 90% accuracy")
        for x, r in reached:
            ax2.annotate(str(r), (x, r), textcoords="offset points",
                         xytext=(0, -17), ha="center", fontsize=9.5, color="#d62728")
    else:
        l2, = ax2.plot([], [], "s--", color="#d62728", label="rounds to reach 90% accuracy")

    # arms that never got there: one marker each, never joined to the rest
    never = [(x, r) for x, r in zip(xs, rounds) if r is None]
    for i, (x, _) in enumerate(never):
        ax2.plot([x], [top], marker="x", markersize=11, markeredgewidth=2.4,
                 color="#d62728", linestyle="none")
        ax2.annotate(f"not reached\n in {budget} rounds", (x, top),
                     textcoords="offset points", xytext=(0, 12), ha="center",
                     va="bottom", fontsize=8.5, color="#d62728")

    # ---- axes dressing --------------------------------------------------
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_xlim(-0.4, len(xs) - 0.6)
    ax1.set_xlabel("partition:  Dirichlet alpha  (left = very skewed, right = almost IID)"
                   "   then the explicit IID split", fontsize=10)
    ax1.set_ylabel(f"final test accuracy after {budget} rounds (%)", color="#1f77b4")
    ax2.set_ylabel("rounds until accuracy >= 90%", color="#d62728")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    low = min([v for v in acc + f1 if v is not None])
    ax1.set_ylim(max(0, low - 5), min(100, max(acc) + 4))
    ax2.set_ylim(-1.5, top + 14)
    ax2.set_yticks([0, 10, 20, 30, 40, 50, 60])
    ax1.grid(alpha=0.3)

    if iid_x is not None:
        ax1.axvline(iid_x - 0.5, color="#999999", linestyle=":", linewidth=1.2)
        ax1.annotate("IID reference", (iid_x - 0.5, ax1.get_ylim()[0]),
                     textcoords="offset points", xytext=(7, 10), fontsize=8.5,
                     color="#666666", rotation=90, va="bottom")

    handles = [l1, l2] + ([lf] if lf is not None else [])
    if prox:
        px = [0, 1][:len(prox)]
        py = [float(r["accuracy"]) * 100 for r in prox]
        lp, = ax1.plot(px, py, "^:", color="#2ca02c", linewidth=1.8, markersize=8,
                       label=f"FedProx mu={prox[0].get('mu')} (bonus arm)")
        base = {0: acc[0], 1: acc[1] if len(acc) > 1 else acc[0]}
        for x, y in zip(px, py):
            ax1.annotate(f"{y:.1f}%", (x, y), textcoords="offset points",
                         xytext=(30, -4), ha="left", fontsize=9, color="#2ca02c")
        handles.append(lp)

    ax1.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17),
               ncol=len(handles), fontsize=9.5, frameon=False)
    ax1.set_title("Our extension: what non-IID skew costs in accuracy and in rounds\n"
                  f"{len(rows)} arms, {rows[0]['clients']} clients, {budget} rounds, "
                  f"{rows[0]['local_epochs']} local epochs, "
                  f"{int(float(rows[0]['subset'])):,} training rows, seed "
                  f"{rows[0]['seed']}", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT, dpi=140)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
