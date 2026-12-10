"""Regenerate docs/architecture.png (matplotlib only, no external assets)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "architecture.png"

fig, ax = plt.subplots(figsize=(13, 7.5))
ax.set_xlim(0, 13)
ax.set_ylim(0, 7.5)
ax.axis("off")


def box(x, y, w, h, label, fc, ec, fs=10, weight="normal", tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                                linewidth=1.4, facecolor=fc, edgecolor=ec))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs,
            weight=weight, color=tc, linespacing=1.35)


def arrow(x1, y1, x2, y2, color="#333333", style="-|>", lw=1.4, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                                 linewidth=lw, color=color, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


ax.text(6.5, 7.15, "SCx61 federated MNIST - system architecture", ha="center",
        fontsize=15, weight="bold")
ax.text(6.5, 6.78, "3 Docker nodes - 1 MPI server + 5 non-IID clients - FedAvg with Comm.Split",
        ha="center", fontsize=10.5, color="#444444")

ax.add_patch(FancyBboxPatch((0.25, 1.5), 12.5, 4.65,
                            boxstyle="round,pad=0.1,rounding_size=0.2",
                            linewidth=1.2, facecolor="#f7f9fc", edgecolor="#9db4d0",
                            linestyle="--"))
ax.text(0.55, 5.82, "docker network: clusternet  (bridge - embedded DNS, nodes reach each other by name)",
        fontsize=9, color="#5b7799", style="italic")

node_y, node_h = 1.95, 3.45
for x, name in [(0.7, "node0"), (5.05, "node1"), (9.4, "node2")]:
    box(x, node_y, 3.2, node_h, "", "#ffffff", "#33506e")
    ax.text(x + 1.6, node_y + node_h - 0.28, name, ha="center", fontsize=11.5, weight="bold",
            color="#1f3a57")

box(0.95, 3.85, 2.7, 1.15,
    "rank 0 - SERVER\nno training data\ntest set + global model\nschedule + FedAvg", "#dbe9f7", "#33506e", fs=8.6)
box(0.95, 2.1, 1.25, 1.2, "rank 1\nclient\nshard 1", "#fde9d9", "#a8663a", fs=8.5)
box(2.4, 2.1, 1.25, 1.2, "rank 2\nclient\nshard 2", "#fde9d9", "#a8663a", fs=8.5)
box(5.3, 2.1, 1.3, 1.2, "rank 3\nclient\nshard 3", "#fde9d9", "#a8663a", fs=8.5)
box(6.7, 2.1, 1.3, 1.2, "rank 4\nclient\nshard 4", "#fde9d9", "#a8663a", fs=8.5)
box(9.65, 2.1, 1.3, 1.2, "rank 5\nclient\nshard 5", "#fde9d9", "#a8663a", fs=8.5)
box(11.05, 2.1, 1.3, 1.2, "idle slot\n(not\nselected)", "#f2f2f2", "#aaaaaa", fs=8.2)

ax.text(6.5, 1.62, "each container: debian bookworm + openssh + Open MPI + python3 (numpy, mpi4py)  |  same image, same path /home/student/app on every node",
        ha="center", fontsize=8.6, color="#555555")

# server <-> its own clients: model down, weighted update up
arrow(1.45, 3.85, 1.45, 3.3, color="#1f6fb2", lw=1.9)
arrow(1.70, 3.3, 1.70, 3.85, color="#c0504d", lw=1.9)
arrow(2.90, 3.85, 2.90, 3.3, color="#1f6fb2", lw=1.9)
arrow(3.15, 3.3, 3.15, 3.85, color="#c0504d", lw=1.9)
ax.text(2.30, 3.60, "Bcast  /  Reduce", fontsize=7.6, color="#444444", ha="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9))

# the two other nodes are reached the same way, by name, over clusternet
for x1, x2 in ((3.95, 5.0), (8.3, 9.35)):
    ax.add_patch(FancyArrowPatch((x1, 4.62), (x2, 4.62), arrowstyle="<|-|>",
                                 mutation_scale=12, linewidth=1.4, color="#6a8fb5",
                                 linestyle=(0, (4, 2)), shrinkA=1, shrinkB=1))
    ax.text((x1 + x2) / 2, 4.3, "clusternet", fontsize=7, color="#6a8fb5", ha="center")

box(0.4, 0.25, 2.6, 0.95, "data/download.sh\nMNIST -> data/mnist/raw/\n(never committed)", "#eef7ee", "#4a7a4a", fs=8.4)
box(3.5, 0.25, 2.7, 0.95, "partition_non_iid()\n2-3 digit classes per client", "#eef7ee", "#4a7a4a", fs=8.4)
box(6.7, 0.25, 2.9, 0.95, "Scatterv -> one shard per client\ntraining rows never cross nodes", "#eef7ee", "#4a7a4a", fs=8.4)
box(10.1, 0.25, 2.4, 0.95, "results/*.npz\nbenchmarks/results.csv", "#eef7ee", "#4a7a4a", fs=8.4)
arrow(3.05, 0.72, 3.45, 0.72)
arrow(6.25, 0.72, 6.65, 0.72)
arrow(9.65, 0.72, 10.05, 0.72)

fig.savefig(OUT, dpi=140, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
