"""Regenerate docs/slides.pdf - the 10-slide deck, following the brief's outline.

Numbers are written as <placeholders> on purpose: fill them from the real run
before presenting. A deck with invented numbers is worse than a deck with gaps.
"""
from pathlib import Path

from reportlab.lib.pagesizes import landscape
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
OUT = HERE / "slides.pdf"
W, H = landscape((33.87 * cm, 19.05 * cm))  # 16:9

SLIDES = [
    ("Federated learning on handwritten digits", [
        "FedAvg across 5 non-IID MNIST clients on a 3-node MPI cluster",
        "",
        "Team MPI Ay7aga - SCx61 Distributed Computing",
        "BFCAI, Benha University - Fall 2026",
        "",
        "Result: skewed data costs 8.9 accuracy points, 8.8 macro F1 points and 30+ rounds vs IID",
    ]),
    ("The problem", [
        "The data cannot move: it is private, regulated, or too big to centralise.",
        "So the training has to happen where the data already is.",
        "",
        "The clients are not alike: a Dirichlet(alpha) split gives each one a different mixture.",
        "And in any round, only some of them are available.",
        "",
        "A naive implementation deadlocks the first time a client is missing.",
    ]),
    ("Architecture", ["__ARCH__"]),
    ("What is distributed, and how", [
        "Rank 0 (server): no data. Holds the test set, the model, the schedule.",
        "Ranks 1-5 (clients): one non-IID shard each, local SGD.",
        "",
        "Per round:",
        "  1. server picks a subset of clients",
        "  2. Comm.Split builds a communicator with only those clients",
        "  3. Bcast the global model (7 850 doubles = 63 KB)",
        "  4. each client returns (n_k * theta_k, n_k)",
        "  5. Reduce(SUM) -> weighted average -> next round",
        "",
        "A client that is not selected gets MPI.COMM_NULL and skips the round.",
    ]),
    ("Live demo", [
        "docker compose up -d --build   -> three healthy nodes",
        "make run                       -> serial baseline, timed",
        "make run-dist                  -> federated rounds on the cluster",
        "make test                      -> PASS",
        "",
        "(Fallback: the recorded demo video, linked in the README.)",
    ]),
    ("Correctness: the distributed answer is the same answer", [
        "We compare against a SERIAL ORACLE, not against centralized training:",
        "the same shards, the same schedule, the same seeds, the same aggregation,",
        "executed in one process.",
        "",
        "PASS requires: final models agree to 1e-6, accuracies within 0.5 pp.",
        "",
        "Measured: max |weight difference| = 8.3e-17   (float64 summation order only)",
        "",
        "Centralized vs federated accuracy is reported separately - the gap is the",
        "cost of non-IID federation, not a bug.",
    ]),
    ("Benchmarks", ["__SPEEDUP__"]),
    ("The failure: every client trained on the wrong rows", [
        "Symptom:  no crash, plausible accuracy - but the distributed model disagreed",
        "          with the serial oracle by 0.128 on round 1",
        "",
        "Hypotheses we considered:",
        "  - schedule differs?  -> both printed selected=[0,1,3]        -> rejected",
        "  - seeds differ?      -> same client_seed(), same local_train  -> rejected",
        "",
        "  - aggregation differs? -> same weighted sum, by inspection  -> rejected",
        "  - wrong rows?        -> Scatterv counts said 'shard order',",
        "                          the buffer was in row order        -> CONFIRMED",
        "Root cause: send buffer layout did not match sendcounts/displs",
        "Fix: X_all = vstack([X[s] for s in shards])",
        "Verification: oracle and MPI agree to 1.1e-16, make test -> PASS",
        "",
        "Full write-up: docs/FAILURE_LOG.md",
    ]),
    ("Our extension + limitations", [
        "Extension: non-IID severity sweep",
        "  same data, same clients, same rounds - only classes/client changes 10 -> 2",
        "  result: 92.52% (IID) -> 83.67% (alpha 0.05) = -8.85 pp accuracy",
        "          macro F1 92.41% -> 83.64% = -8.77 pp",
        "          rounds to 90%: 2 (IID) -> 10 (alpha 0.3) -> never (alpha 0.1, 0.05)",
        "",
        "Limits, honestly:",
        "  - client dropout mid-round is still unhandled",
        "  - linear softmax, not a CNN (CPU-only lab machines)",
        "  - scaling is bounded by the fixed dataset size",
    ]),
    ("Who did what", [
        "Doaa Ahmed     cluster, image, networking",
        "Bassant Mostafa  data pipeline + the three splits",
        "Mohamed Ebrahim  model, schedule, presets",
        "Adham Abdelkader serial baseline + correctness",
        "Sama Mohamed   MPI federated version",
        "Zahraa Mohamed benchmarks, extension, docs",
        "",
        "Everyone can explain their part and how it feeds the next one.",
    ]),
]


def wrap(text, width=95):
    out, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width:
            out.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    if line:
        out.append(line)
    return out


def main():
    c = canvas.Canvas(str(OUT), pagesize=(W, H))
    for i, (title, lines) in enumerate(SLIDES, start=1):
        # header band
        c.setFillColorRGB(0.12, 0.23, 0.35)
        c.rect(0, H - 2.6 * cm, W, 2.6 * cm, stroke=0, fill=1)
        c.setFillColorRGB(1, 1, 1)
        c.setFont("Helvetica-Bold", 22)
        c.drawString(1.6 * cm, H - 1.75 * cm, title)
        c.setFont("Helvetica", 9)
        c.setFillColorRGB(0.75, 0.82, 0.9)
        c.drawRightString(W - 1.4 * cm, H - 2.15 * cm, f"SCx61 - MPI Ay7aga - {i}/10")

        y = H - 4.1 * cm
        c.setFillColorRGB(0.1, 0.1, 0.1)

        if lines and lines[0] == "__ARCH__":
            img = HERE / "architecture.png"
            if img.exists():
                c.drawImage(str(img), 1.4 * cm, 1.6 * cm, width=W - 2.8 * cm,
                            height=H - 5.4 * cm, preserveAspectRatio=True, anchor="n")
            else:
                c.setFont("Helvetica-Oblique", 13)
                c.drawString(1.6 * cm, y, "docs/architecture.png (missing)")
        elif lines and lines[0] == "__SPEEDUP__":
            img = HERE / "speedup.png"
            if img.exists():
                c.drawImage(str(img), 1.4 * cm, 1.9 * cm, width=11.5 * cm,
                            height=H - 5.8 * cm, preserveAspectRatio=True, anchor="n")
            c.setFont("Helvetica", 12)
            tx = 13.6 * cm
            c.drawString(tx, y, "Workers   median (s)   speedup   efficiency")
            c.setFont("Helvetica", 11)
            rows = [("<from make bench>", "<...>", "<...>", "<...>") for _ in range(3)]
            yy = y - 0.8 * cm
            for w_, t_, s_, e_ in rows:
                c.drawString(tx, yy, f"{w_:<18}{t_:<13}{s_:<10}{e_}")
                yy -= 0.65 * cm
            c.setFont("Helvetica-Oblique", 9.5)
            c.drawString(tx, yy - 0.5 * cm, "docs/speedup.png is drawn from")
            c.drawString(tx, yy - 1.1 * cm, "benchmarks/results.csv - never by hand.")
        else:
            for raw in lines:
                if not raw.strip():
                    y -= 0.42 * cm
                    continue
                bullet = raw.startswith("  ")
                c.setFont("Helvetica-Bold" if raw.endswith(":") and not bullet else "Helvetica", 13)
                for ln in wrap(raw, 92):
                    c.drawString((2.4 if bullet else 1.7) * cm, y, ln)
                    y -= 0.62 * cm

        c.setFillColorRGB(0.6, 0.6, 0.6)
        c.setFont("Helvetica", 8)
        c.drawString(1.6 * cm, 0.9 * cm,
                     "SCx61 Distributed Computing - BFCAI Benha University - Fall 2026")
        c.showPage()
    c.save()
    print("wrote", OUT, f"({len(SLIDES)} slides)")


if __name__ == "__main__":
    main()
