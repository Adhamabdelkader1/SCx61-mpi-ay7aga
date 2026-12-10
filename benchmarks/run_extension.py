"""OUR EXTENSION - the Dirichlet(alpha) sweep the TA asked for.

The question: how much does non-IID skew cost a federated run, and how much
more communication does it need to get there?

The split is Dirichlet(alpha) over the digit classes (Hsu, Qi and Brown 2019,
section 3): for every class, draw one proportion vector from Dirichlet(alpha)
and hand client k its share. Small alpha means each client's data is dominated
by a couple of digits; alpha = 1000 is effectively IID. Everything else - the
data, the number of clients, the rounds, the local epochs, the seed - is held
fixed, so the only thing that changes across the sweep is alpha.

The reference arm is the explicit IID split (`--partition iid`): the rows are
shuffled and cut into equal slices, so every client holds all ten digits. It
runs through the same code, with the same rounds and the same seed, and it is
the right-hand point of the chart.

Two numbers per arm, which is what the chart plots:

  accuracy       final test accuracy after the full round budget
  f1_macro       macro F1 over the ten digits at the same point (one F1 per
                 digit, averaged, so every digit counts the same - it is the
                 number that punishes a model for giving up on the digits a
                 skewed client never held)
  rounds_to_90   the first round whose test accuracy reached 90%. If an arm
                 never gets there inside the budget, the column is empty and
                 the chart says "not reached" instead of inventing a number.

Run it inside the cluster (that is what `make extension` does):

    python3 benchmarks/run_extension.py --mode mpi

or on any machine with no MPI at all, against the serial oracle, which runs
the identical arithmetic (that is how the committed CSV was measured):

    python3 benchmarks/run_extension.py --mode serial

The chart is benchmarks/plot_extension.py -> docs/extension_noniid.png.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CSV_PATH = REPO / "benchmarks" / "extension_results.csv"
LOG_DIR = REPO / "results"
TARGET = 0.90

DEFAULT_ALPHAS = "0.05 0.1 0.3 1 10 1000"


def run_one(alpha, args, partition="dirichlet"):
    """Run one arm; return the summary dict, or None if it failed."""
    label = "iid" if partition == "iid" else f"alpha{alpha:g}"
    out = f"extension_{label}.npz"
    common = ["--partition", partition,
              "--clients", str(args.clients), "--rounds", str(args.rounds),
              "--local-epochs", str(args.local_epochs), "--subset", str(args.subset),
              "--test-subset", str(args.test_subset), "--seed", str(args.seed),
              "--participation", str(args.participation),
              "--mu", f"{args.mu:g}", "--quiet", "--out", out]
    if partition == "dirichlet":
        common += ["--alpha", f"{alpha:g}"]
    if args.mode == "mpi":
        mpirun = shutil.which("mpirun") or shutil.which("mpiexec")
        if mpirun is None:
            raise SystemExit("mpirun not found. Run inside node0 (make extension), "
                             "or use --mode serial.")
        cmd = [mpirun]
        if Path(REPO / "src" / "distributed" / "hostfile").exists():
            cmd += ["--hostfile", str(REPO / "src" / "distributed" / "hostfile")]
        cmd += ["-n", str(args.clients + 1), sys.executable,
                "src/distributed/fedavg_mpi.py", *common]
    else:
        cmd = [sys.executable, "src/serial/fedavg_oracle.py", *common]

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"extension_{label}.log"
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    wall = time.perf_counter() - t0
    log.write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        print(f"   FAILED (exit {proc.returncode}) - see {log}", file=sys.stderr)
        print(proc.stderr[-1500:], file=sys.stderr)
        return None

    fields = {}
    for line in proc.stdout.splitlines():
        if "=" in line and line.split("=", 1)[0] in (
                "ACCURACY_FINAL", "F1_MACRO_FINAL", "TIME_TRAIN_SECONDS",
                "ACC_CURVE", "F1_CURVE", "ARM", "MU", "ROWS", "WORKERS"):
            k, v = line.split("=", 1)
            fields[k] = v.strip()
    curve = [float(x) for x in fields.get("ACC_CURVE", "").split(",") if x]
    f1_curve = [float(x) for x in fields.get("F1_CURVE", "").split(",") if x]
    if not curve:
        print(f"   no ACC_CURVE in the output - see {log}", file=sys.stderr)
        return None

    rounds_to_90 = next((i + 1 for i, a in enumerate(curve) if a >= TARGET), None)
    at5 = curve[4] if len(curve) >= 5 else curve[-1]
    f1 = float(fields["F1_MACRO_FINAL"]) if "F1_MACRO_FINAL" in fields else None
    return dict(alpha=alpha, partition=partition, accuracy=curve[-1], f1=f1,
                rounds_to_90=rounds_to_90, acc_at_round5=at5, rounds_run=len(curve),
                seconds=fields.get("TIME_TRAIN_SECONDS", f"{wall:.3f}"),
                rows=fields.get("ROWS", ""), curve=curve, f1_curve=f1_curve)


def main(argv=None):
    p = argparse.ArgumentParser(description="Dirichlet alpha sweep - our extension")
    p.add_argument("--mode", choices=("serial", "mpi"), default="serial",
                   help="serial = the oracle in one process (no MPI needed); "
                        "mpi = the same sweep over the cluster")
    p.add_argument("--alphas", default=DEFAULT_ALPHAS, help="space separated alpha values")
    p.add_argument("--clients", type=int, default=5)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--subset", type=int, default=50000)
    p.add_argument("--test-subset", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mu", type=float, default=0.0, help="FedProx term (0 = FedAvg)")
    p.add_argument("--participation", type=float, default=1.0,
                   help="clients taking part each round; 1.0 keeps alpha the only "
                        "thing that changes across the sweep (default 1.0)")
    p.add_argument("--no-iid", action="store_true",
                   help="skip the IID reference arm")
    p.add_argument("--iid-first", action="store_true", help="run the IID arm first")
    p.add_argument("--out-csv", default=str(CSV_PATH))
    args = p.parse_args(argv)

    alphas = [float(a) for a in args.alphas.split()]
    print(f"extension: mode={args.mode} alphas={alphas} clients={args.clients} "
          f"rounds={args.rounds} local_epochs={args.local_epochs} "
          f"subset={args.subset} mu={args.mu}")
    print(f"           target for rounds_to_90: accuracy >= {TARGET:.0%}\n")

    arms = [(a, "dirichlet") for a in alphas]
    if not args.no_iid:
        arms = ([(None, "iid")] + arms) if args.iid_first else (arms + [(None, "iid")])

    rows = []
    for a, partition in arms:
        print(f"== {'IID' if partition == 'iid' else f'alpha={a:g}'}")
        r = run_one(a, args, partition)
        if r is None:
            continue
        rows.append(r)
        r90 = r["rounds_to_90"] if r["rounds_to_90"] else f"not reached in {r['rounds_run']}"
        f1_txt = f"{r['f1']:.4f}" if r["f1"] is not None else "n/a"
        print(f"   accuracy {r['accuracy']:.4f}   macro F1 {f1_txt}   "
              f"rounds to 90%: {r90}   ({r['seconds']}s of training)")

    if not rows:
        print("\nno arm finished - nothing written", file=sys.stderr)
        return 1

    # One row per (partition, alpha, mu): re-running an arm REPLACES its row
    # instead of appending a duplicate, so running `make extension` again over
    # the cluster does not corrupt the chart with two points per alpha.
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["partition", "alpha", "accuracy", "f1_macro", "rounds_to_90",
              "acc_at_round5", "rounds_run", "seconds", "clients", "local_epochs",
              "subset", "mu", "mode", "seed", "acc_curve", "f1_curve", "timestamp"]
    kept = []
    if out.exists():
        for row in csv.DictReader(out.open()):
            if row.get("partition") and "alpha" in row:
                kept.append(row)
    new_keys = {(r["partition"], "" if r["alpha"] is None else f"{r['alpha']:g}",
                 f"{args.mu:g}") for r in rows}
    kept = [r for r in kept
            if (r.get("partition"), r.get("alpha", ""), r.get("mu", "0")) not in new_keys]
    fresh = []
    for r in rows:
        fresh.append({
            "partition": r["partition"],
            "alpha": "" if r["alpha"] is None else f"{r['alpha']:g}",
            "accuracy": f"{r['accuracy']:.6f}",
            "f1_macro": "" if r["f1"] is None else f"{r['f1']:.6f}",
            "rounds_to_90": "" if not r["rounds_to_90"] else str(r["rounds_to_90"]),
            "acc_at_round5": f"{r['acc_at_round5']:.6f}",
            "rounds_run": r["rounds_run"],
            "seconds": r["seconds"],
            "clients": args.clients,
            "local_epochs": args.local_epochs,
            "subset": args.subset,
            "mu": f"{args.mu:g}",
            "mode": args.mode,
            "seed": args.seed,
            "acc_curve": " ".join(f"{x:.6f}" for x in r["curve"]),
            "f1_curve": " ".join(f"{x:.6f}" for x in r["f1_curve"]),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
    with out.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for row in kept:
            wr.writerow({k: row.get(k, "") for k in fields})
        for row in fresh:
            wr.writerow(row)
    print(f"\nwrote {len(rows)} rows to {out} "
          f"({len(kept)} earlier rows kept, same arm replaced)")

    print(f"\n{'arm':>8} {'accuracy':>9} {'macro F1':>9} {'rounds->90%':>12} "
          f"{'acc@round5':>11}")
    for r in rows:
        r90 = r["rounds_to_90"] if r["rounds_to_90"] else "-"
        name = "IID" if r["partition"] == "iid" else f"{r['alpha']:g}"
        f1_txt = f"{r['f1']*100:.2f}%" if r["f1"] is not None else "n/a"
        print(f"{name:>8} {r['accuracy']*100:>8.2f}% {f1_txt:>9} {str(r90):>12} "
              f"{r['acc_at_round5']*100:>10.2f}%")
    print("\nchart:  python3 benchmarks/plot_extension.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
