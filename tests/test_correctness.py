"""E2 - correctness: does the distributed answer equal the serial one?

The check that actually matters for this project:

  CHECK 1 (the gate). The MPI federated run is compared against the SERIAL
  ORACLE - the same shards, the same participation schedule, the same seed per
  client per round, the same weighted aggregation, run in one process. The
  only difference is that the work happens on 4 client ranks instead of in a
  loop. If the two final models agree to 1e-6 and the accuracies agree, the
  distribution is not changing the answer. This is the same comparison the
  course's own `compare_fl.py` makes in Weeks 3-5.

  CHECK 2 (informational). Federated accuracy vs CENTRALIZED accuracy, with
  the brief's +/-0.5 pp tolerance printed. On non-IID data this gap is
  expected: clients here hold five digit classes each, so they have never seen
  the other five. It is the cost of federation, not a bug, and it is exactly
  what the "Our extension" section measures. It does not decide PASS/FAIL.

Run it inside the cluster (mpirun must exist):
    make test
or directly on a machine with MPI:
    python3 tests/test_correctness.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "common"))
import fl_common as fl  # noqa: E402

# Deliberately small: a correctness check should finish in seconds, not be the
# benchmark. The algorithm is the same as the full run.
CFG = dict(subset=8000, test_subset=2000, clients=5, rounds=5,
           classes_per_client=5, participation=0.8, local_epochs=2, seed=42,
           mu=0.0)

ATOL = 1e-6          # weights: they should match far tighter than this
ACC_TOL_PP = 0.5     # accuracy tolerance in percentage points


def run(cmd, label):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    tail = [ln for ln in proc.stdout.splitlines() if ln.strip()][-6:]
    for ln in tail:
        print("   " + ln)
    if proc.returncode != 0:
        print(f"{label} FAILED (exit {proc.returncode})", file=sys.stderr)
        print(proc.stderr[-2000:], file=sys.stderr)
        return False
    return True


def main():
    print("=" * 68)
    print("SCx61 federated MNIST - correctness check")
    print("=" * 68)
    print(f"config: {CFG}")

    common = ["--subset", str(CFG["subset"]), "--test-subset", str(CFG["test_subset"]),
              "--rounds", str(CFG["rounds"]), "--classes-per-client", str(CFG["classes_per_client"]),
              "--participation", str(CFG["participation"]), "--local-epochs", str(CFG["local_epochs"]),
              "--seed", str(CFG["seed"]), "--mu", str(CFG["mu"]), "--quiet"]

    # ---- the serial oracle ------------------------------------------------
    if not run([sys.executable, "src/serial/fedavg_oracle.py", *common,
                "--clients", str(CFG["clients"]), "--out", "correctness_oracle.npz"],
               "serial oracle"):
        print("\nRESULT: FAIL (the serial oracle did not run)")
        return 1

    # ---- the distributed version -----------------------------------------
    mpirun = shutil.which("mpirun") or shutil.which("mpiexec")
    if mpirun is None:
        print("\nSKIP: mpirun not found on PATH.")
        print("      Run this inside the cluster:  make test")
        print("      (the correctness check needs a real MPI launch)")
        return 2

    n_ranks = CFG["clients"] + 1
    hostfile = REPO / "src" / "distributed" / "hostfile"
    mpi_cmd = [mpirun]
    if hostfile.exists() and os.environ.get("USE_HOSTFILE", "1") == "1":
        mpi_cmd += ["--hostfile", str(hostfile)]
    mpi_cmd += ["-n", str(n_ranks), sys.executable, "src/distributed/fedavg_mpi.py",
                *common, "--clients", str(CFG["clients"]), "--out", "correctness_mpi.npz"]
    if not run(mpi_cmd, "distributed run"):
        print("\nRESULT: FAIL (the distributed run did not finish - a hang here is")
        print("        usually a collective that some rank skipped; see docs/FAILURE_LOG.md)")
        return 1

    # ---- compare ----------------------------------------------------------
    oracle = np.load(REPO / "results" / "correctness_oracle.npz")
    dist = np.load(REPO / "results" / "correctness_mpi.npz")
    w_o, w_d = oracle["W"][-1], dist["W"][-1]
    acc_o, acc_d = float(oracle["acc"][-1]), float(dist["acc"][-1])
    max_diff = float(np.abs(w_o - w_d).max())
    acc_diff_pp = abs(acc_o - acc_d) * 100.0
    weights_ok = np.allclose(w_o, w_d, atol=ATOL, rtol=0)
    acc_ok = acc_diff_pp <= ACC_TOL_PP

    print("\n" + "-" * 68)
    print("CHECK 1  distributed vs serial oracle (the gate)")
    print(f"  final accuracy   oracle {acc_o:.4f}   distributed {acc_d:.4f}   "
          f"delta {acc_diff_pp:.4f} pp")
    print(f"  max |weight diff| {max_diff:.3e}   (tolerance {ATOL:.0e})")
    print(f"  -> {'PASS' if (weights_ok and acc_ok) else 'FAIL'}")

    # ---- informational: centralized vs federated --------------------------
    cent_path = REPO / "results" / "correctness_centralized.npz"
    run([sys.executable, "src/serial/train_centralized.py",
         "--subset", str(CFG["subset"]), "--test-subset", str(CFG["test_subset"]),
         "--rounds", str(CFG["rounds"]), "--local-epochs", str(CFG["local_epochs"]),
         "--seed", str(CFG["seed"]), "--out", "correctness_centralized.npz"],
        "centralized baseline")
    print("\nCHECK 2  centralized vs federated (informational, not the gate)")
    if cent_path.exists():
        acc_c = float(np.load(cent_path)["acc"][-1])
        gap = (acc_c - acc_d) * 100.0
        print(f"  centralized {acc_c:.4f}   federated {acc_d:.4f}   gap {gap:+.2f} pp "
              f"(tolerance {ACC_TOL_PP:.1f} pp)")
        if abs(gap) <= ACC_TOL_PP:
            print("  -> within tolerance")
        else:
            print("  -> outside tolerance, EXPECTED on non-IID data: each client holds")
            print(f"     {CFG['classes_per_client']} digit classes, so it has never seen the rest.")
            print("     This gap is the cost of federation and is measured by 'make extension'.")
    else:
        print("  -> skipped (centralized baseline did not run)")

    print("-" * 68)
    ok = weights_ok and acc_ok
    print(f"RESULT: {'PASS' if ok else 'FAIL'}  (check 1; check 2 is reported, not gated)")
    print("=" * 68)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
