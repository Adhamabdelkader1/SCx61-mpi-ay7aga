"""The splits: the unit test that guards the whole experiment.

Every number in the README depends on one property of the split - the shards
together use the training set EXACTLY ONCE. If they overlap, the federated run
silently trains on more rows than the serial baseline, and the timing
comparison the project is built on becomes meaningless. That happened once
(docs/FAILURE_LOG.md, second entry), so it is a test now instead of a comment.

The other properties the three splits must hold:

  dirichlet  every row once; same seed -> same shards; small alpha really does
             give a more concentrated client than large alpha
  iid        every row once; equal slices; every client holds all ten digits
  classes    every row once; a client holds exactly the number of classes it
             was promised (leftovers appended when n_clients * k < 10)

Runs with no MPI, no Docker and no MNIST download: the labels are synthetic.

    python3 tests/test_partition.py        (or: make test-unit)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "common"))
import fl_common as fl  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def synthetic_labels(n=20000, seed=0):
    """Digits with realistic class imbalance, no MNIST needed."""
    rng = np.random.default_rng(seed)
    p = np.array([0.09, 0.11, 0.10, 0.10, 0.09, 0.08, 0.10, 0.11, 0.10, 0.12])
    return rng.choice(10, size=n, p=p / p.sum()).astype(np.int64)


def coverage(shards):
    total = sum(len(s) for s in shards)
    joined = np.concatenate(shards) if total else np.empty(0, np.int64)
    return total, total - len(np.unique(joined))


def concentration(y, shard):
    """How much of a shard's rows sit on its top digit: 0.1 = IID, 1.0 = one digit."""
    return float(np.bincount(y[shard], minlength=10).max() / len(shard))


def main():
    y = synthetic_labels()

    print("=" * 68)
    print("the three splits: coverage, determinism, shape")
    print("=" * 68)

    # ---- 1. the property everything else rests on -----------------------
    print("\n1. dirichlet: every row belongs to exactly one client")
    for clients in (1, 2, 3, 5, 6):
        for alpha in (0.05, 0.1, 0.5, 1.0, 1000.0):
            total, dup = coverage(fl.partition_dirichlet(y, clients, alpha))
            check(total == len(y) and dup == 0,
                  f"clients={clients} alpha={alpha:g}: {total} rows, {dup} duplicated")

    print("\n2. iid: every row once, equal slices, all ten digits each")
    for clients in (1, 2, 5, 6):
        shards = fl.partition_iid(y, clients)
        total, dup = coverage(shards)
        sizes = [len(s) for s in shards]
        check(total == len(y) and dup == 0, f"clients={clients}: {total} rows, {dup} duplicated")
        check(max(sizes) - min(sizes) <= 1, f"clients={clients}: equal slices {sizes}")
        check(all(len(fl.classes_of(y, s)) == 10 for s in shards),
              f"clients={clients}: every client holds all ten digits")

    print("\n3. classes: every row once, promised class counts honoured")
    for clients, k in ((5, 5), (5, 2), (4, 2), (5, 10), (3, 3), (6, 2)):
        shards = fl.partition_non_iid(y, clients, k)
        total, dup = coverage(shards)
        check(total == len(y) and dup == 0,
              f"clients={clients} classes={k}: {total} rows, {dup} duplicated")
        got = [len(fl.classes_of(y, s)) for s in shards]
        if clients * k >= 10:
            check(all(g == k for g in got), f"clients={clients} classes={k}: {got} classes each")
        else:
            check(min(got) >= k, f"clients={clients} classes={k}: {got} classes (leftovers appended)")

    # ---- 4. the regression from FAILURE_LOG entry 2 ---------------------
    print("\n4. the 5-client x 5-class case that used to double-count")
    shards = fl.partition_non_iid(y, 5, 5)
    sizes = [len(s) for s in shards]
    print(f"  shard sizes {sizes}, total {sum(sizes)} for {len(y)} rows")
    check(sum(sizes) == len(y), f"total rows == {len(y)} (it used to be 2.5x)")

    # ---- 5. determinism -------------------------------------------------
    print("\n5. same seed, same shards (the oracle and MPI depend on this)")
    for name, make in (("dirichlet", lambda s: fl.partition_dirichlet(y, 5, 0.3, seed=s)),
                       ("iid", lambda s: fl.partition_iid(y, 5, seed=s)),
                       ("classes", lambda s: fl.partition_non_iid(y, 5, 5, seed=s))):
        a, b, c = make(42), make(42), make(7)
        check(all(np.array_equal(x, z) for x, z in zip(a, b)), f"{name}: seed 42 twice -> identical")
        check(any(not np.array_equal(x, z) for x, z in zip(a, c)), f"{name}: seed 42 vs 7 -> different")

    # ---- 6. alpha really does control the skew --------------------------
    print("\n6. smaller alpha = more concentrated clients (the extension's premise)")
    for alpha in (0.05, 0.1, 0.3, 1.0, 1000.0):
        shards = fl.partition_dirichlet(y, 5, alpha)
        top = [concentration(y, s) for s in shards]
        print(f"  alpha={alpha:<7} top-digit share per client "
              f"{[round(t, 2) for t in top]}  mean {np.mean(top):.2f}")
    low = np.mean([concentration(y, s) for s in fl.partition_dirichlet(y, 5, 0.05)])
    high = np.mean([concentration(y, s) for s in fl.partition_dirichlet(y, 5, 1000.0)])
    check(low > high + 0.2, f"alpha 0.05 is more concentrated than alpha 1000 "
                            f"({low:.2f} vs {high:.2f} top-digit share)")

    # ---- 7. real MNIST if it happens to be downloaded -------------------
    raw = REPO / "data" / "mnist" / "raw" / "train-labels-idx1-ubyte.gz"
    if raw.exists():
        print("\n7. real MNIST labels, 50 000 rows")
        import gzip
        with gzip.open(str(raw), "rb") as f:
            f.read(8)
            real = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)[:50000]
        for alpha in (0.05, 0.3, 1000.0):
            total, dup = coverage(fl.partition_dirichlet(real, 5, alpha))
            check(total == 50000 and dup == 0, f"dirichlet alpha={alpha:g}: {total} rows, "
                                               f"{dup} duplicated")
        shards = fl.partition_iid(real, 5)
        total, dup = coverage(shards)
        check(total == 50000 and dup == 0, f"iid: {total} rows, {dup} duplicated, "
                                           f"sizes {[len(s) for s in shards]}")
    else:
        print("\n7. real MNIST not downloaded - skipped (synthetic labels cover the logic)")

    print("\n" + "-" * 68)
    print(f"RESULT: {'PASS' if not FAILS else 'FAIL (' + str(len(FAILS)) + ' checks)'}")
    print("=" * 68)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
