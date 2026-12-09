"""E1 - the serial baseline: plain one-process centralized training.

This is the "one machine, no distribution" version the brief asks for: the
same model, the same data, the same seed, but every row in one process and
no communication at all. It prints the final test accuracy and the wall-clock
time, so the repo can answer "how long does this actually take on one box?".

It trains for the SAME total number of passes over the data that the
federated run performs (rounds x local-epochs), which is what makes the two
timings comparable at all.

    python3 src/serial/train_centralized.py --subset 20000 --rounds 15
    python3 src/serial/train_centralized.py --sample --rounds 3        # offline demo
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import fl_common as fl  # noqa: E402


def main(argv=None):
    args = fl.parse_args(argv, "SCx61 federated MNIST - centralized serial baseline")

    t_load = time.perf_counter()
    X, y, X_test, y_test = fl.load_mnist(args.data_dir, args.sample, args.subset, args.test_subset)
    load_seconds = time.perf_counter() - t_load

    theta = fl.initial_theta(args.seed)
    total_epochs = args.rounds * args.local_epochs

    print(f"data: {len(y)} training rows, {len(y_test)} test rows "
          f"({'sample' if args.sample else 'mnist/raw'}), {X.shape[1]} features", flush=True)
    print(f"training centrally for {total_epochs} epochs "
          f"(= {args.rounds} federated rounds x {args.local_epochs} local epoch)", flush=True)

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    n = len(y)
    for epoch in range(1, total_epochs + 1):
        order = rng.permutation(n)
        for start in range(0, n, args.batch):
            idx = order[start:start + args.batch]
            theta -= args.lr * fl.grad(theta, X[idx], y[idx])
        print(f"epoch {epoch}/{total_epochs}: test acc={fl.accuracy(theta, X_test, y_test):.4f} "
              f"loss={fl.loss(theta, X_test, y_test):.4f}", flush=True)
    train_seconds = time.perf_counter() - t0

    acc = fl.accuracy(theta, X_test, y_test)
    print("")
    print(f"ACCURACY_FINAL={acc:.6f}")
    print(f"LOSS_FINAL={fl.loss(theta, X_test, y_test):.6f}")
    print(f"TIME_LOAD_SECONDS={load_seconds:.3f}")
    print(f"TIME_TRAIN_SECONDS={train_seconds:.3f}")
    print(f"ROWS={n} EPOCHS={total_epochs} BATCH={args.batch} LR={args.lr}")
    print(f"PRESET={args.preset or 'none'}")

    if args.out:
        path = fl.results_path(args.out)
        np.savez(path, theta=theta, acc=np.array([acc]), meta=np.array([n, total_epochs]))
        print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
