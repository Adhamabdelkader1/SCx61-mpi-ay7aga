"""The serial FedAvg oracle: the same federated algorithm, in one process.

This is the reference the distributed run is checked against. It runs the
identical shards, the identical participation schedule, the identical local
training (same seed per client per round) and the identical weighted
aggregation - the only thing missing is MPI.

So "does the distributed version compute the right thing?" becomes a real
question with a real answer: run both, compare the final model.

    python3 src/serial/fedavg_oracle.py --subset 8000 --clients 4 --rounds 5 --out oracle.npz
    python3 src/serial/fedavg_oracle.py --sample --rounds 3 --out oracle_sample.npz

Aggregation each round, over the clients that took part:
    theta = sum(n_k * theta_k) / sum(n_k)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import fl_common as fl  # noqa: E402


def main(argv=None):
    args = fl.parse_args(argv, "SCx61 federated MNIST - serial FedAvg oracle")
    n_clients = args.clients or 5
    out_name = args.out or "oracle.npz"

    X, y, X_test, y_test = fl.load_mnist(args.data_dir, args.sample, args.subset, args.test_subset)
    shards = fl.make_shards(y, n_clients, args.partition, args.classes_per_client,
                            args.alpha, args.seed)
    schedule = (fl.load_schedule(args.schedule) if args.schedule
                else fl.make_schedule(n_clients, args.rounds, args.participation, args.seed))

    print(f"oracle: {n_clients} clients, shard sizes {[len(s) for s in shards]}, "
          f"{args.rounds} rounds, classes/client={args.classes_per_client}, "
          f"local_epochs={args.local_epochs}, mu={args.mu}", flush=True)
    print(f"oracle: {fl.split_label(args)}", flush=True)
    print(f"oracle: per client (rows, digits) = {fl.shard_summary(y, shards)}", flush=True)
    # The shards must use the training set exactly once. If they do not, the
    # federated run trains on a different amount of data than the serial
    # baseline and the two timings are not comparable (FAILURE_LOG, entry 2).
    total_rows = sum(len(s) for s in shards)
    if total_rows != len(y):
        raise SystemExit(f"ERROR: shards hold {total_rows} rows but the training set "
                         f"has {len(y)} - the partition is not disjoint")
    print(f"oracle: shards cover {total_rows} training rows exactly once", flush=True)

    theta = fl.initial_theta(args.seed)
    W, ACC, LOSS = [], [], []
    t0 = time.perf_counter()
    for rnd in range(1, args.rounds + 1):
        selected = schedule[rnd]
        total = np.zeros(fl.THETA_LEN + 1)
        for k in selected:
            theta_k = fl.local_train(theta, X[shards[k]], y[shards[k]],
                                     epochs=args.local_epochs, lr=args.lr,
                                     batch=args.batch, seed=fl.client_seed(args.seed, rnd, k),
                                     mu=args.mu, theta_ref=theta)
            n_k = len(shards[k])
            total[:-1] += n_k * theta_k
            total[-1] += n_k
        theta = total[:-1] / total[-1]
        W.append(theta.copy())
        ACC.append(fl.accuracy(theta, X_test, y_test))
        LOSS.append(fl.loss(theta, X_test, y_test))
        print(f"oracle round {rnd}: selected={selected} "
              f"test acc={ACC[-1]:.4f} loss={LOSS[-1]:.4f}", flush=True)
    train_seconds = time.perf_counter() - t0

    path = fl.results_path(out_name)
    np.savez(path, W=np.array(W), acc=np.array(ACC), loss=np.array(LOSS),
             meta=np.array([n_clients, args.rounds, args.seed, args.subset], dtype=np.int64))
    print("")
    print(f"ACCURACY_FINAL={ACC[-1]:.6f}")
    print(f"TIME_TRAIN_SECONDS={train_seconds:.3f}")
    print(f"ARM={fl.arm_name(args.mu)} MU={args.mu} PRESET={args.preset or 'none'} "
          f"ROWS={total_rows} ALPHA={args.alpha} PARTITION={args.partition}")
    print("ACC_CURVE=" + ",".join(f"{a:.6f}" for a in ACC))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
