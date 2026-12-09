"""E2 - the distributed version: FedAvg across MPI client ranks.

Design (Weeks 3 + 4 of the course, applied to real data):

  * world rank 0 is the server. It owns no training rows. It holds the test
    set and the global model.
  * world ranks 1..N are clients. Each owns ONE non-IID shard of MNIST: a
    couple of digit classes, so no client has ever seen most digits.
  * every round the server picks a subset of clients (partial participation)
    and builds a communicator that contains only itself and the selected
    clients: Comm.Split(color, key). A client that was not selected gets
    MPI.UNDEFINED as its color, receives MPI.COMM_NULL, and sits the round
    out. It does NOT wait inside a collective, so the job cannot hang.
  * on that per-round communicator: Bcast the global model, train locally,
    Reduce the weighted sum (n_k * theta_k) and (n_k), average on the server.

The per-round communicator is freed every round, otherwise the job leaks one
communicator per round and eventually runs out.

    mpirun --hostfile src/distributed/hostfile -n 6 \
        python3 src/distributed/fedavg_mpi.py --clients 5 --rounds 10

    mpirun ... python3 src/distributed/fedavg_mpi.py --sample --clients 3 --rounds 3
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import fl_common as fl  # noqa: E402


def main(argv=None):
    args = fl.parse_args(argv, "SCx61 federated MNIST - MPI FedAvg")
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Every rank must agree on the number of clients, so derive it from the
    # world size when the flag is absent.
    n_clients = args.clients or (size - 1)
    problem = None
    if rank == 0 and size != n_clients + 1:
        problem = (f"launched {size} ranks but --clients {n_clients} needs "
                   f"{n_clients + 1} (1 server + {n_clients} clients). "
                   f"Use -n {n_clients + 1}, or drop --clients to use size-1.")
    if comm.bcast(problem, root=0) is not None:
        if rank == 0:
            print("ERROR:", problem, file=sys.stderr, flush=True)
        comm.Abort(2)

    # ---- the server loads the data and cuts it into non-IID shards --------
    t_load0 = time.perf_counter()
    if rank == 0:
        X, y, X_test, y_test = fl.load_mnist(args.data_dir, args.sample,
                                             args.subset, args.test_subset)
        shards = fl.make_shards(y, n_clients, args.partition, args.classes_per_client,
                                args.alpha, args.seed)
        sizes = np.array([len(s) for s in shards], dtype=np.int32)
        schedule = (fl.load_schedule(args.schedule) if args.schedule
                    else fl.make_schedule(n_clients, args.rounds, args.participation, args.seed))
        theta = fl.initial_theta(args.seed)
        # Pack the shards one after another, in client order, because that is
        # exactly the layout Scatterv's counts/displacements describe. Sending
        # X in its original row order instead is the classic Scatterv bug:
        # every client silently gets a contiguous slice of the wrong rows.
        X_all = np.ascontiguousarray(np.vstack([X[s] for s in shards]), dtype=np.float32)
        y_all = np.ascontiguousarray(np.concatenate([y[s] for s in shards]), dtype=np.int32)
    else:
        sizes = np.zeros(n_clients, dtype=np.int32)
        theta = np.zeros(fl.THETA_LEN, dtype=np.float64)
        schedule = None
    comm.Bcast(sizes, root=0)

    # ---- the shards must use the training set exactly once ----------------
    # If a client shares rows with another client, the federated run trains on
    # more rows than the serial baseline and every timing comparison in the
    # README is wrong. Cheap to check, so it is checked on every launch.
    if rank == 0:
        rows_ok = int(sizes.sum()) == len(y)
        rows_msg = (f"server: shards cover {int(sizes.sum())} rows exactly once"
                    if rows_ok else
                    f"ERROR: shards hold {int(sizes.sum())} rows but the training set has "
                    f"{len(y)} - the partition is not disjoint")
    else:
        rows_ok, rows_msg = None, None
    rows_ok = comm.bcast(rows_ok, root=0)
    rows_msg = comm.bcast(rows_msg, root=0)
    if not rows_ok:
        if rank == 0:
            print(rows_msg, file=sys.stderr, flush=True)
        comm.Abort(3)

    # ---- hand each client its shard --------------------------------------
    n_mine = int(sizes[rank - 1]) if rank > 0 else 0
    X_mine = np.empty((n_mine, fl.N_FEATURES), dtype=np.float32)
    y_mine = np.empty(n_mine, dtype=np.int32)

    img_counts = [int(n) * fl.N_FEATURES for n in sizes]
    img_displs = [0] * n_clients
    for i in range(1, n_clients):
        img_displs[i] = img_displs[i - 1] + img_counts[i - 1]
    lbl_displs = [0] * n_clients
    for i in range(1, n_clients):
        lbl_displs[i] = lbl_displs[i - 1] + int(sizes[i - 1])

    # Scatterv runs on COMM_WORLD with one root and N receivers; the server
    # is not a receiver, so it sends a zero-length block to itself.
    if rank == 0:
        sendbuf = (X_all, [0] + img_counts, [0] + img_displs, MPI.FLOAT)
        labs = (y_all, [0] + [int(n) for n in sizes], [0] + lbl_displs, MPI.INT)
        X_recv = np.empty(0, dtype=np.float32)
        y_recv = np.empty(0, dtype=np.int32)
    else:
        sendbuf = None
        labs = None
        X_recv = X_mine
        y_recv = y_mine
    comm.Scatterv(sendbuf, X_recv, root=0)
    comm.Scatterv(labs, y_recv, root=0)

    if rank > 0:
        y_mine = y_recv.astype(np.int64)
    if rank == 0:
        t_load = time.perf_counter() - t_load0
        if not args.quiet:
            print(f"server: {n_clients} clients, shard sizes {sizes.tolist()}, "
                  f"{len(y_test)} test rows, {args.rounds} rounds, "
                  f"classes/client={args.classes_per_client}, "
                  f"local_epochs={args.local_epochs}, mu={args.mu}, "
                  f"preset={args.preset or 'none'}", flush=True)
            print(f"server: {fl.split_label(args)}", flush=True)
            print(f"server: per client (rows, digits) = "
                  f"{fl.shard_summary(y, shards)}", flush=True)
            print(rows_msg, flush=True)

    # ---- the federated rounds -------------------------------------------
    W, ACC, LOSS, F1 = [], [], [], []
    comm.Barrier()
    t0 = MPI.Wtime()
    for rnd in range(1, args.rounds + 1):
        if rank == 0:
            selected = schedule[rnd]
        else:
            selected = None
        selected = comm.bcast(selected, root=0)

        in_round = (rank == 0) or ((rank - 1) in selected)
        color = 1 if in_round else MPI.UNDEFINED
        round_comm = comm.Split(color, key=rank)

        if round_comm == MPI.COMM_NULL:
            if not args.quiet:
                fl.log(rank, rnd, "not selected - skipped, no collective, no wait")
            continue

        round_comm.Bcast(theta, root=0)
        if rank == 0:
            contrib = np.zeros(fl.THETA_LEN + 1)
        else:
            n_k = len(y_mine)
            if n_k == 0:
                contrib = np.zeros(fl.THETA_LEN + 1)
            else:
                theta_k = fl.local_train(theta, X_mine, y_mine,
                                         epochs=args.local_epochs, lr=args.lr,
                                         batch=args.batch,
                                         seed=fl.client_seed(args.seed, rnd, rank - 1),
                                         mu=args.mu, theta_ref=theta)
                contrib = np.empty(fl.THETA_LEN + 1)
                contrib[:-1] = n_k * theta_k
                contrib[-1] = n_k
            if not args.quiet:
                fl.log(rank, rnd, f"trained on {len(y_mine)} rows, "
                                  f"group of {round_comm.Get_size()}")

        total = np.zeros(fl.THETA_LEN + 1)
        round_comm.Reduce(contrib, total, op=MPI.SUM, root=0)

        if rank == 0:
            theta = total[:-1] / total[-1]
            W.append(theta.copy())
            ACC.append(fl.accuracy(theta, X_test, y_test))
            F1.append(fl.f1_macro(theta, X_test, y_test))
            LOSS.append(fl.loss(theta, X_test, y_test))
            if not args.quiet:
                print(f"server round {rnd}: selected={selected} "
                      f"group size={round_comm.Get_size()} "
                      f"test acc={ACC[-1]:.4f} f1={F1[-1]:.4f} "
                      f"loss={LOSS[-1]:.4f}", flush=True)

        # One new communicator per round: give it back, or the job leaks one
        # per round and eventually fails to create the next one.
        round_comm.Free()

    train_seconds = MPI.Wtime() - t0

    if rank == 0:
        out_name = args.out or "mpi.npz"
        path = fl.results_path(out_name)
        np.savez(path, W=np.array(W), acc=np.array(ACC), loss=np.array(LOSS),
                 meta=np.array([n_clients, args.rounds, args.seed, args.subset],
                               dtype=np.int64))
        print("")
        print(f"ACCURACY_FINAL={ACC[-1]:.6f}")
        print(f"F1_MACRO_FINAL={F1[-1]:.6f}")
        print(f"TIME_LOAD_SECONDS={t_load:.3f}")
        print(f"TIME_TRAIN_SECONDS={train_seconds:.3f}")
        print(f"WORKERS={n_clients} ROUNDS={args.rounds} ROWS={int(sizes.sum())}")
        print(f"ARM={fl.arm_name(args.mu)} MU={args.mu} PRESET={args.preset or 'none'} "
              f"ALPHA={args.alpha} PARTITION={args.partition} "
              f"LOCAL_EPOCHS={args.local_epochs}")
        print("ACC_CURVE=" + ",".join(f"{a:.6f}" for a in ACC))
        print("F1_CURVE=" + ",".join(f"{a:.6f}" for a in F1))
        print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
