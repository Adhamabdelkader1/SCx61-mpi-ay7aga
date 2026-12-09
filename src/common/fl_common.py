"""Shared model, schedule and command-line code for the SCx61 federated-MNIST
capstone.

There is NO MPI in this file on purpose. The serial baseline, the serial
FedAvg oracle, the MPI clients and the correctness test all import it, so every
one of them sees exactly the same model and the same arithmetic. That is what
makes "the distributed answer equals the serial answer" a meaningful check
instead of a coincidence.

The data half lives in fl_data.py (loading MNIST + the non-IID split), the
constants in fl_config.py, and the named model configurations in src/models/.
All of them are re-exported here so every entry script can keep using one
import:  import fl_common as fl

Layout of the federated experiment
    world rank 0        = server / aggregator (holds no training data)
    world ranks 1..N    = clients, one non-IID shard of MNIST each

Model: multinomial logistic regression (softmax over 10 digit classes) on
28x28 = 784 pixels. The whole parameter vector is 784*10 + 10 = 7850 float64
values, which is small enough that averaging it every round is cheap and the
network is never the bottleneck.

Two knobs beyond the plain labs:

  --preset 5class|10class   a named model configuration from src/models/
                            (5 classes per client with more local epochs, or
                            all ten digits per client for the IID-ish arm)
  --mu 0.01                 the FedProx proximal term; 0 is plain FedAvg.
                            Our extension measures what it buys.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from fl_config import (DATA_DIR, DEFAULT_TEST_ROWS, DEFAULT_TRAIN_ROWS,
                       MODELS_DIR, N_CLASSES, N_FEATURES, REPO_ROOT,  # noqa: F401
                       RESULTS_DIR, THETA_LEN)
from fl_data import (_as_images, _read_idx, classes_of, load_mnist,  # noqa: F401
                     partition_dirichlet, partition_iid, partition_non_iid,
                     shard_summary)

# --------------------------------------------------------------------------
# named model configurations (src/models/preset_<name>.py)
# --------------------------------------------------------------------------
def available_presets():
    return sorted(p.stem[len("preset_"):] for p in MODELS_DIR.glob("preset_*.py"))


def load_preset(name):
    """Read one preset file and return its PRESET dict.

    A preset is a plain dict of argparse defaults, so a model configuration is
    one small readable file instead of a long command line nobody can retype
    correctly in a demo.
    """
    path = MODELS_DIR / f"preset_{name}.py"
    if not path.exists():
        raise SystemExit(f"unknown --preset {name!r}; available: "
                         f"{', '.join(available_presets()) or 'none'}")
    spec = importlib.util.spec_from_file_location(f"scx61_preset_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.PRESET)


def _preset_from_argv(argv):
    for i, a in enumerate(argv):
        if a == "--preset" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--preset="):
            return a.split("=", 1)[1]
    return None


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------
def build_parser(description, defaults=None):
    d = dict(defaults or {})
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-dir", default=str(DATA_DIR),
                   help="folder holding mnist/raw/*.gz and sample/ (default: <repo>/data)")
    p.add_argument("--sample", action="store_true",
                   help="use data/sample/ instead of the full MNIST download (offline demo)")
    p.add_argument("--preset", default=None,
                   help=f"named model configuration from src/models/ "
                        f"({', '.join(available_presets()) or 'none'}). "
                        f"Flags given on the command line still win.")
    p.add_argument("--subset", type=int, default=d.get("subset", DEFAULT_TRAIN_ROWS),
                   help=f"use only the first N training rows (default {DEFAULT_TRAIN_ROWS}, 0 = all 60000)")
    p.add_argument("--test-subset", type=int, default=d.get("test_subset", DEFAULT_TEST_ROWS),
                   help=f"use only the first N test rows (default {DEFAULT_TEST_ROWS}, 0 = all 10000)")
    p.add_argument("--clients", type=int, default=d.get("clients", 0),
                   help="number of client shards (default: MPI world size - 1)")
    p.add_argument("--rounds", type=int, default=d.get("rounds", 15),
                   help="federated communication rounds")
    p.add_argument("--partition", default=d.get("partition", "dirichlet"),
                   choices=("dirichlet", "iid", "classes"),
                   help="how the training rows are split: 'dirichlet' draws a "
                        "Dirichlet(alpha) mixture per digit class (Hsu et al. 2019, "
                        "the TA's requirement); 'iid' gives every client an equal "
                        "random slice holding all ten digits (the reference arm); "
                        "'classes' gives each client a fixed number of digit classes")
    p.add_argument("--alpha", type=float, default=d.get("alpha", 0.5),
                   help="Dirichlet concentration: small = a few digits per client, "
                        "large (1000) = almost IID")
    p.add_argument("--classes-per-client", type=int, default=d.get("classes_per_client", 5),
                   help="only with --partition classes: how many digit classes each "
                        "client holds (10 = IID-ish, 2 = pathological)")
    p.add_argument("--participation", type=float, default=d.get("participation", 0.8),
                   help="fraction of clients that take part in each round (1.0 = all)")
    p.add_argument("--local-epochs", type=int, default=d.get("local_epochs", 1),
                   help="local SGD epochs per round")
    p.add_argument("--batch", type=int, default=d.get("batch", 64), help="local SGD mini-batch size")
    p.add_argument("--lr", type=float, default=d.get("lr", 0.15), help="local SGD learning rate")
    p.add_argument("--mu", type=float, default=d.get("mu", 0.0),
                   help="FedProx proximal term strength; 0 = plain FedAvg (our extension)")
    p.add_argument("--seed", type=int, default=d.get("seed", 42),
                   help="global seed (data, partition, schedule)")
    p.add_argument("--schedule", default=None,
                   help="JSON file with the participation schedule (default: generated from --participation)")
    p.add_argument("--out", default=None, help="output .npz name inside results/")
    p.add_argument("--quiet", action="store_true", help="only print the final summary lines")
    return p


def parse_args(argv, description="SCx61 federated MNIST"):
    argv = list(sys.argv[1:] if argv is None else argv)
    name = _preset_from_argv(argv)
    defaults = load_preset(name) if name else {}
    return build_parser(description, defaults).parse_args(argv)


# --------------------------------------------------------------------------
# participation schedule
# --------------------------------------------------------------------------
def make_schedule(n_clients, rounds, participation=0.8, seed=42):
    """Which clients take part in which round. Keys are ints 1..rounds.

    The same function is used by the serial oracle and by the MPI program, so
    both run the identical schedule. A client that is not selected in a round
    simply does not join that round's communicator (Week 4's Comm.Split).
    """
    rng = np.random.default_rng([seed, 4242])
    n_sel = max(1, min(n_clients, int(round(participation * n_clients))))
    return {r: sorted(int(x) for x in rng.choice(n_clients, size=n_sel, replace=False))
            for r in range(1, rounds + 1)}


def load_schedule(path):
    with open(path) as f:
        raw = json.load(f)
    return {int(r): list(v) for r, v in raw["selected"].items()}


def save_schedule(schedule, path):
    with open(path, "w") as f:
        json.dump({"selected": {str(r): v for r, v in schedule.items()}}, f, indent=2)


# --------------------------------------------------------------------------
# the model: softmax regression, written out so it fits on one screen
# --------------------------------------------------------------------------
def make_shards(y, n_clients, partition="dirichlet", classes_per_client=5,
                alpha=0.5, seed=42):
    """The one place that decides how the data is split.

    The serial oracle and the MPI program both call this with the same
    arguments, which is what makes "the distributed answer equals the serial
    answer" a real check: if they disagreed about the split, they would be
    training on different data and the comparison would be meaningless.
    """
    if partition == "dirichlet":
        return partition_dirichlet(y, n_clients, alpha=alpha, seed=seed)
    if partition == "iid":
        return partition_iid(y, n_clients, seed=seed)
    return partition_non_iid(y, n_clients, classes_per_client, seed=seed)


def split_label(args):
    """One line describing the split, for every run's log."""
    if args.partition == "dirichlet":
        return f"partition=dirichlet alpha={args.alpha}"
    if args.partition == "iid":
        return "partition=iid (all ten digits on every client)"
    return f"partition=classes classes/client={args.classes_per_client}"


def initial_theta(seed=42):
    """Deterministic starting point (zeros: a deliberately blind first guess)."""
    return np.zeros(THETA_LEN, dtype=np.float64)


def _unpack(theta):
    return theta[:N_FEATURES * N_CLASSES].reshape(N_FEATURES, N_CLASSES), theta[N_FEATURES * N_CLASSES:]


def logits(theta, X):
    W, b = _unpack(theta)
    return X @ W + b


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def accuracy(theta, X, y):
    return float((logits(theta, X).argmax(axis=1) == y).mean())


def f1_macro(theta, X, y):
    """Macro F1 over the ten digit classes.

    One F1 per digit (2*TP / (2*TP + FP + FN)) and then the plain mean of the
    ten, so every digit counts the same however many examples it has. That is
    the right companion to accuracy here: accuracy is dominated by the digits a
    skewed client happens to hold, while macro F1 punishes a model that gives up
    on the digits nobody trained on - which is exactly the failure mode of a
    small alpha.

    A digit with no true and no predicted examples scores 0 and stays in the
    mean; it cannot be scored, and silently dropping it would flatter the number.
    """
    pred = logits(theta, X).argmax(axis=1)
    scores = []
    for c in range(N_CLASSES):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else 2.0 * tp / denom)
    return float(sum(scores) / len(scores))


def loss(theta, X, y):
    p = _softmax(logits(theta, X))
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def grad(theta, X, y):
    """Gradient of mean cross-entropy for one mini-batch."""
    p = _softmax(logits(theta, X))
    p[np.arange(len(y)), y] -= 1.0
    p /= len(y)
    W_grad = X.T @ p
    return np.concatenate([W_grad.ravel(), p.sum(axis=0)])


def local_train(theta, X, y, epochs=1, lr=0.15, batch=64, seed=0,
                mu=0.0, theta_ref=None):
    """One client's local training: mini-batch SGD over its own shard.

    `seed` makes the shuffling reproducible: the oracle and the MPI client
    for (round, client) use the same seed, so they do the same arithmetic in
    the same order.

    `mu > 0` is FedProx (our extension). The client then minimizes

        F_k(theta) + (mu / 2) * ||theta - theta_ref||^2

    where theta_ref is the global model this round started from (the one the
    server broadcast), so the per-batch gradient gains the term
    mu * (theta - theta_ref). It is the smallest possible change: one extra
    vector subtraction, no new messages. mu = 0 is exactly plain FedAvg.
    """
    theta = np.array(theta, dtype=np.float64, copy=True)
    ref = None
    if mu and mu > 0 and theta_ref is not None:
        ref = np.asarray(theta_ref, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(y)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            g = grad(theta, X[idx], y[idx])
            if ref is not None:
                g = g + mu * (theta - ref)
            theta -= lr * g
    return theta


def results_path(name):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / name


def log(rank, rnd, msg):
    """One flushed line per event, so a stalled run leaves usable evidence."""
    print(f"rank {rank} round {rnd}: {msg}", flush=True)


def client_seed(seed, rnd, client):
    """The RNG seed for one client in one round.

    Both the serial oracle and the MPI client call this, so a client's local
    training is bit-for-bit the same shuffle in both programs. Nothing here
    depends on how many workers the job was launched with.
    """
    return int(seed) * 100003 + int(rnd) * 1009 + int(client)


def arm_name(mu):
    """The name the extension CSV and the chart use for one arm."""
    return "fedavg" if not mu else "fedprox"
