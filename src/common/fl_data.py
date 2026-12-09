"""MNIST loading and the non-IID split - the data half of the project.

Everything here is plain numpy: the IDX files are parsed by hand, so there is
no torch, no tensorflow and no extra download. The split is what makes this
project federated learning instead of plain training: each client is given only
a few digit classes, so no client has ever seen most of the digits.

No MPI and no model code in this file.
"""
from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np

from fl_config import (DATA_DIR, DEFAULT_TEST_ROWS, DEFAULT_TRAIN_ROWS,
                       N_CLASSES, N_FEATURES, REPO_ROOT)

def _read_idx(path):
    """Read an MNIST IDX file (gzip-compressed) with numpy only."""
    with gzip.open(str(path), "rb") as f:
        magic = struct.unpack(">I", f.read(4))[0]
        # MNIST IDX magic: two zero bytes, one type byte (0x08 = unsigned
        # byte), one dimension count byte. So 0x00000803 = 3-D ubyte images.
        if (magic >> 8) & 0xFF != 0x08:
            raise ValueError(f"{path} is not an IDX ubyte file (magic {magic:#010x})")
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        buf = f.read()
    return np.frombuffer(buf, dtype=np.uint8).reshape(dims)


def _as_images(raw):
    """(n, 28, 28) uint8 -> (n, 784) float32 in [0, 1]."""
    n = raw.shape[0]
    return (raw.reshape(n, -1).astype(np.float32) / 255.0)


def load_mnist(data_dir=None, sample=False,
               subset=DEFAULT_TRAIN_ROWS, test_subset=DEFAULT_TEST_ROWS):
    """Return (X_train, y_train, X_test, y_test).

    Default scale is the team's: 50 000 training rows, 10 000 test rows.

    sample=True reads the tiny committed copy in data/sample/ so the demo
    runs with no download at all. Otherwise the IDX files that
    data/download.sh fetched into data/mnist/raw/ are used.
    """
    data_dir = Path(data_dir or DATA_DIR)
    if sample:
        tr = np.load(data_dir / "sample" / "sample_train.npz")
        te = np.load(data_dir / "sample" / "sample_test.npz")
        X_tr, y_tr = tr["X"], tr["y"].astype(np.int64)
        X_te, y_te = te["X"], te["y"].astype(np.int64)
    else:
        raw = data_dir / "mnist" / "raw"
        missing = [p.name for p in (
            raw / "train-images-idx3-ubyte.gz", raw / "train-labels-idx1-ubyte.gz",
            raw / "t10k-images-idx3-ubyte.gz", raw / "t10k-labels-idx1-ubyte.gz",
        ) if not p.exists()]
        if missing:
            raise SystemExit(
                "MNIST is not downloaded: missing " + ", ".join(missing) +
                f"\nFix:  bash {REPO_ROOT / 'data' / 'download.sh'}"
                "\nor run with --sample for the tiny committed copy."
            )
        X_tr = _as_images(_read_idx(raw / "train-images-idx3-ubyte.gz"))
        y_tr = _read_idx(raw / "train-labels-idx1-ubyte.gz").astype(np.int64)
        X_te = _as_images(_read_idx(raw / "t10k-images-idx3-ubyte.gz"))
        y_te = _read_idx(raw / "t10k-labels-idx1-ubyte.gz").astype(np.int64)

    if subset:
        X_tr, y_tr = X_tr[:subset], y_tr[:subset]
    if test_subset:
        X_te, y_te = X_te[:test_subset], y_te[:test_subset]
    return X_tr, y_tr, X_te, y_te


def partition_non_iid(y, n_clients, classes_per_client=5, seed=42):
    """Split the training labels into n_clients non-IID shards.

    Each client is given `classes_per_client` digit classes, taken from a
    seeded shuffle of 0..9. A digit that more than one client holds is split
    between them, so **every training row belongs to exactly one client** and
    the shards together use the whole training set exactly once.

    That "exactly once" is not a detail. With 5 clients holding 5 classes each
    there are 25 class slots over 10 digits, so every digit belongs to 2 or 3
    clients. If each of them took every row of its digits, the federated run
    would train on 2.5x the rows the serial baseline trains on: the same
    `--subset 50000` would mean different amounts of work in the two programs,
    and the timing comparison - the point of the project - would be
    meaningless. See docs/FAILURE_LOG.md, second entry, for how that showed up.

    Special cases:
    * classes_per_client=10 means every client holds all ten digits, so each
      class's rows are split across all clients: the IID-ish split used as the
      easy end of the extension.
    * If n_clients * classes_per_client is below 10, some digits would be
      missing from the whole training set and accuracy would collapse for a
      reason that has nothing to do with distribution, so the leftover classes
      go to the first clients in order. With 4 clients and 2 classes each, the
      shards hold 3, 3, 2 and 2 digits.

    Shard sizes stay unequal, exactly like the course labs: some digits have
    more examples than others.

    Returns a list of index arrays, one per client.
    """
    k = max(1, min(int(classes_per_client), N_CLASSES))
    n_clients = max(1, int(n_clients))
    rng = np.random.default_rng([int(seed), 991])
    order = rng.permutation(N_CLASSES)

    # 1. which digit classes each client holds
    assign = [[int(order[(c * k + j) % N_CLASSES]) for j in range(k)]
              for c in range(n_clients)]
    covered = {c for classes in assign for c in classes}
    missing = [int(c) for c in order if int(c) not in covered]
    for j, cls in enumerate(missing):
        assign[j % n_clients].append(cls)

    # 2. which clients hold each class (a class can be held by several)
    holders = {cls: [] for cls in range(N_CLASSES)}
    for c, classes in enumerate(assign):
        for cls in classes:
            holders[cls].append(c)

    # 3. give each class's rows to its holders, split evenly, no row twice
    shards = [[] for _ in range(n_clients)]
    for cls in range(N_CLASSES):
        rows = np.where(y == cls)[0]
        if len(rows) == 0:
            continue
        rows = rows[rng.permutation(len(rows))]
        for c, part in zip(holders[cls], np.array_split(rows, len(holders[cls]))):
            shards[c].append(part)

    out = []
    for s in shards:
        if not s:
            out.append(np.empty(0, dtype=np.int64))
        else:
            out.append(np.sort(np.concatenate(s)).astype(np.int64))
    return out


def partition_dirichlet(y, n_clients, alpha=0.5, seed=42):
    """Split the training labels with a Dirichlet(alpha) partition.

    This is the split Hsu, Qi and Brown (2019) use to make federated image
    classification realistic: for each digit class, draw one proportion vector

        p_c ~ Dirichlet(alpha, alpha, ..., alpha)     (one entry per client)

    and give client k the p_c[k] share of class c's rows. Every class is dealt
    out the same way, so a client ends up with whatever mixture the draws gave
    it: sometimes two digits, sometimes all ten.

    What alpha means (the question the TA asks):

    * alpha small (0.05 - 0.3): each draw is close to one-hot, so a client gets
      almost all of a couple of digits and almost none of the rest. Its local
      model is very good on those digits and knows nothing about the others.
    * alpha large (10 - 1000): the draw is close to uniform, so every client
      gets roughly 10% of every digit - the data is skewed in volume but not
      in label distribution. At alpha = 1000 this is effectively IID.

    Skewed data needs more rounds because each round averages models that were
    trained towards different optima: with few classes per client the local
    updates pull in different directions, so the average lands somewhere none
    of them wanted and it takes more rounds of averaging to agree.

    Every row still lands on exactly one client, so the total work per round
    does not change with alpha - only how the work is distributed.
    """
    n_clients = max(1, int(n_clients))
    alpha = float(alpha)
    if alpha <= 0:
        raise SystemExit("--alpha must be > 0")
    rng = np.random.default_rng([int(seed), 733])
    shards = [[] for _ in range(n_clients)]

    for cls in range(N_CLASSES):
        rows = np.where(y == cls)[0]
        if len(rows) == 0:
            continue
        rows = rows[rng.permutation(len(rows))]
        props = rng.dirichlet([alpha] * n_clients)
        raw = props * len(rows)
        counts = np.floor(raw).astype(np.int64)
        # hand the rows lost to rounding to the clients with the largest
        # remainders, so the counts add up to exactly len(rows)
        remainder = int(len(rows) - counts.sum())
        if remainder > 0:
            for c in np.argsort(-(raw - counts))[:remainder]:
                counts[c] += 1
        start = 0
        for c in range(n_clients):
            n = int(counts[c])
            if n:
                shards[c].append(rows[start:start + n])
            start += n

    out = []
    for s in shards:
        out.append(np.sort(np.concatenate(s)).astype(np.int64) if s
                   else np.empty(0, dtype=np.int64))
    return out


def partition_iid(y, n_clients, seed=42):
    """The IID split: every client gets an equal random slice of ALL ten digits.

    Rows are shuffled once and cut into n_clients contiguous blocks, so each
    client holds all ten digits in roughly their global proportions and every
    client's data looks like everybody else's. This is the reference arm the
    Dirichlet sweep is compared against: same data, same clients, same rounds,
    same seed - the only difference is that the labels are not skewed.
    """
    n_clients = max(1, int(n_clients))
    rng = np.random.default_rng([int(seed), 733])
    perm = rng.permutation(len(y))
    return [np.sort(chunk).astype(np.int64) for chunk in np.array_split(perm, n_clients)]


def shard_summary(y, shards):
    """[(rows, [digit classes])] per client - printed at the start of a run."""
    return [(int(len(s)), classes_of(y, s)) for s in shards]


def classes_of(y, idx):
    """The sorted digit classes present in one shard - used by the tests."""
    return sorted({int(v) for v in np.unique(y[idx])})
