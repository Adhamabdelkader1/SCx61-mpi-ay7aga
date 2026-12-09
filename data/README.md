# Data

**MNIST handwritten digits.** 60 000 training images and 10 000 test images,
28x28 pixels, greyscale, labels 0-9.

| | |
|---|---|
| **What it is** | Images of handwritten digits (0-9) with their labels. Each image is 28x28 = 784 pixels, each pixel 0-255. |
| **Why this dataset** | It is the dataset the course's own Federated Learning idea (#4) names, it is small enough to run on CPU-only lab machines, and its 10 classes are what makes a non-IID split measurable. |
| **Download** | `bash data/download.sh` (also: `make data`) |
| **Where from** | The MNIST files as published by Yann LeCun's group, fetched from the Google Cloud public mirror `https://storage.googleapis.com/cvdf-datasets/mnist/` |
| **Size on disk** | 11 MB compressed, about 55 MB uncompressed in memory at float32 |
| **Licence** | MNIST is distributed by its authors (Yann LeCun, Corinna Cortes, Christopher Burges) for research use. Yann LeCun's MNIST page is the canonical reference; cite it if you reuse the data. Check the page before redistributing it. |
| **Committed?** | **No.** `data/mnist/` is in `.gitignore`. Only `data/sample/` is committed. |
| **Checksums** | `data/download.sh` verifies the sha256 of all four files and refuses to continue on a mismatch. |

## How much of it we use

The project runs on **50 000 training rows and all 10 000 test rows** - the
defaults of every entry script (`--subset 50000 --test-subset 10000`).

The training file is not sorted by class, so taking the first 50 000 of the
60 000 rows keeps every digit in proportion: 4 506 to 5 678 rows per digit
(measured, `--subset 50000`). The 10 000 rows we leave out are the last block of
the file; nothing else depends on them.

`--subset 0` uses all 60 000 rows if you want the bigger run.

## The files

```
data/mnist/raw/                      # after download.sh, never committed
├── train-images-idx3-ubyte.gz       60 000 training images
├── train-labels-idx1-ubyte.gz       their labels
├── t10k-images-idx3-ubyte.gz        10 000 test images
└── t10k-labels-idx1-ubyte.gz        their labels

data/sample/                         # committed, < 1 MB, works offline
├── sample_train.npz                 500 images, 50 per digit
└── sample_test.npz                  200 images, 20 per digit
```

The IDX files are read directly with numpy (`src/common/fl_data.py`,
`_read_idx`) - no torch, no tensorflow, no extra download.

## How the rows are split between clients

Three splits, all in `src/common/fl_data.py`, chosen with `--partition`:

| `--partition` | What each client gets | Used for |
|---|---|---|
| `dirichlet` (default) | for every digit class, a share drawn from `Dirichlet(alpha)`; small alpha = a couple of dominant digits, alpha 1000 = almost IID | the team's model and our extension |
| `iid` | an equal random slice holding all ten digits | the IID reference arm |
| `classes` | a fixed number of digit classes (`--classes-per-client`) | the simple, easily explained arm |

All three put every training row on exactly one client, so the total work per
round is the same whichever split is used. `tests/test_partition.py` checks
that property on every push.

## Running without the full dataset

`data/sample/` exists so the demo still runs when the venue has no internet:

```bash
python3 src/serial/train_centralized.py --sample --rounds 3
mpirun -n 6 python3 src/distributed/fedavg_mpi.py --sample --clients 5 --rounds 3
```

The numbers from `--sample` are only a smoke test: 500 training rows cannot
produce a meaningful accuracy. Every number reported in the README comes from
the full download.

## Regenerating the sample

```bash
python3 - <<'PY'
import sys; sys.path.insert(0, "src/common")
import numpy as np, fl_common as fl
X, y, Xt, yt = fl.load_mnist(subset=0, test_subset=0)
def pick(X, y, per_class, seed=7):
    rng = np.random.default_rng(seed); idx = []
    for c in range(10):
        idx.extend(rng.choice(np.where(y == c)[0], per_class, replace=False).tolist())
    idx = np.array(sorted(idx)); return X[idx], y[idx]
for split, (Xs, ys), n in (("train", pick(X, y, 50), 50), ("test", pick(Xt, yt, 20), 20)):
    np.savez_compressed(f"data/sample/sample_{split}.npz", X=Xs, y=ys)
    print(split, Xs.shape)
PY
```
