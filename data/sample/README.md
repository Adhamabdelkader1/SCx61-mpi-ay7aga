# data/sample/ - tiny committed slice of MNIST

500 training images (50 per digit) and 200 test images (20 per digit), as
compressed `.npz` files. Total ~190 KB, so it is safe to commit and it makes
the repo runnable with no download and no internet.

It is a **smoke test, not a result**: 500 rows cannot train a real model. Use it
to check that the cluster, MPI and the code paths work, then download the full
dataset with `bash data/download.sh` for anything you report.

```bash
python3 src/serial/train_centralized.py --sample --rounds 3
mpirun -n 4 python3 src/distributed/fedavg_mpi.py --sample --clients 3 --rounds 3
```

Regenerating these files from the full MNIST is documented in `data/README.md`.
