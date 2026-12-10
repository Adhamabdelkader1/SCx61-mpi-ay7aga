# Federated learning on handwritten digits, across a 3-node MPI cluster

**Federated averaging (FedAvg) of a digit classifier over 5 clients on a Docker cluster, where the clients' data is skewed by a Dirichlet(alpha) split - measured against a serial oracle that produces the same model, and against an IID split that shows what the skew costs.**

SCx61 Distributed Computing capstone - team **MPI Ay7aga** - BFCAI, Benha University, Fall 2026.

> **Status: checkpoint complete, extension measured.** The cluster starts, the serial baseline runs and is timed, the distributed version is verified against the serial oracle, and the extension (a Dirichlet alpha sweep from very skewed to IID) is implemented and measured. Every number below says where it came from.

---

## 1. Title and pitch

Federated learning trains one model on data that never leaves the machine that
holds it. This project does it on 50 000 real MNIST digits split so that **each
client's data is skewed**: at alpha 0.05 a client is dominated by one or two
digits, at alpha 1000 the split is effectively IID. The clients' models are
aggregated with FedAvg over MPI on the course's 3-node Docker cluster, and the
distributed result is proved to be the same model a single process computes from
the same shards.

One-line pitch: *five skewed MNIST clients, one FedAvg model, MPI on a 3-node
Docker cluster - verified against a serial oracle to 1e-16, and a measured
answer to "what does non-IID skew cost?" - **8.9 accuracy points, 8.8 macro F1
points and 30+ extra rounds**.*

Accuracy and **macro F1** are reported together everywhere: every run prints
`ACCURACY_FINAL` and `F1_MACRO_FINAL`, the sweep CSV carries both, and the
correctness test compares both. Macro F1 is one F1 per digit (2*TP / (2*TP + FP
+ FN)) averaged over the ten digits, so each digit counts the same however many
examples it has - the number that punishes a model for giving up on the digits a
skewed client never held.

---

## 2. Team

| Name | GitHub | Part owned |
|---|---|---|
| Doaa Ahmed | `@DoaaAhmed91` | cluster, Dockerfile, Makefile |
| Bassant Mostafa | `@bassant_demerdash` | data pipeline and the three splits |
| Mohamed Ebrahim | `@ghonimoo` | model, schedule, presets |
| Adham Abdelkader | `@Adhamabdelkader1` | serial baseline, correctness, split tests |
| Sama Mohamed | `@samamohammed556` | the MPI federated version |
| Zahraa Mohamed | `@Zahraa-028` | benchmarks, extension, README and docs |

**SCx61 Distributed Computing - BFCAI (Faculty of Computers and Artificial Intelligence), Benha University - Fall 2026.**

`CONTRIBUTIONS.md` lists the files each member owns; the git history must match
it.

---

## 3. Demo

`<demo video link - 3-5 minutes, YouTube unlisted or Drive "anyone with the link">`

`<one GIF or screenshot of the run, e.g. docs/screenshots/cluster-up.png>`

---

## 4. The problem

A hospital, a bank or a phone keyboard maker wants a better model but cannot
collect the raw data: it is private, it is regulated, or moving it is simply too
expensive. Federated learning keeps the data where it is and moves only the
model.

One machine is not enough because the training data is already spread across
machines that will never pool it - so the work has to happen *where the data
lives*, and only small model updates may cross the network.

The hard part is not "add more machines". It is that the clients are **not
alike**: one client may hold mostly 3s, another mostly 7s, and in any given
round only some of them are available. A naive implementation deadlocks on the
first round where a client is missing.

---

## 5. Architecture

![architecture](docs/architecture.png)

- **node0 / node1 / node2** - three containers on one Docker bridge network
  (`clusternet`), each running `sshd`, all built from one image. They find each
  other by name through Docker's embedded DNS; no IP is ever typed.
- **Rank 0 (on node0) is the server.** It holds no training rows. It owns the
  test set, the global model, the participation schedule and the aggregation.
- **Ranks 1-5 are the clients**, two per node. Each owns one skewed shard of
  MNIST and trains locally.
- **What moves between them, per round:** the global model vector (7 850
  float64 = 63 KB) is broadcast to the selected clients; each client returns
  `(n_k * theta_k, n_k)`; the server sums and divides. That is the only traffic -
  the 50 000 training images never leave the node they were scattered to.
- **`Comm.Split` builds a fresh communicator each round** containing only the
  server and that round's selected clients. A client that was not selected gets
  `MPI.COMM_NULL` and skips the round instead of waiting inside a collective.

Data flow: `data/download.sh` -> `data/mnist/raw/` -> rank 0 splits the rows
(Dirichlet / IID / fixed classes) -> `Scatterv` to the clients -> local SGD ->
`Reduce` -> averaged model -> test accuracy printed each round.

---

## 6. Quick start

From a clean machine with Docker running:

```bash
git clone https://github.com/Adhamabdelkader1/scx61-mpi-ay7aga-federated-mnist.git
cd scx61-mpi-ay7aga-federated-mnist

docker compose up -d --build     # builds the image, starts node0/node1/node2
make data                        # downloads MNIST (11 MB, checksums verified)
make run                         # serial centralized baseline, timed
make test                        # serial oracle vs distributed -> PASS/FAIL
make run-dist                    # the federated run (preset 5class: Dirichlet 0.5, 3 local epochs)
make run-iid                     # the same run on the explicit IID split
make extension-quick             # 30-second slice of the alpha sweep (for the demo)
make extension                   # the full alpha sweep -> benchmarks/extension_results.csv
make extension-plot              # -> docs/extension_noniid.png
make bench                       # 1/2/4 workers x 3 runs -> benchmarks/results.csv
make plot                        # -> docs/speedup.png
docker compose down
```

No download, no internet? The committed sample still runs the whole path:

```bash
make up
docker compose exec -u student -w /home/student/app node0 \
  python3 src/distributed/fedavg_mpi.py --sample --clients 5 --rounds 3
```

Useful extras: `make shell` (a shell inside node0 as `student`), `make
test-unit` (the split's unit tests, no MPI needed), `make status`, `make logs`,
`make down`.

**Requirements:** Docker with the `compose` plugin, 8 GB RAM recommended (4 GB
floor), ~2 GB free disk. Tested on Linux and Windows/WSL2 with Docker Desktop.

---

## 7. Results

### 7.1 Speed: the benchmark

> This table is produced by `make bench` on the cluster, and `docs/speedup.png`
> is drawn from the same `results.csv`. Nothing here is estimated.

| Workers | Median time (s) | Speedup | Efficiency |
|---|---|---|---|
| 1 | `<from make bench>` | 1.00 | 1.00 |
| 2 | `<from make bench>` | `<...>` | `<...>` |
| 4 | `<from make bench>` | `<...>` | `<...>` |

![speedup](docs/speedup.png)

**What we already measured on one laptop (checkpoint configuration: 20 000
rows, 15 rounds, 1 local epoch, 5 clients):** serial baseline
`ACCURACY_FINAL 0.895200` in **27.468 s**; distributed `0.773800` in **53.905 s**;
correctness `PASS` with max |weight diff| **8.327e-17**. That run predates the
F1 reporting, so it has no F1 number; every run after it prints
`F1_MACRO_FINAL` next to `ACCURACY_FINAL`.

Read that honestly: **on one laptop the distributed run is slower, not faster.**
Six MPI ranks share one CPU, and the model exchange is pure overhead when there
is no second machine to compute on. This project demonstrates the distribution
and the correctness of it, not a speedup; a real speedup needs the three
containers on three machines, which is what `make bench` measures when they are.

### 7.2 Our extension: what non-IID skew costs

| Split | Final accuracy | Macro F1 | Rounds to 90% | Accuracy at round 5 |
|---|---|---|---|---|
| Dirichlet alpha 0.05 (very skewed) | **83.67%** | **83.64%** | not reached in 60 | 68.11% |
| Dirichlet alpha 0.1 | **88.29%** | **87.98%** | not reached in 60 | 83.69% |
| Dirichlet alpha 0.3 | **90.80%** | 90.54% | 10 | 89.02% |
| Dirichlet alpha 1 | 92.24% | 92.14% | 2 | 91.36% |
| Dirichlet alpha 10 | 92.47% | 92.35% | 2 | 91.86% |
| Dirichlet alpha 1000 (almost IID) | 92.51% | 92.40% | 1 | 91.73% |
| **IID split (all ten digits everywhere)** | **92.52%** | **92.41%** | 2 | 91.73% |

5 clients, 50 000 training rows, 10 000 test rows, 60 rounds, 2 local epochs,
participation 1.0, seed 42, measured with `benchmarks/run_extension.py`
(`--mode serial`, i.e. the serial oracle, which runs the identical arithmetic as
the MPI clients - see section 8). The IID split and alpha 1000 land within
**0.01 pp** of each other, which is the check that the Dirichlet implementation
behaves as it should at the IID limit.

**The answer in one line: skewing the data costs 8.85 accuracy points (92.52%
-> 83.67%) and 8.77 macro F1 points (92.41% -> 83.64%), and, below alpha 0.3, it
stops being a question of speed at all - the run does not reach 90% accuracy
inside 60 rounds.**

Macro F1 tracks accuracy to within 0.3 points on every arm and is always the
lower of the two: with a linear softmax model the digits a skewed client never
held are not "forgotten" so much as predicted rarely, which costs recall on those
digits and shows up in F1 slightly before it shows up in accuracy.

Two extra measurements, for the discussion:

- **FedProx (`--mu 0.01`) recovers 1.39 accuracy points and 1.36 macro F1
  points at alpha 0.05** (83.67%/83.64% -> 85.06%/85.00%) and 0.31 accuracy
  points at alpha 0.1 (88.29% -> 88.60%, F1 87.98% -> 88.29%). It narrows the
  gap; it does not close it. The rows are in
  `benchmarks/extension_results.csv`.
- **At alpha 0.3 the run reaches 90% at round 10 and finishes at 90.80%**, i.e.
  skewed data needs ~5x the rounds of an IID run to reach the same place
  (round 2).

### 7.3 Where the time goes when it does not scale

- **Communication** - every round ships the model twice (broadcast + reduce);
  with 7 850 parameters that is small, but it is per round and it grows with the
  number of rounds, while the per-client compute shrinks as workers are added.
- **Shrinking per-client work** - the dataset is fixed, so 4 workers means each
  does a quarter of the rows; below a certain size the MPI call overhead is
  comparable to the local training time.
- **Non-IID drift** - skewed shards pull the local models in different
  directions, so accuracy needs more rounds than an IID split would; more rounds
  means more communication. Section 7.2 measures exactly how many.

---

## Our extension

**Problem it solves:** Federated learning assumes clients are roughly alike.
Here they are not: each client's data is skewed, and nobody in the labs measured
what that costs or how much more communication it needs. We measure both, as a
function of the Dirichlet concentration alpha.

**Course concept used:** Week 3 (FedAvg: `Bcast` + `Reduce`, weighted
aggregation) and Week 4 (`Comm.Split` for partial participation), applied to a
split that varies the non-IID severity instead of fixing it.

**What we built:** a Dirichlet(alpha) partition of MNIST (Hsu, Qi and Brown 2019,
section 3: for every digit class, draw a proportion vector from
`Dirichlet(alpha)` and give client k its share), an explicit IID partition for
the reference arm, and a sweep that reruns the identical federated job for alpha
= 0.05, 0.1, 0.3, 1, 10, 1000 and IID, holding the data, the clients, the rounds,
the local epochs and the seed fixed. Each arm reports **accuracy and macro F1**
(the TA's requirement, so the two are never separated). It writes
`benchmarks/extension_results.csv` and draws `docs/extension_noniid.png`.

**Baseline:** the explicit IID split (`--partition iid`) - every client gets an
equal random slice holding all ten digits - run through the same code with the
same rounds and seed. The alpha = 1000 arm is the second reference and matches
it to 0.01 pp.

**Result:** accuracy falls **8.85 points** from **92.52% (IID) to 83.67% (alpha
0.05)** and macro F1 falls **8.77 points** from **92.41% to 83.64%**, while the
rounds needed to reach 90% accuracy go from **2 (IID) to 10 (alpha 0.3)**, and
alpha 0.1 and 0.05 **never reach 90% inside 60 rounds** (88.29% and 83.67%).
FedProx with mu = 0.01 recovers 1.39 accuracy points and 1.36 F1 points at alpha
0.05. Both metrics are measured per arm in the same run and written to the same
CSV row.

**Proof:**

```bash
make extension        # the whole sweep over MPI inside the cluster
make extension-plot   # -> docs/extension_noniid.png
```

The chart is `docs/extension_noniid.png`: alpha on the x axis, final accuracy and
macro F1 on the left y axis, rounds-to-90% on the right, with the IID run as the
right-hand point.

**Limits:** honest ones.

- **A skewed run does not just need more rounds; it caps accuracy.** At alpha
  0.05 the model never reaches 90% in 60 rounds - it plateaus around 84%,
  because the clients collectively still hold every digit but the averaged model
  serves none of them well. Extra rounds buy little after ~30.
- **alpha is a data property, not a fix.** FedProx recovers 1.4 points at alpha
  0.05, which is a real gain and nowhere near the 8.9-point gap.
- **The measurement is the serial oracle, not a live cluster run.** The oracle
  runs the same shards, schedule, seeds and aggregation as the MPI clients and
  the correctness test holds them to 1e-6, so the accuracy numbers are the same
  numbers; `make extension` reruns the sweep over MPI to reproduce them.
- **One seed.** The sweep is deterministic (same seed, same numbers), but a
  single seed cannot separate a 0.3-point difference from noise; the 8.9-point
  gap is far outside that.
- **The model is linear.** These are softmax-regression clients, not CNNs, so the
  absolute accuracies are below what MNIST allows and the shape of the curve
  could differ for a deeper model.

---

## 8. Correctness

`tests/test_correctness.py` runs two things and compares them:

1. **the serial oracle** (`src/serial/fedavg_oracle.py`) - the same shards, the
   same schedule, the same per-client seeds, the same weighted aggregation,
   executed in one process;
2. **the distributed version** (`src/distributed/fedavg_mpi.py`) - the same
   computation, on 1 server rank + 5 client ranks, with `Comm.Split`.

It prints `PASS` only if the final model vectors agree to `atol=1e-6`, the
accuracies agree within 0.5 percentage points **and** the macro F1 scores agree
within 0.5 points. Both metrics are printed side by side:

```
CHECK 1  distributed vs serial oracle (the gate)
  final accuracy   oracle 0.9xxx   distributed 0.9xxx   delta 0.0000 pp
  macro F1         oracle 0.9xxx   distributed 0.9xxx   delta 0.0000 pp  (one F1 per digit)
``` On the checkpoint configuration
the measured maximum weight difference was **8.3e-17** - floating-point noise
from summing in a different order, i.e. the two programs compute the same model.

Both programs also refuse to run if the shards do not cover the training set
exactly once, which is the guard that came out of the second failure log entry:

```
oracle: shards cover 50000 training rows exactly once
server: shards cover 50000 rows exactly once
```

The script also prints centralized accuracy next to federated accuracy. That gap
is **not** a bug and is not part of PASS/FAIL: it is the cost of non-IID
federation, and it is what "Our extension" measures.

```bash
make test        # -> RESULT: PASS
make test-unit   # the split's own tests, no MPI needed -> RESULT: PASS
```

---

## 9. What broke and how we fixed it

Three entries live in [`docs/FAILURE_LOG.md`](docs/FAILURE_LOG.md): two real bugs
found while building this repo, and the bug from the cluster run.

1. **`Scatterv` layout mistake** - the server declared a shard-ordered buffer
   layout but sent row-ordered data, so every client trained on the wrong rows
   and the distributed model disagreed with the oracle by 0.127. Nothing
   crashed; the wrong answer was even *better* than the right one.
2. **The 5-class split trained on 125 262 rows instead of 50 000** - with 5
   clients holding 5 classes each, a digit is held by 2-3 clients, and each of
   them took all of its rows. The federated run silently did 2.5x the work of
   the baseline. Found by counting rows, fixed by splitting each class's rows
   among its holders, and now a test (`tests/test_partition.py`).

---

## 10. Limitations and next steps

- **Skew costs accuracy, and we measure it rather than fix it.** FedProx is
  implemented (`--mu`) and recovers 1.4 of the 8.9 points at alpha 0.05.
- **Client dropout is not handled.** A rank that dies mid-round still breaks the
  job. Only *scheduled* absence (not selected) is handled, by design.
- **Scaling is bounded by the fixed dataset.** At 50 000 rows, adding workers
  shrinks each client's share until communication dominates.
- **CPU only.** No GPU path; the model is a linear softmax, not a CNN, so
  absolute accuracy is below what MNIST allows.
- **Next:** client dropout with re-selection, a CNN client model, a proper
  multi-seed sweep, and a sixth node.

---

## 11. Tech stack

| Piece | Version | Where it comes from |
|---|---|---|
| Python | 3.11 | Debian bookworm base image |
| numpy | 1.24.2 | `python3-numpy` (see `requirements.txt`) |
| mpi4py | 3.1.4 | `python3-mpi4py`, linked against the Open MPI below |
| Open MPI | 4.1.4 | `openmpi-bin` (`mpirun`) |
| matplotlib | 3.6.3 | `python3-matplotlib` (charts only) |
| Docker | Compose v2 (`docker compose`) | host |
| Base image | `debian:bookworm-slim` | Docker Hub |

The image prints these versions at the end of `docker compose build`, so the
build log is the evidence. `requirements.txt` pins the same versions for a
non-Docker (venv) run.

---

## 12. Acknowledgements

- **Course:** SCx61 Distributed Computing, Faculty of Computers and Artificial
  Intelligence, Benha University, Fall 2026. TA: Nourhan Shalaby.
- **Cluster design:** the Week 1 lab (Docker 3-node cluster, healthchecks,
  Docker DNS), reused as the course asks. The `Comm.Split` partial-participation
  pattern and the FedAvg round come from the Week 3 and Week 4 labs.
- **Split:** the Dirichlet(alpha) partition follows Hsu, Qi and Brown,
  *Measuring the Effects of Non-Identical Data Distribution for Federated Visual
  Classification* (2019), section 3. The aggregation rule is FedAvg, McMahan et
  al., *Communication-Efficient Learning of Deep Networks from Decentralized
  Data* (2017).
- **Dataset:** MNIST, Yann LeCun, Corinna Cortes and Christopher Burges. Fetched
  from the Google Cloud public mirror; see `data/README.md` for the licence note.

---

## Repository layout

```
.
├── README.md                  this file (12 required sections)
├── docker-compose.yml         3-node cluster, one command
├── Dockerfile                 the single image all three nodes share
├── entrypoint.sh              fixes results/ ownership before sshd starts
├── requirements.txt           pinned python stack
├── Makefile                   up / data / run / test / bench / extension / down
├── .gitignore                 no datasets, no .env, no keys
├── src/
│   ├── common/
│   │   ├── fl_config.py       shapes, paths, the 50k/10k default scale
│   │   ├── fl_data.py         MNIST loader + the three splits
│   │   └── fl_common.py       model, schedule, seeding, presets (no MPI)
│   ├── models/
│   │   ├── preset_5class.py   the team's model: Dirichlet 0.5, 3 local epochs
│   │   ├── preset_iid.py      the IID reference arm
│   │   └── README.md          how a preset works
│   ├── serial/
│   │   ├── train_centralized.py   E1: the plain one-process baseline
│   │   └── fedavg_oracle.py       the serial FedAvg oracle
│   └── distributed/
│       ├── fedavg_mpi.py      the MPI federated version
│       └── hostfile           2 slots on each of node0/node1/node2
├── data/
│   ├── README.md              source, size, licence, checksums, the splits
│   ├── download.sh            fetches + verifies MNIST (never committed)
│   └── sample/                tiny committed slice, runs offline
├── tests/
│   ├── test_correctness.py    E2: oracle vs distributed -> PASS/FAIL
│   └── test_partition.py      the splits: coverage, determinism, skew
├── benchmarks/
│   ├── run_benchmarks.sh      E3: 1/2/4 workers x 3 runs
│   ├── results.csv            raw timings
│   ├── plot_speedup.py        E4: results.csv -> docs/speedup.png
│   ├── run_extension.py       OUR EXTENSION: the Dirichlet alpha sweep
│   ├── extension_results.csv  the measured sweep
│   └── plot_extension.py      -> docs/extension_noniid.png
├── docs/
│   ├── architecture.png       system diagram
│   ├── speedup.png            speedup vs workers
│   ├── extension_noniid.png   our extension chart
│   ├── screenshots/           terminal evidence, cluster running
│   ├── FAILURE_LOG.md         E5: the real bugs, as debugging reports
│   └── slides.pdf             the 10-slide deck
└── CONTRIBUTIONS.md           who did what, agreed by the team
```

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `docker compose up` leaves a node `unhealthy` | first build is slow, or sshd not up yet | `docker compose logs node0`; wait for `start_period`; retry |
| `mpirun: command not found` | shell opened on the host, not in a node | `make shell` |
| `Permission denied` writing `results/` | host UID is not 1000 and the bind mount is read-only for `student` | the entrypoint warns; run `docker compose exec -u root node0 chown -R student:student /home/student/app/results` |
| a round hangs forever | a rank skipped a collective another rank entered | see `docs/FAILURE_LOG.md` |
| `MNIST is not downloaded` | `data/download.sh` not run | `make data` |
| `ERROR: shards hold ... rows but the training set has ...` | a split is double-counting rows | `make test-unit` |
