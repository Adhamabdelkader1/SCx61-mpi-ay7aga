# Contributions

Six members, six parts. Each part is a complete slice of the system: the owner
can explain it, run it and answer questions about it without needing another
member's files. The git history must match this table - a repo where one
account made every commit loses the individual contribution marks.

| # | Member | GitHub | Part owned | Files | % |
|---|---|---|---|---|---|
| 1 | **Doaa Ahmed** | `@DoaaAhmed91` | **Cluster and build** - the 3-node Docker cluster, the image, and the one-command entry points for every stage | `docker-compose.yml`, `Dockerfile`, `entrypoint.sh`, `requirements.txt`, `.gitignore`, `.env.example`, `Makefile` | 17 |
| 2 | **Bassant Mostafa** | `@bassant_demerdash` | **Data pipeline and the splits** - how MNIST is fetched and verified, and the Dirichlet(alpha) / IID / fixed-class splits that make this federated | `data/README.md`, `data/download.sh`, `data/sample/`, `src/common/fl_config.py`, `src/common/fl_data.py` | 17 |
| 3 | **Mohamed Ebrahim** | `@ghonimoo` | **Model, schedule and presets** - the softmax model, the local training step, the participation schedule, seeding, and the named model configurations | `src/common/fl_common.py`, `src/models/` | 17 |
| 4 | **Adham Abdelkader** | `@Adhamabdelkader1` | **Serial baseline and correctness** - the one-process baseline, the serial oracle, the PASS/FAIL comparison and the split unit tests | `src/serial/train_centralized.py`, `src/serial/fedavg_oracle.py`, `tests/test_correctness.py`, `tests/test_partition.py` | 17 |
| 5 | **Sama Mohamed** | `@samamohammed556` | **The MPI federated version** - server and client ranks, `Comm.Split` partial participation, broadcast and weighted aggregation | `src/distributed/fedavg_mpi.py`, `src/distributed/hostfile` | 16 |
| 6 | **Zahraa Mohamed** | `@Zahraa-028` | **Benchmarks, extension and docs** - the worker sweep, the speedup chart, the Dirichlet alpha extension and its chart, README, slides, failure log | `README.md`, `CONTRIBUTIONS.md`, `benchmarks/`, `docs/`, `results/.gitkeep` | 16 |
| | | | | **Total** | **100** |

## Who can answer what (Q&A preparation)

The TA picks the person, so everyone must be able to answer about their own part
*and* explain how it connects to the next one.

| Question | Owner | One-line answer to be able to give |
|---|---|---|
| Why a bridge network and not host networking? | 1 | It gives us Docker's embedded DNS, so nodes are reached by name and an IP is never hard-coded. |
| Why is the healthcheck `ssh-keyscan` and not a TCP probe? | 1 | "Started" is not "ready": a real SSH handshake proves sshd actually accepts connections. |
| What does `make run` do that `docker compose up` does not? | 1 | `up` only starts the cluster; `make run` executes the training job inside node0 as the `student` user. |
| Why is the dataset not in the repo? | 2 | 11 MB of data does not belong in git; `data/download.sh` fetches it and verifies every checksum, and `data/sample/` keeps the demo runnable offline. |
| What does alpha in the Dirichlet split actually do? | 2 | For each digit class we draw a proportion vector from `Dirichlet(alpha)` and give client k its share. Small alpha makes that vector spiky, so a client ends up dominated by one or two digits; alpha 1000 makes it nearly uniform, which is IID. |
| Why does every row belong to exactly one client? | 2 | Otherwise the federated run trains on more rows than the baseline and the timings are not comparable. It happened once; it is `tests/test_partition.py` now. |
| Why does the model fit in 7850 numbers? | 3 | It is softmax regression: 784 pixels x 10 classes plus 10 biases, so a whole model is 63 KB and moves in one MPI message. |
| Why seed each client per round instead of once? | 3 | So a client's shuffle depends only on (seed, round, client) - the same in the oracle and in MPI, whatever the number of workers. |
| What does the `5class` preset change? | 3 | The split becomes Dirichlet(alpha = 0.5) and each round does 3 local epochs instead of 1, so a round buys three times the local work. |
| Why compare against a serial oracle and not against centralized training? | 4 | Centralized training is a different algorithm; the oracle runs the same algorithm in one process, so any difference is a bug. |
| What does PASS actually require? | 4 | Final models equal to 1e-6 and accuracies within 0.5 pp. |
| What does `Comm.Split` do in one sentence? | 5 | It cuts one communicator into a smaller one containing only the server and this round's selected clients. |
| What happens to a client that is not selected? | 5 | It gets `MPI.COMM_NULL` from `Split` and skips the round - it never enters a collective, so nothing can hang. |
| Why is the model broadcast rather than the data? | 5 | The data is the private part and it never moves; the model is 63 KB, so moving it every round is cheap. |
| Why median and not mean for the benchmark? | 6 | One slow run (another process on the laptop) should not move the reported number. |
| What does the extension measure? | 6 | Accuracy and the number of rounds needed to reach 90% as the split goes from very skewed (alpha 0.05) to IID. |
| Why report macro F1 next to accuracy? | 6 | Accuracy is dominated by the digits a skewed client happens to hold; macro F1 gives every digit the same weight, so it shows a model that gave up on some digits even when accuracy still looks fine. |
| Which F1 exactly? | 6 | One F1 per digit (2*TP/(2*TP+FP+FN)), plain mean over the ten. A digit with no true and no predicted examples scores 0 and stays in the mean. |
| Why does skewed data need more rounds? | 6 | Each round averages models trained towards different optima; with a couple of digits per client the local updates disagree more, so the average lands further from a good model and more rounds are needed to agree. |
| Where does speedup stop, and why? | 6 | At 4 workers each client's share is small enough that the per-round model exchange is no longer negligible. |
