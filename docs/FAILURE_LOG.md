# Failure log

Three entries. The first two are real bugs hit while building this repo, with
the actual evidence and the actual fix. The third is the bug from the cluster
run, filled in at Stage 3.

Keep this file honest: a failure log with a made-up bug is worth less than an
empty one.

---

## Failure: every client trained on the wrong rows, and nothing complained

**Symptom.** The MPI run finished, printed a plausible accuracy, and exited 0 —
but it disagreed with the serial oracle. Same data, same seed, same schedule,
same aggregation, and after **one** round:

```
$ python3 src/serial/fedavg_oracle.py --clients 4 --rounds 1 --subset 8000 --test-subset 2000
oracle: 4 clients, shard sizes [2512, 2385, 1606, 1497], 1 rounds, classes/client=2
oracle round 1: selected=[0, 1, 3] test acc=0.5530 loss=1.8540

$ mpirun -n 5 python3 src/distributed/fedavg_mpi.py --clients 4 --rounds 1 --subset 8000 --test-subset 2000
server: 4 clients, shard sizes [2512, 2385, 1606, 1497], 2000 test rows, 1 rounds, classes/client=2
server round 1: selected=[0, 1, 3] group size=4 test acc=0.8045 loss=0.8818

max |W diff| = 0.12797975   (should be ~1e-16)
```

Note what made this hard: there was no crash, no warning, no hang. The
distributed number was even *better*, which is exactly the kind of "plausible
but wrong" result that survives a demo.

**Hypotheses.**

1. The participation schedule differs between the two programs (different
   clients selected).
2. The per-client seeds differ, so the two programs shuffle differently.
3. The aggregation is not the same weighted average.
4. Each client is training on different rows than the oracle's matching shard.

**Tests.**

- *Hypothesis 1* — both programs printed `selected=[0, 1, 3]` and the same shard
  sizes `[2512, 2385, 1606, 1497]`. Rejected.
- *Hypothesis 2* — both call `fl.client_seed(seed, round, client)` with the same
  arguments, and `local_train` is the same function in the same module. Rejected
  by inspection.
- *Hypothesis 3* — oracle: `total[:-1] += n_k * theta_k; theta = total[:-1] /
  total[-1]`. MPI: `contrib[:-1] = n_k * theta_k` then `Reduce(SUM)`, then the
  same division. Rejected by inspection.
- *Hypothesis 4* — the one that survived. The server packed the data with
  `X_all = np.ascontiguousarray(X)` — the **original row order** — but described
  it to `Scatterv` with counts and displacements computed **shard by shard**.
  `Scatterv` therefore handed rank 1 a contiguous slice of rows from the top of
  the dataset instead of client 0's digit classes.

**Root cause.** `Scatterv`'s send buffer layout must match its `sendcounts` /
`displs`. The code declared a shard-ordered layout and sent a row-ordered
buffer. Every rank received a full-size, correctly-typed, wrong block of rows —
so nothing could fail, and each client happily trained on digits it was never
supposed to have.

**Fix.** Build the send buffer in exactly the order the counts describe:

```python
X_all = np.ascontiguousarray(np.vstack([X[s] for s in shards]), dtype=np.float32)
y_all = np.ascontiguousarray(np.concatenate([y[s] for s in shards]), dtype=np.int32)
```

**Verification.** The oracle and the distributed run now agree to floating-point
noise, round by round:

```
acc oracle [0.553  0.565  0.5685 0.5375 0.682 ]
acc mpi    [0.553  0.565  0.5685 0.5375 0.682 ]
max |W diff| = 1.11e-16
allclose(atol=1e-9) = True
```

and `make test` prints `RESULT: PASS`.

**AI use.** The AI assistant proposed hypotheses 1-3 and the `Scatterv` check
that found hypothesis 4. It did **not** get the last word: the ranking was
useful, but the actual confirmation was running both programs on one round and
comparing the printed shard sizes and the weight difference — the 0.128 gap was
the evidence, not the suggestion.


---

## Failure: the 5-class split trained on 125 262 rows instead of 50 000

**Symptom.** Nothing crashed and nothing warned. The only visible sign was one
line in the server log, and it only looks wrong if you remember what you asked
for:

```
$ python3 src/serial/fedavg_oracle.py --subset 50000 --clients 5 --classes-per-client 5
oracle: 5 clients, shard sizes [25262, 24738, 25262, 24738, 25262], ...
```

Five shards, 50 000 rows requested, **125 262 rows of work**. The federated run
was doing two and a half times the work of the serial baseline with the same
`--subset`, so every timing comparison in the README was comparing different
amounts of work. Accuracy looked fine, because both programs used the same
(wrong) shards.

**Hypotheses.**

1. `--subset` is not being applied and the run used all 60 000 rows.
2. The shards overlap: the same rows appear on more than one client.
3. `np.where(np.isin(...))` is returning duplicates within one client.

**Tests.**

- *Hypothesis 1* - the same command with `--subset 20000` gave 50 176 rows, and
  with `--subset 50000` gave 125 262. The number moves with the subset, so the
  subset is applied. Rejected.
- *Hypothesis 3* - `np.where` returns each index once by construction.
  Rejected by inspection.
- *Hypothesis 2* - the one that survived. Measured directly:

```
$ python3 -c "...; print(sum(len(s) for s in shards), len(set(concat)))"
k=2  total 50000  duplicated 0
k=3  total 75262  duplicated 25262
k=5  total 125262 duplicated 75262
k=10 total 50000  duplicated 0
```

**Root cause.** The split assigned classes to clients with a modulo wrap:

```python
assign = [[order[(c * k + j) % 10] for j in range(k)] for c in range(n_clients)]
```

With 5 clients x 5 classes that is 25 class slots over 10 digits, so digits
0-4 go to clients 0, 2 and 4 and digits 5-9 go to clients 1 and 3. Each client
then took **every** row of its digits, so rows of digits 0-4 were trained on
three times per round and rows of 5-9 twice. The bug is invisible at k=2
(10 slots, 10 digits, no overlap), which is the configuration the labs used -
it only appears once the team moved to 5 classes per client.

**Fix.** Split each class's rows among the clients that hold it, so a class
held by three clients is dealt out in three disjoint parts:

```python
for cls in range(N_CLASSES):
    rows = np.where(y == cls)[0]
    rows = rows[rng.permutation(len(rows))]
    for c, part in zip(holders[cls], np.array_split(rows, len(holders[cls]))):
        shards[c].append(part)
```

**Verification.** The row count is now a hard check in both programs, not a
comment. The oracle refuses to start and the MPI server aborts the job:

```
oracle: shards cover 50000 training rows exactly once
server: shards cover 50000 rows exactly once
```

and the unit test covers the property for every (clients, classes) pair the
team uses:

```
$ make test-unit
  ok    clients=5 classes=5: 50000 rows, 0 duplicated
RESULT: PASS
```

**AI use.** The AI assistant wrote the original modulo split, and the same
assistant found the double counting only after being asked "does the federated
run train on exactly the rows the baseline trains on?". It then proposed the
per-class `array_split` fix and the row-count guard. What it got wrong is worth
recording: the first version looked correct, passed the correctness test (both
sides used the same shards) and printed a plausible accuracy - the mistake was
caught by counting rows, not by reading the code.

---

## Failure: <one-line name — fill in from the cluster run>

- **Symptom**: <exact error / log lines / screenshot path>
- **Hypotheses**: <2-3 possible causes we considered>
- **Tests**: <what we checked for each, and the evidence>
- **Root cause**: <the real reason>
- **Fix**: <the smallest change (link to the commit)>
- **Verification**: <how we proved it is fixed (command + output)>
- **AI use**: <what we asked the AI, what it proposed, what we verified or rejected>

### Where to look first

The three failures this design can actually produce, in order of likelihood:

1. **A hang, not an error.** If one rank enters a collective that another rank
   skipped, `mpirun` waits forever and prints nothing. Check that *every* rank
   calls `Comm.Split` every round, including the ones that then get
   `MPI.COMM_NULL`.
2. **`mpirun` refuses to run as root.** Open MPI refuses by default; the Makefile
   runs everything as `student` for this reason.
3. **A node joins late.** Ray and MPI both need the node to be up *and* reachable
   by name; `docker compose ps` saying `Up` is not enough, which is why the
   healthcheck does a real SSH handshake.

### How to capture the evidence

```bash
docker compose ps                                   # health, not just Up
docker compose exec node0 getent hosts node1         # does the name resolve?
docker compose logs --tail=50 node1                  # did sshd accept?
docker compose exec -u student -w /home/student/app node0 \
  timeout 60 mpirun --hostfile src/distributed/hostfile -n 6 \
  python3 src/distributed/fedavg_mpi.py --clients 5 --rounds 3   # bounded, never bare
```

Always wrap a suspected hang in `timeout`, and paste the real output into this
file. A failure log entry without the exact lines is a story, not evidence.
