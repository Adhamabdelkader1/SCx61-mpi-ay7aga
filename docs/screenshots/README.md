# Screenshots

Terminal evidence for the README and the demo video. Nothing here is generated
by a script: these are captures of real runs.

Capture these, in this order, and commit them:

| File | Command | What it must show |
|---|---|---|
| `cluster-up.png` | `docker compose up -d --build` then `docker compose ps` | three containers, all `Up (healthy)` |
| `dns-by-name.png` | `docker compose exec node0 ssh node1 hostname` | the answer `node1` — the name resolved through Docker DNS |
| `serial-baseline.png` | `make run` | `ACCURACY_FINAL=…` and `TIME_TRAIN_SECONDS=…` |
| `distributed-run.png` | `make run-dist` | per-round `server round N: selected=[…] group size=…` lines |
| `split-skips.png` | the same run | `rank N round M: not selected - skipped` — a client sitting a round out |
| `correctness-pass.png` | `make test` | `RESULT: PASS` |
| `benchmark.png` | `make bench` | the median/speedup/efficiency table |
| `extension.png` | `make extension` | the four `classes/client` rows |

Screenshot, do not retype: a pasted table proves nothing. On Windows use
`Win+Shift+S`; on macOS `Cmd+Shift+4`.

Keep them small (under ~300 KB each) so the repo stays cloneable.
