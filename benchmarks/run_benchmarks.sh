#!/usr/bin/env bash
# E3 - benchmark: 1, 2 and 4 workers x 3 repetitions, raw timings to results.csv.
#
# Run it inside the cluster (that is what `make bench` does):
#     bash benchmarks/run_benchmarks.sh
# or on any machine that has mpirun + mpi4py:
#     USE_HOSTFILE=0 bash benchmarks/run_benchmarks.sh
#
# What is timed: the federated round loop only (TIME_TRAIN_SECONDS). Data
# loading, MPI startup and process teardown are excluded on purpose - they are
# fixed costs that would otherwise be charged to the 1-worker case and inflate
# the speedup.
#
# Total work is held constant: every configuration trains on the same number of
# rows (the same --subset), just split over more clients. Otherwise "4 workers
# is faster" would only mean "4 workers did less work".
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

WORKERS="${WORKERS:-1 2 4}"
REPS="${REPS:-3}"
SUBSET="${SUBSET:-50000}"
TEST_SUBSET="${TEST_SUBSET:-10000}"
ROUNDS="${ROUNDS:-10}"
ALPHA="${ALPHA:-0.5}"
LOCAL_EPOCHS="${LOCAL_EPOCHS:-3}"
SEED="${SEED:-42}"
OUT_CSV="${OUT_CSV:-benchmarks/results.csv}"
USE_HOSTFILE="${USE_HOSTFILE:-1}"

MPIRUN="${MPIRUN:-mpirun}"
command -v "$MPIRUN" >/dev/null 2>&1 || { echo "ERROR: $MPIRUN not found. Run this inside node0 (make bench)." >&2; exit 1; }

HOSTARGS=()
if [ "$USE_HOSTFILE" = "1" ] && [ -f src/distributed/hostfile ]; then
  HOSTARGS=(--hostfile src/distributed/hostfile)
fi

if [ ! -f "$OUT_CSV" ]; then
  echo "workers,run,seconds,accuracy,rounds,clients,subset,local_epochs,seed,timestamp" > "$OUT_CSV"
fi

echo "benchmark: workers=[$WORKERS] reps=$REPS subset=$SUBSET rounds=$ROUNDS"
echo "           local_epochs=$LOCAL_EPOCHS dirichlet alpha=$ALPHA seed=$SEED"
echo "           output: $OUT_CSV"
echo ""

for w in $WORKERS; do
  for r in $(seq 1 "$REPS"); do
    out="bench_w${w}_r${r}.npz"
    echo "== workers=$w rep=$r"
    log="results/bench_w${w}_r${r}.log"
    mkdir -p results
    set +e
    "$MPIRUN" "${HOSTARGS[@]}" -n "$((w + 1))" \
      python3 src/distributed/fedavg_mpi.py \
        --clients "$w" --rounds "$ROUNDS" --subset "$SUBSET" \
        --test-subset "$TEST_SUBSET" --partition dirichlet --alpha "$ALPHA" \
        --local-epochs "$LOCAL_EPOCHS" --seed "$SEED" --quiet \
        --out "$out" > "$log" 2>&1
    rc=$?
    set -e
    if [ "$rc" != "0" ]; then
      echo "   run failed (exit $rc) - see $log" >&2
      tail -5 "$log" >&2 || true
      continue
    fi
    secs=$(grep -E '^TIME_TRAIN_SECONDS=' "$log" | tail -1 | cut -d= -f2)
    acc=$(grep -E '^ACCURACY_FINAL=' "$log" | tail -1 | cut -d= -f2)
    if [ -z "$secs" ]; then
      echo "   no TIME_TRAIN_SECONDS in $log" >&2
      continue
    fi
    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
      "$w" "$r" "$secs" "$acc" "$ROUNDS" "$w" "$SUBSET" "$LOCAL_EPOCHS" "$SEED" \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT_CSV"
    echo "   ${secs}s   accuracy ${acc}"
  done
done

echo ""
echo "== summary (median of the repetitions)"
python3 - "$OUT_CSV" <<'PY'
import csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1])))
if not rows:
    print("no rows yet"); raise SystemExit
by = {}
for r in rows:
    by.setdefault(int(r["workers"]), []).append(float(r["seconds"]))
base = statistics.median(by[min(by)])
print(f"{'workers':>8} {'median s':>10} {'speedup':>9} {'efficiency':>11}   runs")
for w in sorted(by):
    med = statistics.median(by[w])
    sp = base / med
    print(f"{w:>8} {med:>10.3f} {sp:>9.2f} {sp / w:>11.2f}   {len(by[w])}")
PY

echo ""
echo "chart:  python3 benchmarks/plot_speedup.py   (or: make plot)"
