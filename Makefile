# SCx61 federated MNIST - one entry point for everything.
#
# Every target except `up`, `down`, `build`, `shell` and `logs` runs INSIDE
# node0, where python3, mpirun and the data all are. That is deliberate: the
# reviewer's quick start is `docker compose up -d --build` then `make run`,
# with no "now ssh into the container" step in between.
#
# Override any knob on the command line, e.g.
#     make run ROUNDS=10
#     make run-dist PRESET=iid
#     make bench WORKERS="1 2 4 5" REPS=3

COMPOSE   ?= docker compose
SERVICE   ?= node0
APP       ?= /home/student/app
RUN       = $(COMPOSE) exec -T -u student -w $(APP) $(SERVICE)
PY        ?= python3

# The team's scale: 50 000 training rows, all 10 000 test rows.
SUBSET        ?= 50000
TEST_SUBSET   ?= 10000
ROUNDS        ?= 8
CLIENTS       ?= 5
LOCAL_EPOCHS  ?= 3
PARTICIPATION ?= 0.8
PRESET        ?= 5class
SEED          ?= 42
WORKERS       ?= 1 2 4
REPS          ?= 3

# Our extension: the Dirichlet(alpha) sweep.
EXT_ALPHAS    ?= 0.05 0.1 0.3 1 10 1000
EXT_ROUNDS    ?= 60
EXT_EPOCHS    ?= 2

.PHONY: help up down build shell status logs data run run-dist run-iid test         test-unit bench plot extension extension-quick extension-plot clean

help:
	@echo "make up               build the image and start node0/node1/node2"
	@echo "make data             download MNIST into data/mnist/raw (never committed)"
	@echo "make run              E1: the serial centralized baseline, timed"
	@echo "make run-dist         the federated run over MPI (preset 5class)"
	@echo "make run-iid          the same run on the explicit IID split"
	@echo "make test             E2: serial oracle vs distributed -> PASS/FAIL"
	@echo "make test-unit        the split's unit tests (no MPI, no data needed)"
	@echo "make bench            E3: 1/2/4 workers x 3 runs -> benchmarks/results.csv"
	@echo "make plot             E4: results.csv -> docs/speedup.png"
	@echo "make extension        OUR EXTENSION: Dirichlet alpha sweep (long)"
	@echo "make extension-quick  the same sweep, short enough to run in a demo"
	@echo "make extension-plot   -> docs/extension_noniid.png"
	@echo "make shell            a shell inside node0 as the student user"
	@echo "make down             stop and remove the cluster"

up:
	$(COMPOSE) up -d --build
	@echo "waiting for the cluster to report healthy..."
	@for i in $$(seq 1 60); do \
	  n=$$($(COMPOSE) ps --format '{{.Health}}' 2>/dev/null | grep -c healthy || true); \
	  [ "$$n" = "3" ] && break; sleep 1; done
	$(COMPOSE) ps
	@echo "cluster is up. Next: make data && make run"

build:
	$(COMPOSE) build

down:
	$(COMPOSE) down

status:
	$(COMPOSE) ps

logs:
	$(COMPOSE) logs --tail=40

shell:
	$(COMPOSE) exec -u student -w $(APP) $(SERVICE) bash

data:
	bash data/download.sh

run:
	$(RUN) $(PY) src/serial/train_centralized.py \
	    --subset $(SUBSET) --test-subset $(TEST_SUBSET) --rounds $(ROUNDS) \
	    --local-epochs $(LOCAL_EPOCHS) --seed $(SEED)

run-dist:
	$(RUN) mpirun --hostfile src/distributed/hostfile -n $$(( $(CLIENTS) + 1 )) \
	    $(PY) src/distributed/fedavg_mpi.py \
	    --preset $(PRESET) --clients $(CLIENTS) --rounds $(ROUNDS) \
	    --subset $(SUBSET) --test-subset $(TEST_SUBSET) \
	    --participation $(PARTICIPATION) --local-epochs $(LOCAL_EPOCHS) \
	    --seed $(SEED)

run-iid:
	$(MAKE) run-dist PRESET=iid

test:
	$(RUN) $(PY) tests/test_correctness.py

test-unit:
	$(RUN) $(PY) tests/test_partition.py

bench:
	$(RUN) env WORKERS="$(WORKERS)" REPS=$(REPS) SUBSET=$(SUBSET) \
	    TEST_SUBSET=$(TEST_SUBSET) ROUNDS=$(ROUNDS) \
	    LOCAL_EPOCHS=$(LOCAL_EPOCHS) SEED=$(SEED) \
	    bash benchmarks/run_benchmarks.sh

plot:
	$(RUN) $(PY) benchmarks/plot_speedup.py

# Our extension - the Dirichlet(alpha) sweep, over the cluster.
# ~25 s per arm on one laptop; six alphas plus the IID reference.
extension:
	$(RUN) $(PY) benchmarks/run_extension.py --mode mpi \
	    --rounds $(EXT_ROUNDS) --local-epochs $(EXT_EPOCHS) \
	    --alphas "$(EXT_ALPHAS)"

# Short version for the live demo: two alphas, few rounds, ~40 s total.
extension-quick:
	$(RUN) $(PY) benchmarks/run_extension.py --mode mpi \
	    --rounds 6 --local-epochs 1 --alphas "0.05 1000" --out-csv results/extension_quick.csv

extension-plot:
	$(RUN) $(PY) benchmarks/plot_extension.py

clean:
	rm -f results/*.npz results/*.log
	$(COMPOSE) down -v
