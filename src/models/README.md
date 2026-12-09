# Model configurations

Each file here is one named model configuration - a plain dict of defaults that
`fl_common.parse_args` applies when you pass `--preset <name>`. Flags given on
the command line always win, so a preset is a starting point, not a lock.

| Preset | Classes per client | Local epochs | Rounds | What it is for |
|---|---|---|---|---|
| `5class` | 5 of the 10 digits | 3 | 8 | the team's model: each rank trains on 5 classes together |
| `10class` | all 10 digits | 2 | 8 | the IID-ish reference arm of the extension |

```bash
python3 src/serial/fedavg_oracle.py --preset 5class
mpirun -n 6 python3 src/distributed/fedavg_mpi.py --preset 5class
python3 src/serial/fedavg_oracle.py --preset 5class --classes-per-client 10   # switch to all ten
```

A preset may set any of: `clients`, `subset`, `test_subset`, `rounds`,
`classes_per_client`, `participation`, `local_epochs`, `batch`, `lr`, `mu`,
`seed`.

The model itself (softmax regression over 784 pixels, 7 850 parameters) lives
in `src/common/fl_common.py`, because the serial baseline, the oracle and the
MPI clients must all train the identical thing. A preset changes the
experiment around that model, never the model's arithmetic.
