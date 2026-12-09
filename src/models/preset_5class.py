"""The 5-class model - the configuration the team trains by default.

What changed against the first version of this project: a client used to hold
2 fixed digit classes. Here the split is Dirichlet(alpha = 0.5) - the split the
TA asked for - and at that alpha a client holds about 5 of the 10 digits on
average, mixed rather than fixed. Each round also does 3 local epochs instead
of 1, so the same communication round buys three times the local work.

The exact "5 classes per client" arm is still one flag away if it is wanted:

    --partition classes --classes-per-client 5

Switch the shape of the experiment without editing this file:

    --preset 5class                 this file (alpha 0.5, 3 local epochs)
    --preset iid                    alpha 1000, all ten digits per client
    --alpha 0.1                     any other Dirichlet concentration
    --local-epochs 5                more local work per round
"""
PRESET = dict(
    partition="dirichlet",
    alpha=0.5,          # ~5 of the 10 digits per client on average (measured)
    local_epochs=3,     # up from 1 in the first version of this project
    rounds=8,
    participation=0.8,
    batch=64,
    lr=0.15,
    mu=0.0,
    subset=50000,
    test_subset=10000,
    clients=5,
)
