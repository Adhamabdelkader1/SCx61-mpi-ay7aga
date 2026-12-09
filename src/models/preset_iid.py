"""The IID-ish arm: alpha = 1000, so every client holds all ten digits.

This is the easy end of the alpha sweep in our extension: the draw is so close
to uniform that every client gets roughly the same share of every digit. Same
data, same clients, same rounds, same seed as preset_5class.py - only alpha
changes, which is what makes docs/extension_noniid.png a controlled comparison.
"""
PRESET = dict(
    partition="dirichlet",
    alpha=1000.0,
    local_epochs=2,
    rounds=8,
    participation=0.8,
    batch=64,
    lr=0.15,
    mu=0.0,
    subset=50000,
    test_subset=10000,
    clients=5,
)
