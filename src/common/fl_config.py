"""Shapes, paths and the experiment's default scale.

Keeping them in one tiny module means the data code and the model code agree
on the numbers without importing each other.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
MODELS_DIR = REPO_ROOT / "src" / "models"

N_FEATURES = 784          # 28 * 28 pixels
N_CLASSES = 10            # digits 0..9
THETA_LEN = N_FEATURES * N_CLASSES + N_CLASSES   # 7850

# The size the team runs with: 50 000 training rows and all 10 000 test rows.
# MNIST ships 60 000 training images; the first 50 000 are used and the file is
# not sorted by class, so every digit is present in proportion (4 506 - 5 678
# rows per digit, checked).
DEFAULT_TRAIN_ROWS = 50000
DEFAULT_TEST_ROWS = 10000
