"""Single source of truth for the episode-level split.

Both the tactile tokenizer and the policy must use exactly this split, so a
validation number means the same thing in both places.
"""

import glob

import numpy as np


def split_files(pattern, val_frac=0.1, test_frac=0.1, seed=0):
    """Deterministic episode-level train/val/test over sorted cache files."""
    files = sorted(glob.glob(pattern))
    n = len(files)
    if n < 3:
        raise ValueError(f"need at least 3 episodes, got {n}")
    nv = max(1, int(round(n * val_frac)))
    nt = max(1, int(round(n * test_frac)))
    perm = np.random.default_rng(seed).permutation(n)
    test = [files[i] for i in perm[:nt]]
    val = [files[i] for i in perm[nt:nt + nv]]
    train = [files[i] for i in perm[nt + nv:]]
    return train, val, test
