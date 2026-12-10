"""Single source of truth for the episode-level split.

Both the tactile tokenizer and the policy must use exactly this split, so a
validation number means the same thing in both places.
"""

import glob
import os

import numpy as np


def split_names(names, val_frac=0.1, test_frac=0.1, seed=0):
    """Deterministic episode-level split over a list of episode names."""
    names = sorted(names)
    n = len(names)
    if n < 3:
        raise ValueError(f"need at least 3 episodes, got {n}")
    nv = max(1, int(round(n * val_frac)))
    nt = max(1, int(round(n * test_frac)))
    perm = np.random.default_rng(seed).permutation(n)
    test = [names[i] for i in perm[:nt]]
    val = [names[i] for i in perm[nt:nt + nv]]
    train = [names[i] for i in perm[nt + nv:]]
    return train, val, test


def split_files(pattern, val_frac=0.1, test_frac=0.1, seed=0):
    """Same split, expressed as file paths."""
    files = sorted(glob.glob(pattern))
    by_name = {os.path.basename(f)[:-4]: f for f in files}
    tr, va, te = split_names(list(by_name), val_frac, test_frac, seed)
    return [by_name[x] for x in tr], [by_name[x] for x in va], [by_name[x] for x in te]
