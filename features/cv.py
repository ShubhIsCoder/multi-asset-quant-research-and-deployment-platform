"""Purged K-fold with embargo for overlapping labels (positions are bar indices)."""
import numpy as np


def purged_kfold_indices(t0, t1, n_splits: int = 5, embargo: int = 0):
    """Yield (train_idx, test_idx). Samples must be ordered by t0.

    Each test fold is a contiguous block spanning bars [lo, hi]. A training sample is dropped if
    its label interval [t0, t1] overlaps that span (purge), or if it starts within `embargo`
    bars after the span (embargo), because neighbouring labels share information.
    """
    t0, t1 = np.asarray(t0), np.asarray(t1)
    idx = np.arange(len(t0))
    for test in np.array_split(idx, n_splits):
        lo, hi = t0[test].min(), t1[test].max()
        overlap = (t0 <= hi) & (t1 >= lo)
        embargoed = (t0 > hi) & (t0 <= hi + embargo)
        keep = ~(overlap | embargoed)
        yield idx[keep], test