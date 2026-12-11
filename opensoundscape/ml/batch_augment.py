"""Batch-level augmentations that combine samples and their labels

Applied to a collated batch of features `x` (batch, ...) and multi-hot labels `y`
(batch, classes), after preprocessing. Partners are drawn from the same batch, so nothing extra
is loaded. Labels are combined with logical OR (elementwise maximum), the usual convention for
mixing spectrograms of sound events, not blended like image mixup.

Works on numpy arrays and torch tensors.
"""

import numpy as np


def _is_torch(a):
    """True for torch tensors (checked by type name so that torch is never imported here)"""
    return type(a).__module__.startswith("torch")


def _maximum(a, b):
    """elementwise maximum for numpy arrays or torch tensors"""
    if _is_torch(a):
        import torch

        return torch.maximum(a, b)
    return np.maximum(a, b)


def _as_like(values, x):
    """float array of `values` shaped to broadcast against `x`, on the same device/dtype for torch"""
    # one value per sample, with singleton axes for all the other dimensions of x
    values = np.asarray(values, dtype=np.float32).reshape(-1, *([1] * (x.ndim - 1)))
    if _is_torch(x):
        import torch

        return torch.as_tensor(values, dtype=x.dtype, device=x.device)
    return values.astype(x.dtype)


def mixup(x, y, alpha=0.4, rng=None):
    """mixup: `lam * x + (1 - lam) * x[perm]` with `lam ~ Beta(alpha, alpha)` per sample

    The labels of a mixed sample are the OR of the two samples' labels.

    Returns:
        `(x_mixed, y_mixed)`
    """
    rng = np.random.default_rng() if rng is None else rng
    n = len(x)
    # each sample is paired with a random other sample of the batch
    perm = rng.permutation(n)
    # mixing weight of each sample (values near 0 or 1 keep one sample dominant)
    lam = _as_like(rng.beta(alpha, alpha, size=n), x)
    # weighted sum of the features; a sound present in either sample stays labeled present
    return lam * x + (1 - lam) * x[perm], _maximum(y, y[perm])
