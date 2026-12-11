"""Batch-level augmentations that combine samples and their labels

Applied to a collated batch of features `x` (batch, ...) and multi-hot labels `y`
(batch, classes), after preprocessing. Partners are drawn from the same batch, so nothing extra
is loaded. Labels are combined with logical OR (elementwise maximum), the usual convention for
mixing spectrograms of sound events, not blended like image mixup.

Works on numpy arrays and torch tensors.
"""

import numpy as np


def _is_torch(a):
    return type(a).__module__.startswith("torch")


def _maximum(a, b):
    if _is_torch(a):
        import torch

        return torch.maximum(a, b)
    return np.maximum(a, b)


def _as_like(values, x):
    """float array of `values` shaped to broadcast against `x`, on the same device/dtype for torch"""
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
    perm = rng.permutation(n)
    lam = _as_like(rng.beta(alpha, alpha, size=n), x)
    return lam * x + (1 - lam) * x[perm], _maximum(y, y[perm])


def cutmix(x, y, alpha=1.0, rng=None):
    """cutmix: paste a random time-frequency box from another sample of the batch

    The box covers a fraction `1 - lam` of the area (`lam ~ Beta(alpha, alpha)`, one per batch).
    x must be at least 2-dimensional per sample; the last two axes are (frequency, time).
    Labels of a mixed sample are the OR of the two samples' labels.
    """
    rng = np.random.default_rng() if rng is None else rng
    n = len(x)
    perm = rng.permutation(n)
    h, w = x.shape[-2:]
    lam = rng.beta(alpha, alpha)
    ch, cw = int(round(h * np.sqrt(1 - lam))), int(round(w * np.sqrt(1 - lam)))
    top, left = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    out = x.clone() if _is_torch(x) else x.copy()
    out[..., top : top + ch, left : left + cw] = x[perm][
        ..., top : top + ch, left : left + cw
    ]
    return out, _maximum(y, y[perm])
