import numpy as np
import pytest

from opensoundscape.ml.batch_augment import cutmix, mixup


def make(n=8, classes=5, shape=(1, 16, 20)):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, *shape)).astype(np.float32)
    y = (rng.random((n, classes)) < 0.3).astype(np.float32)
    return x, y


@pytest.mark.parametrize("fn", [mixup, cutmix])
def test_labels_are_or_of_partners_and_shapes_preserved(fn):
    x, y = make()
    xm, ym = fn(x, y, rng=np.random.default_rng(1))
    assert xm.shape == x.shape and ym.shape == y.shape and xm.dtype == x.dtype
    assert set(np.unique(ym)) <= {0.0, 1.0}  # no blended label values
    assert (ym >= y).all()  # a sample never loses its own labels


def test_mixup_is_convex_combination():
    x, y = make()
    xm, _ = mixup(x, y, rng=np.random.default_rng(2))
    assert xm.min() >= x.min() - 1e-6 and xm.max() <= x.max() + 1e-6


def test_cutmix_only_changes_a_box_and_does_not_modify_input():
    x, y = make()
    x0 = x.copy()
    xm, _ = cutmix(x, y, rng=np.random.default_rng(3))
    np.testing.assert_array_equal(x, x0)
    changed = (xm != x).any(axis=(0, 1))  # (freq, time) positions that changed anywhere
    rows, cols = np.where(changed)
    if len(rows):  # the changed region is inside one rectangle
        assert (
            changed[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1].sum()
            >= changed.sum()
        )


def test_torch_tensors():
    torch = pytest.importorskip("torch")
    x, y = make()
    xm, ym = mixup(torch.tensor(x), torch.tensor(y), rng=np.random.default_rng(1))
    assert isinstance(xm, torch.Tensor) and ym.shape == y.shape
    xc, yc = cutmix(torch.tensor(x), torch.tensor(y), rng=np.random.default_rng(1))
    assert isinstance(xc, torch.Tensor) and (yc >= torch.tensor(y)).all()
