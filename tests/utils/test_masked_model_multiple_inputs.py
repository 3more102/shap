import numpy as np
import pytest

from shap import links
from shap.utils import MaskedModel


class TwoInputMasker:
    """Two independently masked arguments sharing aligned background rows."""

    def __init__(self, background_a, background_b):
        self.a = background_a
        self.b = background_b
        self.shape = (len(background_a), 2)

    def invariants(self, a, b):
        return np.column_stack([self.a[:, 0] == a[0], self.b[:, 0] == b[0]])

    def __call__(self, mask, a, b):
        return np.where(mask[0], a, self.a), np.where(mask[1], b, self.b)


@pytest.mark.parametrize("batch_size", [None, 1, 2, 4, 8])
def test_row_subset_keeps_all_model_arguments_aligned(batch_size):
    bg_a = np.array([[1.0], [2.0], [1.0], [5.0]])
    bg_b = np.array([[3.0], [3.0], [4.0], [6.0]])
    a, b = np.array([1.0]), np.array([3.0])
    masks = np.array([[False, False], [True, False], [True, True], [False, True], [False, False]])

    def model(left, right):
        assert left.shape == right.shape
        return (left[:, 0] + 2 * right[:, 0]) ** 2

    masked = MaskedModel(model, TwoInputMasker(bg_a, bg_b), links.identity, False, a, b)
    actual = masked(masks, batch_size=batch_size)
    expected = np.array([model(np.where(ma, a, bg_a), np.where(mb, b, bg_b)).mean() for ma, mb in masks])
    np.testing.assert_allclose(actual, expected)


def test_row_subset_when_all_inputs_invariant():
    background = np.ones((3, 1))
    sample = np.ones(1)
    masks = np.array([[False, False], [True, False], [True, True]])

    def model(left, right):
        assert left.shape == right.shape
        return left[:, 0] + right[:, 0]

    masked = MaskedModel(model, TwoInputMasker(background, background), links.identity, False, sample, sample)
    np.testing.assert_array_equal(masked(masks), [2, 2, 2])


def test_row_subset_applies_to_auxiliary_model_inputs():
    background = np.array([[1.0], [2.0], [1.0], [4.0]])
    reference = np.array([[3.0], [4.0], [5.0], [6.0]])
    sample = np.array([1.0])

    class AuxiliaryInputMasker:
        shape = (len(background), 1)

        def invariants(self, x):
            return background == x

        def __call__(self, mask, x):
            return np.where(mask, x, background), reference

    def model(left, right):
        assert left.shape == right.shape
        return left[:, 0] * right[:, 0]

    masks = np.array([[False], [True], [False]])
    masked = MaskedModel(model, AuxiliaryInputMasker(), links.identity, False, sample)
    expected = [np.mean(np.where(mask, sample, background) * reference) for mask in masks]
    np.testing.assert_allclose(masked(masks), expected)
