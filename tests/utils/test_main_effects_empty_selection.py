import numpy as np
import pytest

from shap import links, maskers
from shap.utils import MaskedModel


@pytest.mark.parametrize("output_count", [None, 1, 3])
@pytest.mark.parametrize("empty_selection", [[], np.array([], dtype=int)])
def test_empty_main_effects_preserves_output_shape(output_count, empty_selection):
    background = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
    sample = np.array([3.0, 6.0, 9.0])
    calls = []

    def model(x):
        calls.append(x.copy())
        y = np.sum(x, axis=1)
        if output_count is None:
            return y
        return y[:, None] * np.arange(1, output_count + 1)

    masked = MaskedModel(model, maskers.Independent(background), links.identity, False, sample)
    actual = masked.main_effects(empty_selection)
    expected_shape = (3,) if output_count is None else (3, output_count)
    np.testing.assert_array_equal(actual, np.zeros(expected_shape))
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], background)


def test_selected_main_effects_control():
    background = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
    sample = np.array([3.0, 6.0, 9.0])
    weights = np.array([1.0, 2.0, 4.0])
    masked = MaskedModel(
        lambda x: x @ weights, maskers.Independent(background), links.identity, False, sample
    )
    expected = weights * (sample - background.mean(axis=0))
    np.testing.assert_allclose(masked.main_effects([0, 2]), expected * [1, 0, 1])
    np.testing.assert_allclose(masked.main_effects(), expected)


def test_no_varying_inputs_main_effects():
    sample = np.array([1.0, 2.0])
    background = np.tile(sample, (3, 1))
    masked = MaskedModel(
        lambda x: np.column_stack((x[:, 0], x[:, 1])),
        maskers.Independent(background),
        links.identity,
        False,
        sample,
    )
    inds = masked.varying_inputs()
    assert inds.size == 0
    np.testing.assert_array_equal(masked.main_effects(inds), np.zeros((2, 2)))
