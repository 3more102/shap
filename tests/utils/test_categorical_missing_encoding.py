import numpy as np
import pandas as pd
import pytest

from shap.utils import approximate_interactions
from shap.utils._general import encode_array_if_needed


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_categorical_missing_values(missing, dtype):
    data = np.array(["z", missing, "a", "z", missing, "m"], dtype=object)
    actual = encode_array_if_needed(data, dtype)
    np.testing.assert_array_equal(actual, np.array([2, np.nan, 0, 2, np.nan, 1], dtype=dtype))
    assert actual.dtype == dtype


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
def test_numeric_missing_values(missing):
    data = np.array(["3.5", missing, "-1.25"], dtype=object)
    np.testing.assert_array_equal(encode_array_if_needed(data), [3.5, np.nan, -1.25])


def test_missing_labels_and_numeric_controls():
    np.testing.assert_array_equal(encode_array_if_needed(np.array(["z", "a", "z"])), [1, 0, 1])
    np.testing.assert_array_equal(encode_array_if_needed(np.array(["3.5", "-1.0"])), [3.5, -1])


def test_interaction_ranking_with_missing_category():
    rows = 100
    category = np.array(["a", None, "b", None] * (rows // 4), dtype=object)
    X = np.column_stack([np.arange(rows), category, np.ones(rows)])
    values = np.zeros((rows, 3))
    values[:, 0] = pd.isna(category).astype(float)
    ranking = approximate_interactions(0, values, X)
    assert ranking[0] == 1
