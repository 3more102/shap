import numpy as np
import pytest

import shap
from shap.utils._general import convert_name


@pytest.mark.parametrize("index", [0, 1, 2])
def test_rank_selector_without_names(index):
    values = np.array([[1.0, 10.0, 4.0], [2.0, 9.0, 5.0]])
    expected = [1, 2, 0][index]
    assert convert_name(f"rank({index})", values, None) == expected


def test_public_approximate_interactions_without_names():
    x = np.arange(120, dtype=float).reshape(40, 3)
    values = x * np.array([0.1, 2.0, 0.5])
    np.testing.assert_array_equal(
        shap.approximate_interactions("rank(0)", values, x),
        shap.approximate_interactions(1, values, x),
    )


def test_named_feature_still_precedes_rank_syntax():
    values = np.array([[1.0, 10.0, 4.0]])
    assert convert_name("rank(0)", values, ["rank(0)", "b", "c"]) == 0


def test_missing_feature_and_missing_values_errors():
    with pytest.raises(ValueError, match="Could not find feature"):
        convert_name("no_such_feature", None, None)
    with pytest.raises(ValueError, match="shap_values"):
        convert_name("rank(0)", None, None)
    assert convert_name("sum()", None, None) == "sum()"
