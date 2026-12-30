import numpy as np
import pytest

import shap


@pytest.mark.parametrize("metric", ["sqeuclidean", "euclidean", "cityblock"])
def test_single_row_order(metric):
    x = np.array([[4.0, 1.0, -2.0]])
    np.testing.assert_array_equal(shap.utils.hclust_ordering(x, metric=metric), [0])


@pytest.mark.parametrize("axis,shape", [(0, (1, 4)), (1, (4, 1)), (0, (1, 1)), (1, (1, 1))])
def test_singleton_explanation_axis(axis, shape):
    e = shap.Explanation(values=np.arange(np.prod(shape)).reshape(shape).astype(float))
    np.testing.assert_array_equal(e.hclust(axis=axis), [0])


def test_non_singleton_order_remains_permutation():
    x = np.array([[0.0], [3.0], [1.0], [2.0]])
    order = shap.utils.hclust_ordering(x)
    assert sorted(order.tolist()) == list(range(4))
    assert np.abs(np.diff(x[order], axis=0)).sum() == 3
