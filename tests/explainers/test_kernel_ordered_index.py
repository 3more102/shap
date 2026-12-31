import itertools
import math

import numpy as np
import pandas as pd
import pytest

import shap


@pytest.mark.parametrize("index", [[30, 10, 20], [20, 10, 20], [10, 20, 30]])
@pytest.mark.parametrize("multi_output", [False, True])
def test_ordered_kernel_predictions_return_to_original_background_rows(index, multi_output):
    data = pd.DataFrame(
        [[0.0, 1.0, 2.0], [5.0, 3.0, 0.0], [1.0, 0.0, 4.0]],
        columns=["a", "b", "c"],
        index=pd.Index(index, name="sample"),
    )
    x = pd.DataFrame([[2.0, 4.0, 7.0]], columns=data.columns, index=pd.Index([99], name="sample"))

    def model(frame):
        assert frame.index.is_monotonic_increasing or len(frame) == len(data)
        a, b, c = frame.to_numpy().T
        y = a * b + c**2 + a * c
        return np.column_stack((y, b * c - 2 * a)) if multi_output else y

    explainer = shap.KernelExplainer(model, data, keep_index=True, keep_index_ordered=True)
    actual = explainer.shap_values(x, silent=True, l1_reg=0)
    expected = np.zeros_like(actual[0])
    for perm in itertools.permutations(range(3)):
        baseline = data.copy()
        before = model(baseline).mean(axis=0)
        for feature in perm:
            baseline.iloc[:, feature] = x.iloc[0, feature]
            after = model(baseline).mean(axis=0)
            expected[feature] += (after - before) / math.factorial(3)
            before = after
    np.testing.assert_allclose(actual[0], expected, atol=1e-10)
