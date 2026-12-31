import numpy as np
import pandas as pd
import pytest

import shap


@pytest.mark.parametrize("name", ["a", "b", "index", None])
def test_kernel_keep_index_name_may_also_be_a_feature(name):
    data = pd.DataFrame(
        [[0.0, 1.0, 2.0], [5.0, 3.0, 0.0], [1.0, 0.0, 4.0]],
        columns=["a", "b", "c"],
        index=pd.Index([30, 10, 20], name=name),
    )
    x = pd.DataFrame([[2.0, 4.0, 7.0], [5.0, 3.0, 1.0]], columns=data.columns, index=pd.Index([99, 98], name=name))
    coefficients = np.array([2.0, -3.0, 4.0])
    seen = []

    def model(frame):
        assert list(frame.columns) == list(data.columns)
        assert frame.index.name == name
        seen.extend(frame.index.tolist())
        return frame.to_numpy() @ coefficients

    explainer = shap.KernelExplainer(model, data, keep_index=True)
    result = explainer.shap_values(x, silent=True, l1_reg=0)
    np.testing.assert_allclose(result, (x.to_numpy() - data.to_numpy().mean(axis=0)) * coefficients)
    assert set(seen) == {10, 20, 30, 98, 99}
