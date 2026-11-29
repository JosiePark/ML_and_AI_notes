import numpy as np
import pytest

from ml_and_ai_notes.linear_models import LinearRegression, mean_squared_error


@pytest.fixture
def linear_data():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(200, 2))
    y = 3.0 + X @ np.array([2.0, -1.5])
    return X, y


@pytest.mark.parametrize("method", ["normal", "gd"])
def test_recovers_true_weights(linear_data, method):
    X, y = linear_data
    model = LinearRegression(method=method, learning_rate=0.1, n_iters=5000).fit(X, y)
    np.testing.assert_allclose(model.weights, [3.0, 2.0, -1.5], atol=1e-3)
    assert mean_squared_error(y, model.predict(X)) < 1e-6


def test_gd_loss_decreases(linear_data):
    X, y = linear_data
    model = LinearRegression(method="gd", learning_rate=0.1, n_iters=100).fit(X, y)
    assert model.loss_history[-1] < model.loss_history[0]


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        LinearRegression().predict([[1.0]])


def test_unknown_method_raises(linear_data):
    with pytest.raises(ValueError):
        LinearRegression(method="magic").fit(*linear_data)
