"""Tests for ``ml_and_ai_notes.supervised_learning.linear_regression``.

Notation follows ``docs/notes/supervised_learning/linear_regression.ipynb``:
:math:`\\hat{y}_i = \\mathbf{w}^\\top \\mathbf{x}_i + b` and
:math:`J = \\frac{1}{n}\\sum_i (y_i - \\hat{y}_i)^2`, with parameters laid out
as ``(b, w_1, ..., w_p)``.
"""

from __future__ import annotations

import numpy as np
import pytest

from ml_and_ai_notes.optimisation import (
    BatchGradientDescent,
    MiniBatchGradientDescent,
    OptimisationResult,
)
from ml_and_ai_notes.supervised_learning.linear_regression import LinearRegression


def _design(X: np.ndarray) -> np.ndarray:
    """The design matrix :math:`\\tilde{X} = [\\mathbf{1}, X]`."""
    return np.column_stack([np.ones(X.shape[0]), X])


@pytest.fixture
def regression_data() -> tuple[np.ndarray, np.ndarray]:
    """``y = 1 + 2 x_1 - 3 x_2 + noise`` with 40 examples; condition number ~1.3."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2))
    y = 1.0 + X @ np.array([2.0, -3.0]) + 0.1 * rng.normal(size=40)
    return X, y


@pytest.fixture
def tiny_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three examples with one feature, and parameters ``(b, w) = (1, 2)``.

    The predictions are ``y_hat = 1 + 2x = (3, 5, 7)`` and the residuals
    ``y - y_hat = (0, -1, 2)``.
    """
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([3.0, 4.0, 9.0])
    params = np.array([1.0, 2.0])
    return X, y, params


class TestLinearRegression:
    # --- the objective (MSE) -------------------------------------------------

    def test_objective_hand_computed(self, tiny_data) -> None:
        """``_objective`` is the hook the optimiser calls; J = (0 + 1 + 4) / 3 = 5/3."""
        X, y, params = tiny_data

        J = LinearRegression()._objective(params, X, y)

        # Exact arithmetic on small integers.
        np.testing.assert_allclose(J, 5.0 / 3.0, rtol=1e-12)
        assert isinstance(J, float)

    def test_objective_zero_at_perfect_fit(self) -> None:
        X = np.array([[0.0], [1.0], [2.0]])
        y = 1.0 + 2.0 * X[:, 0]

        J = LinearRegression()._objective(np.array([1.0, 2.0]), X, y)

        np.testing.assert_allclose(J, 0.0, atol=1e-15)

    # --- the gradient ----------------------------------------------------------

    def test_gradient_hand_computed(self, tiny_data) -> None:
        """``_gradient`` is the optimiser's ``grad_fn``. With residuals (0, -1, 2):
        dJ/db = -2/3 * (0 - 1 + 2) = -2/3, dJ/dw = -2/3 * (0*1 - 1*2 + 2*3) = -8/3."""
        X, y, params = tiny_data

        grad = LinearRegression()._gradient(params, X, y)

        np.testing.assert_allclose(grad, [-2.0 / 3.0, -8.0 / 3.0], rtol=1e-12)
        assert grad.shape == (2,)

    @pytest.mark.parametrize("seed", [0, 1, 2], ids=["seed0", "seed1", "seed2"])
    def test_gradient_matches_finite_differences(self, central_difference, seed: int) -> None:
        """``_gradient`` (the optimiser's ``grad_fn`` hook) agrees with a central
        finite-difference approximation of ``_objective`` on a small batch."""
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(4, 3))
        y = rng.normal(size=4)
        params = rng.normal(size=4)
        model = LinearRegression()

        grad = model._gradient(params, X, y)

        expected = central_difference(model._objective, params, X, y)
        # MSE is quadratic, so central differences have no truncation error;
        # the remaining round-off is about eps * |J| / h ~ 1e-10.
        np.testing.assert_allclose(grad, expected, rtol=1e-6, atol=1e-7)

    def test_gradient_averages_over_batch(self, tiny_data) -> None:
        """Doubling every row leaves the average gradient unchanged (divides by B)."""
        X, y, params = tiny_data
        model = LinearRegression()

        grad = model._gradient(params, np.vstack([X, X]), np.concatenate([y, y]))

        np.testing.assert_allclose(grad, [-2.0 / 3.0, -8.0 / 3.0], rtol=1e-12)

    def test_gradient_is_zero_at_least_squares_solution(self, regression_data) -> None:
        X, y = regression_data
        params = np.linalg.lstsq(_design(X), y, rcond=None)[0]

        grad = LinearRegression()._gradient(params, X, y)

        # At the minimum the normal equations hold, so only round-off remains.
        np.testing.assert_allclose(grad, np.zeros(3), atol=1e-10)

    # --- closed-form fit -------------------------------------------------------

    def test_closed_form_matches_lstsq(self, regression_data) -> None:
        X, y = regression_data
        expected = np.linalg.lstsq(_design(X), y, rcond=None)[0]

        model = LinearRegression().fit(X, y)

        # Both are direct solves of a well-conditioned system.
        np.testing.assert_allclose(model.b_, expected[0], rtol=1e-10)
        np.testing.assert_allclose(model.w_, expected[1:], rtol=1e-10)

    def test_closed_form_recovers_noiseless_line(self) -> None:
        """``y = 2x + 1`` exactly gives ``w = 2`` and ``b = 1``."""
        X = np.array([[-1.0], [0.0], [1.0], [2.5], [4.0]])
        y = 2.0 * X[:, 0] + 1.0

        model = LinearRegression().fit(X, y)

        np.testing.assert_allclose(model.w_, [2.0], rtol=1e-10)
        np.testing.assert_allclose(model.b_, 1.0, rtol=1e-10)

    def test_closed_form_sets_result_to_none(self, regression_data) -> None:
        X, y = regression_data

        model = LinearRegression().fit(X, y)

        assert model.result_ is None

    def test_fitted_attributes_shapes_and_types(self, regression_data) -> None:
        X, y = regression_data

        model = LinearRegression().fit(X, y)

        assert model.w_.shape == (2,)
        assert model.w_.dtype == np.float64
        assert isinstance(model.b_, float)

    def test_closed_form_one_feature_two_samples(self) -> None:
        """Two points determine the line: (0, 1) and (1, 3) give w = 2, b = 1."""
        model = LinearRegression().fit(np.array([[0.0], [1.0]]), np.array([1.0, 3.0]))

        np.testing.assert_allclose(model.w_, [2.0], rtol=1e-10)
        np.testing.assert_allclose(model.b_, 1.0, rtol=1e-10)

    # --- iterative fit ---------------------------------------------------------

    def test_batch_gradient_descent_matches_closed_form(self, regression_data) -> None:
        X, y = regression_data
        closed = LinearRegression().fit(X, y)

        model = LinearRegression(BatchGradientDescent(learning_rate=0.1, n_epochs=500)).fit(X, y)

        # Condition number ~1.3: each epoch shrinks the error by at most ~0.8, so
        # after 500 epochs it is at round-off level.
        np.testing.assert_allclose(model.b_, closed.b_, atol=1e-8)
        np.testing.assert_allclose(model.w_, closed.w_, atol=1e-8)

    def test_mini_batch_gradient_descent_reaches_closed_form(self, regression_data) -> None:
        X, y = regression_data
        closed = LinearRegression().fit(X, y)
        optimiser = MiniBatchGradientDescent(
            8, learning_rate=0.01, n_epochs=500, rng=np.random.default_rng(1)
        )

        model = LinearRegression(optimiser).fit(X, y)

        # Noisy gradient estimates with a fixed learning rate keep the parameters
        # moving near the minimum; a simulation stayed within 3e-4 over 5 seeds.
        np.testing.assert_allclose(model.b_, closed.b_, atol=1e-2)
        np.testing.assert_allclose(model.w_, closed.w_, atol=1e-2)

    def test_optimiser_fit_stores_result_with_history(self, regression_data) -> None:
        X, y = regression_data

        model = LinearRegression(BatchGradientDescent(learning_rate=0.1, n_epochs=20)).fit(X, y)

        assert isinstance(model.result_, OptimisationResult)
        assert len(model.result_.history) == 20
        final_mse = float(np.mean((y - (model.b_ + X @ model.w_)) ** 2))
        # The last history entry is the MSE at the returned parameters.
        np.testing.assert_allclose(model.result_.history[-1], final_mse, rtol=1e-10)

    @pytest.mark.parametrize("use_optimiser", [False, True], ids=["closed-form", "optimiser"])
    def test_fit_returns_self(self, regression_data, use_optimiser: bool) -> None:
        X, y = regression_data
        optimiser = BatchGradientDescent(n_epochs=2) if use_optimiser else None
        model = LinearRegression(optimiser)

        assert model.fit(X, y) is model

    # --- predict ---------------------------------------------------------------

    def test_predict_on_known_parameters(self) -> None:
        """Fit ``y = 2x + 1`` exactly, then predict at new points."""
        X = np.array([[0.0], [1.0], [2.0]])
        model = LinearRegression().fit(X, 2.0 * X[:, 0] + 1.0)

        y_hat = model.predict(np.array([[-2.0], [0.5], [10.0]]))

        np.testing.assert_allclose(y_hat, [-3.0, 2.0, 21.0], rtol=1e-10)
        assert y_hat.shape == (3,)

    def test_predict_multiple_features(self, regression_data) -> None:
        X, y = regression_data
        model = LinearRegression().fit(X, y)
        X_new = np.array([[1.0, 1.0], [-2.0, 0.5]])

        y_hat = model.predict(X_new)

        expected = model.b_ + X_new @ model.w_
        np.testing.assert_allclose(y_hat, expected, rtol=1e-12)

    def test_predict_before_fit_raises(self) -> None:
        model = LinearRegression()

        with pytest.raises(RuntimeError) as exc_info:
            model.predict(np.zeros((2, 1)))

        # NotImplementedError subclasses RuntimeError, so rule it out explicitly;
        # otherwise unfinished code would pass this test.
        assert not isinstance(exc_info.value, NotImplementedError)

    def test_predict_wrong_number_of_features_raises(self, regression_data) -> None:
        X, y = regression_data
        model = LinearRegression().fit(X, y)

        with pytest.raises(ValueError, match="feature"):
            model.predict(np.zeros((3, 5)))

    # --- input validation and immutability ------------------------------------

    @pytest.mark.parametrize("use_optimiser", [False, True], ids=["closed-form", "optimiser"])
    @pytest.mark.parametrize(
        ("X", "y", "name"),
        [
            (np.zeros(3), np.zeros(3), "X"),
            (np.zeros((3, 2)), np.zeros((3, 1)), "y"),
            (np.zeros((3, 2)), np.zeros(4), "rows|X|y"),
        ],
        ids=["X-1d", "y-2d", "row-mismatch"],
    )
    def test_fit_invalid_shapes_raise(self, X, y, name, use_optimiser: bool) -> None:
        optimiser = BatchGradientDescent(n_epochs=2) if use_optimiser else None
        model = LinearRegression(optimiser)

        with pytest.raises(ValueError, match=name):
            model.fit(X, y)

    @pytest.mark.parametrize("use_optimiser", [False, True], ids=["closed-form", "optimiser"])
    def test_fit_does_not_modify_inputs(self, regression_data, use_optimiser: bool) -> None:
        X, y = regression_data
        X_orig, y_orig = X.copy(), y.copy()
        optimiser = BatchGradientDescent(n_epochs=3) if use_optimiser else None

        LinearRegression(optimiser).fit(X, y)

        np.testing.assert_array_equal(X, X_orig)
        np.testing.assert_array_equal(y, y_orig)

    def test_predict_does_not_modify_input(self, regression_data) -> None:
        X, y = regression_data
        model = LinearRegression().fit(X, y)
        X_new = np.array([[1.0, 2.0], [3.0, 4.0]])
        X_new_orig = X_new.copy()

        model.predict(X_new)

        np.testing.assert_array_equal(X_new, X_new_orig)

    def test_default_optimiser_is_none(self) -> None:
        assert LinearRegression().optimiser is None
