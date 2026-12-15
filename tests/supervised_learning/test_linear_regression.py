"""Tests for linear regression and its objective in ``noblackbox.supervised_learning``."""

from __future__ import annotations

import numpy as np
import pytest

from noblackbox.optimisation.base import Objective, Optimiser
from noblackbox.optimisation.gradient_descent import (
    BatchGradientDescent,
    MiniBatchGradientDescent,
)
from noblackbox.supervised_learning.linear_regression import LinearRegression, MeanSquaredError


class _CountingGradientDescent(BatchGradientDescent):
    """Batch gradient descent that counts its runs, through the hook called once per run."""

    n_runs = 0

    def _reset(self, objective: Objective, theta: np.ndarray) -> None:
        self.n_runs += 1


@pytest.fixture
def line() -> MeanSquaredError:
    """The objective for x = (1, 2) and y = 2x + 1 = (3, 5)."""
    return MeanSquaredError(np.array([[1.0], [2.0]]), np.array([3.0, 5.0]))


@pytest.fixture
def noisy_data() -> tuple[np.ndarray, np.ndarray]:
    """30 examples of 3 features, with w = (2, -1, 0.5), b = 3 and Gaussian noise."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    y = X @ np.array([2.0, -1.0, 0.5]) + 3.0 + rng.normal(scale=0.5, size=30)
    return X, y


class TestMeanSquaredError:
    # With errors e = y - y_hat and n = 2, J = (e_1^2 + e_2^2) / 2 and the gradient is
    # -(e_1 x_1 + e_2 x_2, e_1 + e_2). The errors are (3, 5) at theta = (0, 0), (1, 1) at
    # (2, 0), (1, 2) at (1, 1) and (0, 0) at the exact fit (2, 1).
    @pytest.mark.parametrize(
        ("theta", "value", "gradient"),
        [
            ([0.0, 0.0], 17.0, [-13.0, -8.0]),
            ([2.0, 0.0], 1.0, [-3.0, -2.0]),
            ([1.0, 1.0], 2.5, [-5.0, -3.0]),
            ([2.0, 1.0], 0.0, [0.0, 0.0]),
        ],
        ids=["zero", "bias_missing", "weight_too_small", "exact_fit"],
    )
    def test_value_and_gradient_match_hand_worked_numbers(
        self, line: MeanSquaredError, theta: list[float], value: float, gradient: list[float]
    ) -> None:
        """The bias is the last entry of theta: swapping w and b changes these numbers."""
        # atol covers the expected zeros, where a relative tolerance is meaningless.
        np.testing.assert_allclose(line.value(np.array(theta)), value, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(line.gradient(np.array(theta)), gradient, rtol=1e-12, atol=1e-12)

    def test_gradient_matches_finite_differences(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        objective = MeanSquaredError(*noisy_data)
        theta = np.array([0.5, -2.0, 1.0, 0.3])
        h = 1e-3

        expected = [
            (objective.value(theta + step) - objective.value(theta - step)) / (2 * h)
            for step in h * np.eye(4)
        ]

        # Central differences are exact for a quadratic, so the only error is rounding in J
        # divided by h, about 1e-12.
        np.testing.assert_allclose(objective.gradient(theta), expected, atol=1e-9)

    def test_gradient_is_zero_at_least_squares_solution(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        X, y = noisy_data
        theta_hat = np.linalg.lstsq(np.column_stack([X, np.ones(30)]), y)[0]

        gradient = MeanSquaredError(X, y).gradient(theta_hat)

        # The problem is well-conditioned, so lstsq is accurate to about machine precision.
        np.testing.assert_allclose(gradient, np.zeros(4), atol=1e-10)

    @pytest.mark.parametrize(
        ("indices", "expected"),
        [([0], [-6.0, -6.0]), ([1], [-20.0, -10.0]), ([0, 1], [-13.0, -8.0])],
        ids=["first", "second", "both"],
    )
    def test_batch_gradient_averages_over_the_batch(
        self, indices: list[int], expected: list[float]
    ) -> None:
        """At theta = 0 each example gives -2 y_i (x_i, 1); the third is never in the batch."""
        objective = MeanSquaredError(np.array([[1.0], [2.0], [3.0]]), np.array([3.0, 5.0, 100.0]))

        gradient = objective.gradient(np.zeros(2), np.array(indices))

        np.testing.assert_allclose(gradient, expected, rtol=1e-12)

    def test_per_example_gradients_average_to_full_gradient(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        objective = MeanSquaredError(*noisy_data)
        theta = np.array([0.5, -2.0, 1.0, 0.3])

        per_example = [objective.gradient(theta, np.array([i])) for i in range(30)]

        np.testing.assert_allclose(
            np.mean(per_example, axis=0), objective.gradient(theta), rtol=1e-10
        )

    def test_sizes_and_types(self, noisy_data: tuple[np.ndarray, np.ndarray]) -> None:
        """There are d + 1 = 4 parameters: one weight per feature, plus the bias."""
        objective = MeanSquaredError(*noisy_data)

        assert objective.n_examples == 30
        assert objective.n_parameters == 4
        assert isinstance(objective.value(np.zeros(4)), float)
        assert objective.gradient(np.zeros(4)).shape == (4,)

    @pytest.mark.parametrize("shape", [(3,), (3, 1, 1)], ids=["1d", "3d"])
    def test_x_not_2d_raises(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match="X must be 2-D"):
            MeanSquaredError(np.ones(shape), np.ones(3))

    @pytest.mark.parametrize(
        "shape", [(2,), (4,), (3, 1), ()], ids=["too_short", "too_long", "2d", "scalar"]
    )
    def test_y_with_wrong_shape_raises(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match="y must have one entry per example"):
            MeanSquaredError(np.ones((3, 2)), np.ones(shape))

    def test_inputs_are_not_modified(self, noisy_data: tuple[np.ndarray, np.ndarray]) -> None:
        X, y = noisy_data
        theta = np.array([0.5, -2.0, 1.0, 0.3])
        X_before, y_before, theta_before = X.copy(), y.copy(), theta.copy()

        objective = MeanSquaredError(X, y)
        objective.value(theta)
        objective.gradient(theta)
        objective.gradient(theta, np.array([0, 5]))

        np.testing.assert_array_equal(X, X_before)
        np.testing.assert_array_equal(y, y_before)
        np.testing.assert_array_equal(theta, theta_before)


def _solve_normal_equations(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve (A^T A) theta = A^T y, where A is X with a last column of ones for the bias."""
    A = np.column_stack([X, np.ones(len(X))])
    return np.linalg.solve(A.T @ A, A.T @ y)


class TestLinearRegression:
    def test_closed_form_recovers_an_exact_line(self) -> None:
        """The points (0, 1), (1, 3) and (2, 5) lie on y = 2x + 1."""
        model = LinearRegression().fit(np.array([[0.0], [1.0], [2.0]]), np.array([1.0, 3.0, 5.0]))

        np.testing.assert_allclose(model.w_, [2.0], rtol=1e-10)
        np.testing.assert_allclose(model.b_, 1.0, rtol=1e-10)
        np.testing.assert_allclose(
            model.predict(np.array([[10.0], [-3.0]])), [21.0, -5.0], rtol=1e-10
        )

    def test_closed_form_solves_the_normal_equations(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        theta_hat = _solve_normal_equations(*noisy_data)

        model = LinearRegression().fit(*noisy_data)

        # The problem is well-conditioned, so both solvers are accurate to near machine precision.
        np.testing.assert_allclose(model.w_, theta_hat[:-1], rtol=1e-10)
        np.testing.assert_allclose(model.b_, theta_hat[-1], rtol=1e-10)

    @pytest.mark.parametrize(
        ("second_feature", "new_second_feature"),
        [([0.0, 2.0, 4.0], 20.0), ([1.0, 1.0, 1.0], 1.0)],
        ids=["multiple_of_the_first", "constant_like_the_bias"],
    )
    def test_closed_form_predicts_correctly_with_collinear_features(
        self, second_feature: list[float], new_second_feature: float
    ) -> None:
        """Many (w, b) fit y = 2x + 1 exactly, but all agree where the collinearity holds."""
        X = np.column_stack([[0.0, 1.0, 2.0], second_feature])

        model = LinearRegression().fit(X, np.array([1.0, 3.0, 5.0]))

        np.testing.assert_allclose(
            model.predict(np.array([[10.0, new_second_feature]])), [21.0], rtol=1e-10
        )

    def test_batch_gradient_descent_agrees_with_the_closed_form(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        theta_hat = _solve_normal_equations(*noisy_data)

        model = LinearRegression(BatchGradientDescent(learning_rate=0.1, tolerance=1e-8)).fit(
            *noisy_data
        )

        assert model.result_.converged
        # J is quadratic, so the error is at most the gradient norm (below 1e-8) divided by the
        # smallest eigenvalue of the Hessian (2/n) A^T A, which is 0.92 for this dataset.
        np.testing.assert_allclose(model.w_, theta_hat[:-1], rtol=0, atol=1.1e-8)
        np.testing.assert_allclose(model.b_, theta_hat[-1], rtol=0, atol=1.1e-8)

    def test_mini_batch_fit_is_close_without_converging(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        theta_hat = _solve_normal_equations(*noisy_data)
        optimiser = MiniBatchGradientDescent(
            batch_size=10, n_iter=500, rng=np.random.default_rng(1)
        )

        model = LinearRegression(optimiser).fit(*noisy_data)

        assert not model.result_.converged
        # With independent batches, the parameters would hover around the minimum with standard
        # deviation of about sqrt(learning_rate * noise variance / batch_size)
        # = sqrt(0.01 * 0.25 / 10) = 0.016. Each epoch uses every example once, so most of the
        # noise cancels and the error after a whole epoch is well below this.
        np.testing.assert_allclose(model.w_, theta_hat[:-1], rtol=0, atol=0.016)
        np.testing.assert_allclose(model.b_, theta_hat[-1], rtol=0, atol=0.016)

    def test_one_step_from_zeros_matches_hand_worked_numbers(self) -> None:
        """One step of 0.1 from theta = 0, for x = (1, 2) and y = (3, 5).

        There J = 17 and the gradient is (-13, -8), so the step goes to w = 1.3, b = 0.8. The
        errors are then (0.9, 1.6), so J = (0.81 + 2.56) / 2 = 1.685.
        """
        model = LinearRegression(BatchGradientDescent(learning_rate=0.1, n_iter=1))

        model.fit(np.array([[1.0], [2.0]]), np.array([3.0, 5.0]))

        np.testing.assert_allclose(model.w_, [1.3], rtol=1e-10)
        np.testing.assert_allclose(model.b_, 0.8, rtol=1e-10)
        np.testing.assert_allclose(model.result_.history, [17.0, 1.685], rtol=1e-10)
        assert model.result_.n_iterations == 1
        assert not model.result_.converged

    def test_result_and_parameters_come_from_the_same_run(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """Batches are shuffled differently in each run, so a second run would not match."""
        optimiser = MiniBatchGradientDescent(n_iter=5, rng=np.random.default_rng(1))

        model = LinearRegression(optimiser).fit(*noisy_data)

        np.testing.assert_array_equal(model.result_.theta, [*model.w_, model.b_])

    def test_optimiser_runs_once_per_fit(self, noisy_data: tuple[np.ndarray, np.ndarray]) -> None:
        optimiser = _CountingGradientDescent(n_iter=2)
        model = LinearRegression(optimiser)

        model.fit(*noisy_data)
        assert optimiser.n_runs == 1
        model.fit(*noisy_data)
        assert optimiser.n_runs == 2

    def test_refitting_without_an_optimiser_resets_the_result(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        model = LinearRegression(BatchGradientDescent(n_iter=2)).fit(*noisy_data)
        assert model.result_ is not None

        model.optimiser = None
        model.fit(*noisy_data)

        assert model.result_ is None

    @pytest.mark.parametrize(
        "optimiser", [None, BatchGradientDescent(n_iter=2)], ids=["closed_form", "optimiser"]
    )
    def test_shapes_and_types(
        self, noisy_data: tuple[np.ndarray, np.ndarray], optimiser: Optimiser | None
    ) -> None:
        model = LinearRegression(optimiser).fit(*noisy_data)

        assert model.w_.shape == (3,)
        assert type(model.b_) is float  # np.float64 is a subclass, so isinstance would allow it
        assert model.predict(np.ones((4, 3))).shape == (4,)
        assert model.predict(np.empty((0, 3))).shape == (0,)

    @pytest.mark.parametrize(
        "optimiser", [None, BatchGradientDescent(n_iter=2)], ids=["closed_form", "optimiser"]
    )
    def test_inputs_are_not_modified(
        self, noisy_data: tuple[np.ndarray, np.ndarray], optimiser: Optimiser | None
    ) -> None:
        X, y = noisy_data
        X_before, y_before = X.copy(), y.copy()

        LinearRegression(optimiser).fit(X, y).predict(X)

        np.testing.assert_array_equal(X, X_before)
        np.testing.assert_array_equal(y, y_before)
