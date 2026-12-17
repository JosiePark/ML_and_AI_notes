"""Tests for ``noblackbox.supervised_learning.logistic_regression``."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

from noblackbox.optimisation.base import Objective
from noblackbox.optimisation.gradient_descent import (
    BatchGradientDescent,
    MiniBatchGradientDescent,
)
from noblackbox.optimisation.newtons_method import NewtonsMethod
from noblackbox.supervised_learning.logistic_regression import (
    CrossEntropy,
    LogisticRegression,
    sigmoid,
)


class _CountingGradientDescent(BatchGradientDescent):
    """Batch gradient descent that counts its runs, through the hook called once per run."""

    n_runs = 0

    def _reset(self, objective: Objective, theta: np.ndarray) -> None:
        self.n_runs += 1


@pytest.fixture
def two_points() -> CrossEntropy:
    """The objective for x = (0, 1) and y = (1, 0)."""
    return CrossEntropy(np.array([[0.0], [1.0]]), np.array([1.0, 0.0]))


@pytest.fixture
def noisy_data() -> tuple[np.ndarray, np.ndarray]:
    """30 examples of 3 features, labelled with P(y = 1) = sigmoid(Xw + b), w = (2, -1, 0.5)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    p = 1 / (1 + np.exp(-(X @ np.array([2.0, -1.0, 0.5]) + 0.5)))
    return X, (rng.random(30) < p).astype(float)


class TestCrossEntropy:
    # The scores are z = (b, w + b), and sigmoid(log 3) = 3/4. With y = (1, 0),
    # J = -(log y_hat_1 + log(1 - y_hat_2)) / 2. The predictions y_hat are (1/2, 1/2) at
    # theta = (0, 0), (1/2, 3/4) at (log 3, 0), (3/4, 3/4) at (0, log 3) and (3/4, 1/4) at
    # (-2 log 3, log 3).
    @pytest.mark.parametrize(
        ("theta", "expected"),
        [
            ([0.0, 0.0], np.log(2)),
            ([np.log(3), 0.0], np.log(8) / 2),
            ([0.0, np.log(3)], np.log(16 / 3) / 2),
            ([-2 * np.log(3), np.log(3)], np.log(4 / 3)),
        ],
        ids=["zero", "weight_only", "bias_only", "both_correct"],
    )
    def test_value_matches_hand_worked_numbers(
        self, two_points: CrossEntropy, theta: list[float], expected: float
    ) -> None:
        """The bias is the last entry of theta: swapping w and b changes these numbers."""
        np.testing.assert_allclose(two_points.value(np.array(theta)), expected, rtol=1e-12)

    def test_value_matches_the_definition(self, noisy_data: tuple[np.ndarray, np.ndarray]) -> None:
        """For moderate scores, the formula in terms of y_hat is accurate as written."""
        X, y = noisy_data
        w, b = np.array([0.5, -2.0, 1.0]), 0.3
        y_hat = 1 / (1 + np.exp(-(X @ w + b)))
        expected = -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))

        value = CrossEntropy(X, y).value(np.append(w, b))

        np.testing.assert_allclose(value, expected, rtol=1e-10)

    @pytest.mark.parametrize(
        ("z", "y", "expected"),
        [(1000.0, 1.0, 0.0), (-1000.0, 0.0, 0.0), (-1000.0, 1.0, 1000.0), (1000.0, 0.0, 1000.0)],
        ids=["correct_1", "correct_0", "wrong_1", "wrong_0"],
    )
    def test_value_is_finite_without_warnings_for_large_scores(
        self, z: float, y: float, expected: float
    ) -> None:
        """The loss is log(1 + e^-|z|) if correct and |z| more if wrong, and e^-1000 is negligible.

        Here y_hat rounds to 0 or 1, so taking its logarithm would give infinity.
        """
        objective = CrossEntropy(np.array([[1.0]]), np.array([y]))

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            value = objective.value(np.array([z, 0.0]))

        # atol covers the expected zeros, where a relative tolerance is meaningless.
        np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-12)

    # With residuals r = y_hat - y and n = 2, the gradient is (r_1 x_1 + r_2 x_2, r_1 + r_2) / 2
    # = (r_2, r_1 + r_2) / 2. The predictions at each theta are listed above the test of value.
    @pytest.mark.parametrize(
        ("theta", "expected"),
        [
            ([0.0, 0.0], [1 / 4, 0.0]),
            ([np.log(3), 0.0], [3 / 8, 1 / 8]),
            ([0.0, np.log(3)], [3 / 8, 1 / 4]),
            ([-2 * np.log(3), np.log(3)], [1 / 8, 0.0]),
        ],
        ids=["zero", "weight_only", "bias_only", "both_correct"],
    )
    def test_gradient_matches_hand_worked_numbers(
        self, two_points: CrossEntropy, theta: list[float], expected: list[float]
    ) -> None:
        """The derivative with respect to the bias is the last entry."""
        gradient = two_points.gradient(np.array(theta))

        # atol covers the expected zeros, where a relative tolerance is meaningless.
        np.testing.assert_allclose(gradient, expected, rtol=1e-12, atol=1e-12)

    def test_gradient_matches_finite_differences(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        objective = CrossEntropy(*noisy_data)
        theta = np.array([0.5, -2.0, 1.0, 0.3])
        h = 1e-5

        expected = [
            (objective.value(theta + step) - objective.value(theta - step)) / (2 * h)
            for step in h * np.eye(4)
        ]

        # The truncation error is about h^2 = 1e-10 at most, and the rounding error in J divided
        # by h is about 1e-11.
        np.testing.assert_allclose(objective.gradient(theta), expected, rtol=0, atol=1e-9)

    def test_gradient_is_zero_at_the_closed_form_minimum(self) -> None:
        """With one binary feature, the best fit predicts the fraction of 1s in each group.

        The fractions are 1/4 for x = 0 and 3/4 for x = 1, so b = -log 3 and w + b = log 3.
        """
        x = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        y = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0])

        gradient = CrossEntropy(x[:, None], y).gradient(np.array([2 * np.log(3), -np.log(3)]))

        # The minimum is known exactly, so the only error is rounding.
        np.testing.assert_allclose(gradient, np.zeros(2), atol=1e-12)

    @pytest.mark.parametrize(
        ("indices", "expected"),
        [
            ([0], [-1 / 2, -1 / 2]),
            ([1], [1.0, 1 / 2]),
            ([0, 1], [1 / 4, 0.0]),
            ([0, 1, 1], [1 / 2, 1 / 6]),
        ],
        ids=["first", "second", "both", "second_repeated"],
    )
    def test_batch_gradient_averages_over_the_batch(
        self, indices: list[int], expected: list[float]
    ) -> None:
        """At theta = 0 each example gives (1/2 - y_i) (x_i, 1); the third is never in the batch."""
        objective = CrossEntropy(np.array([[1.0], [2.0], [100.0]]), np.array([1.0, 0.0, 1.0]))

        gradient = objective.gradient(np.zeros(2), np.array(indices))

        # atol covers the expected zero, where a relative tolerance is meaningless.
        np.testing.assert_allclose(gradient, expected, rtol=1e-12, atol=1e-12)

    def test_per_example_gradients_average_to_full_gradient(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        objective = CrossEntropy(*noisy_data)
        theta = np.array([0.5, -2.0, 1.0, 0.3])

        per_example = [objective.gradient(theta, np.array([i])) for i in range(30)]

        np.testing.assert_allclose(
            np.mean(per_example, axis=0), objective.gradient(theta), rtol=1e-10
        )

    @pytest.mark.parametrize(
        ("z", "y", "expected"),
        [
            (1000.0, 1.0, [0.0, 0.0]),
            (-1000.0, 0.0, [0.0, 0.0]),
            (-1000.0, 1.0, [-2.0, -1.0]),
            (1000.0, 0.0, [2.0, 1.0]),
        ],
        ids=["correct_1", "correct_0", "wrong_1", "wrong_0"],
    )
    def test_gradient_is_finite_without_warnings_for_large_scores(
        self, z: float, y: float, expected: list[float]
    ) -> None:
        """Here y_hat is 0 or 1 to within rounding, so the gradient for x = 2 is (y_hat - y) (2, 1).

        Computing y_hat as 1 / (1 + e^-z) would overflow at z = -1000.
        """
        objective = CrossEntropy(np.array([[2.0]]), np.array([y]))

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gradient = objective.gradient(np.array([z / 2, 0.0]))

        # atol covers the expected zeros, where a relative tolerance is meaningless.
        np.testing.assert_allclose(gradient, expected, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("indices", [None, np.array([4]), np.arange(7)], ids=["all", "1", "7"])
    def test_gradient_has_one_float_per_parameter(
        self, noisy_data: tuple[np.ndarray, np.ndarray], indices: np.ndarray | None
    ) -> None:
        gradient = CrossEntropy(*noisy_data).gradient(np.zeros(4), indices)

        assert gradient.shape == (4,)
        assert gradient.dtype == np.float64

    @pytest.mark.parametrize("indices", [None, np.array([5, 0, 5])], ids=["all", "batch"])
    def test_gradient_does_not_modify_its_inputs(
        self, noisy_data: tuple[np.ndarray, np.ndarray], indices: np.ndarray | None
    ) -> None:
        """The objective's own X is checked too, because it is a copy with a column of ones."""
        X, y = noisy_data
        theta = np.array([0.5, -2.0, 1.0, 0.3])
        objective = CrossEntropy(X, y)
        arrays = [X, y, theta, objective.X, objective.y]
        if indices is not None:
            arrays.append(indices)
        before = [array.copy() for array in arrays]

        objective.gradient(theta, indices)

        for array, array_before in zip(arrays, before, strict=True):
            np.testing.assert_array_equal(array, array_before)

    # With s_i = y_hat_i (1 - y_hat_i) and n = 2, the Hessian for x = (0, 1) is
    # [[s_2, s_2], [s_2, s_1 + s_2]] / 2. A prediction of 1/2 gives s = 1/4, and 3/4 gives
    # s = 3/16. The predictions at each theta are listed above the test of value.
    @pytest.mark.parametrize(
        ("theta", "expected"),
        [
            ([0.0, 0.0], [[1 / 8, 1 / 8], [1 / 8, 1 / 4]]),
            ([np.log(3), 0.0], [[3 / 32, 3 / 32], [3 / 32, 7 / 32]]),
            ([0.0, np.log(3)], [[3 / 32, 3 / 32], [3 / 32, 3 / 16]]),
        ],
        ids=["zero", "weight_only", "bias_only"],
    )
    def test_hessian_matches_hand_worked_numbers(
        self, two_points: CrossEntropy, theta: list[float], expected: list[list[float]]
    ) -> None:
        """The second derivative with respect to the bias is the bottom-right entry."""
        np.testing.assert_allclose(two_points.hessian(np.array(theta)), expected, rtol=1e-12)

    def test_hessian_matches_finite_differences_of_the_gradient(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        objective = CrossEntropy(*noisy_data)
        theta = np.array([0.5, -2.0, 1.0, 0.3])
        h = 1e-5

        expected = [
            (objective.gradient(theta + step) - objective.gradient(theta - step)) / (2 * h)
            for step in h * np.eye(4)
        ]

        # The truncation error is about h^2 = 1e-10 at most, and the rounding error in the
        # gradient divided by h is about 1e-11.
        np.testing.assert_allclose(objective.hessian(theta), expected, rtol=0, atol=1e-9)

    def test_hessian_at_zero_is_a_quarter_of_the_mean_outer_product(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """At theta = 0 every y_hat is 1/2, so S = I / 4 and H = X^T X / (4n)."""
        X, y = noisy_data
        X_with_ones = np.column_stack([X, np.ones(30)])

        hessian = CrossEntropy(X, y).hessian(np.zeros(4))

        np.testing.assert_allclose(hessian, X_with_ones.T @ X_with_ones / 120, rtol=1e-10)

    @pytest.mark.parametrize("n_examples", [30, 2], ids=["full_rank", "fewer_rows_than_columns"])
    def test_hessian_is_symmetric_and_positive_semi_definite(
        self, noisy_data: tuple[np.ndarray, np.ndarray], n_examples: int
    ) -> None:
        """With 2 examples and 4 parameters, H has rank 2, so two eigenvalues are exactly 0."""
        X, y = noisy_data

        hessian = CrossEntropy(X[:n_examples], y[:n_examples]).hessian(
            np.array([0.5, -2.0, 1.0, 0.3])
        )

        # The entries are below 1, so rounding errors in them, and in the eigenvalues, are a
        # few times 1e-16.
        np.testing.assert_allclose(hessian, hessian.T, rtol=0, atol=1e-14)
        assert np.linalg.eigvalsh(hessian).min() >= -1e-14

    @pytest.mark.parametrize("z", [1000.0, -1000.0], ids=["positive", "negative"])
    def test_hessian_is_finite_without_warnings_for_large_scores(self, z: float) -> None:
        """The scores are z and 0. The first prediction is certain, so it adds no curvature.

        The second example, x = 0, has s = 1/4 and adds only to the bias entry, 1/4 / 2.
        """
        objective = CrossEntropy(np.array([[2.0], [0.0]]), np.array([1.0, 0.0]))

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            hessian = objective.hessian(np.array([z / 2, 0.0]))

        # atol covers the expected zeros, where a relative tolerance is meaningless.
        np.testing.assert_allclose(hessian, [[0.0, 0.0], [0.0, 1 / 8]], rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("n_features", [1, 3])
    def test_hessian_has_one_row_and_column_per_parameter(
        self, noisy_data: tuple[np.ndarray, np.ndarray], n_features: int
    ) -> None:
        X, y = noisy_data

        hessian = CrossEntropy(X[:, :n_features], y).hessian(np.zeros(n_features + 1))

        assert hessian.shape == (n_features + 1, n_features + 1)
        assert hessian.dtype == np.float64

    def test_hessian_does_not_modify_its_inputs(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """The objective's own X is checked too, because it is a copy with a column of ones."""
        X, y = noisy_data
        theta = np.array([0.5, -2.0, 1.0, 0.3])
        objective = CrossEntropy(X, y)
        arrays = [X, y, theta, objective.X, objective.y]
        before = [array.copy() for array in arrays]

        objective.hessian(theta)

        for array, array_before in zip(arrays, before, strict=True):
            np.testing.assert_array_equal(array, array_before)

    def test_integer_labels_are_accepted(self) -> None:
        objective = CrossEntropy(np.array([[0.0], [1.0]]), np.array([1, 0]))

        # Same dataset and theta as the "weight_only" case above.
        np.testing.assert_allclose(
            objective.value(np.array([np.log(3), 0.0])), np.log(8) / 2, rtol=1e-12
        )

    def test_sizes_and_types(self, noisy_data: tuple[np.ndarray, np.ndarray]) -> None:
        """There are d + 1 = 4 parameters: one weight per feature, plus the bias."""
        objective = CrossEntropy(*noisy_data)

        assert objective.n_examples == 30
        assert objective.n_parameters == 4
        assert isinstance(objective.value(np.zeros(4)), float)

    @pytest.mark.parametrize("shape", [(3,), (3, 1, 1)], ids=["1d", "3d"])
    def test_x_not_2d_raises(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match="X must be 2-D"):
            CrossEntropy(np.ones(shape), np.ones(3))

    @pytest.mark.parametrize(
        "shape", [(2,), (4,), (3, 1), ()], ids=["too_short", "too_long", "2d", "scalar"]
    )
    def test_y_with_wrong_shape_raises(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match="y must have one entry per example"):
            CrossEntropy(np.ones((3, 2)), np.ones(shape))

    @pytest.mark.parametrize(
        "label", [-1.0, 2.0, 0.5, np.nan], ids=["minus_one", "two", "fraction", "nan"]
    )
    def test_labels_other_than_0_and_1_raise(self, label: float) -> None:
        with pytest.raises(ValueError, match="must be either 0 or 1"):
            CrossEntropy(np.ones((3, 2)), np.array([0.0, 1.0, label]))

    def test_inputs_are_not_modified(self, noisy_data: tuple[np.ndarray, np.ndarray]) -> None:
        X, y = noisy_data
        theta = np.array([0.5, -2.0, 1.0, 0.3])
        X_before, y_before, theta_before = X.copy(), y.copy(), theta.copy()

        CrossEntropy(X, y).value(theta)

        np.testing.assert_array_equal(X, X_before)
        np.testing.assert_array_equal(y, y_before)
        np.testing.assert_array_equal(theta, theta_before)


class TestSigmoid:
    def test_matches_hand_worked_numbers(self) -> None:
        """sigmoid(log(p / (1 - p))) = p, so log 3 gives 3/4 and log 9 gives 9/10."""
        z = np.array([0.0, np.log(3), -np.log(3), np.log(9)])

        y_hat = sigmoid(z)

        np.testing.assert_allclose(y_hat, [0.5, 0.75, 0.25, 0.9], rtol=1e-12)

    def test_is_accurate_for_very_negative_scores(self) -> None:
        """For very negative z, sigmoid(z) = e^z / (1 + e^z) is e^z to within rounding."""
        y_hat = sigmoid(np.array([-40.0, -100.0]))

        # The exponential multiplies the rounding error in z by |z|, giving about 1e-14.
        np.testing.assert_allclose(y_hat, np.exp([-40.0, -100.0]), rtol=1e-12)

    def test_is_finite_without_warnings_for_large_scores(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            y_hat = sigmoid(np.array([-1000.0, 1000.0]))

        # e^-1000 is below the smallest float, so the results are 0 and 1 to within rounding.
        np.testing.assert_allclose(y_hat, [0.0, 1.0], rtol=1e-12, atol=1e-12)

    def test_does_not_modify_its_input(self) -> None:
        z = np.array([-2.0, 0.0, 3.0])
        z_before = z.copy()

        sigmoid(z)

        np.testing.assert_array_equal(z, z_before)


def _solve_with_newton(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Minimise J with Newton's method (IRLS), as in the note, returning theta = (w, b).

    Ten steps from zero are enough for the dataset used here: the gradient norm is about 1e-17
    from the seventh step on.
    """
    A = np.column_stack([X, np.ones(len(X))])
    theta = np.zeros(A.shape[1])
    for _ in range(10):
        y_hat = 1 / (1 + np.exp(-(A @ theta)))
        hessian = (A.T * (y_hat * (1 - y_hat))) @ A / len(y)
        theta = theta - np.linalg.solve(hessian, A.T @ (y_hat - y) / len(y))
    return theta


class TestLogisticRegression:
    @pytest.fixture
    def three_points(self) -> tuple[np.ndarray, np.ndarray]:
        """The examples x = (0, 1, 2) with y = (0, 1, 1).

        At theta = 0 every y_hat is 1/2, so the gradient is (-1/2 - 2/2, 1/2 - 1/2 - 1/2) / 3
        = (-1/2, -1/6). One step of 6 log 3 goes to w = 3 log 3, b = log 3.
        """
        return np.array([[0.0], [1.0], [2.0]]), np.array([0.0, 1.0, 1.0])

    @pytest.fixture
    def one_step(self) -> BatchGradientDescent:
        """One step of 6 log 3, which gives round numbers on ``three_points``."""
        return BatchGradientDescent(learning_rate=6 * np.log(3), n_iter=1)

    def test_one_step_from_zeros_matches_hand_worked_numbers(
        self, three_points: tuple[np.ndarray, np.ndarray], one_step: BatchGradientDescent
    ) -> None:
        """J = log 2 at theta = 0. After the step, the scores are (1, 4, 7) log 3.

        The losses are then log(1 + 3) for y = 0, and log(1 + 3^-4) and log(1 + 3^-7) for y = 1.
        """
        model = LogisticRegression(one_step).fit(*three_points)

        J = (np.log(4) + np.log(1 + 3**-4) + np.log(1 + 3**-7)) / 3
        np.testing.assert_allclose(model.w_, [3 * np.log(3)], rtol=1e-10)
        np.testing.assert_allclose(model.b_, np.log(3), rtol=1e-10)
        np.testing.assert_allclose(model.result_.history, [np.log(2), J], rtol=1e-10)
        assert model.result_.n_iterations == 1
        assert not model.result_.converged

    def test_predict_proba_returns_the_probability_of_class_1(
        self, three_points: tuple[np.ndarray, np.ndarray], one_step: BatchGradientDescent
    ) -> None:
        """The probabilities are neither the scores z = Xw + b nor the class labels.

        For w = 3 log 3 and b = log 3, the scores at x = (-1, -1/3, 0) are (-2, 0, 1) log 3, so
        the probabilities are (1/10, 1/2, 3/4).
        """
        model = LogisticRegression(one_step).fit(*three_points)

        y_hat = model.predict_proba(np.array([[-1.0], [-1 / 3], [0.0]]))

        np.testing.assert_allclose(y_hat, [0.1, 0.5, 0.75], rtol=1e-10)

    def test_predict_returns_the_more_likely_class(
        self, three_points: tuple[np.ndarray, np.ndarray], one_step: BatchGradientDescent
    ) -> None:
        """For w = 3 log 3 and b = log 3, the boundary is at x = -1/3, where z = 0.

        At x = -1/4 the score is log(3) / 4 = 0.27 and the probability is 0.57, so comparing the
        score with 0.5, instead of the probability, would give the wrong class.
        """
        model = LogisticRegression(one_step).fit(*three_points)

        labels = model.predict(np.array([[-1.0], [-0.4], [-0.25], [0.0]]))

        np.testing.assert_array_equal(labels, [0, 0, 1, 1])

    def test_predict_gives_class_1_when_the_classes_are_equally_likely(self) -> None:
        """For x = (-1, 1) and y = (0, 1), the gradient at theta = 0 is (-1/2, 0).

        One step of 2 goes to exactly w = 1, b = 0, so z = 0 and y_hat = 1/2 at x = 0.
        """
        model = LogisticRegression(BatchGradientDescent(learning_rate=2, n_iter=1))
        model.fit(np.array([[-1.0], [1.0]]), np.array([0.0, 1.0]))

        labels = model.predict(np.array([[0.0]]))

        np.testing.assert_array_equal(labels, [1])

    def test_recovers_the_fraction_of_1s_in_each_group(self) -> None:
        """With one binary feature, the best fit predicts the fraction of 1s in each group.

        The fractions are 1/4 for x = 0 and 3/4 for x = 1, so b = -log 3 and w + b = log 3.
        """
        x = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        y = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
        optimiser = BatchGradientDescent(learning_rate=3, tolerance=1e-10)

        model = LogisticRegression(optimiser).fit(x[:, None], y)

        assert model.result_.converged
        # Near the minimum, the error is at most the gradient norm (below 1e-10) divided by the
        # smallest eigenvalue of the Hessian there, (3/32) [[1, 1], [1, 2]], which is 0.0358.
        # The probabilities are less sensitive still, because the sigmoid's slope is at most 1/4.
        np.testing.assert_allclose(model.w_, [2 * np.log(3)], rtol=0, atol=3e-9)
        np.testing.assert_allclose(model.b_, -np.log(3), rtol=0, atol=3e-9)
        np.testing.assert_allclose(
            model.predict_proba(np.array([[0.0], [1.0]])), [0.25, 0.75], rtol=0, atol=3e-9
        )

    def test_batch_gradient_descent_agrees_with_newtons_method(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """There is no closed form, but J is convex, so both methods find the same minimum."""
        theta_hat = _solve_with_newton(*noisy_data)
        optimiser = BatchGradientDescent(learning_rate=4, tolerance=1e-10)

        model = LogisticRegression(optimiser).fit(*noisy_data)

        assert model.result_.converged
        # Near the minimum, the error is at most the gradient norm (below 1e-10) divided by the
        # smallest eigenvalue of the Hessian there, which is 0.0273 for this dataset.
        np.testing.assert_allclose(model.w_, theta_hat[:-1], rtol=0, atol=4e-9)
        np.testing.assert_allclose(model.b_, theta_hat[-1], rtol=0, atol=4e-9)

    def test_one_newton_step_matches_hand_worked_numbers(
        self, three_points: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """At theta = 0, H = X^T X / 12 = [[5, 3], [3, 3]] / 12 and grad J = (-1/2, -1/6).

        H^-1 = 2 [[3, -3], [-3, 5]], so the step -H^-1 grad J is (2, -4/3).
        """
        model = LogisticRegression(NewtonsMethod(n_iter=1)).fit(*three_points)

        np.testing.assert_allclose(model.w_, [2.0], rtol=1e-10)
        np.testing.assert_allclose(model.b_, -4 / 3, rtol=1e-10)

    def test_newtons_method_matches_the_reference_solution(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        theta_hat = _solve_with_newton(*noisy_data)

        model = LogisticRegression(NewtonsMethod(tolerance=1e-10)).fit(*noisy_data)

        assert model.result_.converged
        # The error is at most the gradient norm (below 1e-10) divided by the smallest
        # eigenvalue of the Hessian at the minimum, which is 0.0273 for this dataset.
        np.testing.assert_allclose(model.w_, theta_hat[:-1], rtol=0, atol=4e-9)
        np.testing.assert_allclose(model.b_, theta_hat[-1], rtol=0, atol=4e-9)

    def test_newtons_method_agrees_with_gradient_descent_in_far_fewer_iterations(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """The note says that Newton's method typically needs fewer than 10 iterations."""
        newton = LogisticRegression(NewtonsMethod(tolerance=1e-10)).fit(*noisy_data)
        descent = LogisticRegression(BatchGradientDescent(learning_rate=4, tolerance=1e-10)).fit(
            *noisy_data
        )

        assert newton.result_.converged
        assert descent.result_.converged
        assert newton.result_.n_iterations < 10
        assert descent.result_.n_iterations > 10 * newton.result_.n_iterations
        # Each is within 1e-10 / 0.0273 = 3.7e-9 of the minimum, as in the tests above, so
        # they are within twice that of each other.
        np.testing.assert_allclose(newton.w_, descent.w_, rtol=0, atol=8e-9)
        np.testing.assert_allclose(newton.b_, descent.b_, rtol=0, atol=8e-9)

    def test_gradient_is_near_zero_at_the_newton_fit(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """The gradient X^T (y_hat - y) / n is worked out here, not by the objective."""
        X, y = noisy_data
        tolerance = 1e-10

        model = LogisticRegression(NewtonsMethod(tolerance=tolerance)).fit(X, y)

        residuals = 1 / (1 + np.exp(-(X @ model.w_ + model.b_))) - y
        gradient = np.append(X.T @ residuals, residuals.sum()) / 30
        # The optimiser stops once the norm is below its tolerance.
        assert np.linalg.norm(gradient) < tolerance

    def test_duplicated_feature_raises_with_newtons_method(self) -> None:
        """Two equal columns of X give two equal columns of H, so H is singular.

        With x = (0, 0, 2, 2), the entries of H at theta = 0 are 1/2 and 1/4, so the
        elimination has no rounding error. On other data, rounding could hide the singularity.
        """
        x = np.array([0.0, 0.0, 2.0, 2.0])
        y = np.array([0.0, 1.0, 1.0, 1.0])

        with pytest.raises(np.linalg.LinAlgError, match="Singular matrix"):
            LogisticRegression(NewtonsMethod()).fit(np.column_stack([x, x]), y)

    def test_weights_keep_growing_on_separable_data(self) -> None:
        """For x = (-1, 1) and y = (0, 1), J = log(1 + e^-w) falls towards 0 but has no minimum.

        The gradient also shrinks towards 0, so a much longer run would stop and count as
        converged. These runs are short enough to use every iteration.
        """
        X, y = np.array([[-1.0], [1.0]]), np.array([0.0, 1.0])

        short = LogisticRegression(BatchGradientDescent(learning_rate=1, n_iter=100)).fit(X, y)
        long = LogisticRegression(BatchGradientDescent(learning_rate=1, n_iter=1000)).fit(X, y)

        assert not long.result_.converged
        assert long.w_[0] > short.w_[0] > 0
        assert np.all(np.diff(long.result_.history) < 0)

    def test_newtons_method_can_count_as_converged_on_separable_data(self) -> None:
        """For x = (-1, 1) and y = (0, 1), the gradient is (-1 / (1 + e^w), 0), which is never 0.

        Each Newton step is w <- w + 1 + e^-w, so w = 2 after one step and grows by just over 1
        after that. The norm is below 1e-5 once w > log(1e5 - 1) = 11.51, at the 11th step.
        """
        X, y = np.array([[-1.0], [1.0]]), np.array([0.0, 1.0])

        model = LogisticRegression(NewtonsMethod(tolerance=1e-5)).fit(X, y)

        assert model.result_.converged
        assert model.result_.n_iterations == 11
        assert model.w_[0] > np.log(1e5 - 1)
        assert np.all(np.diff(model.result_.history) < 0)

    def test_predict_proba_is_finite_without_warnings_for_large_scores(
        self, three_points: tuple[np.ndarray, np.ndarray], one_step: BatchGradientDescent
    ) -> None:
        """Computing y_hat as 1 / (1 + e^-z) would overflow at z = -2999 log 3."""
        model = LogisticRegression(one_step).fit(*three_points)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            y_hat = model.predict_proba(np.array([[-1000.0], [1000.0]]))

        # e^-3000 is below the smallest float, so the results are 0 and 1 to within rounding.
        np.testing.assert_allclose(y_hat, [0.0, 1.0], rtol=1e-12, atol=1e-12)

    def test_result_and_parameters_come_from_the_same_run(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """Batches are shuffled differently in each run, so a second run would not match."""
        optimiser = MiniBatchGradientDescent(n_iter=5, rng=np.random.default_rng(1))

        model = LogisticRegression(optimiser).fit(*noisy_data)

        np.testing.assert_array_equal(model.result_.theta, [*model.w_, model.b_])

    def test_optimiser_runs_once_per_fit(self, noisy_data: tuple[np.ndarray, np.ndarray]) -> None:
        optimiser = _CountingGradientDescent(n_iter=2)
        model = LogisticRegression(optimiser)

        model.fit(*noisy_data)
        assert optimiser.n_runs == 1
        model.fit(*noisy_data)
        assert optimiser.n_runs == 2

    def test_refitting_starts_again_from_zeros(
        self, three_points: tuple[np.ndarray, np.ndarray], one_step: BatchGradientDescent
    ) -> None:
        """Swapping the classes flips the sign of the gradient at theta = 0, and so of the step."""
        X, y = three_points
        model = LogisticRegression(one_step).fit(X, y)

        model.fit(X, 1 - y)

        np.testing.assert_allclose(model.w_, [-3 * np.log(3)], rtol=1e-10)
        np.testing.assert_allclose(model.b_, -np.log(3), rtol=1e-10)

    def test_labels_other_than_0_and_1_raise_and_keep_the_previous_fit(
        self, three_points: tuple[np.ndarray, np.ndarray], one_step: BatchGradientDescent
    ) -> None:
        """Labels of -1 and 1 are a common alternative, which this model does not accept."""
        X, y = three_points
        model = LogisticRegression(one_step).fit(X, y)

        with pytest.raises(ValueError, match="must be either 0 or 1"):
            model.fit(X, 2 * y - 1)

        np.testing.assert_allclose(
            model.predict_proba(np.array([[-1.0], [0.0]])), [0.1, 0.75], rtol=1e-10
        )

    def test_predict_proba_before_fit_raises(self) -> None:
        model = LogisticRegression(BatchGradientDescent())

        with pytest.raises(ValueError, match="not fitted yet"):
            model.predict_proba(np.ones((4, 3)))

    @pytest.mark.parametrize(
        "shape",
        [(4, 2), (4, 4), (3,), (4, 3, 1)],
        ids=["too_few_features", "too_many_features", "one_example_1d", "3d"],
    )
    def test_predict_proba_with_x_of_the_wrong_shape_raises(
        self, noisy_data: tuple[np.ndarray, np.ndarray], shape: tuple[int, ...]
    ) -> None:
        """A 1-D example of length d would otherwise give one number instead of an array."""
        model = LogisticRegression(BatchGradientDescent(n_iter=2)).fit(*noisy_data)

        with pytest.raises(
            ValueError, match=re.escape(f"expected shape (n_examples, 3), got {shape}")
        ):
            model.predict_proba(np.ones(shape))

    def test_optimiser_is_required(self) -> None:
        """There is no closed-form solution to fall back on, unlike in linear regression."""
        with pytest.raises(TypeError, match="optimiser"):
            LogisticRegression()  # pyright: ignore[reportCallIssue]

    @pytest.mark.parametrize(
        "optimiser", [None, BatchGradientDescent], ids=["none", "class_not_instance"]
    )
    def test_optimiser_that_is_not_an_instance_raises(self, optimiser: object) -> None:
        """The error comes from the constructor, not later from fit."""
        with pytest.raises(TypeError, match="^optimiser must be an Optimiser instance"):
            LogisticRegression(optimiser)  # pyright: ignore[reportArgumentType]

    def test_fitted_parameters_have_the_right_shape_and_type(
        self, noisy_data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        model = LogisticRegression(BatchGradientDescent(n_iter=2)).fit(*noisy_data)

        assert model.w_.shape == (3,)
        assert type(model.b_) is float  # np.float64 is a subclass, so isinstance would allow it

    @pytest.mark.parametrize("n_examples", [4, 1, 0], ids=["4", "1", "no_rows"])
    def test_predictions_have_one_entry_per_example(
        self, noisy_data: tuple[np.ndarray, np.ndarray], n_examples: int
    ) -> None:
        """Labels are integers, and probabilities are floats."""
        model = LogisticRegression(BatchGradientDescent(n_iter=2)).fit(*noisy_data)
        X = np.ones((n_examples, 3))

        labels, y_hat = model.predict(X), model.predict_proba(X)

        assert labels.shape == (n_examples,)
        assert np.issubdtype(labels.dtype, np.integer)
        assert y_hat.shape == (n_examples,)
        assert y_hat.dtype == np.float64

    def test_inputs_are_not_modified(self, noisy_data: tuple[np.ndarray, np.ndarray]) -> None:
        X, y = noisy_data
        X_before, y_before = X.copy(), y.copy()

        model = LogisticRegression(BatchGradientDescent(n_iter=2)).fit(X, y)
        model.predict(X)
        model.predict_proba(X)

        np.testing.assert_array_equal(X, X_before)
        np.testing.assert_array_equal(y, y_before)
