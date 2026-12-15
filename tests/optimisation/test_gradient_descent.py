"""Tests for the gradient descent optimisers in ``noblackbox.optimisation.gradient_descent``."""

from __future__ import annotations

import numpy as np
import pytest

from noblackbox.optimisation.base import Objective
from noblackbox.optimisation.gradient_descent import (
    BatchGradientDescent,
    GradientDescent,
    MiniBatchGradientDescent,
    StochasticGradientDescent,
)


class _MeanSquaredError(Objective):
    """J = mean((X theta - y)^2), with gradient 2/n X^T (X theta - y)."""

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = X
        self.y = y

    @property
    def n_examples(self) -> int:
        return self.X.shape[0]

    @property
    def n_parameters(self) -> int:
        return self.X.shape[1]

    def value(self, theta: np.ndarray) -> float:
        return float(np.mean((self.X @ theta - self.y) ** 2))

    def gradient(self, theta: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
        X, y = (self.X, self.y) if indices is None else (self.X[indices], self.y[indices])
        return 2 / len(y) * X.T @ (X @ theta - y)


class _RecordingObjective(_MeanSquaredError):
    """J = mean((theta - i)^2) over the examples i = 0, ..., n - 1, recording each batch."""

    def __init__(self, n_examples: int) -> None:
        super().__init__(np.ones((n_examples, 1)), np.arange(n_examples, dtype=float))
        self.calls: list[list[int] | None] = []

    def gradient(self, theta: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
        self.calls.append(None if indices is None else indices.tolist())
        return super().gradient(theta, indices)

    def epochs(self) -> list[list[list[int]]]:
        """Return the batches of each epoch.

        The convergence check asks for the full gradient (None) before the first epoch and
        after every epoch, so each None closes one epoch and opens the next.
        """
        epochs: list[list[list[int]]] = []
        for batch in self.calls:
            if batch is None:
                epochs.append([])
            else:
                epochs[-1].append(batch)
        return epochs[:-1]


class TestGradientDescent:
    def test_settings_are_stored(self) -> None:
        rng = np.random.default_rng(0)

        optimiser = GradientDescent(
            learning_rate=0.5, batch_size=3, n_iter=7, tolerance=0.25, rng=rng
        )

        assert optimiser.learning_rate == 0.5
        assert optimiser.batch_size == 3
        assert optimiser.n_iter == 7
        assert optimiser.tolerance == 0.25
        assert optimiser.rng is rng

    @pytest.mark.parametrize(
        ("seed", "order", "expected"),
        [(0, [0, 1], [1.12, 0.71]), (3, [1, 0], [1.15, 0.65])],
        ids=["in_order", "reversed"],
    )
    def test_parameters_are_updated_after_each_batch(
        self, seed: int, order: list[int], expected: list[float]
    ) -> None:
        """The examples are x = 1, 2 with y = 2x + 1, and theta = (w, b) starts at 0.

        With B = 1, each update subtracts 0.05 * 2 * residual * (x, 1). In order, the residuals
        are -3 then -4.1, so theta is (0.3, 0.3) then (1.12, 0.71). Reversed, they are -5 then
        -1.5, so theta is (1, 0.5) then (1.15, 0.65). Evaluating both gradients at the initial
        theta would give (1.3, 0.8) in either order.
        """
        # The order each seed gives, checked here so that a change is easy to diagnose.
        assert np.random.default_rng(seed).permutation(2).tolist() == order
        objective = _MeanSquaredError(np.array([[1.0, 1.0], [2.0, 1.0]]), np.array([3.0, 5.0]))
        optimiser = GradientDescent(
            learning_rate=0.05, batch_size=1, n_iter=1, rng=np.random.default_rng(seed)
        )

        result = optimiser.minimise(objective, np.zeros(2))

        np.testing.assert_allclose(result.theta, expected, rtol=1e-10)

    @pytest.mark.parametrize(
        ("n_examples", "batch_size", "sizes"),
        [(3, 1, [1, 1, 1]), (6, 3, [3, 3]), (7, 3, [3, 3, 1]), (7, 6, [6, 1])],
        ids=["single_examples", "divides_n", "smaller_last_batch", "one_left_over"],
    )
    def test_each_epoch_uses_every_example_once(
        self, n_examples: int, batch_size: int, sizes: list[int]
    ) -> None:
        objective = _RecordingObjective(n_examples)
        optimiser = GradientDescent(
            batch_size=batch_size, n_iter=3, tolerance=0, rng=np.random.default_rng(0)
        )

        optimiser.minimise(objective, np.zeros(1))

        epochs = objective.epochs()
        assert len(epochs) == 3
        for batches in epochs:
            assert [len(batch) for batch in batches] == sizes
            assert sorted(sum(batches, [])) == list(range(n_examples))

    def test_each_epoch_is_shuffled_afresh(self) -> None:
        """Two shuffles of 30 examples agree with probability 1 / 30!, i.e. never."""
        objective = _RecordingObjective(30)
        optimiser = GradientDescent(
            batch_size=10, n_iter=3, tolerance=0, rng=np.random.default_rng(0)
        )

        optimiser.minimise(objective, np.zeros(1))

        orders = [sum(batches, []) for batches in objective.epochs()]
        first, second, third = orders
        assert list(range(30)) not in orders
        assert first != second
        assert second != third
        assert first != third

    @pytest.mark.parametrize("batch_size", [None, 2, 5], ids=["none", "n", "more_than_n"])
    def test_whole_dataset_batch_is_one_full_update_without_shuffling(
        self, batch_size: int | None
    ) -> None:
        """Two iterations on the data from the hand-worked example in TestBatchGradientDescent."""
        objective = _MeanSquaredError(np.array([[1.0, 1.0], [2.0, 1.0]]), np.array([3.0, 5.0]))
        rng = np.random.default_rng(0)
        optimiser = GradientDescent(learning_rate=0.1, batch_size=batch_size, n_iter=2, rng=rng)

        result = optimiser.minimise(objective, np.zeros(2))

        np.testing.assert_allclose(result.theta, [1.71, 1.05], rtol=1e-10)
        # An unchanged state means that nothing was drawn from the generator.
        assert rng.bit_generator.state == np.random.default_rng(0).bit_generator.state

    def test_mini_batches_get_close_to_the_least_squares_solution(self) -> None:
        rng = np.random.default_rng(0)
        X = np.column_stack([rng.normal(size=(30, 2)), np.ones(30)])
        y = X @ np.array([2.0, -1.0, 1.0]) + rng.normal(scale=0.1, size=30)
        theta_hat = np.linalg.lstsq(X, y)[0]
        learning_rate = 0.01
        optimiser = GradientDescent(
            learning_rate=learning_rate, batch_size=10, n_iter=500, rng=np.random.default_rng(1)
        )

        result = optimiser.minimise(_MeanSquaredError(X, y), np.zeros(3))

        # The batch gradients at theta_hat are not zero, but they cancel over an epoch, so theta
        # hovers around theta_hat by about the distance the 3 updates of one epoch can move it
        # there. That is at most 3 * learning_rate * the largest per-example gradient norm.
        gradient_norms = np.linalg.norm(2 * (X @ theta_hat - y)[:, None] * X, axis=1)
        atol = 3 * learning_rate * gradient_norms.max()
        np.testing.assert_allclose(result.theta, theta_hat, rtol=0, atol=atol)

    def test_same_seed_gives_the_same_run(self) -> None:
        first, second = (
            GradientDescent(batch_size=3, n_iter=5, rng=np.random.default_rng(0)).minimise(
                _RecordingObjective(7), np.zeros(1)
            )
            for _ in range(2)
        )

        np.testing.assert_allclose(second.theta, first.theta, rtol=1e-10)
        np.testing.assert_allclose(second.history, first.history, rtol=1e-10)

    def test_default_generators_are_unseeded(self) -> None:
        """Two unseeded shuffles of 30 examples agree with probability 1 / 30!, i.e. never."""
        objectives = [_RecordingObjective(30), _RecordingObjective(30)]

        for objective in objectives:
            GradientDescent(batch_size=10, n_iter=1).minimise(objective, np.zeros(1))

        assert objectives[0].epochs() != objectives[1].epochs()

    @pytest.mark.parametrize("learning_rate", [0, -0.1, float("nan")])
    def test_non_positive_or_nan_learning_rate_raises(self, learning_rate: float) -> None:
        with pytest.raises(
            ValueError, match=f"learning_rate must be positive, got {learning_rate}"
        ):
            GradientDescent(learning_rate=learning_rate)

    @pytest.mark.parametrize("batch_size", [0, -1])
    def test_batch_size_below_one_raises(self, batch_size: int) -> None:
        with pytest.raises(ValueError, match=f"batch_size must be at least 1, got {batch_size}"):
            GradientDescent(batch_size=batch_size)


class TestBatchGradientDescent:
    def test_settings_are_stored(self) -> None:
        optimiser = BatchGradientDescent(learning_rate=0.5, n_iter=7, tolerance=0.25)

        assert optimiser.learning_rate == 0.5
        assert optimiser.n_iter == 7
        assert optimiser.tolerance == 0.25

    @pytest.mark.parametrize(
        ("n_iter", "expected"), [(1, [1.3, 0.8]), (2, [1.71, 1.05])], ids=["one", "two"]
    )
    def test_each_iteration_is_one_full_gradient_update(
        self, n_iter: int, expected: list[float]
    ) -> None:
        """The examples are x = 1, 2 with y = 2x + 1, and theta = (w, b) starts at 0.

        The residuals are (-3, -5), then (-0.9, -1.6), so the full gradients are (-13, -8),
        then (-4.1, -2.5). Using one example at a time, or a different number of updates per
        iteration, gives different parameters.
        """
        objective = _MeanSquaredError(np.array([[1.0, 1.0], [2.0, 1.0]]), np.array([3.0, 5.0]))
        optimiser = BatchGradientDescent(learning_rate=0.1, n_iter=n_iter)

        result = optimiser.minimise(objective, np.zeros(2))

        assert result.n_iterations == n_iter
        np.testing.assert_allclose(result.theta, expected, rtol=1e-10)

    def test_converges_to_the_least_squares_solution(self) -> None:
        rng = np.random.default_rng(0)
        X = np.column_stack([rng.normal(size=(30, 2)), np.ones(30)])
        y = X @ np.array([2.0, -1.0, 1.0]) + rng.normal(scale=0.1, size=30)
        theta_hat = np.linalg.lstsq(X, y)[0]
        tolerance = 1e-6
        optimiser = BatchGradientDescent(learning_rate=0.1, n_iter=1000, tolerance=tolerance)

        result = optimiser.minimise(_MeanSquaredError(X, y), np.zeros(3))

        assert result.converged is True
        # H (theta - theta_hat) equals the gradient, where H = 2/n X^T X is the Hessian, so the
        # error is at most the gradient norm (below tolerance) over the smallest eigenvalue of H.
        atol = tolerance / np.linalg.eigvalsh(2 / 30 * X.T @ X).min()
        np.testing.assert_allclose(result.theta, theta_hat, rtol=0, atol=atol)


class TestStochasticGradientDescent:
    def test_settings_are_stored(self) -> None:
        optimiser = StochasticGradientDescent(learning_rate=0.5, n_iter=7, tolerance=0.25)

        assert optimiser.learning_rate == 0.5
        assert optimiser.batch_size == 1
        assert optimiser.n_iter == 7
        assert optimiser.tolerance == 0.25

    def test_each_epoch_makes_one_update_per_example(self) -> None:
        objective = _RecordingObjective(5)

        StochasticGradientDescent(n_iter=2, tolerance=0).minimise(objective, np.zeros(1))

        sizes = [[len(batch) for batch in batches] for batches in objective.epochs()]
        assert sizes == [[1, 1, 1, 1, 1]] * 2


class TestMiniBatchGradientDescent:
    def test_settings_are_stored(self) -> None:
        optimiser = MiniBatchGradientDescent(
            learning_rate=0.5, batch_size=3, n_iter=7, tolerance=0.25
        )

        assert optimiser.learning_rate == 0.5
        assert optimiser.batch_size == 3
        assert optimiser.n_iter == 7
        assert optimiser.tolerance == 0.25

    @pytest.mark.parametrize(
        ("n_examples", "expected"),
        [(6, [3, 3]), (7, [3, 3, 1])],
        ids=["divides_n", "smaller_last_batch"],
    )
    def test_each_epoch_makes_one_update_per_batch(
        self, n_examples: int, expected: list[int]
    ) -> None:
        """With B = 3, an epoch makes ceil(n / 3) updates."""
        objective = _RecordingObjective(n_examples)

        MiniBatchGradientDescent(batch_size=3, n_iter=2, tolerance=0).minimise(
            objective, np.zeros(1)
        )

        sizes = [[len(batch) for batch in batches] for batches in objective.epochs()]
        assert sizes == [expected] * 2

    @pytest.mark.parametrize("batch_size", [None, 0, -1])
    def test_invalid_batch_size_raises(self, batch_size: int | None) -> None:
        with pytest.raises(ValueError, match="batch_size"):
            MiniBatchGradientDescent(batch_size=batch_size)


@pytest.mark.parametrize("optimiser_class", [StochasticGradientDescent, MiniBatchGradientDescent])
def test_seed_of_the_generator_determines_the_run(
    optimiser_class: type[StochasticGradientDescent] | type[MiniBatchGradientDescent],
) -> None:
    """Shuffles of 30 examples from different seeds agree with probability 1 / 30!, i.e. never."""
    objectives, thetas = [], []

    for seed in (0, 0, 1):
        objective = _RecordingObjective(30)
        optimiser = optimiser_class(n_iter=2, tolerance=0, rng=np.random.default_rng(seed))
        thetas.append(optimiser.minimise(objective, np.zeros(1)).theta)
        objectives.append(objective)

    first, same_seed, different_seed = (objective.epochs() for objective in objectives)
    assert same_seed == first
    np.testing.assert_allclose(thetas[1], thetas[0], rtol=1e-10)
    assert different_seed != first
