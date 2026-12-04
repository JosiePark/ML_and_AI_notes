"""Tests for ``ml_and_ai_notes.optimisation.gradient_descent``.

The shared training loop (batching, history, early stopping, shape checks) is
tested in ``test_base.py``. These tests cover only what each subclass adds:
its fixed ``batch_size``, its constructor, and its update rule
:math:`\\theta \\leftarrow \\theta - \\eta \\, \\mathbf{g}`.
"""

from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from ml_and_ai_notes.optimisation.base import Optimiser
from ml_and_ai_notes.optimisation.gradient_descent import (
    BatchGradientDescent,
    MiniBatchGradientDescent,
    StochasticGradientDescent,
)

ALL_CLASSES = [BatchGradientDescent, StochasticGradientDescent, MiniBatchGradientDescent]
ALL_IDS = ["batch", "sgd", "mini-batch"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _GradSpy:
    """A ``grad_fn`` that records the batches it receives and returns a fixed gradient."""

    def __init__(self, grad: np.ndarray | None = None) -> None:
        self.grad = grad
        self.y_batches: list[np.ndarray] = []
        self.X_shapes: list[tuple[int, ...]] = []

    def __call__(self, params: np.ndarray, X_batch: np.ndarray, y_batch: np.ndarray) -> np.ndarray:
        self.y_batches.append(y_batch.copy())
        self.X_shapes.append(X_batch.shape)
        return np.zeros_like(params) if self.grad is None else self.grad.copy()


def _indexed_data(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """``X[i] = [i, -i]`` and ``y[i] = i``, so each batch shows which rows it holds."""
    idx = np.arange(n_samples, dtype=np.float64)
    return np.column_stack([idx, -idx]), idx.copy()


def _design(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones, matching the params layout ``[b, w_1, ..., w_p]``."""
    return np.column_stack([np.ones(X.shape[0]), X])


def _mse_grad(params: np.ndarray, X_batch: np.ndarray, y_batch: np.ndarray) -> np.ndarray:
    r"""Gradient of the batch MSE, :math:`-\frac{2}{B} \tilde{X}^T (y - \tilde{X}\theta)`."""
    Xt = _design(X_batch)
    return -2.0 / len(y_batch) * Xt.T @ (y_batch - Xt @ params)


@pytest.fixture
def regression_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A small, well-conditioned problem ``y = 1 + 2 x_1 - 3 x_2`` (+ noise).

    Returns ``X`` of shape (40, 2), noisy targets, and noiseless targets.
    The design matrix (with the column of ones) has condition number ~1.3.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2))
    y_clean = 1.0 + X @ np.array([2.0, -3.0])
    y_noisy = y_clean + 0.1 * rng.normal(size=40)
    return X, y_noisy, y_clean


# ---------------------------------------------------------------------------
# Package exports
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "BatchGradientDescent",
        "StochasticGradientDescent",
        "MiniBatchGradientDescent",
        "Optimiser",
        "OptimisationResult",
    ],
)
def test_public_names_importable_from_optimisation_package(name: str) -> None:
    import ml_and_ai_notes.optimisation as optimisation
    from ml_and_ai_notes.optimisation import base, gradient_descent

    exported = getattr(optimisation, name)

    assert name in optimisation.__all__
    source = gradient_descent if hasattr(gradient_descent, name) else base
    assert exported is getattr(source, name)


# ---------------------------------------------------------------------------
# Behaviour common to all three classes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", ALL_CLASSES, ids=ALL_IDS)
def test_is_concrete_subclass_of_optimiser(cls: type[Optimiser]) -> None:
    optimiser = cls()

    assert isinstance(optimiser, Optimiser)


@pytest.mark.parametrize("cls", ALL_CLASSES, ids=ALL_IDS)
def test_default_hyperparameters(cls: type[Optimiser]) -> None:
    optimiser = cls()

    assert optimiser.learning_rate == 0.01
    assert optimiser.n_epochs == 100
    assert optimiser.tol is None
    assert isinstance(optimiser.rng, np.random.Generator)


@pytest.mark.parametrize("cls", ALL_CLASSES, ids=ALL_IDS)
def test_constructor_arguments_are_stored(cls: type[Optimiser]) -> None:
    optimiser = cls(learning_rate=0.05, n_epochs=7, tol=1e-3)

    assert optimiser.learning_rate == 0.05
    assert optimiser.n_epochs == 7
    assert optimiser.tol == 1e-3


@pytest.mark.parametrize("cls", ALL_CLASSES, ids=ALL_IDS)
@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"learning_rate": -0.1}, "learning_rate"),
        ({"n_epochs": 0}, "n_epochs"),
        ({"tol": -1e-3}, "tol"),
    ],
    ids=["zero-learning-rate", "negative-learning-rate", "zero-epochs", "negative-tol"],
)
def test_invalid_arguments_raise(cls: type[Optimiser], kwargs: dict, name: str) -> None:
    """Validation is inherited from ``Optimiser``, so it must still apply here."""
    with pytest.raises(ValueError, match=name):
        cls(**kwargs)


def test_update_rule_hand_derived_with_param_dependent_gradient() -> None:
    r"""Batch GD on :math:`J = \tfrac12 \lVert\theta\rVert^2`, whose gradient is :math:`\theta`.

    With :math:`\eta = 0.25` each update is :math:`\theta \leftarrow 0.75\,\theta`,
    so after 3 epochs (3 updates) :math:`\theta_3 = 0.421875\,\theta_0`.
    """
    X, y = _indexed_data(4)
    params0 = np.array([4.0, -8.0])
    optimiser = BatchGradientDescent(learning_rate=0.25, n_epochs=3)

    result = optimiser.minimise(lambda p, Xb, yb: p, params0, X, y)

    # 0.75**3 * [4, -8] = [1.6875, -3.375]; exact in binary, tolerance only for safety.
    np.testing.assert_allclose(result.params, [1.6875, -3.375], rtol=1e-12)


@pytest.mark.parametrize(
    ("make_optimiser", "expected"),
    [
        # 3 samples, 2 epochs, constant g = [1, -2], eta = 0.1, theta_0 = [0.5, 0.5].
        # Batch: 1 update/epoch -> 2 updates -> theta_0 - 0.2 g = [0.3, 0.9].
        (lambda: BatchGradientDescent(learning_rate=0.1, n_epochs=2), [0.3, 0.9]),
        # SGD: 3 updates/epoch -> 6 updates -> theta_0 - 0.6 g = [-0.1, 1.7].
        (
            lambda: StochasticGradientDescent(
                learning_rate=0.1, n_epochs=2, rng=np.random.default_rng(0)
            ),
            [-0.1, 1.7],
        ),
        # Mini-batch B=2: ceil(3/2) = 2 updates/epoch -> 4 updates -> theta_0 - 0.4 g = [0.1, 1.3].
        (
            lambda: MiniBatchGradientDescent(
                batch_size=2, learning_rate=0.1, n_epochs=2, rng=np.random.default_rng(0)
            ),
            [0.1, 1.3],
        ),
    ],
    ids=ALL_IDS,
)
def test_update_rule_with_constant_gradient(make_optimiser, expected) -> None:
    """Each update subtracts ``learning_rate * grad``, once per batch."""
    X, y = _indexed_data(3)
    spy = _GradSpy(grad=np.array([1.0, -2.0]))
    optimiser = make_optimiser()

    result = optimiser.minimise(spy, np.array([0.5, 0.5]), X, y)

    # A few additions of multiples of 0.1, so only round-off differs.
    np.testing.assert_allclose(result.params, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("make_optimiser", "expected_sizes"),
    [
        (lambda: BatchGradientDescent(n_epochs=3), [10]),
        (lambda: StochasticGradientDescent(n_epochs=3, rng=np.random.default_rng(0)), [1] * 10),
        (
            lambda: MiniBatchGradientDescent(4, n_epochs=3, rng=np.random.default_rng(0)),
            [4, 4, 2],
        ),
        (lambda: MiniBatchGradientDescent(n_epochs=3, rng=np.random.default_rng(0)), [10]),
    ],
    ids=["batch", "sgd", "mini-batch-4", "mini-batch-default-32-exceeds-n"],
)
def test_updates_per_epoch(make_optimiser, expected_sizes) -> None:
    """1 update per epoch for batch, n for SGD, ceil(n/B) for mini-batch (n=10)."""
    X, y = _indexed_data(10)
    spy = _GradSpy()
    optimiser = make_optimiser()

    optimiser.minimise(spy, np.zeros(2), X, y)

    assert [len(y_batch) for y_batch in spy.y_batches] == expected_sizes * 3


# ---------------------------------------------------------------------------
# Convergence to the least-squares solution
# ---------------------------------------------------------------------------


def test_batch_converges_to_least_squares_on_noisy_data(regression_data) -> None:
    X, y, _ = regression_data
    expected = np.linalg.lstsq(_design(X), y, rcond=None)[0]
    optimiser = BatchGradientDescent(learning_rate=0.1, n_epochs=500)

    result = optimiser.minimise(_mse_grad, np.zeros(3), X, y)

    # Exact gradient and a well-conditioned problem: each epoch shrinks the error
    # by at most ~0.8, so after 500 epochs it is at round-off level.
    np.testing.assert_allclose(result.params, expected, atol=1e-8)


@pytest.mark.parametrize(
    "make_optimiser",
    [
        lambda: StochasticGradientDescent(
            learning_rate=0.02, n_epochs=500, rng=np.random.default_rng(1)
        ),
        lambda: MiniBatchGradientDescent(
            7, learning_rate=0.02, n_epochs=500, rng=np.random.default_rng(1)
        ),
    ],
    ids=["sgd", "mini-batch"],
)
def test_stochastic_variants_converge_exactly_on_noiseless_data(
    regression_data, make_optimiser
) -> None:
    """Without noise every per-example gradient is zero at the least-squares
    solution, so even noisy gradient estimates converge to it exactly."""
    X, _, y = regression_data
    expected = np.linalg.lstsq(_design(X), y, rcond=None)[0]
    optimiser = make_optimiser()

    result = optimiser.minimise(_mse_grad, np.zeros(3), X, y)

    # Error decays geometrically; 1e-6 is a comfortable bound after 500 epochs.
    np.testing.assert_allclose(result.params, expected, atol=1e-6)


@pytest.mark.parametrize(
    "make_optimiser",
    [
        lambda: StochasticGradientDescent(
            learning_rate=0.001, n_epochs=500, rng=np.random.default_rng(1)
        ),
        lambda: MiniBatchGradientDescent(
            8, learning_rate=0.01, n_epochs=500, rng=np.random.default_rng(1)
        ),
    ],
    ids=["sgd", "mini-batch"],
)
def test_stochastic_variants_reach_neighbourhood_of_least_squares_on_noisy_data(
    regression_data, make_optimiser
) -> None:
    """With noise and a fixed learning rate, SGD and mini-batch GD keep moving
    around near the minimum rather than settling exactly (as documented)."""
    X, y, _ = regression_data
    expected = np.linalg.lstsq(_design(X), y, rcond=None)[0]
    optimiser = make_optimiser()

    result = optimiser.minimise(_mse_grad, np.zeros(3), X, y)

    # A reference simulation of these settings over 5 seeds stayed within 3e-4
    # of the minimum. 1e-2 allows for implementation differences in shuffling
    # while still being far smaller than the parameters themselves (1, 2, -3).
    np.testing.assert_allclose(result.params, expected, atol=1e-2)


# ---------------------------------------------------------------------------
# Class-specific behaviour
# ---------------------------------------------------------------------------


class TestBatchGradientDescent:
    def test_batch_size_is_none(self) -> None:
        assert BatchGradientDescent().batch_size is None

    def test_has_no_rng_parameter(self) -> None:
        """Batch GD involves no randomness, so it takes no ``rng``."""
        assert "rng" not in inspect.signature(BatchGradientDescent).parameters
        with pytest.raises(TypeError):
            BatchGradientDescent(rng=np.random.default_rng(0))  # type: ignore[call-arg]

    def test_has_no_batch_size_parameter(self) -> None:
        assert "batch_size" not in inspect.signature(BatchGradientDescent).parameters

    def test_uses_all_rows_in_order(self) -> None:
        X, y = _indexed_data(10)
        spy = _GradSpy()
        optimiser = BatchGradientDescent(n_epochs=2)

        optimiser.minimise(spy, np.zeros(2), X, y)

        for y_batch in spy.y_batches:
            np.testing.assert_array_equal(y_batch, y)


class TestStochasticGradientDescent:
    def test_batch_size_is_one(self) -> None:
        assert StochasticGradientDescent().batch_size == 1

    def test_has_no_batch_size_parameter(self) -> None:
        assert "batch_size" not in inspect.signature(StochasticGradientDescent).parameters

    def test_stores_given_rng(self) -> None:
        rng = np.random.default_rng(0)

        optimiser = StochasticGradientDescent(rng=rng)

        assert optimiser.rng is rng

    def test_each_epoch_visits_every_example_once(self) -> None:
        n_samples = 10
        X, y = _indexed_data(n_samples)
        spy = _GradSpy()
        optimiser = StochasticGradientDescent(n_epochs=2, rng=np.random.default_rng(0))

        optimiser.minimise(spy, np.zeros(2), X, y)

        for epoch in range(2):
            visited = np.concatenate(spy.y_batches[epoch * n_samples : (epoch + 1) * n_samples])
            np.testing.assert_array_equal(np.sort(visited), y)


class TestMiniBatchGradientDescent:
    def test_default_batch_size_is_32(self) -> None:
        assert MiniBatchGradientDescent().batch_size == 32

    def test_batch_size_is_first_positional_argument(self) -> None:
        first = next(iter(inspect.signature(MiniBatchGradientDescent).parameters))

        optimiser = MiniBatchGradientDescent(5)

        assert first == "batch_size"
        assert optimiser.batch_size == 5

    def test_stores_given_rng(self) -> None:
        rng = np.random.default_rng(0)

        optimiser = MiniBatchGradientDescent(rng=rng)

        assert optimiser.rng is rng

    @pytest.mark.parametrize("batch_size", [0, -1], ids=["zero", "negative"])
    def test_batch_size_below_one_raises(self, batch_size: int) -> None:
        with pytest.raises(ValueError, match="batch_size"):
            MiniBatchGradientDescent(batch_size=batch_size)

    def test_batch_size_none_raises(self) -> None:
        """``None`` would silently mean full-batch; ``BatchGradientDescent`` is for that."""
        with pytest.raises(ValueError, match="batch_size"):
            MiniBatchGradientDescent(batch_size=None)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("batch_size", "n_samples"),
        [(1, 10), (3, 10), (4, 12), (10, 10)],
        ids=["B=1", "uneven", "even", "B=n"],
    )
    def test_ceil_n_over_b_updates_per_epoch(self, batch_size: int, n_samples: int) -> None:
        X, y = _indexed_data(n_samples)
        spy = _GradSpy()
        optimiser = MiniBatchGradientDescent(batch_size, n_epochs=1, rng=np.random.default_rng(0))

        optimiser.minimise(spy, np.zeros(2), X, y)

        assert len(spy.y_batches) == math.ceil(n_samples / batch_size)
