"""Tests for ``ml_and_ai_notes.optimisation.base``.

``Optimiser`` is abstract, so its shared training loop is tested through
``_DummyOptimiser``, a minimal subclass whose ``_step`` is plain gradient
descent, :math:`\\theta \\leftarrow \\theta - \\eta \\nabla J(\\theta)`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ml_and_ai_notes.optimisation.base import OptimisationResult, Optimiser

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _DummyOptimiser(Optimiser):
    """Minimal concrete optimiser: plain gradient descent."""

    def _step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        return params - self.learning_rate * grad


class _ResetSpyOptimiser(_DummyOptimiser):
    """Records every call to the ``_reset`` hook."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.reset_calls: list[np.ndarray] = []

    def _reset(self, params: np.ndarray) -> None:
        self.reset_calls.append(params.copy())


class _GradSpy:
    """A ``grad_fn`` that records copies of its arguments and returns zeros."""

    def __init__(self) -> None:
        self.params: list[np.ndarray] = []
        self.X_batches: list[np.ndarray] = []
        self.y_batches: list[np.ndarray] = []

    def __call__(self, params: np.ndarray, X_batch: np.ndarray, y_batch: np.ndarray) -> np.ndarray:
        self.params.append(params.copy())
        self.X_batches.append(X_batch.copy())
        self.y_batches.append(y_batch.copy())
        return np.zeros_like(params)


def _indexed_data(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Data whose rows identify themselves: ``X[i] = [i, -i]`` and ``y[i] = i``.

    This makes it possible to tell from a batch which rows it contains, and to
    check that the rows of ``X_batch`` and ``y_batch`` stay aligned.
    """
    idx = np.arange(n_samples, dtype=np.float64)
    return np.column_stack([idx, -idx]), idx.copy()


def _scripted_objective(values: list[float]):
    """An ``objective_fn`` that ignores its inputs and returns ``values`` in order."""
    it = iter(values)

    def objective_fn(params: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        return next(it)

    return objective_fn


def _zero_grad(params: np.ndarray, X_batch: np.ndarray, y_batch: np.ndarray) -> np.ndarray:
    return np.zeros_like(params)


def _design(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones, matching the params layout ``[b, w_1, ..., w_p]``."""
    return np.column_stack([np.ones(X.shape[0]), X])


def _mse_grad(params: np.ndarray, X_batch: np.ndarray, y_batch: np.ndarray) -> np.ndarray:
    r"""Gradient of the MSE, :math:`-\frac{2}{B} \tilde{X}^T (y - \tilde{X}\theta)`."""
    Xt = _design(X_batch)
    return -2.0 / len(y_batch) * Xt.T @ (y_batch - Xt @ params)


def _mse(params: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    Xt = _design(X)
    return float(np.mean((y - Xt @ params) ** 2))


@pytest.fixture
def regression_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A small, well-conditioned problem ``y = 1 + 2 x_1 - 3 x_2`` (+ noise).

    Returns ``X`` of shape (40, 2), noisy targets, and noiseless targets.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2))
    y_clean = 1.0 + X @ np.array([2.0, -3.0])
    y_noisy = y_clean + 0.1 * rng.normal(size=40)
    return X, y_noisy, y_clean


# ---------------------------------------------------------------------------
# OptimisationResult
# ---------------------------------------------------------------------------


class TestOptimisationResult:
    def test_defaults(self) -> None:
        params = np.array([1.0, 2.0])

        result = OptimisationResult(params=params)

        assert result.params is params
        assert result.history == []
        assert result.n_epochs == 0
        assert result.converged is False

    def test_default_history_is_not_shared_between_instances(self) -> None:
        a = OptimisationResult(params=np.zeros(1))
        b = OptimisationResult(params=np.zeros(1))

        a.history.append(1.0)

        assert b.history == []


# ---------------------------------------------------------------------------
# Optimiser
# ---------------------------------------------------------------------------


class TestOptimiser:
    # --- abstract class ----------------------------------------------------

    def test_cannot_instantiate_abstract_class(self) -> None:
        with pytest.raises(TypeError):
            Optimiser()  # type: ignore[abstract]

    # --- constructor validation ---------------------------------------------

    @pytest.mark.parametrize("learning_rate", [0.0, -0.1], ids=["zero", "negative"])
    def test_non_positive_learning_rate_raises(self, learning_rate: float) -> None:
        with pytest.raises(ValueError, match="learning_rate"):
            _DummyOptimiser(learning_rate=learning_rate)

    @pytest.mark.parametrize("n_epochs", [0, -1], ids=["zero", "negative"])
    def test_n_epochs_below_one_raises(self, n_epochs: int) -> None:
        with pytest.raises(ValueError, match="n_epochs"):
            _DummyOptimiser(n_epochs=n_epochs)

    @pytest.mark.parametrize("batch_size", [0, -1], ids=["zero", "negative"])
    def test_batch_size_below_one_raises(self, batch_size: int) -> None:
        with pytest.raises(ValueError, match="batch_size"):
            _DummyOptimiser(batch_size=batch_size)

    def test_negative_tol_raises(self) -> None:
        with pytest.raises(ValueError, match="tol"):
            _DummyOptimiser(tol=-1e-3)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"learning_rate": 1e-6, "n_epochs": 1, "batch_size": 1, "tol": 0.0},
            {"batch_size": None, "tol": None, "rng": np.random.default_rng(0)},
        ],
        ids=["defaults", "boundary-values", "explicit-nones"],
    )
    def test_valid_arguments_are_accepted(self, kwargs: dict[str, object]) -> None:
        """Boundary values (``n_epochs=1``, ``batch_size=1``, ``tol=0``) are valid."""
        _DummyOptimiser(**kwargs)  # type: ignore[arg-type]

    # --- minimise: shape validation -----------------------------------------

    @pytest.mark.parametrize(
        ("X", "y", "params0", "name"),
        [
            (np.zeros(5), np.zeros(5), np.zeros(2), "X"),
            (np.zeros((5, 2, 1)), np.zeros(5), np.zeros(2), "X"),
            (np.zeros((5, 2)), np.zeros((5, 1)), np.zeros(2), "y"),
            (np.zeros((5, 2)), np.zeros(5), np.zeros((2, 1)), "params0"),
            (np.zeros((5, 2)), np.zeros(4), np.zeros(2), "rows|y|X"),
        ],
        ids=["X-1d", "X-3d", "y-2d", "params0-2d", "row-mismatch"],
    )
    def test_invalid_shapes_raise(
        self, X: np.ndarray, y: np.ndarray, params0: np.ndarray, name: str
    ) -> None:
        optimiser = _DummyOptimiser(n_epochs=1)

        with pytest.raises(ValueError, match=name):
            optimiser.minimise(_zero_grad, params0, X, y)

    # --- minimise: the maths ------------------------------------------------

    def test_history_matches_hand_derived_values(self) -> None:
        r"""Plain GD on :math:`J = \tfrac12 \lVert\theta - t\rVert^2` with :math:`\eta = 0.5`.

        The gradient is :math:`\theta - t`, so each step halves the distance to
        :math:`t`: :math:`\theta_k - t = 0.5^k (\theta_0 - t)`, and therefore
        ``history[k]`` (after epoch ``k + 1``) is :math:`J_0 \cdot 0.25^{k+1}`
        with :math:`J_0 = \tfrac12 \lVert\theta_0 - t\rVert^2 = 4`.
        """
        target = np.array([1.0, -1.0])
        params0 = np.array([3.0, 1.0])  # theta_0 - t = [2, 2], J_0 = 4
        X, y = _indexed_data(3)  # unused by grad_fn and objective_fn

        def grad_fn(params: np.ndarray, X_batch: np.ndarray, y_batch: np.ndarray) -> np.ndarray:
            return params - target

        def objective_fn(params: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
            return 0.5 * float(np.sum((params - target) ** 2))

        optimiser = _DummyOptimiser(learning_rate=0.5, n_epochs=4)

        result = optimiser.minimise(grad_fn, params0, X, y, objective_fn=objective_fn)

        # Exact up to floating-point rounding in a handful of operations.
        np.testing.assert_allclose(result.history, [1.0, 0.25, 0.0625, 0.015625], rtol=1e-12)
        np.testing.assert_allclose(result.params, target + 0.5**4 * (params0 - target), rtol=1e-12)

    def test_full_batch_converges_to_least_squares_solution(self, regression_data) -> None:
        X, y, _ = regression_data
        expected = np.linalg.lstsq(_design(X), y, rcond=None)[0]
        optimiser = _DummyOptimiser(learning_rate=0.1, n_epochs=500)

        result = optimiser.minimise(_mse_grad, np.zeros(3), X, y)

        # The design matrix has condition number ~1.3, so each epoch shrinks the
        # error by a factor of at most ~0.8; after 500 epochs it is at round-off
        # level. 1e-8 leaves a wide margin while still pinning the exact minimum.
        np.testing.assert_allclose(result.params, expected, atol=1e-8)

    @pytest.mark.parametrize("batch_size", [1, 8, 7], ids=["sgd", "mini-batch", "uneven-batches"])
    def test_mini_batch_converges_on_noiseless_data(self, regression_data, batch_size) -> None:
        """Without noise every per-example gradient is zero at the true parameters,
        so stochastic and mini-batch GD converge to them exactly, not just nearby."""
        X, _, y = regression_data
        optimiser = _DummyOptimiser(
            learning_rate=0.02, n_epochs=500, batch_size=batch_size, rng=np.random.default_rng(1)
        )

        result = optimiser.minimise(_mse_grad, np.zeros(3), X, y)

        # Iterative method on an exactly solvable problem: error decays
        # geometrically, so after 500 epochs 1e-6 is a comfortable bound.
        np.testing.assert_allclose(result.params, [1.0, 2.0, -3.0], atol=1e-6)

    def test_history_is_objective_on_full_training_set_after_each_epoch(
        self, regression_data
    ) -> None:
        """The last history entry equals the objective at the returned parameters."""
        X, y, _ = regression_data
        optimiser = _DummyOptimiser(learning_rate=0.1, n_epochs=5)

        result = optimiser.minimise(_mse_grad, np.zeros(3), X, y, objective_fn=_mse)

        expected_last = float(np.mean((y - _design(X) @ result.params) ** 2))
        # Same computation on the same inputs, so only rounding differs.
        np.testing.assert_allclose(result.history[-1], expected_last, rtol=1e-12)

    def test_objective_fn_receives_full_training_set(self) -> None:
        X, y = _indexed_data(10)
        seen: list[tuple[np.ndarray, np.ndarray]] = []

        def objective_fn(params: np.ndarray, X_full: np.ndarray, y_full: np.ndarray) -> float:
            seen.append((X_full.copy(), y_full.copy()))
            return 0.0

        optimiser = _DummyOptimiser(n_epochs=3, batch_size=3, rng=np.random.default_rng(0))

        optimiser.minimise(_zero_grad, np.zeros(2), X, y, objective_fn=objective_fn)

        assert len(seen) == 3
        for X_full, y_full in seen:
            np.testing.assert_array_equal(X_full, X)
            np.testing.assert_array_equal(y_full, y)

    # --- minimise: result shapes and types ---------------------------------

    def test_result_params_shape_and_dtype(self, regression_data) -> None:
        X, y, _ = regression_data
        optimiser = _DummyOptimiser(n_epochs=3)

        result = optimiser.minimise(_mse_grad, np.zeros(3), X, y)

        assert isinstance(result, OptimisationResult)
        assert result.params.shape == (3,)
        assert result.params.dtype == np.float64

    def test_history_is_list_of_floats(self, regression_data) -> None:
        X, y, _ = regression_data
        optimiser = _DummyOptimiser(n_epochs=3)

        result = optimiser.minimise(_mse_grad, np.zeros(3), X, y, objective_fn=_mse)

        assert isinstance(result.history, list)
        assert all(isinstance(value, float) for value in result.history)

    # --- minimise: history, n_epochs, early stopping ------------------------

    @pytest.mark.parametrize("n_epochs", [1, 7], ids=["one-epoch", "seven-epochs"])
    def test_history_has_one_entry_per_epoch(self, regression_data, n_epochs) -> None:
        X, y, _ = regression_data
        optimiser = _DummyOptimiser(n_epochs=n_epochs)

        result = optimiser.minimise(_mse_grad, np.zeros(3), X, y, objective_fn=_mse)

        assert len(result.history) == n_epochs
        assert result.n_epochs == n_epochs
        assert result.converged is False

    def test_history_empty_without_objective_fn(self, regression_data) -> None:
        X, y, _ = regression_data
        optimiser = _DummyOptimiser(n_epochs=5)

        result = optimiser.minimise(_mse_grad, np.zeros(3), X, y)

        assert result.history == []
        assert result.n_epochs == 5

    def test_stops_early_when_decrease_below_tol(self) -> None:
        """Decreases are 5, then 1e-4 < tol, so the run stops after epoch 3."""
        X, y = _indexed_data(4)
        objective_fn = _scripted_objective([10.0, 5.0, 4.9999, 4.0, 3.0, 2.0])
        optimiser = _DummyOptimiser(n_epochs=6, tol=1e-2)

        result = optimiser.minimise(_zero_grad, np.zeros(2), X, y, objective_fn=objective_fn)

        assert result.converged is True
        assert result.n_epochs == 3
        np.testing.assert_allclose(result.history, [10.0, 5.0, 4.9999], rtol=0)

    def test_does_not_stop_while_decrease_at_least_tol(self) -> None:
        X, y = _indexed_data(4)
        objective_fn = _scripted_objective([10.0, 8.0, 6.0, 4.0])
        optimiser = _DummyOptimiser(n_epochs=4, tol=1.0)

        result = optimiser.minimise(_zero_grad, np.zeros(2), X, y, objective_fn=objective_fn)

        assert result.converged is False
        assert result.n_epochs == 4
        assert len(result.history) == 4

    def test_does_not_stop_after_first_epoch(self) -> None:
        """Early stopping needs at least two history values to compare."""
        X, y = _indexed_data(4)
        objective_fn = _scripted_objective([0.0, -10.0, -20.0])
        optimiser = _DummyOptimiser(n_epochs=3, tol=1.0)

        result = optimiser.minimise(_zero_grad, np.zeros(2), X, y, objective_fn=objective_fn)

        assert result.n_epochs == 3
        assert result.converged is False

    def test_tol_none_runs_all_epochs_even_on_plateau(self) -> None:
        X, y = _indexed_data(4)
        optimiser = _DummyOptimiser(n_epochs=5, tol=None)

        result = optimiser.minimise(
            _zero_grad, np.zeros(2), X, y, objective_fn=lambda p, X_, y_: 1.0
        )

        assert result.n_epochs == 5
        assert len(result.history) == 5
        assert result.converged is False

    def test_tol_ignored_without_objective_fn(self) -> None:
        """With zero gradients nothing improves, yet without an objective the run
        cannot detect that and must use every epoch."""
        X, y = _indexed_data(4)
        spy = _GradSpy()
        optimiser = _DummyOptimiser(n_epochs=5, tol=1e3)

        result = optimiser.minimise(spy, np.zeros(2), X, y)

        assert result.n_epochs == 5
        assert result.converged is False
        assert len(spy.params) == 5

    # --- minimise: inputs not modified --------------------------------------

    @pytest.mark.parametrize("batch_size", [None, 3], ids=["full-batch", "mini-batch"])
    def test_inputs_not_modified(self, regression_data, batch_size) -> None:
        X, y, _ = regression_data
        params0 = np.array([0.5, -0.5, 0.25])
        X_orig, y_orig, params0_orig = X.copy(), y.copy(), params0.copy()
        optimiser = _DummyOptimiser(
            learning_rate=0.1, n_epochs=3, batch_size=batch_size, rng=np.random.default_rng(0)
        )

        optimiser.minimise(_mse_grad, params0, X, y, objective_fn=_mse)

        np.testing.assert_array_equal(params0, params0_orig)
        np.testing.assert_array_equal(X, X_orig)
        np.testing.assert_array_equal(y, y_orig)

    # --- batching (observed through grad_fn calls) --------------------------

    def test_full_batch_passes_all_rows_once_per_epoch_unshuffled(self) -> None:
        X, y = _indexed_data(10)
        spy = _GradSpy()
        optimiser = _DummyOptimiser(n_epochs=3, batch_size=None)

        optimiser.minimise(spy, np.zeros(2), X, y)

        assert len(spy.X_batches) == 3
        for X_batch, y_batch in zip(spy.X_batches, spy.y_batches, strict=True):
            np.testing.assert_array_equal(X_batch, X)
            np.testing.assert_array_equal(y_batch, y)

    def test_full_batch_does_not_use_rng(self) -> None:
        X, y = _indexed_data(10)
        rng = np.random.default_rng(0)
        state_before = rng.bit_generator.state
        optimiser = _DummyOptimiser(n_epochs=3, batch_size=None, rng=rng)

        optimiser.minimise(_zero_grad, np.zeros(2), X, y)

        assert rng.bit_generator.state == state_before

    @pytest.mark.parametrize(
        ("n_samples", "batch_size", "expected_sizes"),
        [
            (10, 1, [1] * 10),
            (10, 5, [5, 5]),
            (10, 3, [3, 3, 3, 1]),
            (10, 10, [10]),
            (10, 25, [10]),
            (1, 1, [1]),
        ],
        ids=[
            "sgd",
            "even-split",
            "smaller-last-batch",
            "equal-to-n",
            "larger-than-n",
            "one-sample",
        ],
    )
    def test_batch_sizes_per_epoch(self, n_samples, batch_size, expected_sizes) -> None:
        """``ceil(n / k)`` updates per epoch, all of size ``k`` except a smaller last one."""
        X, y = _indexed_data(n_samples)
        spy = _GradSpy()
        n_epochs = 2
        optimiser = _DummyOptimiser(
            n_epochs=n_epochs, batch_size=batch_size, rng=np.random.default_rng(0)
        )

        optimiser.minimise(spy, np.zeros(2), X, y)

        assert len(expected_sizes) == math.ceil(n_samples / batch_size)  # sanity check
        sizes = [len(y_batch) for y_batch in spy.y_batches]
        assert sizes == expected_sizes * n_epochs
        assert [X_batch.shape for X_batch in spy.X_batches] == [
            (size, 2) for size in expected_sizes * n_epochs
        ]

    @pytest.mark.parametrize("batch_size", [1, 3, 4, 10], ids=["1", "3", "4", "10"])
    def test_each_epoch_covers_every_row_exactly_once(self, batch_size) -> None:
        n_samples, n_epochs = 10, 3
        X, y = _indexed_data(n_samples)
        spy = _GradSpy()
        optimiser = _DummyOptimiser(
            n_epochs=n_epochs, batch_size=batch_size, rng=np.random.default_rng(0)
        )

        optimiser.minimise(spy, np.zeros(2), X, y)

        per_epoch = math.ceil(n_samples / batch_size)
        for epoch in range(n_epochs):
            batches = spy.y_batches[epoch * per_epoch : (epoch + 1) * per_epoch]
            rows = np.sort(np.concatenate(batches))
            np.testing.assert_array_equal(rows, np.arange(n_samples))

    @pytest.mark.parametrize("batch_size", [1, 3], ids=["sgd", "mini-batch"])
    def test_X_and_y_rows_stay_aligned(self, batch_size) -> None:
        X, y = _indexed_data(10)
        spy = _GradSpy()
        optimiser = _DummyOptimiser(n_epochs=3, batch_size=batch_size, rng=np.random.default_rng(0))

        optimiser.minimise(spy, np.zeros(2), X, y)

        for X_batch, y_batch in zip(spy.X_batches, spy.y_batches, strict=True):
            np.testing.assert_array_equal(X_batch[:, 0], y_batch)
            np.testing.assert_array_equal(X_batch[:, 1], -y_batch)

    def test_mini_batch_shuffles_rows(self) -> None:
        """With 20 rows, a seeded shuffle leaving them in order has probability 1/20!."""
        X, y = _indexed_data(20)
        spy = _GradSpy()
        optimiser = _DummyOptimiser(n_epochs=1, batch_size=1, rng=np.random.default_rng(0))

        optimiser.minimise(spy, np.zeros(2), X, y)

        order = np.concatenate(spy.y_batches)
        assert not np.array_equal(order, y)

    def test_mini_batch_reshuffles_every_epoch(self) -> None:
        """Two epochs in the same order would have probability 1/20!."""
        X, y = _indexed_data(20)
        spy = _GradSpy()
        optimiser = _DummyOptimiser(n_epochs=2, batch_size=1, rng=np.random.default_rng(0))

        optimiser.minimise(spy, np.zeros(2), X, y)

        epoch_1 = np.concatenate(spy.y_batches[:20])
        epoch_2 = np.concatenate(spy.y_batches[20:])
        assert not np.array_equal(epoch_1, epoch_2)

    def test_same_seed_gives_identical_runs(self, regression_data) -> None:
        X, y, _ = regression_data
        spies = [_GradSpy(), _GradSpy()]
        results = []
        for spy in spies:
            optimiser = _DummyOptimiser(n_epochs=3, batch_size=7, rng=np.random.default_rng(42))

            def grad_fn(params, X_batch, y_batch, spy=spy):
                spy(params, X_batch, y_batch)
                return _mse_grad(params, X_batch, y_batch)

            results.append(optimiser.minimise(grad_fn, np.zeros(3), X, y))

        for a, b in zip(spies[0].y_batches, spies[1].y_batches, strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(results[0].params, results[1].params)

    def test_unseeded_rng_shuffles_differently(self) -> None:
        """``rng=None`` creates a fresh unseeded generator per optimiser; two runs
        giving the same order of 20 rows would have probability 1/20!."""
        X, y = _indexed_data(20)
        spies = [_GradSpy(), _GradSpy()]
        for spy in spies:
            _DummyOptimiser(n_epochs=1, batch_size=1, rng=None).minimise(spy, np.zeros(2), X, y)

        orders = [np.concatenate(spy.y_batches) for spy in spies]
        assert not np.array_equal(orders[0], orders[1])

    def test_grad_fn_receives_current_params(self) -> None:
        """Each call sees the parameters produced by the previous ``_step``."""
        X, y = _indexed_data(4)
        seen: list[np.ndarray] = []

        def grad_fn(params: np.ndarray, X_batch: np.ndarray, y_batch: np.ndarray) -> np.ndarray:
            seen.append(params.copy())
            return np.ones_like(params)

        optimiser = _DummyOptimiser(learning_rate=0.5, n_epochs=3)

        optimiser.minimise(grad_fn, np.zeros(2), X, y)

        # theta_k = -0.5 k, exact in binary floating point.
        np.testing.assert_array_equal(seen, [[0.0, 0.0], [-0.5, -0.5], [-1.0, -1.0]])

    # --- the _reset hook ----------------------------------------------------

    def test_reset_called_once_at_start_with_params0(self) -> None:
        """``_reset`` is a hook subclasses rely on (e.g. momentum), so it is
        checked directly: once per ``minimise`` call, given the starting params."""
        X, y = _indexed_data(6)
        params0 = np.array([1.5, -2.0])
        optimiser = _ResetSpyOptimiser(n_epochs=4, batch_size=2, rng=np.random.default_rng(0))

        optimiser.minimise(_zero_grad, params0, X, y)

        assert len(optimiser.reset_calls) == 1
        np.testing.assert_array_equal(optimiser.reset_calls[0], params0)

    def test_reset_called_on_every_minimise_call(self) -> None:
        """Repeated runs on one instance each start from a clean state."""
        X, y = _indexed_data(6)
        optimiser = _ResetSpyOptimiser(n_epochs=2)

        optimiser.minimise(_zero_grad, np.zeros(2), X, y)
        optimiser.minimise(_zero_grad, np.ones(2), X, y)

        assert len(optimiser.reset_calls) == 2
        np.testing.assert_array_equal(optimiser.reset_calls[1], np.ones(2))

    # --- edge cases ---------------------------------------------------------

    def test_one_sample_one_feature(self) -> None:
        r"""Fit :math:`y = b + w x` to the single point (2, 5) with :math:`\theta = [b, w]`.

        Any :math:`(b, w)` with :math:`b + 2w = 5` is a minimum. Starting from
        zero, GD moves along :math:`[1, 2]`, so it reaches the minimum-norm
        solution :math:`[1, 2]`, which is what ``lstsq`` also returns.
        """
        X = np.array([[2.0]])
        y = np.array([5.0])
        expected = np.linalg.lstsq(_design(X), y, rcond=None)[0]
        optimiser = _DummyOptimiser(learning_rate=0.05, n_epochs=500)

        result = optimiser.minimise(_mse_grad, np.zeros(2), X, y)

        # Contraction factor per epoch is 1 - 0.05 * 2 * 5 = 0.5, so after 500
        # epochs the error is at round-off level; 1e-10 still leaves margin.
        np.testing.assert_allclose(result.params, expected, atol=1e-10)
        np.testing.assert_allclose(expected, [1.0, 2.0], atol=1e-12)
