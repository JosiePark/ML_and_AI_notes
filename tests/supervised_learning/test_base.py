"""Tests for ``ml_and_ai_notes.supervised_learning.base``.

``LinearModel`` is abstract, so it is tested through ``_DummyLinearModel``, a
minimal subclass with a mean-squared-error objective written directly in
NumPy (independently of ``LinearRegression``).

``fit`` is tested with ``_FakeOptimiser``, which records what ``fit`` passes to
``minimise`` and returns preset parameters. That isolates the shared fitting
logic from any real optimiser. One test also fits with a real
``BatchGradientDescent`` end to end.
"""

from __future__ import annotations

import numpy as np
import pytest

from ml_and_ai_notes.optimisation import BatchGradientDescent, OptimisationResult
from ml_and_ai_notes.supervised_learning.base import LinearModel

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _DummyLinearModel(LinearModel):
    """Minimal concrete linear model: identity prediction, MSE objective."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        return self._linear_score(X, self.w_, self.b_)

    def _objective(self, params: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        residual = y - (params[0] + X @ params[1:])
        return float(np.mean(residual**2))

    def _gradient(self, params: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        residual = y - (params[0] + X @ params[1:])
        return -2.0 / len(y) * np.concatenate([[residual.sum()], X.T @ residual])


class _FakeOptimiser:
    """Stands in for an ``Optimiser``: records the call and returns ``params_out``."""

    def __init__(self, params_out: np.ndarray) -> None:
        self.params_out = params_out
        self.calls: list[dict[str, object]] = []

    def minimise(self, grad_fn, params0, X, y, objective_fn=None) -> OptimisationResult:
        self.calls.append(
            {
                "grad_fn": grad_fn,
                "params0": params0.copy(),
                "X": X.copy(),
                "y": y.copy(),
                "objective_fn": objective_fn,
            }
        )
        return OptimisationResult(
            params=self.params_out.copy(), history=[3.0, 2.0], n_epochs=2, converged=False
        )


@pytest.fixture
def small_data() -> tuple[np.ndarray, np.ndarray]:
    """Three examples with two features."""
    X = np.array([[1.0, 2.0], [3.0, -1.0], [0.5, 0.0]])
    y = np.array([1.0, -2.0, 0.5])
    return X, y


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_public_names_importable_from_supervised_learning_package() -> None:
    import ml_and_ai_notes.supervised_learning as sl
    from ml_and_ai_notes.supervised_learning import base, linear_regression, logistic_regression

    assert set(sl.__all__) == {"LinearModel", "LinearRegression", "LogisticRegression", "sigmoid"}
    assert sl.LinearModel is base.LinearModel
    assert sl.LinearRegression is linear_regression.LinearRegression
    assert sl.LogisticRegression is logistic_regression.LogisticRegression
    assert sl.sigmoid is logistic_regression.sigmoid


class TestLinearModel:
    # --- abstract class and constructor --------------------------------------

    def test_cannot_instantiate_abstract_class(self) -> None:
        with pytest.raises(TypeError):
            LinearModel(None)  # type: ignore[abstract]

    def test_stores_optimiser(self) -> None:
        optimiser = _FakeOptimiser(np.zeros(3))

        model = _DummyLinearModel(optimiser)  # type: ignore[arg-type]

        assert model.optimiser is optimiser

    # --- parameter layout helpers (hooks every subclass relies on) -----------

    def test_pack_puts_bias_first(self) -> None:
        """``_pack`` defines the ``(b, w_1, ..., w_p)`` layout that every subclass's
        ``_gradient`` must follow, so it is tested directly."""
        params = LinearModel._pack(np.array([2.0, 3.0]), 1.0)

        np.testing.assert_array_equal(params, [1.0, 2.0, 3.0])
        assert params.shape == (3,)

    def test_unpack_splits_bias_and_weights(self) -> None:
        """``_unpack`` is the inverse layout hook used by ``fit`` and subclasses."""
        w, b = LinearModel._unpack(np.array([1.0, 2.0, 3.0]))

        np.testing.assert_array_equal(w, [2.0, 3.0])
        assert w.shape == (2,)
        assert isinstance(b, float)
        assert b == 1.0

    @pytest.mark.parametrize(
        ("w", "b"),
        [(np.array([2.0, -3.5, 0.25]), -1.5), (np.array([7.0]), 0.0)],
        ids=["three-features", "one-feature"],
    )
    def test_pack_unpack_round_trip(self, w: np.ndarray, b: float) -> None:
        """``_unpack(_pack(w, b))`` returns ``(w, b)`` unchanged."""
        w_out, b_out = LinearModel._unpack(LinearModel._pack(w, b))

        np.testing.assert_array_equal(w_out, w)
        assert b_out == b

    def test_unpack_pack_round_trip(self) -> None:
        params = np.array([0.5, -1.0, 4.0])

        np.testing.assert_array_equal(LinearModel._pack(*LinearModel._unpack(params)), params)

    def test_pack_does_not_modify_weights(self) -> None:
        w = np.array([2.0, 3.0])

        LinearModel._pack(w, 1.0)

        np.testing.assert_array_equal(w, [2.0, 3.0])

    def test_linear_score_hand_computed(self) -> None:
        r"""``_linear_score`` is the :math:`z_i = \mathbf{w}^\top\mathbf{x}_i + b` hook
        shared by all subclasses. With w = (2, -1), b = 0.5:
        z = (2*1 - 2 + 0.5, 2*3 + 1 + 0.5, 0 + 0 + 0.5) = (0.5, 7.5, 0.5)."""
        X = np.array([[1.0, 2.0], [3.0, -1.0], [0.0, 0.0]])

        z = LinearModel._linear_score(X, np.array([2.0, -1.0]), 0.5)

        # A few exact additions and multiplications.
        np.testing.assert_allclose(z, [0.5, 7.5, 0.5], rtol=1e-12)
        assert z.shape == (3,)

    # --- fit -----------------------------------------------------------------

    def test_fit_starts_from_zeros(self, small_data) -> None:
        X, y = small_data
        optimiser = _FakeOptimiser(np.array([1.0, 2.0, 3.0]))
        model = _DummyLinearModel(optimiser)  # type: ignore[arg-type]

        model.fit(X, y)

        assert len(optimiser.calls) == 1
        np.testing.assert_array_equal(optimiser.calls[0]["params0"], np.zeros(3))

    def test_fit_passes_gradient_objective_and_data_to_optimiser(self, small_data) -> None:
        X, y = small_data
        optimiser = _FakeOptimiser(np.array([1.0, 2.0, 3.0]))
        model = _DummyLinearModel(optimiser)  # type: ignore[arg-type]

        model.fit(X, y)

        call = optimiser.calls[0]
        assert call["grad_fn"] == model._gradient
        assert call["objective_fn"] == model._objective
        np.testing.assert_array_equal(call["X"], X)
        np.testing.assert_array_equal(call["y"], y)

    def test_fit_stores_unpacked_params_and_result(self, small_data) -> None:
        X, y = small_data
        optimiser = _FakeOptimiser(np.array([1.0, 2.0, 3.0]))
        model = _DummyLinearModel(optimiser)  # type: ignore[arg-type]

        model.fit(X, y)

        np.testing.assert_array_equal(model.w_, [2.0, 3.0])
        assert model.b_ == 1.0
        assert isinstance(model.result_, OptimisationResult)
        assert model.result_.history == [3.0, 2.0]

    def test_fit_returns_self(self, small_data) -> None:
        X, y = small_data
        model = _DummyLinearModel(_FakeOptimiser(np.zeros(3)))  # type: ignore[arg-type]

        assert model.fit(X, y) is model

    def test_fit_with_real_optimiser_reaches_least_squares(self) -> None:
        """End to end with ``BatchGradientDescent`` on a well-conditioned problem."""
        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 2))
        y = 1.0 + X @ np.array([2.0, -3.0]) + 0.1 * rng.normal(size=40)
        expected = np.linalg.lstsq(np.column_stack([np.ones(40), X]), y, rcond=None)[0]
        model = _DummyLinearModel(BatchGradientDescent(learning_rate=0.1, n_epochs=500))

        model.fit(X, y)

        # Condition number ~1.3, so 500 full-batch steps reach round-off level.
        np.testing.assert_allclose(model.b_, expected[0], atol=1e-8)
        np.testing.assert_allclose(model.w_, expected[1:], atol=1e-8)

    def test_fit_without_optimiser_raises(self, small_data) -> None:
        X, y = small_data
        model = _DummyLinearModel(None)

        with pytest.raises(ValueError, match="optimiser"):
            model.fit(X, y)

    @pytest.mark.parametrize(
        ("X", "y", "name"),
        [
            (np.zeros(3), np.zeros(3), "X"),
            (np.zeros((3, 2)), np.zeros((3, 1)), "y"),
            (np.zeros((3, 2)), np.zeros(4), "rows|X|y"),
        ],
        ids=["X-1d", "y-2d", "row-mismatch"],
    )
    def test_fit_invalid_shapes_raise(self, X: np.ndarray, y: np.ndarray, name: str) -> None:
        model = _DummyLinearModel(_FakeOptimiser(np.zeros(3)))  # type: ignore[arg-type]

        with pytest.raises(ValueError, match=name):
            model.fit(X, y)

    def test_fit_does_not_modify_inputs(self, small_data) -> None:
        X, y = small_data
        X_orig, y_orig = X.copy(), y.copy()
        model = _DummyLinearModel(BatchGradientDescent(learning_rate=0.1, n_epochs=5))

        model.fit(X, y)

        np.testing.assert_array_equal(X, X_orig)
        np.testing.assert_array_equal(y, y_orig)

    # --- fitted check ----------------------------------------------------------

    def test_predict_before_fit_raises(self) -> None:
        """``_check_is_fitted`` is the hook every subclass's ``predict`` calls."""
        model = _DummyLinearModel(_FakeOptimiser(np.zeros(3)))  # type: ignore[arg-type]

        with pytest.raises(RuntimeError) as exc_info:
            model.predict(np.zeros((2, 2)))

        # NotImplementedError subclasses RuntimeError, so rule it out explicitly;
        # otherwise unfinished code would pass this test.
        assert not isinstance(exc_info.value, NotImplementedError)

    def test_predict_after_fit_does_not_raise(self, small_data) -> None:
        X, y = small_data
        model = _DummyLinearModel(_FakeOptimiser(np.array([1.0, 2.0, 3.0])))  # type: ignore[arg-type]

        y_hat = model.fit(X, y).predict(X)

        # z = 1 + 2 x_1 + 3 x_2 on the three rows: (9, 4, 2).
        np.testing.assert_allclose(y_hat, [9.0, 4.0, 2.0], rtol=1e-12)
