"""Tests for ``ml_and_ai_notes.supervised_learning.logistic_regression``.

Notation follows ``docs/notes/supervised_learning/logistic_regression.ipynb``:
:math:`\\hat{y}_i = \\sigma(z_i)` with :math:`z_i = \\mathbf{w}^\\top \\mathbf{x}_i + b`,
and the binary cross-entropy
:math:`J = -\\frac{1}{n}\\sum_i [y_i \\log \\hat{y}_i + (1 - y_i)\\log(1 - \\hat{y}_i)]`.

Hand-computed examples use :math:`z = \\pm\\ln 3`, for which
:math:`\\sigma(\\ln 3) = 3/4` and :math:`\\sigma(-\\ln 3) = 1/4` exactly.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from ml_and_ai_notes.optimisation import BatchGradientDescent, OptimisationResult
from ml_and_ai_notes.supervised_learning.logistic_regression import LogisticRegression, sigmoid

LN3 = math.log(3.0)


def _model(threshold: float = 0.5, **optimiser_kwargs) -> LogisticRegression:
    """A logistic regression with a full-batch optimiser."""
    kwargs = {"learning_rate": 0.5, "n_epochs": 500} | optimiser_kwargs
    return LogisticRegression(BatchGradientDescent(**kwargs), threshold=threshold)


def _with_params(model: LogisticRegression, w: list[float], b: float) -> LogisticRegression:
    """Set known fitted parameters directly (the documented ``w_`` and ``b_`` attributes)."""
    model.w_ = np.array(w, dtype=np.float64)
    model.b_ = b
    return model


@pytest.fixture
def tiny_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three examples with one feature and ``(b, w) = (0, ln 3)``.

    The scores are ``z = (ln 3, -ln 3, 0)``, so ``y_hat = (3/4, 1/4, 1/2)``.
    With labels ``y = (1, 1, 0)`` the residuals ``y - y_hat`` are ``(1/4, 3/4, -1/2)``.
    """
    X = np.array([[1.0], [-1.0], [0.0]])
    y = np.array([1.0, 1.0, 0.0])
    params = np.array([0.0, LN3])
    return X, y, params


@pytest.fixture
def classification_data() -> tuple[np.ndarray, np.ndarray]:
    """60 examples, 2 features, labelled by the line ``1.5 x_1 - 2 x_2 + 0.5 = 0``.

    About 10% of labels are flipped, so the data are separable-ish rather than
    perfectly separable and the minimum of J is finite.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = (X @ np.array([1.5, -2.0]) + 0.5 > 0).astype(np.float64)
    flip = rng.random(60) < 0.1
    y[flip] = 1.0 - y[flip]
    return X, y


# ---------------------------------------------------------------------------
# sigmoid
# ---------------------------------------------------------------------------


def test_sigmoid_hand_computed_values() -> None:
    """sigma(0) = 1/2, sigma(ln 3) = 3/4, sigma(-ln 3) = 1/4."""
    z = np.array([0.0, LN3, -LN3])

    s = sigmoid(z)

    # Closed-form values; only round-off in exp/log.
    np.testing.assert_allclose(s, [0.5, 0.75, 0.25], rtol=1e-12)
    assert s.shape == (3,)
    assert s.dtype == np.float64


def test_sigmoid_of_zero_is_exactly_one_half() -> None:
    """The default threshold rule depends on sigma(0) being 0.5 exactly."""
    assert sigmoid(np.array([0.0]))[0] == 0.5


def test_sigmoid_symmetry() -> None:
    r""":math:`\sigma(-z) = 1 - \sigma(z)`."""
    z = np.linspace(-20.0, 20.0, 41)

    # Both sides are O(1); the subtraction loses at most a few ulps.
    np.testing.assert_allclose(sigmoid(-z), 1.0 - sigmoid(z), atol=1e-15)


def test_sigmoid_derivative_matches_finite_differences() -> None:
    r""":math:`\sigma'(z) = \sigma(z)(1 - \sigma(z))`, as used in the notes."""
    z = np.linspace(-5.0, 5.0, 11)
    h = 1e-6

    numeric = (sigmoid(z + h) - sigmoid(z - h)) / (2 * h)

    s = sigmoid(z)
    # Central differences: O(h^2) truncation plus ~eps/h round-off, both < 1e-9.
    np.testing.assert_allclose(numeric, s * (1 - s), atol=1e-9)


def test_sigmoid_in_open_unit_interval_for_moderate_inputs() -> None:
    z = np.linspace(-30.0, 30.0, 61)

    s = sigmoid(z)

    assert np.all(s > 0.0)
    assert np.all(s < 1.0)
    assert np.all(np.diff(s) > 0.0)


def test_sigmoid_stable_for_large_inputs() -> None:
    """No overflow warnings and correct limits for very large ``|z|``."""
    z = np.array([-1000.0, -745.0, 745.0, 1000.0])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(over="raise", invalid="raise"):
            s = sigmoid(z)

    assert np.all(np.isfinite(s))
    # sigma(745) and sigma(1000) round to 1; sigma(-745), sigma(-1000) are < 1e-300.
    np.testing.assert_allclose(s, [0.0, 0.0, 1.0, 1.0], atol=1e-300)


def test_sigmoid_does_not_modify_input() -> None:
    z = np.array([-1.0, 0.0, 2.0])
    z_orig = z.copy()

    sigmoid(z)

    np.testing.assert_array_equal(z, z_orig)


# ---------------------------------------------------------------------------
# LogisticRegression
# ---------------------------------------------------------------------------


class TestLogisticRegression:
    # --- constructor -------------------------------------------------------------

    def test_stores_threshold_and_optimiser(self) -> None:
        optimiser = BatchGradientDescent()

        model = LogisticRegression(optimiser, threshold=0.7)

        assert model.threshold == 0.7
        assert model.optimiser is optimiser

    def test_default_threshold_is_one_half(self) -> None:
        assert LogisticRegression(BatchGradientDescent()).threshold == 0.5

    @pytest.mark.parametrize(
        "threshold", [0.0, 1.0, -0.1, 1.5], ids=["zero", "one", "negative", "above-one"]
    )
    def test_threshold_outside_open_unit_interval_raises(self, threshold: float) -> None:
        with pytest.raises(ValueError, match="threshold"):
            LogisticRegression(BatchGradientDescent(), threshold=threshold)

    def test_requires_an_optimiser(self) -> None:
        """There is no closed form, so ``optimiser=None`` must be rejected,
        either in the constructor or (per ``LinearModel.fit``) when fitting."""
        X = np.array([[0.0], [1.0]])
        y = np.array([0.0, 1.0])

        with pytest.raises(ValueError, match="optimiser"):
            LogisticRegression(None).fit(X, y)  # type: ignore[arg-type]

    # --- the objective (binary cross-entropy) ------------------------------------

    def test_objective_hand_computed(self, tiny_data) -> None:
        """``_objective`` is the optimiser's ``objective_fn`` hook. With
        y_hat = (3/4, 1/4, 1/2) and y = (1, 1, 0), the y=1 terms give log(3/4) and
        log(1/4) and the y=0 term gives log(1 - 1/2), so
        J = -(log(3/4) + log(1/4) + log(1/2)) / 3."""
        X, y, params = tiny_data
        expected = -(math.log(0.75) + math.log(0.25) + math.log(0.5)) / 3.0

        J = _model()._objective(params, X, y)

        # Closed-form value; only round-off in exp/log.
        np.testing.assert_allclose(J, expected, rtol=1e-12)
        assert isinstance(J, float)

    @pytest.mark.parametrize(
        ("label", "expected"),
        [(1.0, -math.log(0.75)), (0.0, -math.log(0.25))],
        ids=["y=1-term", "y=0-term"],
    )
    def test_objective_single_example_terms(self, label: float, expected: float) -> None:
        """One example with y_hat = 3/4: the loss is -log(3/4) if y = 1, -log(1/4) if y = 0."""
        X = np.array([[1.0]])

        J = _model()._objective(np.array([0.0, LN3]), X, np.array([label]))

        np.testing.assert_allclose(J, expected, rtol=1e-12)

    def test_objective_at_zero_params_is_log_two(self) -> None:
        """At params = 0 every y_hat is 1/2, so J = log 2 whatever the labels."""
        X = np.array([[1.0, 2.0], [-3.0, 0.5], [0.0, 4.0]])
        y = np.array([1.0, 0.0, 1.0])

        J = _model()._objective(np.zeros(3), X, y)

        np.testing.assert_allclose(J, math.log(2.0), rtol=1e-12)

    def test_objective_finite_when_wrong_prediction_saturates(self) -> None:
        """y_hat rounds to exactly 0 or 1 for |z| = 1000; clipping keeps log finite."""
        X = np.array([[1.0], [-1.0]])
        y = np.array([0.0, 1.0])  # both confidently wrong

        J = _model()._objective(np.array([0.0, 1000.0]), X, y)

        assert np.isfinite(J)
        assert J > 0.0

    def test_objective_near_zero_when_right_prediction_saturates(self) -> None:
        X = np.array([[1.0], [-1.0]])
        y = np.array([1.0, 0.0])  # both confidently right

        J = _model()._objective(np.array([0.0, 1000.0]), X, y)

        assert np.isfinite(J)
        # With clipping at eps ~ 1e-12, J is at most about eps.
        np.testing.assert_allclose(J, 0.0, atol=1e-6)

    # --- the gradient ---------------------------------------------------------------

    def test_gradient_hand_computed(self, tiny_data) -> None:
        """``_gradient`` is the optimiser's ``grad_fn``. With residuals (1/4, 3/4, -1/2):
        dJ/db = -1/3 * (1/4 + 3/4 - 1/2) = -1/6,
        dJ/dw = -1/3 * (1/4 * 1 + 3/4 * (-1) + (-1/2) * 0) = 1/6."""
        X, y, params = tiny_data

        grad = _model()._gradient(params, X, y)

        np.testing.assert_allclose(grad, [-1.0 / 6.0, 1.0 / 6.0], rtol=1e-12)
        assert grad.shape == (2,)

    @pytest.mark.parametrize("seed", [0, 1, 2], ids=["seed0", "seed1", "seed2"])
    def test_gradient_matches_finite_differences(self, central_difference, seed: int) -> None:
        """``_gradient`` (the optimiser's ``grad_fn`` hook) agrees with a central
        finite-difference approximation of ``_objective`` on a small batch."""
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(4, 3))
        y = (rng.random(4) < 0.5).astype(np.float64)
        params = rng.normal(size=4)
        model = _model()

        grad = model._gradient(params, X, y)

        expected = central_difference(model._objective, params, X, y)
        # Truncation error O(h^2) ~ 1e-12 and round-off ~ eps * |J| / h ~ 1e-10,
        # with moderate scores so clipping is never active.
        np.testing.assert_allclose(grad, expected, rtol=1e-6, atol=1e-7)

    def test_gradient_averages_over_batch(self, tiny_data) -> None:
        """Doubling every row leaves the average gradient unchanged (divides by B)."""
        X, y, params = tiny_data

        grad = _model()._gradient(params, np.vstack([X, X]), np.concatenate([y, y]))

        np.testing.assert_allclose(grad, [-1.0 / 6.0, 1.0 / 6.0], rtol=1e-12)

    # --- predict_proba and predict on known parameters -------------------------------

    def test_predict_proba_on_known_parameters(self) -> None:
        model = _with_params(_model(), w=[LN3], b=0.0)

        proba = model.predict_proba(np.array([[1.0], [-1.0], [0.0]]))

        np.testing.assert_allclose(proba, [0.75, 0.25, 0.5], rtol=1e-12)
        assert proba.shape == (3,)

    def test_predict_proba_uses_bias(self) -> None:
        """With w = 0 and b = ln 3, every probability is 3/4."""
        model = _with_params(_model(), w=[0.0, 0.0], b=LN3)

        proba = model.predict_proba(np.array([[5.0, -2.0], [0.0, 1.0]]))

        np.testing.assert_allclose(proba, [0.75, 0.75], rtol=1e-12)

    def test_predict_default_threshold_rule(self) -> None:
        """Class 1 when z >= 0; z = 0 gives probability exactly 0.5, so class 1."""
        model = _with_params(_model(), w=[1.0], b=0.0)

        classes = model.predict(np.array([[-2.0], [-1e-3], [0.0], [1e-3], [2.0]]))

        np.testing.assert_array_equal(classes, [0.0, 0.0, 1.0, 1.0, 1.0])
        assert classes.dtype == np.float64

    def test_predict_custom_threshold(self) -> None:
        """With threshold 0.8: y_hat = 3/4 (z = ln 3) is class 0, y_hat = 5/6 (z = ln 5) is 1."""
        model = _with_params(_model(threshold=0.8), w=[1.0], b=0.0)

        classes = model.predict(np.array([[LN3], [math.log(5.0)], [0.0]]))

        np.testing.assert_array_equal(classes, [0.0, 1.0, 0.0])

    def test_predict_is_threshold_of_predict_proba(self, classification_data) -> None:
        X, y = classification_data
        model = _model(threshold=0.3).fit(X, y)

        classes = model.predict(X)

        expected = (model.predict_proba(X) >= 0.3).astype(np.float64)
        np.testing.assert_array_equal(classes, expected)

    # --- fit ---------------------------------------------------------------------------

    def test_fitted_model_classifies_training_data_well(self, classification_data) -> None:
        X, y = classification_data
        model = _model()

        model.fit(X, y)

        accuracy = np.mean(model.predict(X) == y)
        # About 10% of labels were flipped, so ~90% is the best a linear boundary
        # can do; 0.8 leaves margin while ruling out a broken fit (~50%).
        assert accuracy >= 0.8

    def test_fit_reaches_stationary_point_of_objective(self, classification_data) -> None:
        """At the minimum of the convex objective the full-batch gradient is zero."""
        X, y = classification_data
        model = _model(n_epochs=5000)

        model.fit(X, y)

        params = np.concatenate([[model.b_], model.w_])
        # Gradient descent on a smooth, strongly convex-near-the-minimum objective
        # decays geometrically; 1e-6 is a generous bound after 5000 epochs.
        np.testing.assert_allclose(model._gradient(params, X, y), np.zeros(3), atol=1e-6)

    def test_fit_stores_result_with_decreasing_history(self, classification_data) -> None:
        X, y = classification_data

        model = _model(n_epochs=50).fit(X, y)

        assert isinstance(model.result_, OptimisationResult)
        assert len(model.result_.history) == 50
        # The first value is below log 2, the objective at the all-zero start.
        assert model.result_.history[0] < math.log(2.0)
        assert model.result_.history[-1] < model.result_.history[0]

    def test_fit_returns_self(self, classification_data) -> None:
        X, y = classification_data
        model = _model(n_epochs=2)

        assert model.fit(X, y) is model

    def test_predict_proba_in_open_unit_interval_after_fit(self, classification_data) -> None:
        X, y = classification_data
        model = _model().fit(X, y)

        proba = model.predict_proba(X)

        assert proba.shape == (60,)
        assert np.all((proba > 0.0) & (proba < 1.0))

    @pytest.mark.parametrize(
        "labels",
        [[0.0, 1.0, 2.0], [0.0, 1.0, -1.0], [0.0, 0.5, 1.0]],
        ids=["two", "minus-one", "half"],
    )
    def test_fit_non_binary_labels_raise(self, labels: list[float]) -> None:
        X = np.array([[0.0], [1.0], [2.0]])

        with pytest.raises(ValueError, match=r"\b0\b.*\b1\b"):
            _model(n_epochs=2).fit(X, np.array(labels))

    def test_fit_accepts_single_class_labels(self) -> None:
        """Labels need only be 0 or 1; both classes need not be present."""
        X = np.array([[0.0], [1.0], [2.0]])

        model = _model(n_epochs=2).fit(X, np.zeros(3))

        assert model.w_.shape == (1,)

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
        with pytest.raises(ValueError, match=name):
            _model(n_epochs=2).fit(X, y)

    def test_fit_does_not_modify_inputs(self, classification_data) -> None:
        X, y = classification_data
        X_orig, y_orig = X.copy(), y.copy()

        _model(n_epochs=5).fit(X, y)

        np.testing.assert_array_equal(X, X_orig)
        np.testing.assert_array_equal(y, y_orig)

    # --- errors before fitting and with wrong features ------------------------------

    @pytest.mark.parametrize("method", ["predict", "predict_proba"])
    def test_predict_before_fit_raises(self, method: str) -> None:
        model = _model()

        with pytest.raises(RuntimeError) as exc_info:
            getattr(model, method)(np.zeros((2, 1)))

        # NotImplementedError subclasses RuntimeError, so rule it out explicitly;
        # otherwise unfinished code would pass this test.
        assert not isinstance(exc_info.value, NotImplementedError)

    @pytest.mark.parametrize("method", ["predict", "predict_proba"])
    def test_wrong_number_of_features_raises(self, classification_data, method: str) -> None:
        X, y = classification_data
        model = _model(n_epochs=2).fit(X, y)

        with pytest.raises(ValueError, match="feature"):
            getattr(model, method)(np.zeros((3, 5)))
