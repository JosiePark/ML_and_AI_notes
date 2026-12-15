"""Tests for the abstract model in ``noblackbox.supervised_learning.base``."""

from __future__ import annotations

import numpy as np
import pytest

from noblackbox.supervised_learning.base import SupervisedModel


class _DummyModel(SupervisedModel):
    """Minimal concrete model: predicts the sum of a row of X plus the mean of y in fit.

    It counts the calls to ``_fit``, which raises ``ArithmeticError`` if ``fails`` is true.
    """

    def __init__(self, fails: bool = False) -> None:
        super().__init__()
        self.fails = fails
        self.n_fit_calls = 0

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.n_fit_calls += 1
        if self.fails:
            raise ArithmeticError("fitting failed")
        self.y_mean_ = y.mean()

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return X.sum(axis=1) + self.y_mean_


class _NoFit(SupervisedModel):
    def _predict(self, X: np.ndarray) -> np.ndarray:
        return X[:, 0]


class _NoPredict(SupervisedModel):
    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        pass


@pytest.fixture
def X() -> np.ndarray:
    return np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])


@pytest.fixture
def y() -> np.ndarray:
    return np.array([10.0, 20.0, 60.0])  # mean 30


class TestSupervisedModel:
    def test_predictions_use_the_fitted_values_and_new_X(
        self, X: np.ndarray, y: np.ndarray
    ) -> None:
        y_hat = _DummyModel().fit(X, y).predict(np.array([[1.0, 1.0], [0.0, -5.0]]))
        # Row sums 2 and -5, plus the mean target 30. Exact up to rounding, so a tight tolerance.
        np.testing.assert_allclose(y_hat, [32.0, 25.0], rtol=1e-10)

    def test_fit_returns_the_same_object(self, X: np.ndarray, y: np.ndarray) -> None:
        model = _DummyModel()
        assert model.fit(X, y) is model

    def test_refitting_updates_the_number_of_features(self, X: np.ndarray, y: np.ndarray) -> None:
        model = _DummyModel().fit(X, y)
        assert model.n_features_ == 2
        model.fit(np.ones((3, 4)), y)
        assert model.n_features_ == 4
        assert model.predict(np.ones((5, 4))).shape == (5,)
        with pytest.raises(ValueError, match="features"):
            model.predict(X)

    def test_one_example_with_one_feature(self) -> None:
        model = _DummyModel().fit(np.array([[2.0]]), np.array([3.0]))
        # 2 + 3, exact up to rounding.
        np.testing.assert_allclose(model.predict(np.array([[2.0]])), [5.0], rtol=1e-10)

    def test_predict_allows_X_with_no_rows(self, X: np.ndarray, y: np.ndarray) -> None:
        assert _DummyModel().fit(X, y).predict(np.empty((0, 2))).shape == (0,)

    def test_inputs_are_not_modified(self, X: np.ndarray, y: np.ndarray) -> None:
        X_before, y_before = X.copy(), y.copy()
        _DummyModel().fit(X, y).predict(X)
        np.testing.assert_array_equal(X, X_before)
        np.testing.assert_array_equal(y, y_before)

    @pytest.mark.parametrize(
        ("X_shape", "y_shape", "match"),
        [
            ((3,), (3,), "2-D"),
            ((3, 2, 1), (3,), "2-D"),
            ((3, 2), (3, 1), "1-D"),
            ((3, 2), (), "1-D"),
            ((0, 2), (0,), "at least one"),
            ((3, 2), (2,), "one entry per example"),
            ((3, 2), (4,), "one entry per example"),
        ],
        ids=["X_1d", "X_3d", "y_2d", "y_0d", "no_rows", "y_too_short", "y_too_long"],
    )
    def test_fit_rejects_invalid_data_before_fitting(
        self, X_shape: tuple[int, ...], y_shape: tuple[int, ...], match: str
    ) -> None:
        model = _DummyModel()
        with pytest.raises(ValueError, match=match):
            model.fit(np.ones(X_shape), np.ones(y_shape))
        assert model.n_fit_calls == 0

    def test_predict_before_fit_is_rejected(self, X: np.ndarray) -> None:
        with pytest.raises(ValueError, match="fitted"):
            _DummyModel().predict(X)

    def test_failed_first_fit_leaves_the_model_unfitted(self, X: np.ndarray, y: np.ndarray) -> None:
        model = _DummyModel(fails=True)
        with pytest.raises(ArithmeticError):
            model.fit(X, y)
        with pytest.raises(ValueError, match="fitted"):
            model.predict(X)

    @pytest.mark.parametrize(
        "shape",
        [(2,), (3, 2, 1), (3, 1), (3, 3)],
        ids=["1d", "3d", "too_few_features", "too_many_features"],
    )
    def test_predict_rejects_X_of_the_wrong_shape(
        self, X: np.ndarray, y: np.ndarray, shape: tuple[int, ...]
    ) -> None:
        model = _DummyModel().fit(X, y)
        with pytest.raises(ValueError, match="features"):
            model.predict(np.ones(shape))

    @pytest.mark.parametrize("cls", [SupervisedModel, _NoFit, _NoPredict])
    def test_incomplete_classes_cannot_be_instantiated(self, cls: type[SupervisedModel]) -> None:
        with pytest.raises(TypeError, match="abstract"):
            cls()
