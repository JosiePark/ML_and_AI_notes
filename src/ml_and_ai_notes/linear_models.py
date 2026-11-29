"""Linear models implemented from scratch with NumPy."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _add_bias(X: NDArray[np.float64]) -> NDArray[np.float64]:
    """Prepend a column of ones to ``X`` so the first weight acts as the intercept."""
    return np.hstack([np.ones((X.shape[0], 1)), X])


def mean_squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    r"""Mean squared error.

    .. math::

        \text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))


@dataclass
class LinearRegression:
    """Ordinary least squares linear regression.

    Parameters
    ----------
    method:
        ``"normal"`` solves the normal equations in closed form;
        ``"gd"`` uses batch gradient descent.
    learning_rate:
        Step size for gradient descent.
    n_iters:
        Number of gradient descent iterations.

    Attributes
    ----------
    weights:
        Fitted parameters, with the intercept at index 0.
    loss_history:
        MSE recorded at each gradient descent iteration (empty for ``"normal"``).
    """

    method: str = "normal"
    learning_rate: float = 0.01
    n_iters: int = 1000
    weights: NDArray[np.float64] | None = field(default=None, init=False)
    loss_history: list[float] = field(default_factory=list, init=False)

    def fit(self, X: ArrayLike, y: ArrayLike) -> LinearRegression:
        X_b = _add_bias(np.atleast_2d(np.asarray(X, dtype=float)).reshape(len(y), -1))
        y = np.asarray(y, dtype=float)

        if self.method == "normal":
            # lstsq is more numerically stable than inverting X^T X directly.
            self.weights, *_ = np.linalg.lstsq(X_b, y, rcond=None)
        elif self.method == "gd":
            n = X_b.shape[0]
            self.weights = np.zeros(X_b.shape[1])
            self.loss_history = []
            for _ in range(self.n_iters):
                residuals = X_b @ self.weights - y
                gradient = (2 / n) * X_b.T @ residuals
                self.weights -= self.learning_rate * gradient
                self.loss_history.append(float(np.mean(residuals**2)))
        else:
            raise ValueError(f"Unknown method {self.method!r}; expected 'normal' or 'gd'.")
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        if self.weights is None:
            raise RuntimeError("Model has not been fitted yet; call fit() first.")
        X = np.asarray(X, dtype=float).reshape(-1, len(self.weights) - 1)
        return _add_bias(X) @ self.weights
