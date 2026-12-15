"""Linear regression, fitted with a closed-form solution or an optimiser."""

from __future__ import annotations

import numpy as np

from ..optimisation.base import Objective, Optimiser
from .base import SupervisedModel


class MeanSquaredError(Objective):
    r"""The objective of linear regression: the mean squared error on one dataset.

    A column of ones is appended to the :math:`n \times d` design matrix, so that
    :math:`\boldsymbol{\theta} = (\mathbf{w}, b)` holds the :math:`d` weights followed by
    the bias. With :math:`\mathbf{X}` including that column, the objective is

    .. math::

        J(\boldsymbol{\theta}) = \frac{1}{n} \sum_{i=1}^{n}
        \left( y_i - \mathbf{w}^\top \mathbf{x}_i - b \right)^2
        = \frac{1}{n} \lVert \mathbf{y} - \mathbf{X} \boldsymbol{\theta} \rVert^2

    This is a function of the parameters of a linear model, for an optimiser to minimise.
    It is not a general metric that compares any :math:`\mathbf{y}` and
    :math:`\hat{\mathbf{y}}`.

    Parameters
    ----------
    X : ndarray of shape (n_examples, n_features)
        Design matrix, without a column of ones. Not modified.
    y : ndarray of shape (n_examples,)
        Targets :math:`\mathbf{y}`. Not modified.

    Attributes
    ----------
    X : ndarray of shape (n_examples, n_features + 1)
        Copy of the design matrix with the column of ones added as the last column, so it
        is not the same as the ``X`` passed in.
    y : ndarray of shape (n_examples,)
        Targets, as passed in.

    Raises
    ------
    ValueError
        If ``X`` is not 2-D, or if ``y`` is not 1-D with one entry per row of ``X``.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_examples, n_features), got shape {X.shape}")
        if y.shape != (X.shape[0],):
            raise ValueError(
                f"y must have one entry per example in X: expected shape ({X.shape[0]},), "
                f"got {y.shape}"
            )
        self.X = np.column_stack([X, np.ones(X.shape[0])])  # last column is for the bias
        self.y = y

    @property
    def n_examples(self) -> int:
        """Number of examples :math:`n` in the dataset.

        Returns
        -------
        int
            The number of examples.
        """
        return self.X.shape[0]

    @property
    def n_parameters(self) -> int:
        """Number of parameters, :math:`d + 1`, i.e. one weight per feature, plus the bias.

        Returns
        -------
        int
            The number of parameters.
        """
        return self.X.shape[1]

    def value(self, theta: np.ndarray) -> float:
        r"""Evaluate the mean squared error over the whole dataset.

        .. math::

            J(\boldsymbol{\theta}) = \frac{1}{n}
            \lVert \mathbf{y} - \mathbf{X} \boldsymbol{\theta} \rVert^2

        Parameters
        ----------
        theta : ndarray of shape (n_features + 1,)
            Parameters :math:`\boldsymbol{\theta}`, with the bias last. Not modified.

        Returns
        -------
        float
            The mean squared error :math:`J(\boldsymbol{\theta})`.
        """
        return float(np.mean((self.y - self.X @ theta) ** 2))

    def gradient(self, theta: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
        r"""Evaluate the gradient, over the whole dataset or a batch of examples.

        Over the whole dataset, this is

        .. math::

            \nabla J(\boldsymbol{\theta}) = \frac{2}{n} \mathbf{X}^\top
            (\mathbf{X} \boldsymbol{\theta} - \mathbf{y})

        Over a batch of :math:`B` examples, only their rows of :math:`\mathbf{X}` and
        :math:`\mathbf{y}` are used, and the average is over the batch: :math:`B` replaces
        :math:`n`. The result estimates the full gradient, on the same scale.

        Parameters
        ----------
        theta : ndarray of shape (n_features + 1,)
            Parameters :math:`\boldsymbol{\theta}`, with the bias last. Not modified.
        indices : ndarray of shape (batch_size,) or None, default None
            Row indices of the examples in the batch. If None, use every example.

        Returns
        -------
        ndarray of shape (n_features + 1,)
            The gradient: the derivatives with respect to the weights
            :math:`\mathbf{w}`, then the derivative with respect to the bias :math:`b`.
        """
        X, y = (self.X, self.y) if indices is None else (self.X[indices], self.y[indices])
        return 2 / len(y) * X.T @ (X @ theta - y)


class LinearRegression(SupervisedModel):
    r"""Linear regression, which predicts a weighted sum of the features plus a bias.

    For a design matrix :math:`\mathbf{X}` with one row per example, the predictions are

    .. math::

        \hat{\mathbf{y}} = \mathbf{X} \mathbf{w} + b

    Fitting finds the weights :math:`\mathbf{w}` and bias :math:`b` that minimise the mean
    squared error on the training examples, :class:`MeanSquaredError`:

    .. math::

        J(\mathbf{w}, b) = \frac{1}{n} \sum_{i=1}^{n}
        \left( y_i - \mathbf{w}^\top \mathbf{x}_i - b \right)^2

    With ``optimiser=None``, it uses the closed-form solution, found with a least-squares
    solver (:func:`numpy.linalg.lstsq`) instead of by inverting a matrix. This also works
    when the minimiser is not unique, e.g. when one feature is an exact linear combination
    of the others. It then returns the minimiser :math:`(\mathbf{w}, b)` with the smallest
    norm. That norm includes the bias, so :math:`b` is made small along with
    :math:`\mathbf{w}`.

    Otherwise, the optimiser minimises :math:`J`, starting from :math:`\mathbf{w} =
    \mathbf{0}` and :math:`b = 0`. If the run does not converge, there is no error or
    warning, so check ``result_.converged`` and ``result_.history`` after fitting.
    Stochastic and mini-batch methods often report ``converged=False`` even when the fit is
    good, because the parameters keep moving around near the minimum. In that case, check
    that the history has levelled off.

    Parameters
    ----------
    optimiser : Optimiser or None, default None
        Method used to minimise the objective, e.g.
        :class:`~noblackbox.optimisation.gradient_descent.GradientDescent`. If None, use
        the closed-form solution.

    Attributes
    ----------
    w\_ : ndarray of shape (n_features,)
        Fitted weights :math:`\mathbf{w}`.
    b\_ : float
        Fitted bias :math:`b`.
    result\_ : OptimisationResult or None
        Outcome of the optimiser's run, or None if the closed-form solution was used. Its
        ``theta`` holds the weights followed by the bias.
    n_features\_ : int
        Number of features :math:`d` in the data passed to :meth:`fit`.
    """

    def __init__(self, optimiser: Optimiser | None = None) -> None:
        self.optimiser = optimiser

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Find the weights and bias, with the closed-form solution or the optimiser."""
        objective = MeanSquaredError(X, y)
        if self.optimiser is None:
            result = None
            theta = np.linalg.lstsq(objective.X, y)[0]
        else:
            theta_0 = np.zeros(objective.n_parameters)
            result = self.optimiser.minimise(objective, theta_0)
            theta = result.theta

        self.w_ = theta[:-1]
        self.b_ = float(theta[-1])
        self.result_ = result

    def _predict(self, X: np.ndarray) -> np.ndarray:
        """Compute the weighted sum of the features plus the bias, for each row of ``X``."""
        return X @ self.w_ + self.b_
