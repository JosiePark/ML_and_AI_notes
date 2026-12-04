r"""Linear regression.

Predicts a real-valued target as a linear function of the features,

.. math::

    \hat{y}_i = \mathbf{w}^\top \mathbf{x}_i + b,

with the parameters chosen to minimise the mean squared error. See the notes in
``docs/notes/supervised_learning/linear_regression.ipynb``.
"""

from __future__ import annotations

from typing import Self

import numpy as np

from ..optimisation.base import Optimiser
from .base import LinearModel


class LinearRegression(LinearModel):
    r"""Linear regression, fitted by least squares.

    **Model:**

    .. math::

        \hat{y}_i = \mathbf{w}^\top \mathbf{x}_i + b

    **Objective** (mean squared error):

    .. math::

        J(\mathbf{w}, b) = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2

    The model can be fitted in two ways, chosen by ``optimiser``:

    - ``optimiser=None``: the **closed-form solution** (normal equations),
      solved exactly in one step;
    - an :class:`~ml_and_ai_notes.optimisation.base.Optimiser`, e.g.
      ``BatchGradientDescent(learning_rate=0.1)``: **iterative** minimisation
      using :meth:`_gradient`.

    Both find the same minimum, because :math:`J` is convex.

    Parameters
    ----------
    optimiser : Optimiser or None, default=None
        The optimiser used to minimise :math:`J`. ``None`` uses the closed-form
        solution instead.

    Attributes
    ----------
    w_ : ndarray of shape (n_features,)
        The fitted weights. Set by :meth:`fit`.
    b_ : float
        The fitted bias. Set by :meth:`fit`.
    result_ : OptimisationResult or None
        The optimiser's result, including the objective history. ``None``
        when fitted with the closed-form solution.

    Examples
    --------
    >>> model = LinearRegression().fit(X, y)  # closed form
    >>> model = LinearRegression(BatchGradientDescent(learning_rate=0.1)).fit(X, y)
    >>> y_hat = model.predict(X_new)
    """

    def __init__(self, optimiser: Optimiser | None = None) -> None:
        super().__init__(optimiser)

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        r"""Learn the weights and bias that minimise the mean squared error.

        If ``optimiser`` is ``None``, solves the normal equations directly with
        :meth:`_fit_normal_equations`. Otherwise uses the optimiser, as in
        :meth:`LinearModel.fit`.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training features. Not modified.
        y : ndarray of shape (n_samples,)
            Real-valued training targets. Not modified.

        Returns
        -------
        Self
            The fitted model.

        Raises
        ------
        ValueError
            If ``X`` is not 2-D, ``y`` is not 1-D, or ``X`` and ``y`` have
            different numbers of rows.
        """
        # TODO:
        # 1. If self.optimiser is None (closed form):
        #    a. Validate X and y: the same three checks as LinearModel.fit (X 2-D,
        #       y 1-D, same number of rows). Consider moving them into a helper on
        #       LinearModel (e.g. _validate_fit_inputs) so both fits can share them.
        #    b. Call self._fit_normal_equations(X, y).
        #    c. Set self.result_ = None (there was no optimiser run).
        #    d. Return self.
        # 2. Otherwise: return super().fit(X, y).
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        r"""Predict real-valued targets: :math:`\hat{y}_i = \mathbf{w}^\top \mathbf{x}_i + b`.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            The examples to predict.

        Returns
        -------
        ndarray of shape (n_samples,)
            The predictions :math:`\hat{y}_i`.

        Raises
        ------
        RuntimeError
            If the model has not been fitted yet.
        ValueError
            If ``X`` does not have the same number of features as the training
            data.
        """
        # TODO:
        # 1. self._check_is_fitted().
        # 2. Check X.shape[1] == self.w_.shape[0]; if not, raise ValueError with a
        #    message that mentions "features".
        # 3. Return self._linear_score(X, self.w_, self.b_).
        raise NotImplementedError

    def _objective(self, params: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        r"""Mean squared error.

        .. math::

            J = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2,
            \qquad \hat{y}_i = \mathbf{w}^\top \mathbf{x}_i + b

        Parameters
        ----------
        params : ndarray of shape (n_features + 1,)
            The parameters in the layout ``(b, w_1, ..., w_p)``.
        X : ndarray of shape (n_samples, n_features)
            Features.
        y : ndarray of shape (n_samples,)
            Targets.

        Returns
        -------
        float
            The mean squared error.
        """
        # TODO:
        # 1. Unpack: w, b = self._unpack(params).
        # 2. Predict: y_hat = self._linear_score(X, w, b).
        # 3. Return the mean squared error as a float: float(np.mean((y - y_hat) ** 2)).
        raise NotImplementedError

    def _gradient(self, params: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        r"""Gradient of the mean squared error, averaged over the batch.

        For a batch of :math:`B` examples:

        .. math::

            \frac{\partial J}{\partial b} = -\frac{2}{B} \sum_{i=1}^{B} (y_i - \hat{y}_i)

            \frac{\partial J}{\partial \mathbf{w}} = -\frac{2}{B} \sum_{i=1}^{B}
            (y_i - \hat{y}_i) \, \mathbf{x}_i

        Parameters
        ----------
        params : ndarray of shape (n_features + 1,)
            The current parameters in the layout ``(b, w_1, ..., w_p)``.
        X : ndarray of shape (batch_size, n_features)
            The features of the current batch.
        y : ndarray of shape (batch_size,)
            The targets of the current batch.

        Returns
        -------
        ndarray of shape (n_features + 1,)
            :math:`\left(\frac{\partial J}{\partial b},
            \frac{\partial J}{\partial \mathbf{w}}\right)`, in the same layout
            as ``params``.
        """
        # TODO:
        # 1. Unpack and predict, as in _objective.
        # 2. Residuals: err = y - y_hat, shape (B,).
        # 3. B = len(y): the size of THIS batch, not of the full dataset.
        # 4. Bias gradient:   grad_b = -2 * err.sum() / B
        # 5. Weight gradient: grad_w = -2 * X.T @ err / B, shape (n_features,)
        #    (the matrix form of -2/B * sum_i err_i * x_i).
        # 6. Return them in the same layout as params (bias first):
        #    self._pack(grad_w, grad_b).
        raise NotImplementedError

    def _fit_normal_equations(self, X: np.ndarray, y: np.ndarray) -> None:
        r"""Fit the parameters exactly with the closed-form solution.

        Appends a column of ones to ``X`` for the bias, giving the design
        matrix :math:`\tilde{X} = [\mathbf{1}, X]` of shape
        ``(n_samples, n_features + 1)``, and solves the normal equations

        .. math::

            \tilde{X}^\top \tilde{X} \, \boldsymbol{\theta} = \tilde{X}^\top \mathbf{y}

        for :math:`\boldsymbol{\theta} = (b, w_1, \dots, w_p)`. Sets ``w_`` and
        ``b_``.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training features.
        y : ndarray of shape (n_samples,)
            Training targets.

        Notes
        -----
        Do not compute :math:`(\tilde{X}^\top \tilde{X})^{-1}` explicitly: it is
        slow and numerically unstable. Use a least-squares solver such as
        ``np.linalg.lstsq``, which also handles the case where
        :math:`\tilde{X}^\top \tilde{X}` is not invertible (returning the
        minimum-norm solution).
        """
        # TODO:
        # 1. Design matrix with a column of ones at the front, for the bias:
        #    A = np.column_stack([np.ones(len(X)), X]), shape (n_samples, n_features + 1).
        # 2. Solve least squares (don't invert X^T X yourself):
        #    theta = np.linalg.lstsq(A, y, rcond=None)[0]
        # 3. theta is already in the layout [b, w_1, ...], so:
        #    self.w_, self.b_ = self._unpack(theta)
        raise NotImplementedError
