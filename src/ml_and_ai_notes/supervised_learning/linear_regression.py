r"""Linear regression.

Predicts a real-valued target as a linear function of the features,

.. math::

    \hat{y}_i = \mathbf{w}^\top \mathbf{x}_i + b,

with the parameters chosen to minimise the mean squared error. See the notes in
``docs/notes/supervised_learning/linear_regression.ipynb``.
"""

from __future__ import annotations

from typing import Self

from ..optimisation.base import Array, Optimiser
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

    def fit(self, X: Array, y: Array) -> Self:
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
        # - If self.optimiser is None: validate inputs, call
        #   self._fit_normal_equations(X, y), set self.result_ = None, return self.
        # - Otherwise: return super().fit(X, y).
        raise NotImplementedError

    def predict(self, X: Array) -> Array:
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
        raise NotImplementedError

    def _objective(self, params: Array, X: Array, y: Array) -> float:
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
        raise NotImplementedError

    def _gradient(self, params: Array, X: Array, y: Array) -> Array:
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
        raise NotImplementedError

    def _fit_normal_equations(self, X: Array, y: Array) -> None:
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
        raise NotImplementedError
