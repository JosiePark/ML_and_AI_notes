r"""Logistic regression.

A binary classifier: predicts the probability that an example belongs to
class 1 by passing a linear score through the sigmoid function,

.. math::

    \hat{y}_i = \sigma(\mathbf{w}^\top \mathbf{x}_i + b) = P(y_i = 1 \mid \mathbf{x}_i),

with the parameters chosen to minimise the binary cross-entropy. See the notes
in ``docs/notes/supervised_learning/logistic_regression.ipynb``.
"""

from __future__ import annotations

from typing import Self

from ..optimisation.base import Array, Optimiser
from .base import LinearModel


def sigmoid(z: Array) -> Array:
    r"""The sigmoid (logistic) function.

    .. math::

        \sigma(z) = \frac{1}{1 + e^{-z}}

    Maps any real number to the range :math:`(0, 1)`, so the output can be read
    as a probability. :math:`\sigma(0) = 0.5`, :math:`\sigma(z) \to 1` as
    :math:`z \to \infty`, and :math:`\sigma(z) \to 0` as :math:`z \to -\infty`.

    Parameters
    ----------
    z : ndarray of shape (n_samples,)
        Linear scores.

    Returns
    -------
    ndarray of shape (n_samples,)
        :math:`\sigma(z)`, element-wise.

    Notes
    -----
    For large negative :math:`z`, computing :math:`e^{-z}` overflows. A
    numerically stable version uses :math:`\frac{1}{1 + e^{-z}}` for
    :math:`z \geq 0` and the equivalent :math:`\frac{e^{z}}{1 + e^{z}}` for
    :math:`z < 0`.
    """
    raise NotImplementedError


class LogisticRegression(LinearModel):
    r"""Logistic regression for binary classification.

    **Model:**

    .. math::

        \hat{y}_i = \sigma(\mathbf{w}^\top \mathbf{x}_i + b) = P(y_i = 1 \mid \mathbf{x}_i)

    **Objective** (binary cross-entropy):

    .. math::

        J(\mathbf{w}, b) = -\frac{1}{n} \sum_{i=1}^{n}
        \big[\, y_i \log \hat{y}_i + (1 - y_i) \log (1 - \hat{y}_i) \,\big]

    There is no closed-form solution, so an optimiser is required. Because
    :math:`J` is convex, any minimum it finds is the global one.

    Parameters
    ----------
    optimiser : Optimiser
        The optimiser used to minimise :math:`J`, e.g.
        ``MiniBatchGradientDescent(batch_size=32, learning_rate=0.1)``.
    threshold : float, default=0.5
        The probability at or above which :meth:`predict` returns class 1. Must be
        strictly between 0 and 1. Raising it makes the classifier more
        cautious about predicting class 1.

    Attributes
    ----------
    threshold : float
        The decision threshold passed to the constructor.
    w_ : ndarray of shape (n_features,)
        The fitted weights. Set by :meth:`fit`.
    b_ : float
        The fitted bias. Set by :meth:`fit`.
    result_ : OptimisationResult
        The optimiser's result, including the objective history.

    Raises
    ------
    ValueError
        If ``threshold`` is not strictly between 0 and 1.

    Examples
    --------
    >>> model = LogisticRegression(BatchGradientDescent(learning_rate=0.5)).fit(X, y)
    >>> probabilities = model.predict_proba(X_new)
    >>> classes = model.predict(X_new)
    """

    threshold: float

    def __init__(self, optimiser: Optimiser, threshold: float = 0.5) -> None:
        # TODO: validate threshold, store it, and call super().__init__(optimiser).
        raise NotImplementedError

    def fit(self, X: Array, y: Array) -> Self:
        """Learn the weights and bias that minimise the cross-entropy.

        Checks the labels, then fits as in :meth:`LinearModel.fit`.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training features. Not modified.
        y : ndarray of shape (n_samples,)
            Training labels, each 0 or 1. Not modified.

        Returns
        -------
        Self
            The fitted model.

        Raises
        ------
        ValueError
            If ``y`` contains values other than 0 and 1, or for any of the
            reasons listed in :meth:`LinearModel.fit`.
        """
        # TODO: check that y only contains 0 and 1, then return super().fit(X, y).
        raise NotImplementedError

    def predict_proba(self, X: Array) -> Array:
        r"""Predict the probability that each example belongs to class 1.

        .. math::

            \hat{y}_i = \sigma(\mathbf{w}^\top \mathbf{x}_i + b)

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            The examples to predict.

        Returns
        -------
        ndarray of shape (n_samples,)
            :math:`P(y_i = 1 \mid \mathbf{x}_i)` for each example, in
            :math:`(0, 1)`.

        Raises
        ------
        RuntimeError
            If the model has not been fitted yet.
        ValueError
            If ``X`` does not have the same number of features as the training
            data.
        """
        raise NotImplementedError

    def predict(self, X: Array) -> Array:
        r"""Predict class labels by thresholding the probability.

        .. math::

            \text{class}_i =
            \begin{cases}
                1 & \text{if } \hat{y}_i \geq \text{threshold} \\
                0 & \text{otherwise}
            \end{cases}

        With the default threshold of 0.5, this is the same as predicting 1
        when the linear score :math:`z_i \geq 0`.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            The examples to classify.

        Returns
        -------
        ndarray of shape (n_samples,)
            The predicted class of each example, 0 or 1, as floats.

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
        r"""Binary cross-entropy.

        .. math::

            J = -\frac{1}{n} \sum_{i=1}^{n}
            \big[\, y_i \log \hat{y}_i + (1 - y_i) \log (1 - \hat{y}_i) \,\big],
            \qquad \hat{y}_i = \sigma(\mathbf{w}^\top \mathbf{x}_i + b)

        Parameters
        ----------
        params : ndarray of shape (n_features + 1,)
            The parameters in the layout ``(b, w_1, ..., w_p)``.
        X : ndarray of shape (n_samples, n_features)
            Features.
        y : ndarray of shape (n_samples,)
            Labels, each 0 or 1.

        Returns
        -------
        float
            The binary cross-entropy.

        Notes
        -----
        If :math:`\hat{y}_i` is exactly 0 or 1, :math:`\log` returns
        :math:`-\infty`. Clip :math:`\hat{y}_i` to
        :math:`[\epsilon, 1 - \epsilon]` (e.g. :math:`\epsilon = 10^{-12}`)
        before taking logs.
        """
        raise NotImplementedError

    def _gradient(self, params: Array, X: Array, y: Array) -> Array:
        r"""Gradient of the binary cross-entropy, averaged over the batch.

        For a batch of :math:`B` examples:

        .. math::

            \frac{\partial J}{\partial b} = -\frac{1}{B} \sum_{i=1}^{B} (y_i - \hat{y}_i)

            \frac{\partial J}{\partial \mathbf{w}} = -\frac{1}{B} \sum_{i=1}^{B}
            (y_i - \hat{y}_i) \, \mathbf{x}_i

        This has the same form as the gradient of linear regression, with
        :math:`\hat{y}_i = \sigma(z_i)` instead of :math:`z_i` and no factor of
        2. The derivative of the sigmoid, :math:`\sigma'(z) = \sigma(z)(1 -
        \sigma(z))`, cancels with the derivative of the logs.

        Parameters
        ----------
        params : ndarray of shape (n_features + 1,)
            The current parameters in the layout ``(b, w_1, ..., w_p)``.
        X : ndarray of shape (batch_size, n_features)
            The features of the current batch.
        y : ndarray of shape (batch_size,)
            The labels of the current batch, each 0 or 1.

        Returns
        -------
        ndarray of shape (n_features + 1,)
            :math:`\left(\frac{\partial J}{\partial b},
            \frac{\partial J}{\partial \mathbf{w}}\right)`, in the same layout
            as ``params``.
        """
        raise NotImplementedError
