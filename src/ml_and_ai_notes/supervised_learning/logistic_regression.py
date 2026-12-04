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

import numpy as np

from ..optimisation.base import Optimiser
from .base import LinearModel


def sigmoid(z: np.ndarray) -> np.ndarray:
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
    # TODO:
    # 1. 1 / (1 + np.exp(-z)) overflows for large negative z (np.exp(1000) is inf),
    #    and the tests check there is no overflow warning. So only ever take exp of
    #    numbers <= 0, using two equivalent formulas:
    #    - where z >= 0: 1 / (1 + exp(-z))
    #    - where z < 0:  exp(z) / (1 + exp(z))
    # 2. out = np.empty_like(z, dtype=float) and pos = z >= 0 (a boolean mask).
    # 3. Fill out[pos] with the first formula (using z[pos]) and out[~pos] with the
    #    second (using z[~pos]).
    # 4. Return out. Don't modify z.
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
        # TODO:
        # 1. If not 0 < threshold < 1, raise ValueError with a message that mentions
        #    "threshold".
        # 2. self.threshold = threshold
        # 3. super().__init__(optimiser)
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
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
        # TODO:
        # 1. Check every label is 0 or 1: np.isin(y, [0, 1]).all(). If not, raise
        #    ValueError saying labels must be 0 or 1.
        # 2. Return super().fit(X, y). That does the shape checks, runs the optimiser
        #    and stores w_, b_ and result_.
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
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
        # TODO:
        # 1. self._check_is_fitted().
        # 2. Check the number of features, as in LinearRegression.predict
        #    (raise ValueError mentioning "features").
        # 3. Return sigmoid(self._linear_score(X, self.w_, self.b_)).
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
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
        # TODO:
        # 1. proba = self.predict_proba(X). This also runs the fitted and feature checks.
        # 2. Apply the threshold with >= (so a probability of exactly 0.5 gives class 1).
        # 3. Return 0/1 as floats: (proba >= self.threshold).astype(float).
        raise NotImplementedError

    def _objective(self, params: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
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
        # TODO:
        # 1. Unpack: w, b = self._unpack(params).
        # 2. y_hat = sigmoid(self._linear_score(X, w, b)).
        # 3. Clip so log() never sees exactly 0 or 1: eps = 1e-12,
        #    y_hat = np.clip(y_hat, eps, 1 - eps).
        # 4. Return the binary cross-entropy as a float:
        #    -mean(y * log(y_hat) + (1 - y) * log(1 - y_hat)).
        raise NotImplementedError

    def _gradient(self, params: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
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
        # TODO: same steps as LinearRegression._gradient, with two differences:
        # 1. Predictions go through the sigmoid: y_hat = sigmoid(self._linear_score(X, w, b)).
        # 2. The factor is -1/B, not -2/B:
        #    grad_b = -err.sum() / B
        #    grad_w = -X.T @ err / B
        # 3. Return self._pack(grad_w, grad_b).
        raise NotImplementedError
