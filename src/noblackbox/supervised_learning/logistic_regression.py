"""Logistic regression for two classes, fitted with an optimiser."""

from __future__ import annotations

import numpy as np

from ..optimisation.base import Optimiser, TwiceDifferentiableObjective
from .base import SupervisedModel


def sigmoid(z: np.ndarray) -> np.ndarray:
    r"""Sigmoid function, which maps any score to a probability between 0 and 1.

    .. math::

        \sigma(z) = \frac{1}{1 + e^{-z}}

    It is computed in the equivalent form :math:`e^{-\log(1 + e^{-z})}`, with
    :func:`numpy.logaddexp` for the logarithm, so that :math:`e^{-z}` does not overflow when
    :math:`z` is very negative. For scores of very large size, the result rounds to exactly
    0 or 1.

    Parameters
    ----------
    z : ndarray of any shape
        Scores :math:`z`. Not modified.

    Returns
    -------
    ndarray of the same shape as ``z``
        The value of :math:`\sigma(z)` for each score.
    """
    return np.exp(-np.logaddexp(0, -z))  # 1 / (1 + e^-z), without overflow


class CrossEntropy(TwiceDifferentiableObjective):
    r"""The objective of logistic regression: the mean cross-entropy on one dataset.

    A column of ones is appended to the :math:`n \times d` design matrix, so that
    :math:`\boldsymbol{\theta} = (\mathbf{w}, b)` holds the :math:`d` weights followed by
    the bias. With predictions :math:`\hat{y}_i = \sigma(\mathbf{w}^\top \mathbf{x}_i + b)`,
    where :math:`\sigma` is the :func:`sigmoid`, the objective is

    .. math::

        J(\boldsymbol{\theta}) = -\frac{1}{n} \sum_{i=1}^{n}
        \big[\, y_i \log \hat{y}_i + (1 - y_i) \log (1 - \hat{y}_i) \,\big]

    This is a function of the parameters of a logistic regression model, for an optimiser to
    minimise. It is not a general metric that compares any :math:`\mathbf{y}` and
    :math:`\hat{\mathbf{y}}`. There is no regularisation penalty.

    It provides its Hessian as well as its gradient, so it also works with optimisers that
    use curvature, such as :class:`~noblackbox.optimisation.newtons_method.NewtonsMethod`.

    Parameters
    ----------
    X : ndarray of shape (n_examples, n_features)
        Design matrix, without a column of ones. Not modified.
    y : ndarray of shape (n_examples,)
        Class labels :math:`\mathbf{y}`, each 0 or 1. Not modified.

    Attributes
    ----------
    X : ndarray of shape (n_examples, n_features + 1)
        Copy of the design matrix with the column of ones added as the last column, so it
        is not the same as the ``X`` passed in.
    y : ndarray of shape (n_examples,)
        Class labels, as passed in.

    Raises
    ------
    ValueError
        If ``X`` is not 2-D, if ``y`` is not 1-D with one entry per row of ``X``, or if
        ``y`` contains any value other than 0 and 1.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_examples, n_features), got shape {X.shape}")
        if y.shape != (X.shape[0],):
            raise ValueError(
                f"y must have one entry per example in X: expected shape ({X.shape[0]},), "
                f"got {y.shape}"
            )
        if not np.isin(y, [0, 1]).all():
            raise ValueError("All values in y must be either 0 or 1")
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
        r"""Evaluate the mean cross-entropy over the whole dataset.

        It is computed from the scores :math:`z_i = \mathbf{w}^\top \mathbf{x}_i + b`
        instead of the predictions :math:`\hat{y}_i = \sigma(z_i)`:

        .. math::

            J(\boldsymbol{\theta}) = \frac{1}{n} \sum_{i=1}^{n}
            \big[ \log(1 + e^{z_i}) - y_i z_i \big]

        This equals the definition in :class:`CrossEntropy`, but never takes
        :math:`\log 0`, even when :math:`\hat{y}_i` rounds to 0 or 1.

        Parameters
        ----------
        theta : ndarray of shape (n_features + 1,)
            Parameters :math:`\boldsymbol{\theta}`, with the bias last. Not modified.

        Returns
        -------
        float
            The mean cross-entropy :math:`J(\boldsymbol{\theta})`.
        """
        z = self.X @ theta
        # cross-entropy written in terms of z, so it never takes log(0)
        return float(np.mean(np.logaddexp(0, z) - self.y * z))

    def gradient(self, theta: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
        r"""Evaluate the gradient, over the whole dataset or a batch of examples.

        Over the whole dataset, with :math:`\mathbf{X}` including the column of ones, this
        is

        .. math::

            \nabla J(\boldsymbol{\theta}) = \frac{1}{n} \mathbf{X}^\top
            (\hat{\mathbf{y}} - \mathbf{y}),
            \qquad \hat{\mathbf{y}} = \sigma(\mathbf{X} \boldsymbol{\theta})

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
        return X.T @ (sigmoid(X @ theta) - y) / len(y)

    def hessian(self, theta: np.ndarray) -> np.ndarray:
        r"""Evaluate the Hessian over the whole dataset.

        With :math:`\mathbf{X}` including the column of ones, this is

        .. math::

            \mathbf{H}(\boldsymbol{\theta}) = \frac{1}{n} \mathbf{X}^\top \mathbf{S}
            \mathbf{X},
            \qquad \mathbf{S} = \operatorname{diag}\big( \hat{y}_i (1 - \hat{y}_i) \big),
            \qquad \hat{\mathbf{y}} = \sigma(\mathbf{X} \boldsymbol{\theta})

        The :math:`n \times n` matrix :math:`\mathbf{S}` is never formed. Multiplying by it
        only scales row :math:`i` of :math:`\mathbf{X}` by :math:`\hat{y}_i (1 - \hat{y}_i)`,
        so the rows are scaled directly.

        :math:`\mathbf{H}` is positive semi-definite everywhere, so :math:`J` is convex. It
        is singular if the columns of :math:`\mathbf{X}` are linearly dependent, e.g. if two
        features are identical, although rounding can hide this. It also shrinks towards
        zero as the predictions approach 0 and 1.

        Parameters
        ----------
        theta : ndarray of shape (n_features + 1,)
            Parameters :math:`\boldsymbol{\theta}`, with the bias last. Not modified.

        Returns
        -------
        ndarray of shape (n_features + 1, n_features + 1)
            The Hessian: the second derivatives, with the weights :math:`\mathbf{w}` first
            and the bias :math:`b` in the last row and column.
        """
        y_hat = sigmoid(self.X @ theta)
        s = y_hat * (1 - y_hat)
        return self.X.T @ (s[:, None] * self.X) / self.n_examples


class LogisticRegression(SupervisedModel):
    r"""Logistic regression, which predicts which of two classes an example belongs to.

    The model passes a weighted sum of the features plus a bias through the
    :func:`sigmoid`, which gives the probability of class 1:

    .. math::

        \hat{y}_i = \sigma(\mathbf{w}^\top \mathbf{x}_i + b)
        = P(y_i = 1 \mid \mathbf{x}_i)

    :meth:`predict_proba` returns these probabilities. :meth:`predict` returns class labels,
    as integers: 1 if :math:`\hat{y}_i \geq 0.5`, otherwise 0.

    Fitting looks for the weights :math:`\mathbf{w}` and bias :math:`b` that minimise the
    mean cross-entropy on the training examples, :class:`CrossEntropy`:

    .. math::

        J(\mathbf{w}, b) = -\frac{1}{n} \sum_{i=1}^{n}
        \big[\, y_i \log \hat{y}_i + (1 - y_i) \log (1 - \hat{y}_i) \,\big]

    The targets passed to :meth:`fit` must be class labels, each 0 or 1. Any other value
    raises ``ValueError``.

    There is no closed-form solution, so an optimiser is required. It starts from
    :math:`\mathbf{w} = \mathbf{0}` and :math:`b = 0`. :math:`J` is convex, so any minimum
    is the global one. If the run does not converge, there is no error or warning, so check
    ``result_.converged`` and ``result_.history`` after fitting. Stochastic and mini-batch
    methods often report ``converged=False`` even when the fit is good, because the
    parameters keep moving around near the minimum. In that case, check that the history has
    levelled off.

    :class:`~noblackbox.optimisation.newtons_method.NewtonsMethod` usually needs far fewer
    iterations than gradient descent and has no learning rate to choose, but :meth:`fit`
    then raises ``numpy.linalg.LinAlgError`` if the Hessian is singular at any step, e.g.
    because two features are identical. Rounding can hide this, so an error is not guaranteed.

    If the classes are linearly separable, i.e. a hyperplane separates them perfectly,
    :math:`J` has no minimum. It gets closer and closer to 0 as the weights grow without
    limit, so the fitted weights depend on when the optimiser stops, and the probabilities
    become overconfident. ``result_.converged`` does not reliably detect this: the gradient
    also shrinks towards zero, so a long enough run can fall below the optimiser's
    ``tolerance`` and report ``converged=True``. Newton's method can do so after far
    fewer iterations. Large weights and a history that keeps falling towards 0 are signs of
    separable data.

    Parameters
    ----------
    optimiser : Optimiser
        Method used to minimise the objective, e.g.
        :class:`~noblackbox.optimisation.gradient_descent.GradientDescent` or
        :class:`~noblackbox.optimisation.newtons_method.NewtonsMethod`.

    Attributes
    ----------
    w\_ : ndarray of shape (n_features,)
        Fitted weights :math:`\mathbf{w}`.
    b\_ : float
        Fitted bias :math:`b`.
    result\_ : OptimisationResult
        Outcome of the optimiser's run. Its ``theta`` holds the weights followed by the
        bias.
    n_features\_ : int
        Number of features :math:`d` in the data passed to :meth:`fit`.

    Raises
    ------
    TypeError
        If ``optimiser`` is not an :class:`~noblackbox.optimisation.base.Optimiser`
        instance, e.g. if it is None.
    """

    def __init__(self, optimiser: Optimiser) -> None:
        if not isinstance(optimiser, Optimiser):
            raise TypeError(
                "optimiser must be an Optimiser instance, because logistic regression has no "
                f"closed-form solution, got {optimiser!r}"
            )
        self.optimiser = optimiser

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Find the weights and bias with the optimiser, starting from zeros."""
        objective = CrossEntropy(X, y)
        theta_0 = np.zeros(objective.n_parameters)
        result = self.optimiser.minimise(objective, theta_0)
        theta = result.theta

        self.w_ = theta[:-1]
        self.b_ = float(theta[-1])
        self.result_ = result

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        r"""Predict the probability that each example belongs to class 1.

        .. math::

            \hat{y}_i = \sigma(\mathbf{w}^\top \mathbf{x}_i + b)
            = P(y_i = 1 \mid \mathbf{x}_i)

        The probability of class 0 is :math:`1 - \hat{y}_i`. It is not returned, unlike in
        scikit-learn, whose ``predict_proba`` has one column per class.

        Parameters
        ----------
        X : ndarray of shape (n_examples, n_features)
            Design matrix :math:`\mathbf{X}` of the examples to predict, with the same
            features as in :meth:`fit`. May have no rows. Not modified.

        Returns
        -------
        ndarray of shape (n_examples,)
            Probabilities :math:`\hat{y}_1, \dots, \hat{y}_n` of class 1, one per row of
            ``X``. Empty if ``X`` has no rows.

        Raises
        ------
        ValueError
            If the model has not been fitted, or if ``X`` is not 2-D with ``n_features_``
            columns.
        """
        self._check_predict_input(X)
        return sigmoid(X @ self.w_ + self.b_)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        """Return class 1 where its probability is at least 0.5, otherwise class 0."""
        return (self.predict_proba(X) >= 0.5).astype(int)
