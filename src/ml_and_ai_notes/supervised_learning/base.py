"""Base class shared by all linear models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

from ..optimisation.base import Array, OptimisationResult, Optimiser


class LinearModel(ABC):
    r"""Parent class for models built on a linear score.

    Every linear model computes, for each example :math:`\mathbf{x}_i`, the
    **linear score**

    .. math::

        z_i = \mathbf{w}^\top \mathbf{x}_i + b

    where :math:`\mathbf{w} \in \mathbb{R}^p` are the **weights** and
    :math:`b \in \mathbb{R}` is the **bias**. Models differ in how they turn
    the score into a prediction (e.g. linear regression uses :math:`z_i`
    directly, logistic regression passes it through the sigmoid) and in the
    objective they minimise.

    This class implements what is the same for every linear model: fitting the
    parameters with an :class:`~ml_and_ai_notes.optimisation.base.Optimiser`,
    computing the linear score, and converting between :math:`(\mathbf{w}, b)`
    and the flat parameter vector the optimiser works with. Subclasses
    implement :meth:`predict`, :meth:`_objective` and :meth:`_gradient`.

    Parameters
    ----------
    optimiser : Optimiser or None
        The optimiser used by :meth:`fit` to minimise the objective, e.g.
        ``MiniBatchGradientDescent(batch_size=32, learning_rate=0.1)``. The
        model gives it the gradient and objective; the optimiser decides how
        to step. ``None`` is only valid for subclasses that can fit without an
        optimiser (e.g. :class:`LinearRegression` with its closed-form
        solution). Otherwise :meth:`fit` raises ``ValueError``.

    Attributes
    ----------
    optimiser : Optimiser or None
        The optimiser passed to the constructor.
    w_ : ndarray of shape (n_features,)
        The fitted weights :math:`\hat{\mathbf{w}}`. Set by :meth:`fit`.
    b_ : float
        The fitted bias :math:`\hat{b}`. Set by :meth:`fit`.
    result_ : OptimisationResult or None
        The optimiser's full result from the last call to :meth:`fit`,
        including the objective history for plotting. ``None`` if the model
        was fitted without an optimiser.

    Notes
    -----
    **Parameter layout.** The optimiser works with a single flat vector
    ``params`` of length ``n_features + 1``. This class always uses the layout

    .. math::

        \text{params} = (b, w_1, \dots, w_p)

    i.e. the bias first, then the weights. :meth:`_pack` and :meth:`_unpack`
    convert between the two forms, and :meth:`_gradient` must return its
    entries in the same order.
    """

    optimiser: Optimiser | None
    w_: Array
    b_: float
    result_: OptimisationResult | None

    def __init__(self, optimiser: Optimiser | None) -> None:
        # TODO: store the optimiser.
        raise NotImplementedError

    def fit(self, X: Array, y: Array) -> Self:
        r"""Learn the weights and bias from training data.

        Finds :math:`\hat{\mathbf{w}}, \hat{b} = \arg\min_{\mathbf{w}, b} J(\mathbf{w}, b)`
        by passing :meth:`_gradient` and :meth:`_objective` to the optimiser,
        starting from all-zero parameters.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training features: one row per example, one column per feature.
            Not modified.
        y : ndarray of shape (n_samples,)
            Training targets, one per row of ``X``. Not modified.

        Returns
        -------
        Self
            The fitted model, so calls can be chained:
            ``model.fit(X, y).predict(X_new)``.

        Raises
        ------
        ValueError
            If ``X`` is not 2-D, ``y`` is not 1-D, ``X`` and ``y`` have
            different numbers of rows, or ``self.optimiser`` is ``None``.
        """
        # TODO:
        # 1. Validate X and y.
        # 2. Check self.optimiser is not None.
        # 3. params0 = zeros of length n_features + 1.
        # 4. result = self.optimiser.minimise(self._gradient, params0, X, y, self._objective)
        # 5. Store self.w_, self.b_ (via self._unpack) and self.result_.
        # 6. Return self.
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: Array) -> Array:
        """Predict targets for new examples. Each model defines this.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            The examples to predict, with the same features as the training
            data.

        Returns
        -------
        ndarray of shape (n_samples,)
            One prediction per row of ``X``.

        Raises
        ------
        RuntimeError
            If the model has not been fitted yet.
        ValueError
            If ``X`` does not have the same number of features as the training
            data.
        """

    @abstractmethod
    def _objective(self, params: Array, X: Array, y: Array) -> float:
        """Compute the objective :math:`J` for the given parameters.

        Passed to the optimiser as its ``objective_fn``. The optimiser calls it
        on the full training set at the end of each epoch, to record the
        history and check for early stopping.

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
            The average loss over the given examples.
        """

    @abstractmethod
    def _gradient(self, params: Array, X: Array, y: Array) -> Array:
        r"""Compute the gradient of the objective for the given parameters.

        Passed to the optimiser as its ``grad_fn``. The optimiser calls it on
        **one batch at a time**, so it must average over the rows it is given
        (:math:`B` = ``len(y)``), not over the full training set. The same
        method then works for batch, mini-batch and stochastic gradient
        descent.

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
            \frac{\partial J}{\partial w_1}, \dots,
            \frac{\partial J}{\partial w_p}\right)`, in the same layout as
            ``params``.
        """

    @staticmethod
    def _linear_score(X: Array, w: Array, b: float) -> Array:
        r"""Compute the linear score :math:`z_i = \mathbf{w}^\top \mathbf{x}_i + b`.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Features.
        w : ndarray of shape (n_features,)
            Weights.
        b : float
            Bias.

        Returns
        -------
        ndarray of shape (n_samples,)
            One score per row of ``X``, i.e. :math:`X\mathbf{w} + b`.
        """
        raise NotImplementedError

    @staticmethod
    def _pack(w: Array, b: float) -> Array:
        """Combine the weights and bias into one parameter vector.

        Parameters
        ----------
        w : ndarray of shape (n_features,)
            Weights.
        b : float
            Bias.

        Returns
        -------
        ndarray of shape (n_features + 1,)
            ``(b, w_1, ..., w_p)``.
        """
        raise NotImplementedError

    @staticmethod
    def _unpack(params: Array) -> tuple[Array, float]:
        """Split a parameter vector into weights and bias.

        The inverse of :meth:`_pack`.

        Parameters
        ----------
        params : ndarray of shape (n_features + 1,)
            Parameters in the layout ``(b, w_1, ..., w_p)``.

        Returns
        -------
        w : ndarray of shape (n_features,)
            The weights, ``params[1:]``.
        b : float
            The bias, ``params[0]``.
        """
        raise NotImplementedError

    def _check_is_fitted(self) -> None:
        """Raise an error if :meth:`fit` has not been called yet.

        Call this at the start of :meth:`predict` and any other method that
        needs the fitted parameters.

        Raises
        ------
        RuntimeError
            If ``w_`` and ``b_`` have not been set.
        """
        raise NotImplementedError
