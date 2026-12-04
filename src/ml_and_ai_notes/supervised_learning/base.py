"""Base class shared by all linear models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

import numpy as np

from ..optimisation.base import OptimisationResult, Optimiser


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
    w_: np.ndarray
    b_: float
    result_: OptimisationResult | None

    def __init__(self, optimiser: Optimiser | None) -> None:
        # TODO:
        # 1. Store the optimiser: self.optimiser = optimiser.
        #    No validation here; fit() checks for None.
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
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
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_samples, n_features), got shape {X.shape}")
        if y.ndim != 1:
            raise ValueError(f"y must be 1-D (n_samples,), got shape {y.shape}")
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y must have the same number of rows, "
                f"got X with {X.shape[0]} rows and y with {y.shape[0]}"
            )

        if self.optimiser is None:
            # TODO: raise ValueError instead of AttributeError, to match the docstring
            # and the tests. Keep the word "optimiser" in the message.
            raise AttributeError("No optimiser initialised")

        params0 = np.zeros(X.shape[1] + 1)
        result = self.optimiser.minimise(self._gradient, params0, X, y, self._objective)
        self.w_, self.b_ = self._unpack(result.params)
        self.result_ = result
        return self

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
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
    def _objective(self, params: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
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
    def _gradient(self, params: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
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
    def _linear_score(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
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
        # TODO:
        # 1. Compute z = X w + b in one line: X @ w + b.
        #    X @ w has shape (n_samples,); adding the scalar b broadcasts it to every row.
        # 2. Return z.
        raise NotImplementedError

    @staticmethod
    def _pack(w: np.ndarray, b: float) -> np.ndarray:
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
        # TODO:
        # 1. Build one array with the bias first, then the weights: [b, w_1, ..., w_p].
        #    np.concatenate([[b], w]) does this and returns a new array (w is not modified).
        # 2. Return it.
        raise NotImplementedError

    @staticmethod
    def _unpack(params: np.ndarray) -> tuple[np.ndarray, float]:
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
        # TODO:
        # 1. b = float(params[0])  -> the first entry, as a plain Python float.
        # 2. w = params[1:].copy() -> everything after it. The .copy() stops w sharing
        #    memory with params (a slice is a view).
        # 3. Return (w, b), in that order, to match the type hint.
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
        # TODO:
        # 1. w_ and b_ only exist once fit() has set them, so check for the attribute,
        #    e.g. hasattr(self, "w_").
        # 2. If it is missing, raise RuntimeError with a message such as
        #    f"{type(self).__name__} is not fitted yet; call fit(X, y) first".
        raise NotImplementedError
