"""Abstract parent class for supervised learning models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

import numpy as np


class SupervisedModel(ABC):
    """Abstract parent class for models that learn to predict targets from features.

    Covers every model fitted to features ``X`` and targets ``y``, including those with no
    optimiser or parameter vector, such as nearest neighbours and decision trees.
    Subclasses implement :meth:`_fit`, which learns from the data, and :meth:`_predict`,
    which makes the predictions; :meth:`fit` and :meth:`predict` are shared.
    """

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        r"""Fit the model to a dataset.

        Checks the shapes of the inputs, then runs the subclass's fitting method on the
        :math:`n` examples. Once that succeeds, stores the number of features :math:`d` as
        ``n_features_``, which marks the model as fitted.

        Parameters
        ----------
        X : ndarray of shape (n_examples, n_features)
            Design matrix :math:`\mathbf{X}`, with at least one example. Not modified.
        y : ndarray of shape (n_examples,)
            Targets :math:`\mathbf{y}`. Not modified.

        Returns
        -------
        Self
            The same model, now fitted, so calls can be chained, e.g.
            ``model.fit(X, y).predict(X_new)``.

        Raises
        ------
        ValueError
            If ``X`` is not 2-D or has no rows, or if ``y`` is not 1-D with one entry per
            row of ``X``. Subclasses may raise further errors; see each subclass.
        """
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_examples, n_features), got shape {X.shape}")
        if y.ndim != 1:
            raise ValueError(f"y must be 1-D (n_examples,), got shape {y.shape}")
        if X.shape[0] == 0:
            raise ValueError(f"X must have at least one example, got shape {X.shape}")
        if y.shape[0] != X.shape[0]:
            raise ValueError(
                f"y must have one entry per example in X: expected shape ({X.shape[0]},), "
                f"got {y.shape}"
            )

        self._fit(X, y)
        self.n_features_ = X.shape[1]  # set last, so a failed first fit does not look fitted
        return self

    @abstractmethod
    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Learn from the data, storing the learned values as attributes.

        Called by :meth:`fit` with checked inputs, which must not be modified. Subclasses
        store what they learn in attributes with a trailing underscore, and set them only
        once fitting has succeeded, so that a failed refit does not leave a mix of old and
        new values.

        Parameters
        ----------
        X : ndarray of shape (n_examples, n_features)
            Features, with at least one example.
        y : ndarray of shape (n_examples,)
            Targets.

        Returns
        -------
        None
            The learned values are stored on the model.
        """

    def predict(self, X: np.ndarray) -> np.ndarray:
        r"""Predict the target of each example.

        Checks that the model is fitted and that ``X`` has the right shape, then returns
        the subclass's predictions. What a prediction :math:`\hat{y}_i` represents depends
        on the model; see each subclass.

        Parameters
        ----------
        X : ndarray of shape (n_examples, n_features)
            Design matrix :math:`\mathbf{X}` of the examples to predict, with the same
            features as in :meth:`fit`. May have no rows. Not modified.

        Returns
        -------
        ndarray of shape (n_examples,)
            Predictions :math:`\hat{y}_1, \dots, \hat{y}_n`, one per row of ``X``. Empty if
            ``X`` has no rows.

        Raises
        ------
        ValueError
            If the model has not been fitted, or if ``X`` is not 2-D with ``n_features_``
            columns.
        """
        self._check_predict_input(X)
        return self._predict(X)

    def _check_predict_input(self, X: np.ndarray) -> None:
        """Raise ``ValueError`` if the model is not fitted or ``X`` has the wrong shape.

        Called by :meth:`predict`. Subclasses call it first in any other public method that
        makes predictions, such as one that returns probabilities.
        """
        if not hasattr(self, "n_features_"):
            raise ValueError("This model is not fitted yet: call fit before predict")
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError(
                f"X must have the same features as in fit: expected shape "
                f"(n_examples, {self.n_features_}), got {X.shape}"
            )

    @abstractmethod
    def _predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the target for each row of ``X``.

        Called by :meth:`predict` on a fitted model, with checked inputs. Subclasses return
        one prediction per row, including when ``X`` has no rows, and must not modify ``X``.

        Parameters
        ----------
        X : ndarray of shape (n_examples, n_features)
            Features of the examples to predict. May have no rows.

        Returns
        -------
        ndarray of shape (n_examples,)
            The predictions.
        """
