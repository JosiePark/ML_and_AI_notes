r"""Gradient descent: batch, stochastic and mini-batch.

All three variants use the same update rule,

.. math::

    \theta \leftarrow \theta - \eta \, \mathbf{g},

where :math:`\eta` is the learning rate and :math:`\mathbf{g}` is an estimate of
the gradient :math:`\nabla J(\theta)`. They differ only in how many training
examples :math:`\mathbf{g}` is computed from:

- :class:`BatchGradientDescent`: all :math:`n` examples (the exact gradient);
- :class:`StochasticGradientDescent`: one random example at a time;
- :class:`MiniBatchGradientDescent`: a random batch of :math:`B` examples.

Each class fixes the ``batch_size`` of :class:`~ml_and_ai_notes.optimisation.base.Optimiser`
accordingly. The training loop, batching, history and early stopping are all
inherited from that parent class.
"""

from __future__ import annotations

import numpy as np

from .base import Optimiser


class BatchGradientDescent(Optimiser):
    r"""Batch (full-batch) gradient descent.

    Every update uses the gradient over the **whole** training set:

    .. math::

        \theta \leftarrow \theta - \eta \, \frac{1}{n} \sum_{i=1}^{n} \nabla \ell_i(\theta)

    The gradient is exact, so the path to the minimum is smooth, but each
    update costs a full pass over the data. There is one update per epoch, and
    the data are never shuffled.

    Parameters
    ----------
    learning_rate : float, default=0.01
        The step size :math:`\eta`. Must be positive. See
        :class:`~ml_and_ai_notes.optimisation.base.Optimiser`.
    n_epochs : int, default=100
        The maximum number of epochs, which for batch gradient descent is also
        the maximum number of updates. Must be at least 1.
    tol : float or None, default=None
        Early-stopping tolerance on the decrease of the objective between
        epochs. ``None`` disables early stopping. Must be non-negative.

    Raises
    ------
    ValueError
        If ``learning_rate`` is not positive, ``n_epochs`` is less than 1, or
        ``tol`` is negative.

    Notes
    -----
    There is no ``rng`` argument, because batch gradient descent uses every
    example in the same order and involves no randomness.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_epochs: int = 100,
        tol: float | None = None,
    ) -> None:
        super().__init__(
            learning_rate=learning_rate,
            n_epochs=n_epochs,
            batch_size=None,
            tol=tol,
            rng=None,
        )

    def _step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        r"""Take one step against the full-batch gradient.

        Parameters
        ----------
        params : ndarray of shape (n_params,)
            The current parameters :math:`\theta`.
        grad : ndarray of shape (n_params,)
            The gradient of the objective over all :math:`n` examples.

        Returns
        -------
        ndarray of shape (n_params,)
            :math:`\theta - \eta \, \nabla J(\theta)`, as a new array.
        """
        return params - self.learning_rate * grad


class StochasticGradientDescent(Optimiser):
    r"""Stochastic gradient descent (SGD).

    Every update uses the gradient of a **single** training example :math:`i`,
    visited in a random order each epoch:

    .. math::

        \theta \leftarrow \theta - \eta \, \nabla \ell_i(\theta)

    Because :math:`i` is chosen at random, :math:`\nabla \ell_i` is an unbiased
    but noisy estimate of the full gradient
    :math:`\nabla J = \frac{1}{n} \sum_i \nabla \ell_i`. Each update is very
    cheap, and there are :math:`n` updates per epoch, but the path to the
    minimum is jittery. With a fixed learning rate the parameters keep moving
    around near the minimum rather than settling exactly.

    Parameters
    ----------
    learning_rate : float, default=0.01
        The step size :math:`\eta`. Must be positive. SGD usually needs a
        smaller learning rate than batch gradient descent, because each
        gradient estimate is noisier.
    n_epochs : int, default=100
        The maximum number of epochs (full passes through the data). Each
        epoch makes ``n_samples`` updates. Must be at least 1.
    tol : float or None, default=None
        Early-stopping tolerance on the decrease of the objective between
        epochs. ``None`` disables early stopping. Must be non-negative. Because
        the objective is noisy from epoch to epoch, a small ``tol`` can stop
        the run early by chance.
    rng : numpy.random.Generator or None, default=None
        Random number generator used to shuffle the examples at the start of
        every epoch. Pass ``np.random.default_rng(seed)`` for reproducible
        runs. If ``None``, a new unseeded generator is created.

    Raises
    ------
    ValueError
        If ``learning_rate`` is not positive, ``n_epochs`` is less than 1, or
        ``tol`` is negative.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_epochs: int = 100,
        tol: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(
            learning_rate=learning_rate,
            n_epochs=n_epochs,
            batch_size=1,
            tol=tol,
            rng=rng,
        )

    def _step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        r"""Take one step against a single example's gradient.

        Parameters
        ----------
        params : ndarray of shape (n_params,)
            The current parameters :math:`\theta`.
        grad : ndarray of shape (n_params,)
            The gradient of the loss of one training example,
            :math:`\nabla \ell_i(\theta)`.

        Returns
        -------
        ndarray of shape (n_params,)
            :math:`\theta - \eta \, \nabla \ell_i(\theta)`, as a new array.
        """
        return params - self.learning_rate * grad


class MiniBatchGradientDescent(Optimiser):
    r"""Mini-batch gradient descent.

    Every update uses the average gradient over a random **mini-batch**
    :math:`\mathcal{B}` of :math:`B` training examples:

    .. math::

        \mathbf{g}_{\mathcal{B}} = \frac{1}{B} \sum_{i \in \mathcal{B}} \nabla \ell_i(\theta)

        \theta \leftarrow \theta - \eta \, \mathbf{g}_{\mathcal{B}}

    This sits between the other two variants. Averaging over :math:`B`
    examples makes the gradient estimate less noisy than SGD, while each
    update is still much cheaper than a full pass over the data. There are
    :math:`\lceil n / B \rceil` updates per epoch. This is the variant used
    most in practice.

    Parameters
    ----------
    batch_size : int, default=32
        The number of examples :math:`B` in each mini-batch. Must be at least
        1. If ``n_samples`` is not a multiple of ``batch_size``, the last batch
        of each epoch is smaller. ``batch_size=1`` behaves like
        :class:`StochasticGradientDescent`, and a ``batch_size`` of at least
        ``n_samples`` behaves like :class:`BatchGradientDescent` (except that
        the examples are shuffled).
    learning_rate : float, default=0.01
        The step size :math:`\eta`. Must be positive.
    n_epochs : int, default=100
        The maximum number of epochs (full passes through the data). Must be
        at least 1.
    tol : float or None, default=None
        Early-stopping tolerance on the decrease of the objective between
        epochs. ``None`` disables early stopping. Must be non-negative.
    rng : numpy.random.Generator or None, default=None
        Random number generator used to shuffle the examples into new
        mini-batches at the start of every epoch. Pass
        ``np.random.default_rng(seed)`` for reproducible runs. If ``None``, a
        new unseeded generator is created.

    Raises
    ------
    ValueError
        If ``batch_size`` is ``None`` or less than 1, ``learning_rate`` is not
        positive, ``n_epochs`` is less than 1, or ``tol`` is negative. For
        full-batch updates, use :class:`BatchGradientDescent`.
    """

    def __init__(
        self,
        batch_size: int = 32,
        learning_rate: float = 0.01,
        n_epochs: int = 100,
        tol: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        if batch_size is None:  # pyright: ignore[reportUnnecessaryComparison]
            raise ValueError(
                "batch_size must be an integer of at least 1, got None; "
                "use BatchGradientDescent for full-batch updates"
            )
        super().__init__(
            learning_rate=learning_rate,
            n_epochs=n_epochs,
            batch_size=batch_size,
            tol=tol,
            rng=rng,
        )

    def _step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        r"""Take one step against the mini-batch gradient.

        Parameters
        ----------
        params : ndarray of shape (n_params,)
            The current parameters :math:`\theta`.
        grad : ndarray of shape (n_params,)
            The gradient of the objective averaged over the current
            mini-batch.

        Returns
        -------
        ndarray of shape (n_params,)
            :math:`\theta - \eta \, \mathbf{g}_{\mathcal{B}}`, as a new array.
        """
        return params - self.learning_rate * grad
