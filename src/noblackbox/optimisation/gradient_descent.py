"""Gradient descent, using the whole dataset or batches of examples for each update."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .base import Objective, Optimiser


class GradientDescent(Optimiser):
    r"""Gradient descent with a fixed learning rate and any batch size.

    Each iteration is one pass over the dataset (an epoch). It shuffles the :math:`n`
    examples, divides them into batches of :math:`B`, and updates the parameters once for
    each batch :math:`\mathcal{B}`:

    .. math::

        \boldsymbol{\theta} \leftarrow \boldsymbol{\theta}
        - \eta \, \nabla J_{\mathcal{B}}(\boldsymbol{\theta})

    where :math:`\eta` is the learning rate and :math:`\nabla J_{\mathcal{B}}` is the
    gradient estimated from the examples in the batch. That makes
    :math:`\lceil n / B \rceil` updates per iteration. If :math:`B` does not divide
    :math:`n`, the last batch is smaller.

    If the batch holds the whole dataset, this is batch gradient descent: one update per
    iteration, using the exact gradient :math:`\nabla J`, with no shuffling. With
    :math:`B = 1` it is stochastic gradient descent.

    With smaller batches, the gradient estimates are noisy and the parameters keep moving
    around near the minimum, so a run may use all ``n_iter`` iterations without converging.

    Parameters
    ----------
    learning_rate : float, default 0.01
        Learning rate :math:`\eta`, which sets the size of each step. Must be positive.
    batch_size : int or None, default None
        Number of examples :math:`B` in each batch. If None, or at least :math:`n`, every
        update uses the whole dataset.
    n_iter : int, default 1000
        Maximum number of iterations, i.e. epochs.
    tolerance : float, default 1e-5
        Stop once the norm of the gradient over the whole dataset, checked after each
        iteration, is below this.
    rng : numpy.random.Generator or None, default None
        Random number generator for shuffling the examples. If None, a new unseeded
        generator is created.

    Raises
    ------
    ValueError
        If ``learning_rate`` is not positive, ``batch_size`` or ``n_iter`` is less than 1,
        or ``tolerance`` is negative.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        batch_size: int | None = None,
        n_iter: int = 1000,
        tolerance: float = 1e-5,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(n_iter=n_iter, tolerance=tolerance)
        if not learning_rate > 0:  # written this way round so that NaN is rejected too
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.rng = rng if rng is not None else np.random.default_rng()

    def _step(self, objective: Objective, theta: np.ndarray) -> np.ndarray:
        """Run one epoch: update the parameters once for each batch."""
        for indices in self._batches(objective.n_examples):
            theta = theta - self.learning_rate * objective.gradient(theta, indices)
        return theta

    def _batches(self, n_examples: int) -> Iterator[np.ndarray | None]:
        """Yield the row indices of each batch in one epoch.

        Yields None once, meaning every example, if one batch holds the whole dataset.
        """
        if self.batch_size is None or self.batch_size >= n_examples:
            yield None
            return

        shuffled = self.rng.permutation(n_examples)
        for start in range(0, n_examples, self.batch_size):
            yield shuffled[start : start + self.batch_size]


class BatchGradientDescent(GradientDescent):
    r"""Gradient descent using the whole dataset for every update.

    This is :class:`GradientDescent` with one batch that holds all :math:`n` examples.
    Each iteration (epoch) makes a single update, using the exact gradient of the
    objective:

    .. math::

        \boldsymbol{\theta} \leftarrow \boldsymbol{\theta}
        - \eta \, \nabla J(\boldsymbol{\theta})

    where :math:`\eta` is the learning rate. Nothing is shuffled, so there is no
    randomness.

    The steps shrink as the gradient does, so with a suitable learning rate the parameters
    settle at a minimum instead of moving around near it. The cost is that every update
    has to process all :math:`n` examples.

    Parameters
    ----------
    learning_rate : float, default 0.01
        Learning rate :math:`\eta`, which sets the size of each step. Must be positive.
    n_iter : int, default 1000
        Maximum number of iterations, i.e. epochs.
    tolerance : float, default 1e-5
        Stop once the norm of the gradient over the whole dataset, checked after each
        iteration, is below this.

    Raises
    ------
    ValueError
        If ``learning_rate`` is not positive, ``n_iter`` is less than 1, or ``tolerance``
        is negative.
    """

    def __init__(
        self, learning_rate: float = 0.01, n_iter: int = 1000, tolerance: float = 1e-5
    ) -> None:
        super().__init__(
            learning_rate=learning_rate, batch_size=None, n_iter=n_iter, tolerance=tolerance
        )


class StochasticGradientDescent(GradientDescent):
    r"""Gradient descent using one example for each update.

    This is :class:`GradientDescent` with a batch size of :math:`B = 1`. Each iteration
    (epoch) shuffles the :math:`n` examples, then updates the parameters once for each
    example :math:`i` in turn, making :math:`n` updates:

    .. math::

        \boldsymbol{\theta} \leftarrow \boldsymbol{\theta}
        - \eta \, \nabla J_i(\boldsymbol{\theta})

    where :math:`\eta` is the learning rate and :math:`\nabla J_i` is the gradient
    estimated from example :math:`i` alone. If :math:`J` is an average of per-example
    losses, this is the gradient of one loss, :math:`\nabla \ell_i`, plus the full gradient
    of the regularisation penalty, if there is one.

    Each update is cheap, but its gradient is a very noisy estimate of :math:`\nabla J`.
    With a fixed learning rate, the parameters usually keep moving around near the minimum
    instead of settling, so a run may use all ``n_iter`` iterations without converging.

    If the dataset has only one example, that example is the whole dataset, so each
    iteration is one update with the exact gradient and no shuffling.

    Parameters
    ----------
    learning_rate : float, default 0.01
        Learning rate :math:`\eta`, which sets the size of each step. Must be positive.
    n_iter : int, default 1000
        Maximum number of iterations, i.e. epochs.
    tolerance : float, default 1e-5
        Stop once the norm of the gradient over the whole dataset, checked after each
        iteration, is below this.
    rng : numpy.random.Generator or None, default None
        Random number generator for shuffling the examples. If None, a new unseeded
        generator is created.

    Raises
    ------
    ValueError
        If ``learning_rate`` is not positive, ``n_iter`` is less than 1, or ``tolerance``
        is negative.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_iter: int = 1000,
        tolerance: float = 1e-5,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(
            learning_rate=learning_rate, batch_size=1, n_iter=n_iter, tolerance=tolerance, rng=rng
        )


class MiniBatchGradientDescent(GradientDescent):
    r"""Gradient descent using a small batch of examples for each update.

    This is :class:`GradientDescent` whose batch size is always a number, never None.
    Each iteration (epoch) shuffles the :math:`n` examples, divides them into batches of
    :math:`B`, and updates the parameters once for each batch :math:`\mathcal{B}`:

    .. math::

        \boldsymbol{\theta} \leftarrow \boldsymbol{\theta}
        - \eta \, \nabla J_{\mathcal{B}}(\boldsymbol{\theta})

    where :math:`\eta` is the learning rate and :math:`\nabla J_{\mathcal{B}}` is the
    gradient estimated from the examples in the batch. If :math:`J` is an average of
    per-example losses, this is the average of :math:`\nabla \ell_i` over the batch, plus
    the full gradient of the regularisation penalty, if there is one.

    Each iteration makes :math:`\lceil n / B \rceil` updates. If :math:`B` does not divide
    :math:`n`, the last batch is smaller.

    Larger batches give less noisy gradients, but fewer updates per iteration. With a fixed
    learning rate, the parameters usually keep moving around near the minimum, though less
    than in :class:`StochasticGradientDescent` with the same learning rate, so a run may
    use all ``n_iter`` iterations without converging.

    If :math:`B \geq n`, each iteration is one update using the whole dataset, with no
    shuffling, as in :class:`BatchGradientDescent`.

    Parameters
    ----------
    learning_rate : float, default 0.01
        Learning rate :math:`\eta`, which sets the size of each step. Must be positive.
    batch_size : int, default 10
        Number of examples :math:`B` in each batch. Must be at least 1.
    n_iter : int, default 1000
        Maximum number of iterations, i.e. epochs.
    tolerance : float, default 1e-5
        Stop once the norm of the gradient over the whole dataset, checked after each
        iteration, is below this.
    rng : numpy.random.Generator or None, default None
        Random number generator for shuffling the examples. If None, a new unseeded
        generator is created.

    Raises
    ------
    ValueError
        If ``learning_rate`` is not positive, ``batch_size`` is None or less than 1,
        ``n_iter`` is less than 1, or ``tolerance`` is negative.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        batch_size: int = 10,
        n_iter: int = 1000,
        tolerance: float = 1e-5,
        rng: np.random.Generator | None = None,
    ) -> None:
        if batch_size is None:  # pyright: ignore[reportUnnecessaryComparison]
            raise ValueError("batch_size must be an integer, got None")
        super().__init__(
            learning_rate=learning_rate,
            batch_size=batch_size,
            n_iter=n_iter,
            tolerance=tolerance,
            rng=rng,
        )
