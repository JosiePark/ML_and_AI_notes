"""Base class shared by all optimisers, and the types they use."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np

GradientFn = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
"""Signature of a gradient function: ``grad_fn(params, X_batch, y_batch) -> grad``.

``grad`` has the same shape as ``params``. It is the gradient of the objective,
evaluated on the given batch of examples only.
"""

ObjectiveFn = Callable[[np.ndarray, np.ndarray, np.ndarray], float]
"""Signature of an objective function: ``objective_fn(params, X, y) -> J``.

Returns the value of the objective (e.g. the mean squared error) for the given
parameters, as a single number.
"""


@dataclass
class OptimisationResult:
    r"""The outcome of a call to :meth:`Optimiser.minimise`.

    Attributes
    ----------
    params : ndarray of shape (n_params,)
        The parameters found by the optimiser, i.e. its estimate of
        :math:`\arg\min_\theta J(\theta)`.
    history : list of float
        The objective :math:`J` on the full training set, recorded at the end of
        every epoch. ``history[k]`` is the value after epoch ``k + 1``. Empty if
        no ``objective_fn`` was given to :meth:`Optimiser.minimise`.
    n_epochs : int
        The number of epochs actually run. This is less than the requested
        number if the optimiser stopped early because it converged.
    converged : bool
        ``True`` if the run stopped early because the objective stopped
        improving (see ``tol`` in :class:`Optimiser`). ``False`` if it ran for
        the full number of epochs.
    """

    params: np.ndarray
    history: list[float] = field(default_factory=list[float])
    n_epochs: int = 0
    converged: bool = False


class Optimiser(ABC):
    r"""Parent class for iterative, gradient-based optimisers.

    An optimiser finds parameters :math:`\theta` that minimise an objective
    function :math:`J(\theta)`, by repeatedly updating them using the gradient
    :math:`\nabla J(\theta)`. It is model-agnostic: it never sees the model
    itself, only a function that returns the gradient for a given set of
    parameters.

    This class runs the training loop (epochs, mini-batches, history,
    early stopping), which is the same for every optimiser. Subclasses define
    only the update rule, by implementing :meth:`_step`.

    Parameters
    ----------
    learning_rate : float, default=0.01
        The step size :math:`\eta`: how far the parameters move against the
        gradient at each update. Must be positive. Too small and training is
        slow; too large and the updates overshoot the minimum and can diverge.
        A good value depends on the problem and is usually found by trying a
        few values on a log scale (0.001, 0.01, 0.1, ...).
    n_epochs : int, default=100
        The maximum number of **epochs** to run. One epoch is one full pass
        through the training data. The number of parameter updates per epoch
        depends on ``batch_size``: one update for full-batch gradient descent,
        ``n_samples`` updates for SGD. Must be at least 1.
    batch_size : int or None, default=None
        The number of training examples used to estimate the gradient at each
        update. This setting chooses between the three variants of gradient
        descent:

        - ``None``: **batch** gradient descent. Every update uses all
          ``n_samples`` examples, so the gradient is exact.
        - ``1``: **stochastic** gradient descent (SGD). Every update uses a
          single example, so the gradient is a cheap but noisy estimate.
        - Anything in between (e.g. 32): **mini-batch** gradient descent.

        When it is not ``None``, the data are shuffled at the start of every
        epoch so that each epoch sees the batches in a different order. If
        ``n_samples`` is not a multiple of ``batch_size``, the last batch of
        each epoch is smaller. Must be at least 1.
    tol : float or None, default=None
        Tolerance for **early stopping**. After each epoch, if the objective
        decreased by less than ``tol`` compared with the previous epoch, the
        run stops and is marked as converged. ``None`` disables early stopping,
        so the run always lasts ``n_epochs`` epochs. Early stopping needs the
        objective's value, so it only works if an ``objective_fn`` is passed to
        :meth:`minimise`. Must be non-negative.
    rng : numpy.random.Generator or None, default=None
        The random number generator used to shuffle the data between epochs.
        Pass ``np.random.default_rng(seed)`` to make runs reproducible. If
        ``None``, a new unseeded generator is created, so each run shuffles
        differently. Not used for full-batch gradient descent, which does not
        shuffle.

    Raises
    ------
    ValueError
        If ``learning_rate`` is not positive, ``n_epochs`` or ``batch_size`` is
        less than 1, or ``tol`` is negative.

    Attributes
    ----------
    learning_rate, n_epochs, batch_size, tol
        The constructor arguments, stored unchanged under the same names.
    rng : numpy.random.Generator
        The generator used for shuffling: the one passed in, or a new
        unseeded one if ``rng`` was ``None``.
    """

    learning_rate: float
    n_epochs: int
    batch_size: int | None
    tol: float | None
    rng: np.random.Generator

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_epochs: int = 100,
        batch_size: int | None = None,
        tol: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        if n_epochs < 1:
            raise ValueError(f"n_epochs must be at least 1, got {n_epochs}")
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be at least 1 or None, got {batch_size}")
        if tol is not None and tol < 0:
            raise ValueError(f"tol must be non-negative or None, got {tol}")

        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.tol = tol
        self.rng = rng if rng is not None else np.random.default_rng()

    def minimise(
        self,
        grad_fn: GradientFn,
        params0: np.ndarray,
        X: np.ndarray,
        y: np.ndarray,
        objective_fn: ObjectiveFn | None = None,
    ) -> OptimisationResult:
        r"""Find the parameters that minimise the objective.

        This method is the same for every optimiser and should not be
        overridden. Subclasses change its behaviour through :meth:`_step` and
        :meth:`_reset`.

        Parameters
        ----------
        grad_fn : callable
            The gradient of the objective, called as
            ``grad_fn(params, X_batch, y_batch)``. It receives the current
            parameters and a batch of training examples, and must return the
            gradient of the objective averaged over that batch, as an array
            with the same shape as ``params``. This is the only place the
            optimiser learns about the model. For linear regression, for
            example, it computes :math:`-\frac{2}{B} \sum_i (y_i - \hat{y}_i)\,
            \mathbf{x}_i` over the :math:`B` examples in the batch.
        params0 : ndarray of shape (n_params,)
            The starting point: the initial values of the parameters, flattened
            into one vector. The optimiser does not know what each entry means.
            The model decides the layout (e.g. ``[b, w_1, ..., w_p]`` for
            linear regression) and its ``grad_fn`` must use the same layout.
            Common choices are all zeros or small random values. Not modified.
        X : ndarray of shape (n_samples, n_features)
            The training features: one row per example, one column per
            feature. The optimiser only slices it into batches and passes it to
            ``grad_fn`` and ``objective_fn``. Not modified.
        y : ndarray of shape (n_samples,)
            The training targets, one per row of ``X``. Batched together with
            ``X`` so that rows stay aligned. Not modified.
        objective_fn : callable or None, default=None
            The objective :math:`J`, called as ``objective_fn(params, X, y)``
            on the **full** training set at the end of each epoch. Its values
            are recorded in :attr:`OptimisationResult.history` and used for
            early stopping (see ``tol``). It is optional because evaluating it
            costs one extra pass over the data per epoch. If ``None``, no
            history is recorded and early stopping is disabled.

        Returns
        -------
        OptimisationResult
            The final parameters, the objective history, the number of epochs
            run, and whether the run stopped early.

        Raises
        ------
        ValueError
            If ``X`` is not 2-D, ``y`` or ``params0`` is not 1-D, or ``X`` and
            ``y`` have different numbers of rows.
        """
        # 1. Validate shapes. Work on a float copy so params0 is never modified.
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_samples, n_features), got shape {X.shape}")
        if y.ndim != 1:
            raise ValueError(f"y must be 1-D (n_samples,), got shape {y.shape}")
        if params0.ndim != 1:
            raise ValueError(f"params0 must be 1-D (n_params,), got shape {params0.shape}")
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y must have the same number of rows, "
                f"got X with {X.shape[0]} rows and y with {y.shape[0]}"
            )
        params = np.array(params0, dtype=np.float64, copy=True)

        # 2. Clear any state left over from a previous run (e.g. momentum).
        self._reset(params)

        history: list[float] = []
        converged = False
        epochs_run = 0

        # 3. One epoch = one pass over the data, split into batches by batch_size.
        for _ in range(self.n_epochs):
            for X_batch, y_batch in self._batches(X, y):
                grad = grad_fn(params, X_batch, y_batch)
                params = self._step(params, grad)
            epochs_run += 1

            # Evaluate J on the full training set, then check for early stopping.
            if objective_fn is not None:
                history.append(float(objective_fn(params, X, y)))
                if self._has_converged(history):
                    converged = True
                    break

        # 4. Package the result.
        return OptimisationResult(
            params=params,
            history=history,
            n_epochs=epochs_run,
            converged=converged,
        )

    def _batches(self, X: np.ndarray, y: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Split the training data into the batches for one epoch.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            The training features.
        y : ndarray of shape (n_samples,)
            The training targets.

        Yields
        ------
        X_batch : ndarray of shape (batch_size, n_features)
            The features of the examples in this batch. The last batch may be
            smaller.
        y_batch : ndarray of shape (batch_size,)
            The targets of the same examples, in the same order.

        Notes
        -----
        If ``batch_size`` is ``None``, yield ``(X, y)`` once, without
        shuffling. Otherwise, shuffle the row indices with ``self.rng``, then
        yield consecutive slices of ``batch_size`` rows.
        """
        # Batch gradient descent: the whole dataset, in its original order.
        if self.batch_size is None:
            yield X, y
            return

        # Mini-batch / SGD: a new random order every epoch, so batches differ.
        # Indexing X and y with the same indices keeps their rows aligned.
        order = self.rng.permutation(X.shape[0])
        for start in range(0, X.shape[0], self.batch_size):
            idx = order[start : start + self.batch_size]
            yield X[idx], y[idx]

    def _has_converged(self, history: list[float]) -> bool:
        """Decide whether to stop early.

        Parameters
        ----------
        history : list of float
            The objective values recorded so far, one per completed epoch.

        Returns
        -------
        bool
            ``True`` if ``tol`` is set, there are at least two values, and the
            last epoch decreased the objective by less than ``tol``.
            ``False`` otherwise.
        """
        if self.tol is None or len(history) < 2:
            return False
        decrease = history[-2] - history[-1]
        return decrease < self.tol

    def _reset(self, params: np.ndarray) -> None:  # noqa: B027
        """Clear any internal state before a new run.

        Called once at the start of :meth:`minimise`. Plain gradient descent
        has no state, so the default does nothing. Optimisers with state
        override it. For example, momentum sets its velocity to zeros with the
        same shape as ``params``.

        Parameters
        ----------
        params : ndarray of shape (n_params,)
            The starting parameters, so that state can be created with
            matching shapes.
        """

    @abstractmethod
    def _step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        r"""Apply one update to the parameters. Each optimiser defines this.

        For plain gradient descent this is
        :math:`\theta \leftarrow \theta - \eta \nabla J(\theta)`.

        Parameters
        ----------
        params : ndarray of shape (n_params,)
            The current parameters.
        grad : ndarray of shape (n_params,)
            The gradient of the objective at ``params``, estimated on the
            current batch.

        Returns
        -------
        ndarray of shape (n_params,)
            The updated parameters. Return a new array rather than modifying
            ``params`` in place.
        """
