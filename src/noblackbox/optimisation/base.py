"""Abstract parent classes for objectives and for the optimisers that minimise them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class Objective(ABC):
    """Abstract parent class for functions that an optimiser can minimise.

    Covers the objectives of models, which hold one dataset, and plain test functions,
    which have no data. Subclasses implement :attr:`n_examples`, :attr:`n_parameters`,
    :meth:`value` and :meth:`gradient`, and take any data they need in their constructor.
    """

    @property
    @abstractmethod
    def n_examples(self) -> int:
        """Number of examples in the dataset.

        Subclasses with no data return 1.

        Returns
        -------
        int
            The number of examples.
        """

    @property
    @abstractmethod
    def n_parameters(self) -> int:
        """Number of parameters, i.e. the length of ``theta``.

        Subclasses count every parameter that is fitted, including any bias.

        Returns
        -------
        int
            The number of parameters.
        """

    @abstractmethod
    def value(self, theta: np.ndarray) -> float:
        """Evaluate the objective over the whole dataset.

        Subclasses include any regularisation penalty, and must not modify ``theta``.

        Parameters
        ----------
        theta : ndarray of shape (n_parameters,)
            Parameters to evaluate the objective at.

        Returns
        -------
        float
            The value of the objective.
        """

    @abstractmethod
    def gradient(self, theta: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
        """Evaluate the gradient, over the whole dataset or a batch of examples.

        Over a batch, subclasses return an estimate of the full gradient on the same
        scale: if the objective is a mean over examples, average over the batch. Include
        any regularisation penalty in full, whatever the batch. Subclasses with no data
        ignore ``indices``. Must not modify ``theta``.

        Parameters
        ----------
        theta : ndarray of shape (n_parameters,)
            Parameters to evaluate the gradient at.
        indices : ndarray of shape (batch_size,) or None, default None
            Row indices of the examples in the batch. If None, use every example.

        Returns
        -------
        ndarray of shape (n_parameters,)
            The gradient of the objective.
        """


class TwiceDifferentiableObjective(Objective):
    """Abstract parent class for objectives that also provide their Hessian.

    Covers objectives for optimisers that use curvature, such as Newton's method.
    Subclasses implement :meth:`hessian`, as well as everything in :class:`Objective`.
    """

    @abstractmethod
    def hessian(self, theta: np.ndarray) -> np.ndarray:
        """Evaluate the Hessian over the whole dataset.

        Subclasses return the full symmetric matrix of second derivatives, including those
        of any regularisation penalty, and must not modify ``theta``.

        Parameters
        ----------
        theta : ndarray of shape (n_parameters,)
            Parameters to evaluate the Hessian at.

        Returns
        -------
        ndarray of shape (n_parameters, n_parameters)
            The Hessian of the objective.
        """


@dataclass
class OptimisationResult:
    r"""The outcome of one run of an optimiser.

    Holds the final parameters :math:`\boldsymbol{\theta}^{(T)}` after :math:`T`
    iterations, and the value of the objective at every iteration on the way there.

    Parameters
    ----------
    theta : ndarray of shape (n_parameters,)
        Final parameters :math:`\boldsymbol{\theta}^{(T)}`.
    history : ndarray of shape (n_iterations + 1,)
        Objective values :math:`J(\boldsymbol{\theta}^{(0)}), \dots,
        J(\boldsymbol{\theta}^{(T)})`, starting with the value at the initial parameters.
    n_iterations : int
        Number of iterations :math:`T` that were run.
    converged : bool
        Whether the run stopped because it met the convergence criterion. False if it
        ran out of iterations or the objective stopped being finite.
    """

    theta: np.ndarray
    history: np.ndarray
    n_iterations: int
    converged: bool


class Optimiser(ABC):
    """Abstract parent class for iterative methods that minimise an objective.

    Covers methods that improve the parameters step by step, such as gradient descent
    and Newton's method. Subclasses implement :meth:`_step`, which runs one iteration,
    and may override :meth:`_reset` if they keep state between iterations or need to check
    the objective before a run; :meth:`minimise` is shared.

    Parameters
    ----------
    n_iter : int, default 1000
        Maximum number of iterations. One iteration is one pass over the dataset, so a
        mini-batch method updates the parameters several times in each.
    tolerance : float, default 1e-5
        Stop once the norm of the gradient is below this. If 0, always run ``n_iter``
        iterations, unless the objective stops being finite.
    """

    def __init__(self, n_iter: int = 1000, tolerance: float = 1e-5) -> None:
        if n_iter < 1:
            raise ValueError(f"n_iter must be at least 1, got {n_iter}")
        if not tolerance >= 0:  # written this way round so that NaN is rejected too
            raise ValueError(f"tolerance must be non-negative, got {tolerance}")
        self.n_iter = n_iter
        self.tolerance = tolerance

    def minimise(self, objective: Objective, theta_0: np.ndarray) -> OptimisationResult:
        r"""Minimise an objective, starting from the given parameters.

        Starting from :math:`\boldsymbol{\theta}^{(0)}`, repeatedly applies the
        subclass's update to get :math:`\boldsymbol{\theta}^{(1)},
        \boldsymbol{\theta}^{(2)}, \dots`, recording :math:`J` after each iteration.
        It stops at the first iteration :math:`t` where one of these holds:

        - the gradient over the whole dataset is close to zero, so the parameters are
          near a flat point of :math:`J`, which is the only case that counts as converged:

          .. math::

              \lVert \nabla J(\boldsymbol{\theta}^{(t)}) \rVert_2 < \texttt{tolerance}

        - :math:`J(\boldsymbol{\theta}^{(t)})` is infinite or NaN, usually because the
          steps are too large and the parameters have diverged;
        - :math:`t = \texttt{n\_iter}`.

        The starting point is checked too, so a run that starts at a flat point takes no
        iterations. Each call is a fresh run: nothing carries over from earlier calls,
        except the state of any random number generator the subclass uses.

        Parameters
        ----------
        objective : Objective
            The objective :math:`J` to minimise.
        theta_0 : ndarray of shape (n_parameters,)
            Initial parameters :math:`\boldsymbol{\theta}^{(0)}`. Not modified.

        Returns
        -------
        OptimisationResult
            The final parameters, the history of the objective, the number of iterations
            and whether the run converged.

        Raises
        ------
        ValueError
            If ``theta_0`` does not have shape ``(n_parameters,)``. Subclasses may raise
            further errors; see each subclass.
        """
        if theta_0.shape != (objective.n_parameters,):
            raise ValueError(
                f"theta_0 must have one entry per parameter: expected shape "
                f"({objective.n_parameters},), got {theta_0.shape}"
            )

        theta = theta_0.astype(float)  # a copy, so theta_0 is never modified
        self._reset(objective, theta)

        J = objective.value(theta)
        history = [J]
        converged = bool(np.isfinite(J)) and self._has_converged(objective, theta)
        t = 0

        while not converged and np.isfinite(J) and t < self.n_iter:
            theta = self._step(objective, theta)
            t += 1
            J = objective.value(theta)
            history.append(J)
            converged = bool(np.isfinite(J)) and self._has_converged(objective, theta)

        return OptimisationResult(
            theta=theta, history=np.array(history), n_iterations=t, converged=converged
        )

    @abstractmethod
    def _step(self, objective: Objective, theta: np.ndarray) -> np.ndarray:
        """Run one iteration, i.e. one pass over the dataset.

        Called repeatedly by :meth:`minimise`. Subclasses get the derivatives they need
        from ``objective`` and return the updated parameters as a new array, without
        modifying ``theta``.

        Parameters
        ----------
        objective : Objective
            The objective to minimise.
        theta : ndarray of shape (n_parameters,)
            Current parameters.

        Returns
        -------
        ndarray of shape (n_parameters,)
            The updated parameters.
        """

    def _reset(self, objective: Objective, theta: np.ndarray) -> None:  # noqa: B027
        """Prepare for a new run.

        Called once by :meth:`minimise`, before the first iteration. Does nothing by
        default. Subclasses override it to clear any state they keep between iterations,
        or to check that they can minimise this kind of objective.

        Parameters
        ----------
        objective : Objective
            The objective about to be minimised.
        theta : ndarray of shape (n_parameters,)
            Initial parameters. Must not be modified.
        """

    def _has_converged(self, objective: Objective, theta: np.ndarray) -> bool:
        """Check whether the norm of the full gradient is below ``tolerance``.

        Parameters
        ----------
        objective : Objective
            The objective being minimised.
        theta : ndarray of shape (n_parameters,)
            Current parameters.

        Returns
        -------
        bool
            True if the run can stop.
        """
        return bool(np.linalg.norm(objective.gradient(theta)) < self.tolerance)
