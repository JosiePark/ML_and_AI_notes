"""Newton's method, which uses the curvature of the objective to choose each step."""

from __future__ import annotations

import numpy as np

from .base import Objective, Optimiser, TwiceDifferentiableObjective


class NewtonsMethod(Optimiser):
    r"""Newton's method with full steps.

    Each iteration replaces the objective by the quadratic that matches its value, gradient
    and curvature at the current parameters :math:`\boldsymbol{\theta}`:

    .. math::

        J(\boldsymbol{\theta} + \boldsymbol{\delta}) \approx J(\boldsymbol{\theta})
        + \nabla J(\boldsymbol{\theta})^\top \boldsymbol{\delta}
        + \tfrac{1}{2} \boldsymbol{\delta}^\top \mathbf{H}(\boldsymbol{\theta})
        \boldsymbol{\delta}

    where :math:`\mathbf{H}` is the Hessian of :math:`J`. It then moves to the point where
    the gradient of this quadratic is zero, which is its minimum if :math:`\mathbf{H}` is
    positive definite:

    .. math::

        \boldsymbol{\theta} \leftarrow \boldsymbol{\theta}
        - \mathbf{H}(\boldsymbol{\theta})^{-1} \nabla J(\boldsymbol{\theta})

    The step :math:`\boldsymbol{\delta}` is found by solving the linear system
    :math:`\mathbf{H} \boldsymbol{\delta} = -\nabla J`, without computing the inverse. There
    is no learning rate to choose. Each iteration makes one update, using the whole dataset.

    If :math:`J` is a quadratic with a positive definite Hessian, one iteration reaches the
    minimum. Otherwise, convergence is usually very fast near a minimum where the Hessian is
    positive definite. The cost is that every iteration has to build a :math:`d \times d`
    matrix and solve a linear system, which takes roughly :math:`O(d^3)` operations for
    :math:`d` parameters.

    The full step is always taken, with no line search, trust region or change to the
    Hessian, so there are no safeguards:

    - Far from the minimum, a step can overshoot and the run can diverge, even if :math:`J`
      is convex.
    - If :math:`\mathbf{H}` is not positive definite, the step can go uphill. The run can
      then settle at a maximum or a saddle point and still count as converged, because only
      the norm of the gradient is checked.

    The objective passed to :meth:`minimise` must be a
    :class:`~noblackbox.optimisation.base.TwiceDifferentiableObjective`. For any other
    objective, :meth:`minimise` raises ``TypeError`` before the first iteration. It raises
    ``numpy.linalg.LinAlgError`` if the Hessian is singular at any step, which can also
    happen when a run diverges. Rounding can hide this, so an error is not guaranteed.

    Parameters
    ----------
    n_iter : int, default 100
        Maximum number of iterations, i.e. updates.
    tolerance : float, default 1e-5
        Stop once the norm of the gradient over the whole dataset, checked after each
        iteration, is below this.

    Raises
    ------
    ValueError
        If ``n_iter`` is less than 1, or ``tolerance`` is negative.
    """

    def __init__(self, n_iter: int = 100, tolerance: float = 1e-5) -> None:
        super().__init__(n_iter=n_iter, tolerance=tolerance)

    def _reset(self, objective: Objective, theta: np.ndarray) -> None:
        """Check that the objective provides a Hessian, before the first iteration."""
        self._check_objective(objective)

    def _step(self, objective: Objective, theta: np.ndarray) -> np.ndarray:
        """Move to the flat point of the local quadratic approximation to the objective."""
        objective = self._check_objective(objective)
        # solve H delta = -grad J for the step, rather than computing the inverse of H
        delta = np.linalg.solve(objective.hessian(theta), -objective.gradient(theta))
        return theta + delta

    @staticmethod
    def _check_objective(objective: Objective) -> TwiceDifferentiableObjective:
        """Return the objective, or raise ``TypeError`` if it does not provide a Hessian."""
        if not isinstance(objective, TwiceDifferentiableObjective):
            raise TypeError(
                "Newton's method needs the Hessian, so objective must be a "
                f"TwiceDifferentiableObjective, got {type(objective).__name__}"
            )
        return objective
