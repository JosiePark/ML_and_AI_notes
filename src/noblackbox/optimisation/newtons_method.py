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

    :class:`DampedNewtonsMethod` adds a line search, which guards against overshooting and
    uphill steps.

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


class DampedNewtonsMethod(NewtonsMethod):
    r"""Newton's method with a backtracking line search.

    Each iteration moves along the Newton direction :math:`\boldsymbol{\delta}`, but only a
    fraction :math:`\alpha \leq 1` of the way:

    .. math::

        \boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \alpha \boldsymbol{\delta},
        \qquad
        \boldsymbol{\delta} = -\mathbf{H}(\boldsymbol{\theta})^{-1}
        \nabla J(\boldsymbol{\theta})

    where :math:`\mathbf{H}` is the Hessian of :math:`J`. The line search starts at the full
    step, :math:`\alpha = 1`, and halves :math:`\alpha` until :math:`J` decreases enough,
    which is the Armijo condition:

    .. math::

        J(\boldsymbol{\theta} + \alpha \boldsymbol{\delta}) \leq J(\boldsymbol{\theta})
        + c \, \alpha \, \nabla J(\boldsymbol{\theta})^\top \boldsymbol{\delta},
        \qquad c = 10^{-4}

    Here :math:`\nabla J^\top \boldsymbol{\delta}` is the slope of :math:`J` along
    :math:`\boldsymbol{\delta}`, so the decrease must be at least a small fraction :math:`c`
    of what the slope alone predicts. A step where :math:`J` is :math:`+\infty` or NaN fails
    the condition. If none of the first 50 values of :math:`\alpha` passes, the parameters
    stay where they are, so the run makes no more progress and does not count as converged.

    If the slope is not negative, the Newton direction does not go downhill, which can only
    happen if :math:`\mathbf{H}` is not positive definite. The search then uses the gradient
    descent direction :math:`\boldsymbol{\delta} = -\nabla J` instead.

    Compared with the full steps of :class:`NewtonsMethod`:

    - Every step that meets the condition decreases :math:`J`, up to rounding, so the run
      does not diverge by overshooting.
    - Near a minimum where the Hessian is positive definite, the full step is accepted, so
      convergence is just as fast. A quadratic with a positive definite Hessian still takes
      one iteration.
    - Each iteration costs at least two extra evaluations of :math:`J`, and more if the step
      is halved.

    Some problems remain:

    - Only the norm of the gradient is checked, so a run can still count as converged at a
      point that is not a minimum. A run that starts at a maximum or a saddle point takes no
      iterations, and a run can also move downhill onto a saddle point.
    - The Newton direction is always computed first, so a singular Hessian raises an error
      rather than falling back to gradient descent.

    The objective passed to :meth:`minimise` must be a
    :class:`~noblackbox.optimisation.base.TwiceDifferentiableObjective`. For any other
    objective, :meth:`minimise` raises ``TypeError`` before the first iteration. It raises
    ``numpy.linalg.LinAlgError`` if the Hessian is singular at any step. Rounding can hide
    this, so an error is not guaranteed.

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

    _SUFFICIENT_DECREASE = 1e-4  # c in the Armijo condition
    _MAX_HALVINGS = 50  # by then alpha is about 1e-15

    def _step(self, objective: Objective, theta: np.ndarray) -> np.ndarray:
        """Move along the Newton direction, halving the step until J decreases enough."""
        objective = self._check_objective(objective)
        J = objective.value(theta)
        gradient = objective.gradient(theta)

        delta = np.linalg.solve(objective.hessian(theta), -gradient)
        slope = gradient @ delta
        if not slope < 0:  # not downhill, so use the gradient descent direction instead
            delta = -gradient
            slope = gradient @ delta

        alpha = 1.0
        for _ in range(self._MAX_HALVINGS):
            theta_new = theta + alpha * delta
            J_new = objective.value(theta_new)
            # the Armijo condition, which is false if J_new overflows to infinity or is NaN
            if J_new <= J + self._SUFFICIENT_DECREASE * alpha * slope:
                return theta_new
            alpha /= 2
        return theta  # no step was good enough, so stay put
