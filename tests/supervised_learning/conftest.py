"""Fixtures shared by the supervised-learning tests."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

Array = np.ndarray
ObjectiveFn = Callable[[Array, Array, Array], float]


def _central_difference(
    objective_fn: ObjectiveFn, params: Array, X: Array, y: Array, h: float = 1e-6
) -> Array:
    r"""Approximate :math:`\nabla J(\theta)` by central differences.

    .. math::

        \frac{\partial J}{\partial \theta_j}
        \approx \frac{J(\theta + h e_j) - J(\theta - h e_j)}{2h}

    The truncation error is :math:`O(h^2)`; with ``h = 1e-6`` it is negligible
    next to the round-off error of order ``eps * |J| / h`` (about 1e-10).
    """
    grad = np.zeros_like(params, dtype=np.float64)
    for j in range(params.size):
        step = np.zeros_like(params, dtype=np.float64)
        step[j] = h
        grad[j] = (objective_fn(params + step, X, y) - objective_fn(params - step, X, y)) / (2 * h)
    return grad


@pytest.fixture
def central_difference() -> Callable[..., Array]:
    """The central finite-difference gradient approximation, as a fixture."""
    return _central_difference
