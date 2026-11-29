"""Model-agnostic, gradient-based optimisers."""

from .base import OptimisationResult, Optimiser
from .gradient_descent import (
    BatchGradientDescent,
    MiniBatchGradientDescent,
    StochasticGradientDescent,
)

__all__ = [
    "BatchGradientDescent",
    "MiniBatchGradientDescent",
    "OptimisationResult",
    "Optimiser",
    "StochasticGradientDescent",
]
