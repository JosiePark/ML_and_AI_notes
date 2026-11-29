"""Supervised learning models, fitted with the optimisers in ``optimisation``."""

from .base import LinearModel
from .linear_regression import LinearRegression
from .logistic_regression import LogisticRegression, sigmoid

__all__ = ["LinearModel", "LinearRegression", "LogisticRegression", "sigmoid"]
