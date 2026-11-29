"""Plotting helpers shared across notebooks."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes


def plot_loss_curve(
    losses: Sequence[float],
    ax: Axes | None = None,
    title: str = "Training loss",
    log_scale: bool = False,
) -> Axes:
    """Plot a loss value per iteration and return the axes."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, len(losses) + 1), losses)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    if log_scale:
        ax.set_yscale("log")
    ax.grid(alpha=0.3)
    return ax
