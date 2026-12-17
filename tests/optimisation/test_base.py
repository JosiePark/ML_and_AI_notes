"""Tests for the abstract parent classes in ``noblackbox.optimisation.base``."""

from __future__ import annotations

import re

import numpy as np
import pytest

from noblackbox.optimisation.base import (
    Objective,
    OptimisationResult,
    Optimiser,
    TwiceDifferentiableObjective,
)

# A trivial implementation of each abstract member: the constant objective J = 0.
_MEMBERS = {
    "n_examples": property(lambda self: 1),
    "n_parameters": property(lambda self: 2),
    "value": lambda self, theta: 0.0,
    "gradient": lambda self, theta, indices=None: np.zeros(2),
}


def _make_subclass(
    members: dict[str, object], parent: type[Objective] = Objective
) -> type[Objective]:
    """Subclass ``parent`` with only the given members implemented."""
    return type("_DummyObjective", (parent,), dict(members))


class TestObjective:
    def test_cannot_be_instantiated(self) -> None:
        with pytest.raises(TypeError, match="abstract class Objective"):
            Objective()

    @pytest.mark.parametrize("missing", ["n_examples", "n_parameters", "value", "gradient"])
    def test_subclass_missing_a_member_cannot_be_instantiated(self, missing: str) -> None:
        """The error names only the missing member, so the other three are implemented."""
        members = {name: member for name, member in _MEMBERS.items() if name != missing}
        incomplete_class = _make_subclass(members)

        with pytest.raises(TypeError, match=f"abstract method '{missing}'$"):
            incomplete_class()

    def test_complete_subclass_can_be_instantiated(self) -> None:
        """The four documented members are all that a subclass has to implement."""
        objective = _make_subclass(_MEMBERS)()

        assert isinstance(objective, Objective)


class TestTwiceDifferentiableObjective:
    def test_cannot_be_instantiated(self) -> None:
        with pytest.raises(TypeError, match="abstract class TwiceDifferentiableObjective"):
            TwiceDifferentiableObjective()

    def test_subclass_missing_the_hessian_cannot_be_instantiated(self) -> None:
        """The error names only ``hessian``, so it is all that is added to ``Objective``."""
        incomplete_class = _make_subclass(_MEMBERS, parent=TwiceDifferentiableObjective)

        with pytest.raises(TypeError, match="abstract method 'hessian'$"):
            incomplete_class()

    def test_complete_subclass_is_an_objective(self) -> None:
        members = {**_MEMBERS, "hessian": lambda self, theta: np.zeros((2, 2))}

        objective = _make_subclass(members, parent=TwiceDifferentiableObjective)()

        assert isinstance(objective, Objective)


class _Quadratic(Objective):
    """J = (theta_1 - 1)^2 / 2 + (theta_2 + 2)^2, with its minimum J = 0 at (1, -2)."""

    minimum = np.array([1.0, -2.0])
    n_examples = 1
    n_parameters = 2

    def value(self, theta: np.ndarray) -> float:
        return float(np.sum(np.array([0.5, 1.0]) * (theta - self.minimum) ** 2))

    def gradient(self, theta: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
        return np.array([1.0, 2.0]) * (theta - self.minimum)


class _SquaredDistance(Objective):
    """J = mean((theta - x_i)^2) / 2 over the two examples x = (0, 2)."""

    x = np.array([0.0, 2.0])
    n_examples = 2
    n_parameters = 1

    def value(self, theta: np.ndarray) -> float:
        return float(np.mean((theta - self.x) ** 2) / 2)

    def gradient(self, theta: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
        x = self.x if indices is None else self.x[indices]
        return np.array([np.mean(theta - x)])


class _NonFinitePlateau(Objective):
    """J = theta^2 for theta >= 0, but a non-finite constant with zero gradient below 0."""

    n_examples = 1
    n_parameters = 1

    def __init__(self, plateau: float) -> None:
        self.plateau = plateau

    def value(self, theta: np.ndarray) -> float:
        return float(theta[0] ** 2) if theta[0] >= 0 else self.plateau

    def gradient(self, theta: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
        return 2 * theta if theta[0] >= 0 else np.zeros(1)


class _FixedStep(Optimiser):
    """Gradient descent, theta <- theta - learning_rate * gradient, on a fixed batch."""

    def __init__(
        self, learning_rate: float = 0.25, batch: np.ndarray | None = None, **settings: float
    ) -> None:
        super().__init__(**settings)
        self.learning_rate = learning_rate
        self.batch = batch

    def _step(self, objective: Objective, theta: np.ndarray) -> np.ndarray:
        return theta - self.learning_rate * objective.gradient(theta, self.batch)


class _Momentum(Optimiser):
    """Keeps a velocity between iterations, and logs the calls to its hooks."""

    def __init__(self, **settings: float) -> None:
        super().__init__(**settings)
        self.calls: list[str] = []

    def _reset(self, objective: Objective, theta: np.ndarray) -> None:
        self.calls.append("reset")
        self.velocity = np.zeros_like(theta)

    def _step(self, objective: Objective, theta: np.ndarray) -> np.ndarray:
        self.calls.append("step")
        self.velocity = 0.5 * self.velocity - 0.25 * objective.gradient(theta)
        return theta + self.velocity


class TestOptimiser:
    def test_cannot_be_instantiated(self) -> None:
        """The error names only ``_step``, so it is all that a subclass has to implement."""
        with pytest.raises(TypeError, match="abstract class Optimiser .*abstract method '_step'$"):
            Optimiser()

    @pytest.mark.parametrize("n_iter", [0, -1])
    def test_n_iter_below_one_raises(self, n_iter: int) -> None:
        with pytest.raises(ValueError, match=f"n_iter must be at least 1, got {n_iter}"):
            _FixedStep(n_iter=n_iter)

    @pytest.mark.parametrize("tolerance", [-0.1, float("nan")])
    def test_negative_or_nan_tolerance_raises(self, tolerance: float) -> None:
        with pytest.raises(ValueError, match=f"tolerance must be non-negative, got {tolerance}"):
            _FixedStep(tolerance=tolerance)

    @pytest.mark.parametrize("dtype", [float, int])
    def test_run_matches_hand_calculation(self, dtype: type) -> None:
        """The iterates are (5, 0), (4, -1), (3.25, -1.5), with gradients (4, 4), (3, 2)."""
        theta_0 = np.array([5, 0], dtype=dtype)

        result = _FixedStep(n_iter=2).minimise(_Quadratic(), theta_0)

        assert isinstance(result, OptimisationResult)
        assert result.theta.dtype == float
        np.testing.assert_allclose(result.theta, [3.25, -1.5], rtol=1e-10)
        np.testing.assert_allclose(result.history, [12.0, 5.5, 2.78125], rtol=1e-10)

    def test_converges_to_the_minimum(self) -> None:
        tolerance = 1e-6

        result = _FixedStep(tolerance=tolerance).minimise(_Quadratic(), np.array([5.0, 0.0]))

        assert result.converged is True
        # Both curvatures are at least 1, so the error in theta is at most the gradient norm,
        # which is below the tolerance.
        np.testing.assert_allclose(result.theta, _Quadratic.minimum, rtol=0, atol=tolerance)

    @pytest.mark.parametrize("n_iter", [2, 100], ids=["on_last_iteration", "before_n_iter"])
    def test_stops_at_first_iteration_with_gradient_norm_below_tolerance(self, n_iter: int) -> None:
        """The gradients (4, 4), (3, 2), (2.25, 1) have L2 norms 5.66, 3.61, 2.46.

        With a tolerance of 3.2, the max norm would stop at t = 1 and the L1 norm at t = 3.
        """
        optimiser = _FixedStep(n_iter=n_iter, tolerance=3.2)

        result = optimiser.minimise(_Quadratic(), np.array([5.0, 0.0]))

        assert result.n_iterations == 2
        assert result.converged is True

    @pytest.mark.parametrize("n_iter", [1, 3])
    def test_stops_unconverged_at_n_iter(self, n_iter: int) -> None:
        result = _FixedStep(n_iter=n_iter).minimise(_Quadratic(), np.array([5.0, 0.0]))

        assert result.n_iterations == n_iter
        assert result.history.shape == (n_iter + 1,)
        assert result.converged is False

    def test_zero_tolerance_runs_every_iteration(self) -> None:
        """Starts at the minimum, where the gradient norm is 0, which is not below 0."""
        result = _FixedStep(n_iter=5, tolerance=0).minimise(_Quadratic(), _Quadratic.minimum)

        assert result.n_iterations == 5
        assert result.converged is False

    def test_starting_at_the_minimum_takes_no_iterations(self) -> None:
        theta_0 = _Quadratic.minimum.copy()

        result = _FixedStep().minimise(_Quadratic(), theta_0)

        assert result.n_iterations == 0
        assert result.converged is True
        # J is exactly 0 at the minimum, so only an absolute tolerance is meaningful.
        np.testing.assert_allclose(result.history, [0.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(result.theta, _Quadratic.minimum, rtol=1e-10)
        assert not np.shares_memory(result.theta, theta_0)

    def test_convergence_uses_the_full_gradient(self) -> None:
        """At theta = 0 the gradient is 0 over the batch {x_1 = 0}, but -1 over all the data."""
        optimiser = _FixedStep(batch=np.array([0]), n_iter=3)

        result = optimiser.minimise(_SquaredDistance(), np.array([0.0]))

        assert result.n_iterations == 3
        assert result.converged is False

    def test_divergence_stops_early(self) -> None:
        """A learning rate of 10 multiplies the errors by -9 and -19 in each iteration."""
        optimiser = _FixedStep(learning_rate=10.0, n_iter=1000)

        with np.errstate(over="ignore"):  # J is meant to overflow
            result = optimiser.minimise(_Quadratic(), np.array([5.0, 0.0]))

        assert result.n_iterations < 1000
        assert result.converged is False
        assert result.history.shape == (result.n_iterations + 1,)
        assert np.isinf(result.history[-1])
        assert np.all(np.isfinite(result.history[:-1]))

    @pytest.mark.parametrize("plateau", [float("inf"), float("nan")])
    @pytest.mark.parametrize(
        ("start", "n_iterations"), [(1.0, 1), (-1.0, 0)], ids=["after_a_step", "at_the_start"]
    )
    def test_non_finite_objective_with_zero_gradient_is_not_converged(
        self, plateau: float, start: float, n_iterations: int
    ) -> None:
        """From theta = 1, one step of 1 * 2 lands on the plateau at theta = -1."""
        optimiser = _FixedStep(learning_rate=1.0)

        result = optimiser.minimise(_NonFinitePlateau(plateau), np.array([start]))

        assert result.n_iterations == n_iterations
        assert result.converged is False

    def test_theta_0_is_not_modified(self) -> None:
        theta_0 = np.array([5.0, 0.0])
        original = theta_0.copy()

        _FixedStep(n_iter=3).minimise(_Quadratic(), theta_0)

        np.testing.assert_array_equal(theta_0, original)

    @pytest.mark.parametrize("shape", [(), (1,), (3,), (2, 1)], ids=str)
    def test_wrong_theta_0_shape_raises(self, shape: tuple[int, ...]) -> None:
        message = re.escape(f"expected shape (2,), got {shape}")

        with pytest.raises(ValueError, match=message):
            _FixedStep().minimise(_Quadratic(), np.zeros(shape))

    def test_reset_is_called_once_before_the_steps_of_each_run(self) -> None:
        """Subclasses rely on the ``_reset`` hook to clear their state between runs."""
        optimiser = _Momentum(n_iter=2)

        optimiser.minimise(_Quadratic(), np.array([5.0, 0.0]))
        optimiser.minimise(_Quadratic(), np.array([5.0, 0.0]))

        assert optimiser.calls == ["reset", "step", "step"] * 2

    def test_reusing_a_stateful_optimiser_repeats_the_run(self) -> None:
        optimiser = _Momentum(n_iter=3)

        first = optimiser.minimise(_Quadratic(), np.array([5.0, 0.0]))
        second = optimiser.minimise(_Quadratic(), np.array([5.0, 0.0]))

        np.testing.assert_allclose(second.theta, first.theta, rtol=1e-10)
        np.testing.assert_allclose(second.history, first.history, rtol=1e-10)
