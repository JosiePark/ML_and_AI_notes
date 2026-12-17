"""Tests for Newton's method in ``noblackbox.optimisation.newtons_method``."""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
import pytest

from noblackbox.optimisation.base import Objective, TwiceDifferentiableObjective
from noblackbox.optimisation.newtons_method import NewtonsMethod


class _Function(TwiceDifferentiableObjective):
    """A plain function of ``n_parameters`` parameters, with hand-derived derivatives."""

    n_examples = 1
    n_parameters = 1

    def __init__(
        self,
        value: Callable[[np.ndarray], np.ndarray],
        gradient: Callable[[np.ndarray], np.ndarray],
        hessian: Callable[[np.ndarray], np.ndarray],
        n_parameters: int = 1,
    ) -> None:
        self._value = value
        self._gradient = gradient
        self._hessian = hessian
        self.n_parameters = n_parameters

    def value(self, theta: np.ndarray) -> float:
        return np.asarray(self._value(theta)).item()

    def gradient(self, theta: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
        return np.asarray(self._gradient(theta))

    def hessian(self, theta: np.ndarray) -> np.ndarray:
        return np.reshape(self._hessian(theta), (self.n_parameters, self.n_parameters))


# J = e^t + e^(-2t), convex, with its minimum at ln(2) / 3, where e^t = 2 e^(-2t).
_EXPONENTIALS = _Function(
    value=lambda t: np.exp(t) + np.exp(-2 * t),
    gradient=lambda t: np.exp(t) - 2 * np.exp(-2 * t),
    hessian=lambda t: np.exp(t) + 4 * np.exp(-2 * t),
)
_EXPONENTIALS_MINIMUM = np.log(2) / 3

# J = sqrt(1 + t^2), convex, with its minimum at 0. The Newton update is t <- -t^3.
_SQUARE_ROOT = _Function(
    value=lambda t: np.sqrt(1 + t**2),
    gradient=lambda t: t / np.sqrt(1 + t**2),
    hessian=lambda t: (1 + t**2) ** -1.5,
)

# J = t^4/4 - t^2/2, with minima at -1 and 1 and a maximum at 0.
_DOUBLE_WELL = _Function(
    value=lambda t: t**4 / 4 - t**2 / 2,
    gradient=lambda t: t**3 - t,
    hessian=lambda t: 3 * t**2 - 1,
)

# J = theta_1^4/4 + theta_1 theta_2 + theta_2^2, whose Hessian is not constant or diagonal.
_COUPLED_QUARTIC = _Function(
    value=lambda t: t[0] ** 4 / 4 + t[0] * t[1] + t[1] ** 2,
    gradient=lambda t: np.array([t[0] ** 3 + t[1], t[0] + 2 * t[1]]),
    hessian=lambda t: np.array([[3 * t[0] ** 2, 1.0], [1.0, 2.0]]),
    n_parameters=2,
)

# J = (theta_1^2 - theta_2^2)/2, with a saddle point at (0, 0).
_SADDLE = _Function(
    value=lambda t: (t[0] ** 2 - t[1] ** 2) / 2,
    gradient=lambda t: np.array([t[0], -t[1]]),
    hessian=lambda t: np.diag([1.0, -1.0]),
    n_parameters=2,
)

# J = theta_1^2/2, which does not depend on theta_2, so its Hessian is singular everywhere.
_VALLEY_FLOOR = _Function(
    value=lambda t: t[0] ** 2 / 2,
    gradient=lambda t: np.array([t[0], 0.0]),
    hessian=lambda t: np.diag([1.0, 0.0]),
    n_parameters=2,
)

# J = t^3/3 + t, whose Hessian 2t is singular only at 0.
_CUBIC = _Function(
    value=lambda t: t**3 / 3 + t,
    gradient=lambda t: t**2 + 1,
    hessian=lambda t: 2 * t,
)


class _FirstOrderOnly(Objective):
    """J = theta^2 / 2, with no Hessian."""

    n_examples = 1
    n_parameters = 1

    def value(self, theta: np.ndarray) -> float:
        return float(theta[0] ** 2 / 2)

    def gradient(self, theta: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
        return theta.copy()


class TestNewtonsMethod:
    def test_default_settings(self) -> None:
        optimiser = NewtonsMethod()

        assert optimiser.n_iter == 100
        assert optimiser.tolerance == 1e-5

    def test_settings_are_stored(self) -> None:
        optimiser = NewtonsMethod(n_iter=7, tolerance=0.25)

        assert optimiser.n_iter == 7
        assert optimiser.tolerance == 0.25

    @pytest.mark.parametrize("n_iter", [0, -1])
    def test_n_iter_below_one_raises(self, n_iter: int) -> None:
        with pytest.raises(ValueError, match=f"n_iter must be at least 1, got {n_iter}"):
            NewtonsMethod(n_iter=n_iter)

    @pytest.mark.parametrize("tolerance", [-0.1, float("nan")])
    def test_negative_or_nan_tolerance_raises(self, tolerance: float) -> None:
        with pytest.raises(ValueError, match=f"tolerance must be non-negative, got {tolerance}"):
            NewtonsMethod(tolerance=tolerance)

    @pytest.mark.parametrize(
        ("n_iter", "expected"),
        [(1, [0.8, -0.4]), (2, [0.8 - 0.224 / 2.84, -0.4 + 0.112 / 2.84])],
        ids=["one", "two"],
    )
    def test_updates_match_hand_calculation(self, n_iter: int, expected: list[float]) -> None:
        """Two updates of theta_1^4/4 + theta_1 theta_2 + theta_2^2 from (1, 1).

        At (1, 1), the gradient is (2, 3) and H = [[3, 1], [1, 2]] has determinant 5, so
        H^-1 grad J = (2*2 - 3, -2 + 3*3) / 5 = (0.2, 1.4). At (0.8, -0.4), the gradient is
        (0.112, 0) and H = [[1.92, 1], [1, 2]] has determinant 2.84, so
        H^-1 grad J = (0.224, -0.112) / 2.84.
        """
        optimiser = NewtonsMethod(n_iter=n_iter)

        result = optimiser.minimise(_COUPLED_QUARTIC, np.array([1.0, 1.0]))

        assert result.n_iterations == n_iter
        np.testing.assert_allclose(result.theta, expected, rtol=1e-10)

    def test_ill_conditioned_quadratic_takes_one_iteration(self) -> None:
        """J = (theta - c)^T A (theta - c) / 2, where A has eigenvalues 1 and 10^6."""
        minimum = np.array([2.0, 1.0])
        rotation = np.array([[0.6, -0.8], [0.8, 0.6]])
        A = rotation @ np.diag([1.0, 1e6]) @ rotation.T
        quadratic = _Function(
            value=lambda t: (t - minimum) @ A @ (t - minimum) / 2,
            gradient=lambda t: A @ (t - minimum),
            hessian=lambda t: A,
            n_parameters=2,
        )

        result = NewtonsMethod().minimise(quadratic, np.array([-1.5, 3.0]))

        assert result.n_iterations == 1
        assert result.converged is True
        # Solving the system loses up to the condition number times the machine precision,
        # 10^6 * 2e-16 = 2e-10, relative to a step of length 4, so 1e-8 leaves a small margin.
        np.testing.assert_allclose(result.theta, minimum, rtol=0, atol=1e-8)

    def test_converges_to_the_minimum_of_a_convex_function(self) -> None:
        tolerance = 1e-6

        result = NewtonsMethod(tolerance=tolerance).minimise(_EXPONENTIALS, np.array([1.2]))

        assert result.converged is True
        # J'' = e^t + 4 e^(-2t) is smallest at t = ln 2, where it is 3, so the error in theta is
        # at most a third of the gradient norm, which is below the tolerance.
        np.testing.assert_allclose(
            result.theta, [_EXPONENTIALS_MINIMUM], rtol=0, atol=tolerance / 3
        )

    @pytest.mark.parametrize("error", [0.1, 0.01, -0.01, -0.1])
    def test_convergence_is_quadratic(self, error: float) -> None:
        """One iteration turns an error e into C e^2, where C = J''' / (2 J'') at the minimum.

        With a = 2^(1/3), the derivatives there are J'' = a + 2a and J''' = a - 4a, so C = -1/2.
        """
        theta_0 = np.array([_EXPONENTIALS_MINIMUM + error])

        result = NewtonsMethod(n_iter=1).minimise(_EXPONENTIALS, theta_0)

        new_error = result.theta[0] - _EXPONENTIALS_MINIMUM
        # Expanding one step further gives -e^2 (1 - e) / 2, so C e^2 has a relative error of
        # about |e|. Twice that allows for the remaining terms.
        np.testing.assert_allclose(new_error, -0.5 * error**2, rtol=2 * abs(error))

    @pytest.mark.parametrize(
        ("start", "expected"), [(0.9, 0.387420489), (1.1, 2.357947691)], ids=["inside", "outside"]
    )
    def test_full_steps_are_taken_even_when_they_overshoot(
        self, start: float, expected: float
    ) -> None:
        """On sqrt(1 + t^2) each full step maps t to -t^3, so two steps map it to t^9."""
        result = NewtonsMethod(n_iter=2).minimise(_SQUARE_ROOT, np.array([start]))

        np.testing.assert_allclose(result.theta, [expected], rtol=1e-10)

    def test_convex_function_converges_from_a_close_start(self) -> None:
        """|t| after k steps is 0.9^(3^k), i.e. 2e-4 for k = 4 and 8e-12 for k = 5."""
        result = NewtonsMethod().minimise(_SQUARE_ROOT, np.array([0.9]))

        assert result.n_iterations == 5
        assert result.converged is True
        # The exact value is 8e-12, and the true minimum is 0.
        np.testing.assert_allclose(result.theta, [0.0], rtol=0, atol=1e-11)

    def test_convex_function_diverges_from_a_distant_start(self) -> None:
        """|t| after k steps is 1.1^(3^k), so t^2 and J overflow long before 100 iterations."""
        with np.errstate(over="ignore"):  # J is meant to overflow
            result = NewtonsMethod().minimise(_SQUARE_ROOT, np.array([1.1]))

        assert result.n_iterations < 100
        assert result.converged is False
        assert np.isinf(result.history[-1])
        assert np.all(np.diff(result.history) > 0)

    def test_can_converge_to_a_maximum(self) -> None:
        """From 0.4, where J'' < 0, the double well goes uphill to the maximum at 0."""
        tolerance = 1e-5

        result = NewtonsMethod(tolerance=tolerance).minimise(_DOUBLE_WELL, np.array([0.4]))

        assert result.converged is True
        assert result.history[-1] > result.history[0]
        # The gradient norm |t| (1 - t^2) is below the tolerance, and 1 - t^2 > 1/2 near 0.
        np.testing.assert_allclose(result.theta, [0.0], rtol=0, atol=2 * tolerance)

    def test_can_converge_to_a_saddle_point(self) -> None:
        """J is a quadratic, so one step reaches its only flat point, (0, 0)."""
        result = NewtonsMethod().minimise(_SADDLE, np.array([1.0, 2.0]))

        assert result.n_iterations == 1
        assert result.converged is True
        # The step is exact up to rounding, and the expected value is 0.
        np.testing.assert_allclose(result.theta, [0.0, 0.0], rtol=0, atol=1e-12)

    @pytest.mark.parametrize("start", [1.0, 0.0], ids=["away_from_minimum", "at_minimum"])
    def test_objective_without_hessian_raises_before_the_first_iteration(
        self, start: float
    ) -> None:
        """A run from the minimum takes no iterations, so there the check must come earlier."""
        message = re.escape(
            "Newton's method needs the Hessian, so objective must be a "
            "TwiceDifferentiableObjective, got _FirstOrderOnly"
        )

        with pytest.raises(TypeError, match=f"^{message}$"):
            NewtonsMethod().minimise(_FirstOrderOnly(), np.array([start]))

    @pytest.mark.parametrize(
        ("objective", "theta_0"),
        [(_VALLEY_FLOOR, [1.0, 0.0]), (_CUBIC, [1.0])],
        ids=["first_step", "second_step"],
    )
    def test_singular_hessian_raises(self, objective: _Function, theta_0: list[float]) -> None:
        """From 1, the first step on t^3/3 + t is -2/2, which lands on t = 0, where J'' = 0."""
        with pytest.raises(np.linalg.LinAlgError, match="Singular matrix"):
            NewtonsMethod().minimise(objective, np.array(theta_0))

    def test_theta_0_is_not_modified(self) -> None:
        theta_0 = np.array([1.0, 1.0])
        original = theta_0.copy()

        NewtonsMethod(n_iter=3).minimise(_COUPLED_QUARTIC, theta_0)

        np.testing.assert_array_equal(theta_0, original)
