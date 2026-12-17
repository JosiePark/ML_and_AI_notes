"""Tests for Newton's method in ``noblackbox.optimisation.newtons_method``."""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
import pytest

from noblackbox.optimisation.base import Objective, TwiceDifferentiableObjective
from noblackbox.optimisation.newtons_method import DampedNewtonsMethod, NewtonsMethod
from noblackbox.supervised_learning.logistic_regression import CrossEntropy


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

# J = t - ln(t), with its minimum at 1. It is infinite at 0 and NaN below 0. The Newton step
# is delta = t - t^2.
_LOG_BARRIER = _Function(
    value=lambda t: t - np.log(t),
    gradient=lambda t: 1 - 1 / t,
    hessian=lambda t: t**-2,
)

# The mean cross-entropy of logistic regression on four examples whose classes overlap, so
# that the minimum is finite.
_CROSS_ENTROPY = CrossEntropy(
    X=np.array([[0.0], [1.0], [2.0], [3.0]]), y=np.array([0.0, 1.0, 0.0, 1.0])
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


class TestDampedNewtonsMethod:
    def test_step_is_halved_until_the_objective_decreases_enough(self) -> None:
        """On sqrt(1 + t^2) from 2, delta = -t - t^3 = -10.

        J(2) = sqrt(5). The trial points for alpha = 1, 0.5 and 0.25 are -8, -3 and -0.5, where
        J is sqrt(65), sqrt(10) and sqrt(1.25), so the third is the first to decrease J.
        """
        result = DampedNewtonsMethod(n_iter=1).minimise(_SQUARE_ROOT, np.array([2.0]))

        np.testing.assert_allclose(result.theta, [-0.5], rtol=1e-10)
        np.testing.assert_allclose(result.history, [np.sqrt(5), np.sqrt(1.25)], rtol=1e-10)

    @pytest.mark.parametrize(
        ("start", "expected"),
        [(0.9998, -(0.9998**3)), (0.99995, (0.99995 - 0.99995**3) / 2)],
        ids=["enough_decrease", "too_little_decrease"],
    )
    def test_decrease_must_be_proportional_to_the_slope(
        self, start: float, expected: float
    ) -> None:
        """On sqrt(1 + t^2) from t = 1 - e, the full step to -t^3 decreases J by about sqrt(2) e.

        The slope along delta is about -sqrt(2), so the decrease has to be at least
        1e-4 sqrt(2), i.e. e must be at least about 1e-4. For e = 2e-4 the full step is taken.
        For e = 5e-5 it is rejected, although J decreases, and half of it goes to (t - t^3) / 2.
        """
        result = DampedNewtonsMethod(n_iter=1).minimise(_SQUARE_ROOT, np.array([start]))

        # Both results come from adding numbers of size 1, so they have an absolute rounding
        # error of a few times 1e-16.
        np.testing.assert_allclose(result.theta, [expected], rtol=0, atol=1e-14)

    @pytest.mark.parametrize("start", [1.1, 1.5, 3.0, 50.0])
    def test_converges_where_full_steps_diverge(self, start: float) -> None:
        """Full steps on sqrt(1 + t^2) diverge from any start with |t| > 1."""
        tolerance = 1e-5

        result = DampedNewtonsMethod(tolerance=tolerance).minimise(_SQUARE_ROOT, np.array([start]))

        assert result.converged is True
        # The gradient norm |t| / sqrt(1 + t^2) is below the tolerance, and is at least |t| / 2
        # near 0.
        np.testing.assert_allclose(result.theta, [0.0], rtol=0, atol=2 * tolerance)

    @pytest.mark.parametrize(
        ("objective", "theta_0"),
        [
            (_SQUARE_ROOT, [50.0]),
            (_EXPONENTIALS, [-3.0]),
            (_DOUBLE_WELL, [0.1]),
            (_COUPLED_QUARTIC, [0.1, 1.0]),
            (_CROSS_ENTROPY, [4.0, 4.0]),
        ],
        ids=["square_root", "exponentials", "double_well", "coupled_quartic", "cross_entropy"],
    )
    def test_objective_never_increases(
        self, objective: TwiceDifferentiableObjective, theta_0: list[float]
    ) -> None:
        result = DampedNewtonsMethod().minimise(objective, np.array(theta_0))

        assert result.n_iterations > 1
        assert np.all(np.diff(result.history) <= 0)

    def test_positive_definite_quadratic_takes_one_iteration(self) -> None:
        """The full step decreases J by half the size of the slope, so it is accepted."""
        minimum = np.array([2.0, 1.0])
        A = np.array([[3.0, 1.0], [1.0, 2.0]])
        quadratic = _Function(
            value=lambda t: (t - minimum) @ A @ (t - minimum) / 2,
            gradient=lambda t: A @ (t - minimum),
            hessian=lambda t: A,
            n_parameters=2,
        )

        result = DampedNewtonsMethod().minimise(quadratic, np.array([-1.5, 3.0]))

        assert result.n_iterations == 1
        assert result.converged is True
        np.testing.assert_allclose(result.theta, minimum, rtol=1e-10)

    @pytest.mark.parametrize(
        ("objective", "theta_0"),
        [(_EXPONENTIALS, [1.2]), (_CROSS_ENTROPY, [0.0, 0.0])],
        ids=["exponentials", "cross_entropy"],
    )
    def test_matches_newtons_method_where_full_steps_are_accepted(
        self, objective: TwiceDifferentiableObjective, theta_0: list[float]
    ) -> None:
        full = NewtonsMethod().minimise(objective, np.array(theta_0))

        damped = DampedNewtonsMethod().minimise(objective, np.array(theta_0))

        assert damped.converged is True
        assert damped.n_iterations == full.n_iterations > 1
        np.testing.assert_allclose(damped.history, full.history, rtol=1e-10)
        np.testing.assert_allclose(damped.theta, full.theta, rtol=1e-10)

    @pytest.mark.parametrize(
        ("objective", "theta_0", "expected"),
        [(_DOUBLE_WELL, [0.4], [0.736]), (_SADDLE, [1.0, 1.0], [0.0, 2.0])],
        ids=["uphill", "flat"],
    )
    def test_negative_gradient_is_used_if_newton_direction_is_not_downhill(
        self, objective: _Function, theta_0: list[float], expected: list[float]
    ) -> None:
        """The step is then -grad J, with alpha = 1 accepted in both cases.

        Double well at 0.4: J' = -0.336 and J'' = -0.52, so the Newton step is uphill, and
        0.4 + 0.336 = 0.736. Saddle at (1, 1): grad J = (1, -1) and the Newton step is (-1, -1),
        so the slope is exactly 0, and (1, 1) - (1, -1) = (0, 2).
        """
        result = DampedNewtonsMethod(n_iter=1).minimise(objective, np.array(theta_0))

        # One expected entry is 0, so this needs an absolute tolerance, at the level of rounding.
        np.testing.assert_allclose(result.theta, expected, rtol=0, atol=1e-12)

    @pytest.mark.parametrize(("start", "minimum"), [(0.4, 1.0), (-0.4, -1.0)])
    def test_reaches_a_minimum_where_full_steps_reach_a_maximum(
        self, start: float, minimum: float
    ) -> None:
        tolerance = 1e-5

        result = DampedNewtonsMethod(tolerance=tolerance).minimise(_DOUBLE_WELL, np.array([start]))

        assert result.converged is True
        # J'' = 2 at both minima, so the error in theta is about half the gradient norm, which is
        # below the tolerance.
        np.testing.assert_allclose(result.theta, [minimum], rtol=0, atol=tolerance)

    @pytest.mark.parametrize("start", [2.0, 4.0], ids=["infinite", "nan"])
    def test_trial_step_without_a_finite_objective_is_rejected(self, start: float) -> None:
        """Both runs on t - ln(t) are halved to a step that lands on the minimum at 1.

        From 2, delta = -2, so the trial points are 0, where J is infinite, and 1. From 4,
        delta = -12, so they are -8 and -2, where J is NaN, and 1.
        """
        with np.errstate(divide="ignore", invalid="ignore"):  # J is meant not to be finite
            result = DampedNewtonsMethod().minimise(_LOG_BARRIER, np.array([start]))

        assert result.n_iterations == 1
        assert result.converged is True
        np.testing.assert_allclose(result.theta, [1.0], rtol=1e-10)

    @pytest.mark.parametrize(
        ("longest_step", "expected"),
        [(2.0**-49, 2.0**-49), (2.0**-50, 0.0)],
        ids=["passes_at_the_50th", "would_pass_at_the_51st"],
    )
    def test_search_tries_50_values_of_alpha(self, longest_step: float, expected: float) -> None:
        """From 0, delta = 1, and J = -t decreases only for steps up to ``longest_step``.

        The 50th value of alpha is 2^-49. If that fails too, the parameters stay at 0.
        """
        cliff = _Function(
            value=lambda t: np.where(t <= longest_step, -t, 1.0),
            gradient=lambda t: -np.ones(1),
            hessian=lambda t: np.ones(1),
        )

        result = DampedNewtonsMethod(n_iter=1).minimise(cliff, np.array([0.0]))

        # Relative only, as both results are exact powers of two or zero.
        np.testing.assert_allclose(result.theta, [expected], rtol=1e-10, atol=0)

    def test_run_does_not_converge_if_no_step_is_good_enough(self) -> None:
        """J = t with a gradient of the wrong sign, so every step along delta = 1 increases J."""
        wrong_gradient = _Function(
            value=lambda t: t,
            gradient=lambda t: -np.ones(1),
            hessian=lambda t: np.ones(1),
        )

        result = DampedNewtonsMethod(n_iter=3).minimise(wrong_gradient, np.array([2.0]))

        assert result.n_iterations == 3
        assert result.converged is False
        np.testing.assert_array_equal(result.theta, [2.0])
        np.testing.assert_array_equal(result.history, [2.0, 2.0, 2.0, 2.0])

    def test_start_at_a_maximum_takes_no_iterations(self) -> None:
        """The gradient is zero at the maximum of the double well, so the run stops at once."""
        result = DampedNewtonsMethod().minimise(_DOUBLE_WELL, np.array([0.0]))

        assert result.n_iterations == 0
        assert result.converged is True
        np.testing.assert_array_equal(result.theta, [0.0])

    def test_can_move_downhill_onto_a_saddle_point(self) -> None:
        """From (2, 1), grad J = (2, -1) and delta = (-2, -1), so the slope is -4 + 1 = -3.

        The full step to (0, 0) decreases J from 1.5 to 0, so it meets the Armijo condition.
        """
        result = DampedNewtonsMethod().minimise(_SADDLE, np.array([2.0, 1.0]))

        assert result.n_iterations == 1
        assert result.converged is True
        # The step is exact up to rounding, and the expected values include 0.
        np.testing.assert_allclose(result.theta, [0.0, 0.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(result.history, [1.5, 0.0], rtol=0, atol=1e-12)

    @pytest.mark.parametrize("start", [1.0, 0.0], ids=["away_from_minimum", "at_minimum"])
    def test_objective_without_hessian_raises_before_the_first_iteration(
        self, start: float
    ) -> None:
        """A run from the minimum takes no iterations, so there the check must come earlier."""
        with pytest.raises(TypeError, match="TwiceDifferentiableObjective, got _FirstOrderOnly"):
            DampedNewtonsMethod().minimise(_FirstOrderOnly(), np.array([start]))

    @pytest.mark.parametrize(
        ("objective", "theta_0"),
        [(_VALLEY_FLOOR, [1.0, 0.0]), (_CUBIC, [1.0])],
        ids=["first_step", "second_step"],
    )
    def test_singular_hessian_raises(self, objective: _Function, theta_0: list[float]) -> None:
        """From 1, the full step on t^3/3 + t is accepted and lands on t = 0, where J'' = 0."""
        with pytest.raises(np.linalg.LinAlgError, match="Singular matrix"):
            DampedNewtonsMethod().minimise(objective, np.array(theta_0))

    def test_theta_0_is_not_modified(self) -> None:
        theta_0 = np.array([1.0, 1.0])
        original = theta_0.copy()

        DampedNewtonsMethod(n_iter=3).minimise(_COUPLED_QUARTIC, theta_0)

        np.testing.assert_array_equal(theta_0, original)
