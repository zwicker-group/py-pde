"""Implements MLX-accelerated solvers.

MLX prefers functional array code. Numerical kernels are compiled with
``mlx.core.compile``, while solver-level control flow currently remains in
Python because MLX does not provide JAX-like generic loop primitives.

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mlx.core as mx
import numpy as np

from ...solvers import (
    AdamsBashforthSolver,
    CrankNicolsonSolver,
    DormandPrinceSolver,
    EulerSolver,
    ImplicitSolver,
    RungeKuttaLegendreSolver,
    RungeKuttaSolver,
    ScipySolver,
)
from ...solvers.base import AdaptiveSolverBase, SolverBase, _make_dt_adjuster
from ...tools.math import OnlineStatistics
from .backend import MLXBackend

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...tools.typing import StepperHook, TField
    from .typing import MLXInnerStepperType

TESTED_SOLVERS = [
    AdamsBashforthSolver,
    CrankNicolsonSolver,
    DormandPrinceSolver,
    EulerSolver,
    RungeKuttaSolver,
    ScipySolver,
]


def _to_float(value: mx.array | float) -> float:
    """Convert a scalar MLX array to a Python float.

    This forces lazy MLX evaluation when necessary. It should only be used at
    a Python control-flow boundary, such as adaptive time-step selection.
    """
    if isinstance(value, mx.array):
        mx.eval(value)
        return float(np.asarray(value))
    return float(value)


def _time_array(t: mx.array | float) -> mx.array:
    """Convert a Python time value to a scalar MLX floating-point array."""
    if isinstance(t, mx.array):
        return t
    return mx.array(t, dtype=mx.float32)


def _make_post_step_hook(solver: SolverBase, state: TField) -> StepperHook:
    """Create the PDE post-step hook for the MLX backend.

    Args:
        solver: The solver instance.
        state: Example field providing grid information for the PDE hook.

    Returns:
        The PDE post-step hook, or a no-op hook where appropriate.
    """
    post_step_hook = solver._make_post_step_hook(state)
    solver._logger.debug("Created post-step hook")
    return post_step_hook


def _make_crank_nicolson_single_step(
    solver: CrankNicolsonSolver, state: TField
) -> Callable[[mx.array, mx.array], mx.array]:
    """Return an MLX-compatible Crank-Nicolson step function.

    The fixed-point iteration is controlled from Python so it can terminate
    early without requiring unnecessary RHS evaluations.

    Args:
        solver: The Crank-Nicolson solver instance.
        state: Example field defining the grid and data shape.

    Returns:
        A function taking an MLX state array and scalar MLX time array.
    """
    if solver.pde.is_sde:
        msg = "Deterministic Crank-Nicolson does not support stochastic equations"
        raise RuntimeError(msg)

    dt = float(solver.info["dt"])
    rhs_pde = solver.backend.make_pde_rhs(solver.pde, state)

    maxiter = int(solver.maxiter)
    maxerror2 = float(solver.maxerror**2)
    alpha = float(solver.explicit_fraction)
    size = state.data.size
    dt_array = _time_array(dt)

    @solver.backend.compile_function
    def crank_nicolson_iteration(
        state_cur: mx.array, state_t: mx.array, rate_t: mx.array, t: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Perform one fixed-point iteration and return state and error."""
        rhs_tdt = rhs_pde(state_cur, t + dt_array)  # type: ignore
        state_cn = state_t + 0.5 * dt_array * (rhs_tdt + rate_t)
        state_new = alpha * state_cur + (1.0 - alpha) * state_cn

        error = mx.linalg.norm(state_new - state_cur) / size
        return state_new, error

    def crank_nicolson_step(state_data: mx.array, t: mx.array) -> mx.array:
        """Perform one Crank-Nicolson step."""
        state_t = state_data
        rate_t = rhs_pde(state_t, t)  # type: ignore
        state_cur = state_data

        for _ in range(maxiter):
            state_cur, error = crank_nicolson_iteration(state_cur, state_t, rate_t, t)

            if _to_float(error) < maxerror2:
                break

        return state_cur

    return crank_nicolson_step


def _make_fixed_stepper(solver: SolverBase, state: TField) -> MLXInnerStepperType:
    """Return a backend-level MLX stepping function for fixed time stepping.

    Args:
        solver: The solver instance.
        state: Example field defining grid and data shape.

    Returns:
        Function advancing a native MLX state from ``t_start`` to ``t_end``.
    """
    dt = float(solver.info["dt"])

    if isinstance(solver, CrankNicolsonSolver):
        single_step = _make_crank_nicolson_single_step(solver, state)

    elif isinstance(solver, ImplicitSolver):
        msg = "ImplicitSolver is not available for the MLX backend"
        raise NotImplementedError(msg)

    else:
        assert isinstance(solver.backend, MLXBackend)
        with solver.backend._capture_noise_states() as noise_states:
            single_step = solver._make_single_step_fixed_dt(state, dt)  # type: ignore
        single_step = solver.backend._compile_function_with_noise(
            single_step, noise_states
        )

    post_step_hook = _make_post_step_hook(solver, state)

    def fixed_stepper(
        state_data: mx.array, t_start: float, t_end: float
    ) -> tuple[mx.array, float]:
        """Advance ``state_data`` using fixed time steps."""
        steps = max(1, round((t_end - t_start) / dt))

        for i in range(steps):
            t = t_start + i * dt
            t_native = _time_array(t)

            state_data = single_step(state_data, t_native)
            state_data, solver.info["post_step_data"] = post_step_hook(
                state_data, t, solver.info["post_step_data"]
            )

        solver.info["steps"] += steps
        return state_data, t_start + steps * dt

    solver._logger.info("Initialized fixed MLX stepping function with dt=%g", dt)
    return fixed_stepper


def _make_adams_bashforth_stepper(
    solver: AdamsBashforthSolver, state: TField
) -> MLXInnerStepperType:
    """Return a backend-level Adams-Bashforth MLX stepping function.

    Args:
        solver: The Adams-Bashforth solver instance.
        state: Example field defining grid and data shape.

    Returns:
        Function advancing a native MLX state from ``t_start`` to ``t_end``.
    """
    if solver.pde.is_sde:
        msg = "Deterministic Adams-Bashforth does not support stochastic equations"
        raise RuntimeError(msg)

    dt = float(solver.info["dt"])
    dt_native = _time_array(dt)

    rhs_pde = solver.backend.make_pde_rhs(solver.pde, state)
    post_step_hook = _make_post_step_hook(solver, state)

    # Preserve history between successive calls. The controller is assumed to
    # call the returned stepper along one continuous simulation trajectory.
    state_prev_holder: list[mx.array | None] = [None]

    @solver.backend.compile_function
    def adams_bashforth_step(
        state_cur: mx.array, state_prev: mx.array, t: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Perform one explicit second-order Adams-Bashforth update."""
        rhs_prev = rhs_pde(state_prev, t - dt_native)  # type: ignore
        rhs_cur = rhs_pde(state_cur, t)  # type: ignore

        state_new = state_cur + dt_native * (1.5 * rhs_cur - 0.5 * rhs_prev)
        return state_new, state_cur

    def fixed_stepper(
        state_data: mx.array, t_start: float, t_end: float
    ) -> tuple[mx.array, float]:
        """Advance ``state_data`` using Adams-Bashforth steps."""
        if state_prev_holder[0] is None:
            rate = rhs_pde(state_data, _time_array(t_start))  # type: ignore
            state_prev_holder[0] = state_data - dt_native * rate

        state_prev: mx.array = state_prev_holder[0]  # type: ignore
        steps = max(1, round((t_end - t_start) / dt))

        for i in range(steps):
            t = t_start + i * dt
            state_data, state_prev = adams_bashforth_step(
                state_data, state_prev, _time_array(t)
            )

            state_data, solver.info["post_step_data"] = post_step_hook(
                state_data, t, solver.info["post_step_data"]
            )

        state_prev_holder[0] = state_prev
        solver.info["steps"] += steps

        return state_data, t_start + steps * dt

    solver._logger.info(
        "Initialized explicit MLX Adams-Bashforth stepping function with dt=%g",
        dt,
    )
    return fixed_stepper


def _make_adaptive_stepper_general(
    solver: AdaptiveSolverBase, state: TField
) -> MLXInnerStepperType:
    """Return a backend-level MLX stepping function for adaptive stepping.

    Args:
        solver: The adaptive solver instance.
        state: Example field defining grid and data shape.

    Returns:
        Function advancing a native MLX state from ``t_start`` to ``t_end``.
    """
    solver.info["dt_adaptive"] = solver.adaptive
    solver.info["dt_statistics"] = OnlineStatistics()

    single_step_error = solver._make_single_step_error_estimate(state)
    single_step_error = solver.backend.compile_function(single_step_error)
    post_step_hook = _make_post_step_hook(solver, state)

    adjust_dt = _make_dt_adjuster(solver.dt_min, solver.dt_max)
    tolerance = float(solver.tolerance)
    dt_min = float(solver.dt_min)

    def adaptive_stepper(
        state_data: mx.array, t_start: float, t_end: float
    ) -> tuple[mx.array, float]:
        """Advance the state adaptively."""
        dt_opt = float(solver.info["dt"])
        t = float(t_start)
        steps = 0

        while t < t_end:
            dt_step = max(min(dt_opt, t_end - t), dt_min)

            new_state, error = single_step_error(
                state_data,
                _time_array(t),  # type: ignore
                _time_array(dt_step),  # type: ignore
            )
            error_rel = _to_float(error) / tolerance

            if error_rel <= 1:
                steps += 1
                t += dt_step
                state_data, solver.info["post_step_data"] = post_step_hook(
                    new_state,
                    t,
                    solver.info["post_step_data"],
                )
                solver.info["dt_statistics"].add(dt_step)

            if t < t_end:
                dt_opt = adjust_dt(dt_step, error_rel)
            else:
                break

        solver.info["dt"] = dt_opt
        solver.info["steps"] += steps

        return state_data, t

    solver._logger.info("Initialized adaptive MLX stepping function")
    return adaptive_stepper


def _make_adaptive_stepper_euler(
    solver: AdaptiveSolverBase,
    state: TField,
) -> MLXInnerStepperType:
    """Return a backend-level adaptive Euler MLX stepping function.

    Args:
        solver: The adaptive Euler solver instance.
        state: Example field defining grid and data shape.

    Returns:
        Function advancing a native MLX state from ``t_start`` to ``t_end``.
    """
    solver.info["dt_adaptive"] = solver.adaptive
    solver.info["dt_statistics"] = OnlineStatistics()

    rhs_pde = solver.backend.make_pde_rhs(solver.pde, state)
    post_step_hook = _make_post_step_hook(solver, state)

    adjust_dt = _make_dt_adjuster(solver.dt_min, solver.dt_max)
    tolerance = float(solver.tolerance)
    dt_min = float(solver.dt_min)

    @solver.backend.compile_function
    def estimate_euler_step(
        state_data: mx.array,
        rate: mx.array,
        t: mx.array,
        dt_step: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Estimate the local Euler error using one full and two half steps."""
        step_large = state_data + dt_step * rate

        step_small = state_data + 0.5 * dt_step * rate
        rate_midpoint = rhs_pde(step_small, t + 0.5 * dt_step)  # type: ignore
        step_small = step_small + 0.5 * dt_step * rate_midpoint

        error = mx.max(mx.abs(step_large - step_small))
        return step_small, rate_midpoint, error

    def adaptive_stepper(
        state_data: mx.array, t_start: float, t_end: float
    ) -> tuple[mx.array, float]:
        """Advance the state adaptively using Euler step doubling."""
        dt_opt = float(solver.info["dt"])
        t = float(t_start)
        steps = 0

        rate = rhs_pde(state_data, _time_array(t_start))  # type: ignore

        while t < t_end:
            dt_step = max(min(dt_opt, t_end - t), dt_min)

            try:
                step_small, _rate_midpoint, error = estimate_euler_step(
                    state_data, rate, _time_array(t), _time_array(dt_step)
                )
            except Exception:
                error_rel = float("nan")
            else:
                error_rel = _to_float(error) / tolerance

            if error_rel <= 1:
                try:
                    # Evaluate the rate at the accepted candidate state and the
                    # associated time.
                    rate = rhs_pde(step_small, _time_array(t + dt_step))  # type: ignore
                except Exception:
                    error_rel = float("nan")
                else:
                    steps += 1
                    t += dt_step

                    state_data, solver.info["post_step_data"] = post_step_hook(
                        step_small, t, solver.info["post_step_data"]
                    )
                    solver.info["dt_statistics"].add(dt_step)

            if t < t_end:
                dt_opt = adjust_dt(dt_step, error_rel)
            else:
                break

        solver.info["dt"] = dt_opt
        solver.info["steps"] += steps

        return state_data, t

    solver._logger.info("Initialized adaptive MLX Euler stepping function")
    return adaptive_stepper


def make_inner_stepper(solver: SolverBase, state: TField) -> MLXInnerStepperType:
    """Return the backend-level stepping function for the MLX backend.

    Args:
        solver: Solver instance determining the requested algorithm.
        state: Example field used to initialize operators and RHS functions.

    Returns:
        A function with signature::

            (state_data, t_start, t_end) -> (state_data, t_final)
    """
    if isinstance(solver, RungeKuttaLegendreSolver):
        msg = "RungeKuttaLegendreSolver is not available for the MLX backend"
        raise NotImplementedError(msg)

    if solver.__class__ not in TESTED_SOLVERS:
        solver._logger.warning(
            "Solver %s not explicitly tested for backend %s", solver, solver.backend
        )

    if isinstance(solver, AdaptiveSolverBase) and solver.adaptive:
        if isinstance(solver, EulerSolver):
            return _make_adaptive_stepper_euler(solver, state)
        return _make_adaptive_stepper_general(solver, state)

    if isinstance(solver, AdamsBashforthSolver):
        return _make_adams_bashforth_stepper(solver, state)
    return _make_fixed_stepper(solver, state)
