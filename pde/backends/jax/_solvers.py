"""Implements jax-accelerated solvers.

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax import Array

from ... import SDEBase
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
from ...solvers.base import (
    AdaptiveSolverBase,
    ConvergenceError,
    SolverBase,
    _make_dt_adjuster,
)
from ...tools.math import OnlineStatistics

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...tools.typing import StepperHook, TField
    from .typing import JaxInnerStepperType


TESTED_SOLVERS = [
    AdamsBashforthSolver,
    CrankNicolsonSolver,
    DormandPrinceSolver,
    EulerSolver,
    ImplicitSolver,
    RungeKuttaLegendreSolver,
    RungeKuttaSolver,
    ScipySolver,
]


def _make_post_step_hook(solver: SolverBase, state: TField) -> StepperHook:
    """Create a callable that executes the PDE's post-step hook for JAX.

    The returned function calls the post-step hook provided by the PDE (if any)
    after each completed time step.  If no hook is provided (or
    :attr:`~pde.solvers.base.SolverBase._use_post_step_hook` is ``False``), a no-op is
    returned and ``solver.info["post_step_data"]`` is set to ``None``.

    The hook always has the signature
    ``(state_data, t: float, post_step_data) -> (state_data, post_step_data)``
    and operates on JAX arrays.

    Args:
        solver (:class:`~pde.solvers.base.SolverBase`):
            The solver instance.
        state (:class:`~pde.fields.base.FieldBase`):
            Example field providing grid information for the PDE hook.

    Returns:
        callable: The (possibly no-op) post-step hook.
    """
    post_step_hook = solver._make_post_step_hook(state)
    solver._logger.debug("Created post-step hook")
    return post_step_hook


type _TCarryType = tuple[Array, Array, Array]


def _make_crank_nicolson_single_step(
    solver: CrankNicolsonSolver, state: TField
) -> Callable[[Array, float], Array]:
    """Return a JAX-compatible Crank-Nicolson step function.

    The fixed-point iteration terminates early when convergence is reached. If
    convergence is not reached after ``maxiter`` iterations, the last iterate is
    returned.

    Args:
        solver (:class:`~pde.solvers.crank_nicolson.CrankNicolsonSolver`):
            The solver instance.
        state (:class:`~pde.fields.base.FieldBase`):
            An example for the state from which grid and other information can be
            extracted.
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

    @solver.backend.compile_function
    def crank_nicolson_step(state_data: Array, t: float) -> Array:
        """Perform one Crank-Nicolson step using a JAX while loop."""
        # JAX arrays are immutable, so state_t can simply reference state_data.
        state_t = state_data
        rate_t = rhs_pde(state_t, t)

        # The initial state is used as the first fixed-point estimate.
        state_initial = state_data

        # Loop state:
        #   n          number of completed fixed-point iterations
        #   state_cur  current fixed-point estimate
        #   err        error of the most recent update
        initial_carry: _TCarryType = (
            jnp.asarray(0, dtype=jnp.int32),
            state_initial,
            jnp.asarray(jnp.inf),
        )

        def condition(carry: _TCarryType) -> Array:
            n, _state_cur, err = carry
            return (n < maxiter) & (err >= maxerror2)

        def body(carry: _TCarryType) -> _TCarryType:
            n, state_cur, _err = carry

            # Crank-Nicolson fixed-point update
            state_cn = state_t + 0.5 * dt * (rhs_pde(state_cur, t + dt) + rate_t)
            state_new = alpha * state_cur + (1.0 - alpha) * state_cn

            diff = state_new - state_cur
            err = jnp.linalg.norm(diff) / size

            return n + 1, state_new, err

        _n, state_final, _err = jax.lax.while_loop(condition, body, initial_carry)

        return state_final

    return crank_nicolson_step


def _make_implicit_single_step(
    solver: ImplicitSolver, state: TField
) -> Callable[[Array, float], Array]:
    """Compile the fixed-point loop and check convergence on the host."""
    dt = float(solver.info["dt"])
    backend = solver.backend
    rhs_pde = backend.make_pde_rhs(solver.pde, state)
    maxiter = int(solver.maxiter)
    maxerror2 = float(solver.maxerror**2)
    size = state.data.size
    solver.info["function_evaluations"] = 0
    solver.info["stochastic"] = solver.pde.is_sde

    if solver.pde.is_sde:
        assert isinstance(solver.pde, SDEBase)
        implementation = solver.pde._get_noise_implementation()
        if implementation != "variance":
            msg = f"Implicit solver does not support noise {implementation!r}."
            raise NotImplementedError(msg)
        stochastic_pde = solver.pde
        noise_drift_factor = stochastic_pde._noise_drift_factor
        has_noise_drift_term = noise_drift_factor != 0
        noise_var = stochastic_pde.make_noise_variance(  # type: ignore
            state, backend=backend, ret_diff=has_noise_drift_term
        )
        gaussian_noise = backend.make_gaussian_noise(state, rng=stochastic_pde.rng)
        inv_cell = 1 / state.grid.cell_volumes

        def reference_state(state_t: Array, t: float) -> Array:
            if has_noise_drift_term:
                variance, variance_diff = noise_var(state_t, t)
            else:
                variance = noise_var(state_t, t)
            update = jnp.sqrt(dt * variance * inv_cell) * gaussian_noise()

            # add a drift term if the interpretation is not Itô
            if has_noise_drift_term:
                update += 0.5 * dt * noise_drift_factor * variance_diff * inv_cell
            return state_t + update.astype(state_t.dtype)  # type: ignore

    else:

        def reference_state(state_t: Array, t: float) -> Array:
            return state_t

    @backend.compile_function
    def iterate(state_t: Array, t: float) -> tuple[Array, Array, Array]:
        reference = reference_state(state_t, t)
        state_initial = reference + dt * rhs_pde(state_t, t)
        initial_carry = (
            jnp.asarray(0, dtype=jnp.int32),
            state_initial,
            jnp.asarray(jnp.inf, dtype=state_t.real.dtype),
        )

        def condition(carry: _TCarryType) -> Array:
            n, _, error = carry
            return (n < maxiter) & (error >= maxerror2)

        def body(carry: _TCarryType) -> _TCarryType:
            n, estimate, _ = carry
            updated = reference + dt * rhs_pde(estimate, t + dt)
            error = jnp.linalg.norm(updated - estimate) / size
            return n + 1, updated, error

        return jax.lax.while_loop(condition, body, initial_carry)

    def single_step(state_t: Array, t: float) -> Array:
        iterations, updated, error = iterate(state_t, t)
        solver.info["function_evaluations"] += 1 + int(iterations)
        if not bool(error < maxerror2):
            if solver.pde.is_sde:
                msg = (
                    "Semi-implicit Euler-Maruyama step did not converge. "
                    "Try a smaller `dt`."
                )
            else:
                msg = "Implicit Euler step did not converge. Try a smaller `dt`."
            raise ConvergenceError(msg)
        return updated

    return single_step


def _make_fixed_stepper(solver: SolverBase, state: TField) -> JaxInnerStepperType:
    """Return a backend-level stepping function for fixed time stepping.

    Args:
        solver (:class:`~pde.solvers.base.SolverBase`):
            The solver instance, which determines how the stepper is constructed.
        state (:class:`~pde.fields.base.FieldBase`):
            An example for the state from which grid and other information can be
            extracted.

    Returns:
        callable:
            Function that advances the state from ``t_start`` to ``t_end`` with
            signature ``(state_data, t_start, t_end) -> (state_data, t_final)``.
    """
    dt = float(solver.info["dt"])

    # get compiled version of a single step
    if isinstance(solver, CrankNicolsonSolver):
        single_step = _make_crank_nicolson_single_step(solver, state)

    elif isinstance(solver, ImplicitSolver):
        single_step = _make_implicit_single_step(solver, state)
    else:
        single_step = solver.backend.compile_function(
            solver._make_single_step_fixed_dt(state, dt)
        )
    post_step_hook = _make_post_step_hook(solver, state)

    def fixed_stepper(
        state_data: Array, t_start: float, t_end: float
    ) -> tuple[Array, float]:
        """Advance ``state`` from ``t_start`` to ``t_end`` using fixed steps."""
        steps = max(1, round((t_end - t_start) / dt))
        for i in range(steps):
            t = t_start + i * dt
            state_data = single_step(state_data, t)
            state_data, solver.info["post_step_data"] = post_step_hook(
                state_data, t, solver.info["post_step_data"]
            )
        solver.info["steps"] += steps
        return state_data, t_start + steps * dt

    solver._logger.info("Initialized fixed stepping function with dt=%g", dt)
    return fixed_stepper


def _make_adams_bashforth_stepper(
    solver: AdamsBashforthSolver, state: TField
) -> JaxInnerStepperType:
    """Return a backend-level Adams-Bashforth stepping function.

    Args:
        solver (:class:`~pde.solvers.adams_bashforth.AdamsBashforthSolver`):
            The solver instance.
        state (:class:`~pde.fields.base.FieldBase`):
            An example for the state from which grid and other information can be
            extracted.

    Returns:
        callable:
            Function that advances the state from ``t_start`` to ``t_end`` with
            signature ``(state_data, t_start, t_end) -> (state_data, t_final)``.
    """
    if solver.pde.is_sde:
        msg = "Deterministic Adams-Bashforth does not support stochastic equations"
        raise RuntimeError(msg)

    dt = float(solver.info["dt"])
    rhs_pde = solver.pde.make_pde_rhs(state, backend=solver.backend)
    rhs_pde = solver.backend.compile_function(rhs_pde)
    post_step_hook = _make_post_step_hook(solver, state)

    # use a mutable container so the inner function can update the previous state
    _state_prev: list[Array | None] = [None]

    def fixed_stepper(
        state_data: Array, t_start: float, t_end: float
    ) -> tuple[Array, float]:
        """Advance ``state`` from ``t_start`` to ``t_end`` using Adams-Bashforth."""
        if _state_prev[0] is None:
            # initialise the previous state with a backward Euler estimate
            _state_prev[0] = state_data - dt * rhs_pde(state_data, t_start)

        state_prev = _state_prev[0]
        steps = max(1, round((t_end - t_start) / dt))

        for i in range(steps):
            t = t_start + i * dt
            rhs_prev = rhs_pde(state_prev, t - dt)
            rhs_cur = rhs_pde(state_data, t)
            state_prev = state_data
            state_data = state_data + dt * (1.5 * rhs_cur - 0.5 * rhs_prev)
            state_data, solver.info["post_step_data"] = post_step_hook(
                state_data, t, solver.info["post_step_data"]
            )

        _state_prev[0] = state_prev
        solver.info["steps"] += steps
        return state_data, t_start + steps * dt

    solver._logger.info(
        "Initialized explicit Adams-Bashforth stepping function with dt=%g", dt
    )
    return fixed_stepper


def _make_adaptive_stepper_general(
    solver: AdaptiveSolverBase, state: TField
) -> JaxInnerStepperType:
    """Return a backend-level stepping function for adaptive time stepping.

    Args:
        solver (:class:`~pde.solvers.base.AdaptiveSolverBase`):
            The solver instance, which determines how the stepper is constructed.
        state (:class:`~pde.fields.base.FieldBase`):
            An example for the state from which grid and other information can be
            extracted.

    Returns:
        callable:
            Function that advances the state from ``t_start`` to ``t_end`` with
            signature ``(state_data, t_start, t_end) -> (state_data, t_final)``.
    """
    # add extra information
    solver.info["dt_adaptive"] = solver.adaptive
    solver.info["dt_statistics"] = OnlineStatistics()

    # obtain functions determining how the PDE is evolved
    single_step_error = solver._make_single_step_error_estimate(state)
    single_step_error = solver.backend.compile_function(single_step_error)
    post_step_hook = _make_post_step_hook(solver, state)

    # obtain auxiliary functions
    adjust_dt = _make_dt_adjuster(solver.dt_min, solver.dt_max)
    tolerance = solver.tolerance
    dt_min = solver.dt_min

    def adaptive_stepper(
        state_data: Array, t_start: float, t_end: float
    ) -> tuple[Array, float]:
        """Adaptive stepping function that advances the state in time."""
        dt_opt = float(solver.info["dt"])
        t = t_start
        steps = 0

        while t < t_end:
            # use a smaller (but not too small) time step if close to t_end
            dt_step = max(min(dt_opt, t_end - t), dt_min)

            new_state, error = single_step_error(state_data, t, dt_step)
            error_rel = float(error) / tolerance

            if error_rel <= 1:
                steps += 1
                t += dt_step
                state_data = new_state
                state_data, solver.info["post_step_data"] = post_step_hook(
                    state_data, t, solver.info["post_step_data"]
                )
                solver.info["dt_statistics"].add(dt_step)

            if t < t_end:
                dt_opt = adjust_dt(dt_step, error_rel)
            else:
                break

        solver.info["dt"] = dt_opt
        solver.info["steps"] += steps
        return state_data, t

    solver._logger.info("Initialized adaptive stepping function")
    return adaptive_stepper


def _make_adaptive_stepper_euler(
    solver: AdaptiveSolverBase, state: TField
) -> JaxInnerStepperType:
    """Return a backend-level stepping function for adaptive Euler stepping.

    Args:
        solver (:class:`~pde.solvers.euler.EulerSolver`):
            The solver instance, which determines how the stepper is constructed.
        state (:class:`~pde.fields.base.FieldBase`):
            An example for the state from which grid and other information can be
            extracted.

    Returns:
        callable:
            Function that advances the state from ``t_start`` to ``t_end`` with
            signature ``(state_data, t_start, t_end) -> (state_data, t_final)``.
    """
    if solver.pde.is_sde:
        msg = "Adaptive stepping does not support stochastic equations"
        raise RuntimeError(msg)

    # add extra information
    solver.info["dt_adaptive"] = solver.adaptive
    solver.info["dt_statistics"] = OnlineStatistics()

    # obtain functions determining how the PDE is evolved
    rhs_pde = solver.backend.make_pde_rhs(solver.pde, state)
    rhs_pde = solver.backend.compile_function(rhs_pde)
    post_step_hook = _make_post_step_hook(solver, state)

    # obtain auxiliary functions
    adjust_dt = _make_dt_adjuster(solver.dt_min, solver.dt_max)
    tolerance = solver.tolerance
    dt_min = solver.dt_min

    def adaptive_stepper(
        state_data: Array, t_start: float, t_end: float
    ) -> tuple[Array, float]:
        """Adaptive Euler stepping function that advances the state in time."""
        dt_opt = float(solver.info["dt"])
        rate = rhs_pde(state_data, t_start)  # calculate initial rate
        t = t_start
        steps = 0

        while t < t_end:
            # use a smaller (but not too small) time step if close to t_end
            dt_step = max(min(dt_opt, t_end - t), dt_min)

            # do single step with dt
            step_large = state_data + dt_step * rate
            # do double step with half the time step
            step_small = state_data + 0.5 * dt_step * rate

            try:
                # calculate rate at the midpoint of the double step
                rate_midpoint = rhs_pde(step_small, t + 0.5 * dt_step)
            except Exception:
                # an exception likely signals that the rate could not be calculated
                error_rel = float("nan")
            else:
                # advance to end of double step
                step_small = step_small + 0.5 * dt_step * rate_midpoint

                # calculate maximal error (NaN propagates naturally in JAX)
                error = jnp.abs(step_large - step_small).max()
                error_rel = float(error) / tolerance

            if error_rel <= 1:
                try:
                    # calculate rate at the putative new state
                    rate = rhs_pde(step_small, t + dt_step)
                except Exception:
                    # calculating the rate failed => retry with smaller dt
                    error_rel = float("nan")
                else:
                    # everything worked => do the step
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

    solver._logger.info("Initialized adaptive Euler stepping function")
    return adaptive_stepper


def make_inner_stepper(solver: SolverBase, state: TField) -> JaxInnerStepperType:
    """Return the backend-level stepping function for the JAX backend.

    Args:
        solver (:class:`~pde.solvers.base.SolverBase`):
            The solver instance, which determines how the stepper is constructed.
        state (:class:`~pde.fields.base.FieldBase`):
            Example field from which grid and other information is read.

    Returns:
        callable:
            Function that advances the state from ``t_start`` to ``t_end`` with
            signature ``(state_data, t_start, t_end) -> (state_data, t_final)``.
    """
    if solver.__class__ not in TESTED_SOLVERS:
        solver._logger.warning(
            "Solver %s not explicitly tested for backend %s", solver, solver.backend
        )

    # get the backend-level stepping function
    if isinstance(solver, AdaptiveSolverBase) and solver.adaptive:
        # dealing with a solver configured for adaptive stepping
        if isinstance(solver, EulerSolver):
            return _make_adaptive_stepper_euler(solver, state)
        return _make_adaptive_stepper_general(solver, state)

    # dealing with a solver configured for fixed time stepping
    if isinstance(solver, AdamsBashforthSolver):
        return _make_adams_bashforth_stepper(solver, state)
    return _make_fixed_stepper(solver, state)
