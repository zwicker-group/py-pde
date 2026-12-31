"""Implements torch-accelerated solvers.

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

from pde.backends.torch import TorchBackend

from ...pdes.base import SDEBase
from ...solvers import (
    AdamsBashforthSolver,
    CrankNicolsonSolver,
    EulerSolver,
    ImplicitSolver,
    MilsteinSolver,
    RungeKuttaSolver,
)
from ...solvers.base import AdaptiveSolverBase, ConvergenceError, SolverBase
from ...tools.math import OnlineStatistics
from .utils import TorchOperatorBase

if TYPE_CHECKING:
    from numpy.typing import DTypeLike

    from ...tools.typing import StepperHook, TField
    from .typing import TorchInnerStepperType, TorchRHSType


def _make_post_step_hook(
    solver: SolverBase, state: TField, backend: TorchBackend
) -> StepperHook | None:
    """Create a callable that executes the PDE's post-step hook.

    If no hook is provided by the PDE (i.e., `make_post_step_hook` raises
    :class:`NotImplementedError`) or if the solver's `_use_post_step_hook` flag
    is `False`, ``None`` is returned and ``solver.info["post_step_data"]`` is set to
    ``None``.

    The hook returned by this method always conforms to the signature
    `(state_data: numpy.ndarray, t: float, post_step_data: numpy.ndarray) -> None`
    and is suitable for JIT compilation where supported.

    Args:
        solver (:class:`~pde.solvers.base.SolverBase`):
            The solver instance, which determines how the hook is constructed
        state (:class:`~pde.fields.base.FieldBase`):
            Example field providing the array shape and grid information required
            by the PDE when constructing the post-step hook.
        backend (:class:`~pde.backends.torch.TorchBackend`):
            The specific backend used to create the stepper

    Returns:
        callable or None:
            A compiled function invoking the PDE's post-step hook, or ``None`` if
            no hook is defined.
    """
    # get uncompiled post_step_hook
    post_step_hook: StepperHook | None = None

    if solver._use_post_step_hook:
        try:
            # try to get hook function and initial data from PDE instance
            post_step_hook, solver.info["post_step_data"] = (
                solver.pde.make_post_step_hook(state, backend=backend)
            )
            solver._logger.info("Created post-step hook from PDE")

        except NotImplementedError:
            pass  # no hook function defined on the PDE

    if post_step_hook is None:
        solver.info["post_step_data"] = None
    else:
        # compile post_step_hook
        post_step_hook = backend.compile_function(post_step_hook, to_device=True)
        solver._logger.debug("Compiled post-step hook")

    return post_step_hook


class TorchStepper(TorchOperatorBase):
    """Basic single-step integrator module."""

    def single_step(self, state_data: Tensor, t: Tensor, dt: Tensor) -> Tensor:
        """Advance the state by one time step.

        Args:
            state_data (:class:`Tensor`):
                The current state in native torch format.
            t (:class:`Tensor`):
                The current time.
            dt (:class:`Tensor`):
                The time-step size.

        Returns:
            :class:`Tensor`:
                The updated state after one step.
        """
        raise NotImplementedError

    def single_step_error_estimate(
        self, state_data: Tensor, t: Tensor, dt: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Estimate the local integration error using Richardson extrapolation.

        Args:
            state_data (:class:`Tensor`):
                The current state in native torch format.
            t (:class:`Tensor`):
                The current time.
            dt (:class:`Tensor`):
                The time-step size.

        Returns:
            tuple:
                A tuple ``(state, error)`` containing the updated state and a scalar
                absolute error estimate.
        """
        # single step with dt
        k1 = self.single_step(state_data, t, dt)

        # double step with half the time step
        k2a = self.single_step(state_data, t, 0.5 * dt)
        k2 = self.single_step(k2a, t + 0.5 * dt, 0.5 * dt)

        # calculate maximal error
        error = torch.max(torch.abs(k1 - k2))

        return k2, error


class TorchEulerStepper(TorchStepper):
    """Explicit classical Euler stepper using PyTorch"""

    def __init__(self, solver: EulerSolver, state: TField):
        """Initialize the explicit Euler single-step module.

        Args:
            solver (:class:`~pde.solvers.base.SolverBase`):
                The solver instance, which determines how the stepper is constructed
            state (:class:`~pde.fields.base.FieldBase`):
                Example field from which grid and other information is read
        """
        assert isinstance(solver.backend, TorchBackend)
        super().__init__(dtype=solver.backend.get_numpy_dtype(state.dtype))
        self.rhs = solver.backend.make_pde_rhs(solver.pde, state)

    def single_step(self, state_data: Tensor, t: Tensor, dt: Tensor) -> Tensor:
        """Basic implementation of Euler scheme."""
        return state_data + dt * self.rhs(state_data, t)


class TorchRungeKuttaStepper(TorchStepper):
    """Explicit classical fourth-order Runge-Kutta stepper using PyTorch"""

    def __init__(self, solver: RungeKuttaSolver, state: TField):
        """Initialize the explicit Runge-Kutta single-step module."""
        assert isinstance(solver.backend, TorchBackend)

        if solver.pde.is_sde:
            msg = "Deterministic Runge-Kutta does not support stochastic equations"
            raise RuntimeError(msg)

        super().__init__(dtype=solver.backend.get_numpy_dtype(state.dtype))
        self.rhs = solver.backend.make_pde_rhs(solver.pde, state)

    def single_step(
        self,
        state_data: Tensor,
        t: Tensor,
        dt: Tensor,
    ) -> Tensor:
        """Perform one explicit fourth-order Runge-Kutta step."""
        half_dt = 0.5 * dt

        k1 = dt * self.rhs(state_data, t)
        k2 = dt * self.rhs(state_data + 0.5 * k1, t + half_dt)
        k3 = dt * self.rhs(state_data + 0.5 * k2, t + half_dt)
        k4 = dt * self.rhs(state_data + k3, t + dt)

        return state_data + (k1 + 2 * k2 + 2 * k3 + k4) / 6


class TorchCrankNicolsonStepper(TorchStepper):
    """Crank-Nicolson stepper using PyTorch dynamic control flow."""

    def __init__(self, solver: CrankNicolsonSolver, state: TField):
        """Initialize the Crank-Nicolson single-step module.

        Args:
            solver:
                The Crank-Nicolson solver defining the numerical parameters.
            state:
                Example field used to determine the data type and construct the PDE
                right-hand side.
        """
        assert isinstance(solver.backend, TorchBackend)

        if solver.pde.is_sde:
            msg = "Deterministic Crank-Nicolson does not support stochastic equations"
            raise RuntimeError(msg)

        super().__init__(dtype=solver.backend.get_numpy_dtype(state.dtype))

        self.rhs = solver.backend.make_pde_rhs(solver.pde, state)
        self.maxiter = int(solver.maxiter)
        self.maxerror2 = float(solver.maxerror**2)
        self.explicit_fraction = float(solver.explicit_fraction)

    def single_step(self, state_data: Tensor, t: Tensor, dt: Tensor) -> Tensor:
        """Perform one Crank-Nicolson step.

        The fixed-point iteration stops as soon as the update norm is below
        ``maxerror2`` or when ``maxiter`` iterations have been performed.

        This method uses ``torch.while_loop`` and is therefore suitable for use with
        ``torch.compile``. No additional RHS evaluations are made after convergence.
        """
        # Keep time values as tensors. In particular, this avoids recompiling
        # the RHS merely because `t` changes from one solver step to the next.
        scalar_dtype = state_data.real.dtype

        alpha = self.explicit_fraction
        maxiter = self.maxiter
        maxerror2 = self.maxerror2
        size = state_data.numel()

        # Ensure the initial carried state has standard contiguous layout.
        state_initial = state_data.contiguous()

        # Retain a distinct immutable-in-practice reference state. The clone
        # also avoids aliasing state_t and state_cur in torch.while_loop.
        state_t = state_data.clone()
        rate_t = self.rhs(state_t, t).contiguous()

        # torch.linalg.vector_norm returns a real scalar, including for
        # complex-valued state data.
        err0 = torch.full((), np.inf, dtype=scalar_dtype, device=state_data.device)
        n0 = torch.zeros((), dtype=torch.int64, device=state_data.device)

        # state_t, rate_t, t_tensor, and dt_tensor are included in the loop
        # carry so the loop body depends only on its explicit tensor inputs.
        initial_carry = (n0, state_initial, err0)

        def condition(n: Tensor, state_cur: Tensor, err: Tensor) -> Tensor:
            """Continue while not converged and below the iteration limit."""
            del state_cur

            return torch.logical_and(n < maxiter, err >= maxerror2)

        def body(
            n: Tensor, state_cur: Tensor, err: Tensor
        ) -> tuple[Tensor, Tensor, Tensor]:
            """Perform one fixed-point iteration."""
            del err

            rate_cur = self.rhs(state_cur, t + dt).contiguous()
            state_cn = state_t + 0.5 * dt * (rate_cur + rate_t)
            state_new = (alpha * state_cur + (1.0 - alpha) * state_cn).contiguous()

            error = torch.linalg.vector_norm(state_new - state_cur) / size

            return n + 1, state_new, error

        _n, state_final, _error = torch.while_loop(condition, body, initial_carry)

        return state_final  # type: ignore


class TorchImplicitEulerStepper(TorchStepper):
    """Backward Euler stepper with an optional explicit stochastic increment."""

    inv_cell: Tensor

    def __init__(self, solver: ImplicitSolver, state: TField):
        """Initialize the right-hand side and the fixed-point iteration."""
        backend = solver.backend
        assert isinstance(backend, TorchBackend)
        super().__init__(dtype=backend.get_numpy_dtype(state.dtype))

        self.solver = solver
        self.rhs = backend.make_pde_rhs(solver.pde, state)
        self.maxiter = int(solver.maxiter)
        self.maxerror2 = float(solver.maxerror**2)
        self.is_sde = solver.pde.is_sde
        if self.is_sde:
            assert isinstance(solver.pde, SDEBase)
            implementation = solver.pde._get_noise_implementation()
            if implementation != "variance":
                msg = f"Torch implicit does not support noise {implementation!r}."
                raise NotImplementedError(msg)
            self.noise_drift_factor = solver.pde._noise_drift_factor
            self.has_noise_drift_term = self.noise_drift_factor != 0
            self.noise_var = solver.pde.make_noise_variance(  # type: ignore
                state, backend=backend, ret_diff=self.has_noise_drift_term
            )
            self.gaussian_noise = backend.make_gaussian_noise(state, rng=solver.pde.rng)
            self.register_array("inv_cell", 1 / state.grid.cell_volumes)

        solver.info["function_evaluations"] = 0
        solver.info["stochastic"] = solver.pde.is_sde

    def single_step(self, state_data: Tensor, t: Tensor, dt: Tensor) -> Tensor:
        """Solve one implicit step and reject an unconverged result."""
        rate_t = self.rhs(state_data, t)
        reference = state_data
        if self.is_sde:
            if self.has_noise_drift_term:
                noise_var, noise_var_diff = self.noise_var(state_data, t)
            else:
                noise_var = self.noise_var(state_data, t)
            update = torch.sqrt(dt * noise_var * self.inv_cell) * self.gaussian_noise()

            # add a drift term if the interpretation is not Itô
            if self.has_noise_drift_term:
                update += (
                    0.5 * dt * self.noise_drift_factor * noise_var_diff * self.inv_cell
                )
            reference = state_data + update.to(state_data.dtype)
        estimate = (reference + dt * rate_t).contiguous()
        size = state_data.numel()
        n0 = torch.zeros((), dtype=torch.int64, device=state_data.device)
        err0 = torch.full(
            (), torch.inf, dtype=state_data.real.dtype, device=state_data.device
        )

        def condition(n: Tensor, estimate: Tensor, error: Tensor) -> Tensor:
            return (n < self.maxiter) & (error >= self.maxerror2)

        def body(
            n: Tensor, estimate: Tensor, error: Tensor
        ) -> tuple[Tensor, Tensor, Tensor]:
            updated = (reference + dt * self.rhs(estimate, t + dt)).contiguous()
            error = torch.linalg.vector_norm(updated - estimate) / size
            return n + 1, updated, error

        iterations, updated, error = torch.while_loop(
            condition, body, (n0, estimate, err0)
        )
        self.solver.info["function_evaluations"] += 1 + int(iterations)
        if not bool(error < self.maxerror2):
            if self.solver.pde.is_sde:
                msg = (
                    "Semi-implicit Euler-Maruyama step did not converge. "
                    "Try a smaller `dt`."
                )
            else:
                msg = "Implicit Euler step did not converge. Try a smaller `dt`."
            raise ConvergenceError(msg)
        return updated  # type: ignore


class TorchAdamsBashforthStepper(TorchStepper):
    """Explicit second-order Adams-Bashforth stepper.

    The first call initializes the required history automatically using an Euler
    extrapolation. Later calls are assumed to continue the same trajectory with the same
    fixed time step.
    """

    state_prev: Tensor
    history_initialized: Tensor

    def __init__(self, solver: AdamsBashforthSolver, state: TField):
        """Initialize the Adams-Bashforth stepper."""
        assert isinstance(solver.backend, TorchBackend)

        if solver.pde.is_sde:
            msg = "Deterministic Adams-Bashforth does not support stochastic equations"
            raise RuntimeError(msg)

        super().__init__(dtype=solver.backend.get_numpy_dtype(state.dtype))

        self.rhs = solver.backend.make_pde_rhs(solver.pde, state)

        # Previous accepted state u_{n-1}. Its initial contents do not matter:
        # it is selected only once `history_initialized` is true.
        self.register_array("state_prev", np.empty_like(state.data))

        # This buffer follows the module when .to(device) or .to(dtype) is
        # called. It must be a tensor, rather than a Python bool, because the
        # stepper can be called repeatedly inside torch.compile code.
        self.register_buffer(
            "history_initialized",
            torch.tensor(False, dtype=torch.bool),
            persistent=False,
        )

    def reset_history(self) -> None:
        """Reset the multistep history before starting a new trajectory."""
        self.history_initialized.zero_()

    def single_step(self, state_data: Tensor, t: Tensor, dt: Tensor) -> Tensor:
        """Perform one second-order Adams-Bashforth step.

        The first invocation initializes the virtual previous state as
        ``state_prev = state_data - dt * rhs(state_data, t)``.

        All later invocations use the state stored after the preceding step.
        """
        # This RHS is required in all cases.
        rhs_cur = self.rhs(state_data, t)

        # On the first step, estimate the state at t - dt. On subsequent
        # steps, this value is ignored in favor of the stored history.
        state_prev_initial = state_data - dt * rhs_cur

        # `where` works with a scalar Boolean tensor and broadcasts it over
        # the state. Unlike `if self.history_initialized`, this is compatible
        # with torch.compile.
        state_prev = torch.where(
            self.history_initialized,
            self.state_prev,
            state_prev_initial,
        )

        rhs_prev = self.rhs(state_prev, t - dt)

        state_new = state_data + dt * (1.5 * rhs_cur - 0.5 * rhs_prev)

        # Store u_n for the next invocation. Do this after all computations
        # using the old history have completed.
        self.state_prev.copy_(state_data)
        self.history_initialized.fill_(True)

        return state_new


class TorchEulerMaruyamaStepper(TorchEulerStepper):
    """Euler-Maruyama stepper implemented in PyTorch"""

    def __init__(self, solver: EulerSolver, state: TField):
        """Initialize the Euler-Maruyama single-step module."""
        super().__init__(solver, state)
        assert isinstance(solver.pde, SDEBase)
        implementation = solver.pde._get_noise_implementation()
        if implementation != "variance":
            msg = f"Torch Euler solver does not support noise {implementation!r}."
            raise NotImplementedError(msg)
        self.noise_drift_factor = solver.pde._noise_drift_factor
        self.has_noise_drift_term = self.noise_drift_factor != 0
        # store function calculating the noise variance
        self.noise_var = solver.pde.make_noise_variance(  # type: ignore
            state, backend=solver.backend, ret_diff=self.has_noise_drift_term
        )
        # store function calculating gaussian white noise
        self.gaussian_noise = solver.backend.make_gaussian_noise(
            state, rng=solver.pde.rng
        )
        # store the inverse cell volumes to scale the noise variance
        self.register_array("inv_cell", 1 / state.grid.cell_volumes)

    def single_step(self, state_data: Tensor, t: Tensor, dt: Tensor) -> Tensor:
        """Basic implementation of Euler-Maruyama scheme."""
        # evaluate deterministic part and variance without modifying field, yet
        evolution_rate = self.rhs(state_data, t)
        if self.has_noise_drift_term:
            noise_var, noise_var_diff = self.noise_var(state_data, t)
        else:
            noise_var = self.noise_var(state_data, t)

        # change the state
        scale = torch.sqrt(dt * noise_var * self.inv_cell)
        state_data = state_data + dt * evolution_rate + scale * self.gaussian_noise()

        # add a drift term if the interpretation is not Itô
        if self.has_noise_drift_term:
            state_data += (
                0.5 * dt * self.noise_drift_factor * noise_var_diff * self.inv_cell
            )

        return state_data


class TorchEulerMilsteinStepper(TorchEulerStepper):
    """Euler-Milstein stepper implemented in PyTorch"""

    def __init__(self, solver: MilsteinSolver, state: TField):
        """Initialize the Euler-Milstein single-step module."""
        super().__init__(solver, state)
        assert isinstance(solver.pde, SDEBase)
        implementation = solver.pde._get_noise_implementation()
        if implementation != "variance":
            msg = f"Torch Milstein solver does not support noise {implementation!r}."
            raise NotImplementedError(msg)
        self.noise_drift_factor = solver.pde._noise_drift_factor
        # store function calculating the noise variance
        self.noise_var = solver.pde.make_noise_variance(
            state, backend=solver.backend, ret_diff=True
        )
        # store function calculating gaussian white noise
        self.gaussian_noise = solver.backend.make_gaussian_noise(
            state, rng=solver.pde.rng
        )
        # store the inverse cell volumes to scale the noise variance
        self.register_array("inv_cell", 1 / state.grid.cell_volumes)

    def single_step(self, state_data: Tensor, t: Tensor, dt: Tensor) -> Tensor:
        """Basic implementation of Euler-Milstein scheme."""
        # evaluate deterministic part and variance without modifying field, yet
        evolution_rate = self.rhs(state_data, t)
        noise_var, noise_var_diff = self.noise_var(state_data, t)  # type: ignore[arg-type]

        # change the state
        dW = torch.sqrt(dt) * self.gaussian_noise()
        return (  # type: ignore
            state_data
            + dt * evolution_rate
            + 0.5 * dt * self.noise_drift_factor * noise_var_diff * self.inv_cell
            + torch.sqrt(noise_var * self.inv_cell) * dW
            + 0.25 * noise_var_diff * self.inv_cell * (dW**2 - dt)
        )


class TorchFixedSolver(TorchOperatorBase):
    """Solver that calls a stepper with fixed time steps implemented in PyTorch"""

    def __init__(
        self,
        stepper: TorchStepper,
        dt: float,
        post_step_hook: StepperHook | None,
        post_step_data: Any,
        dtype: DTypeLike,
    ):
        """Initialize a fixed-step time integrator.

        Args:
            stepper (:class:`TorchStepper`):
                Compiled single-step module performing individual updates.
            dt (float):
                Constant time-step size.
            post_step_hook (callable):
                Optional hook applied after each accepted step.
            post_step_data (Any):
                Mutable data passed to the post-step hook.
            dtype:
                The data type of the field using the numpy convention
        """
        super().__init__(dtype=dtype)
        self.stepper = stepper
        self.dt = torch.tensor(dt)
        self.post_step_hook = post_step_hook
        if post_step_hook is not None:
            self.register_array("post_step_data", post_step_data)

    def forward(self, state_data: Tensor, t_start: float, steps: int) -> Tensor:
        """Advance the state for a fixed number of steps.

        Args:
            state_data (:class:`Tensor`):
                The initial state.
            t_start (float):
                The initial time.
            steps (int):
                Number of integration steps to perform.

        Returns:
            :class:`Tensor`:
                The updated state.
        """
        # we need to wrap time in a tensor to prevent re-compilation of RHS
        t_start_device = torch.tensor(t_start, device=state_data.device)

        for i in range(steps):
            t = t_start_device + i * self.dt  # get current time
            # perform single time step
            state_data = self.stepper.single_step(state_data, t, self.dt)
            if self.post_step_hook is not None:  # apply to post-step hook
                state_data, self.post_step_data[...] = self.post_step_hook(  # type: ignore
                    state_data, t.item(), self.post_step_data
                )
        return state_data


def _make_fixed_stepper(solver: SolverBase, state: TField) -> TorchInnerStepperType:
    """Return a backend-level stepping function for fixed time stepping.

    Args:
        solver (:class:`~pde.solvers.base.SolverBase`):
            The solver instance, which determines how the stepper is constructed
        state (:class:`~pde.fields.base.FieldBase`):
            Example field from which grid and other information is read

    Returns:
        callable:
            Function advancing a torch state from ``t_start`` to ``t_end``.
    """
    assert isinstance(solver.backend, TorchBackend)

    dt = float(solver.info["dt"])
    # create subfunctions
    solver.backend.make_pde_rhs(solver.pde, state)
    post_step_hook = _make_post_step_hook(solver, state, backend=solver.backend)

    # get compiled version of a single step
    if isinstance(solver, MilsteinSolver) and solver.pde.is_sde:
        stepper: TorchStepper = TorchEulerMilsteinStepper(solver, state)
    elif isinstance(solver, AdamsBashforthSolver):
        stepper = TorchAdamsBashforthStepper(solver, state)
    elif isinstance(solver, CrankNicolsonSolver):
        stepper = TorchCrankNicolsonStepper(solver, state)
    elif isinstance(solver, ImplicitSolver):
        stepper = TorchImplicitEulerStepper(solver, state)
    elif isinstance(solver, EulerSolver):
        if solver.pde.is_sde:
            stepper = TorchEulerMaruyamaStepper(solver, state)
        else:
            stepper = TorchEulerStepper(solver, state)
    elif isinstance(solver, RungeKuttaSolver):
        stepper = TorchRungeKuttaStepper(solver, state)
    else:
        msg = f"Torch backend does not support {solver}"
        raise NotImplementedError(msg)
    stepper = solver.backend.compile_function(stepper, to_device=True)

    # define the executable fixed-step integrator module
    inner_solver = TorchFixedSolver(
        stepper,
        dt,
        post_step_hook=post_step_hook,
        post_step_data=solver.info["post_step_data"],
        dtype=solver.backend.get_numpy_dtype(state.data.dtype),
    ).to(solver.backend.device)

    def fixed_stepper(
        state_data: Tensor, t_start: float, t_end: float
    ) -> tuple[Tensor, float]:
        """Advance `state` from `t_start` to `t_end` using fixed steps."""
        # calculate number of steps that lead to an end time closest to t_end
        steps = max(1, round((t_end - t_start) / dt))
        # execute the fixed-step integrator module
        state_data = inner_solver(state_data, t_start, steps)
        solver.info["steps"] += steps
        if post_step_hook is not None:
            solver.info["post_step_data"] = inner_solver.post_step_data.cpu()
        return state_data, t_start + dt * steps

    return fixed_stepper


class TorchAdaptiveSolverBase(TorchOperatorBase):
    """Base module for adaptive time steppers."""

    atol = 1e-6
    dt: Tensor
    post_step_data: Tensor

    def __init__(
        self,
        dt_init: Tensor,
        post_step_hook: StepperHook | None,
        post_step_data: Any,
        *,
        tolerance: float,
        dt_min: float,
        dt_max: float,
        dtype: DTypeLike,
    ):
        """Initialize an adaptive time stepper

        Args:
            dt_init (:class:`Tensor`):
                Initial time-step size.
            post_step_hook (callable):
                Optional hook applied after each accepted step.
            post_step_data (Any):
                Mutable data passed to the post-step hook.
            tolerance (float):
                Target error tolerance for adaptive stepping.
            dt_min (float):
                Minimum allowed time-step size.
            dt_max (float):
                Maximum allowed time-step size.
            dtype:
                The data type of the field using the numpy convention
        """
        super().__init__(dtype=dtype)
        self.register_array("dt", dt_init)
        self.post_step_hook = post_step_hook
        if post_step_hook is not None:
            self.register_array("post_step_data", post_step_data)

        self.dt_min = dt_min
        self.dt_max = dt_max
        self.tolerance = tolerance
        self.steps = 0
        self.dt_stats = OnlineStatistics()

        self._dt_min_nan_err = f"Encountered NaN even though dt < {dt_min}"
        self._dt_min_err = f"Time step below {dt_min}"

    def adjust_dt(self, dt: Tensor, error_rel: Tensor) -> Tensor:
        """Adjust the next time-step size.

        The goal is to keep the relative error `error_rel` close to 1.

        Args:
            dt (:class:`Tensor`):
                Current time step
            error_rel (:class:`Tensor`):
                Current (normalized) error estimate

        Returns:
            :class:`Tensor`: Time step of the next iteration
        """
        # adjust the time step
        if error_rel < 0.00057665:
            # error was very small => maximal increase in dt
            # The constant on the right hand side of the comparison is chosen to
            # agree with the equation for adjusting dt below
            dt *= 4.0
        elif torch.isnan(error_rel):
            # state contained NaN => decrease time step strongly
            dt *= 0.25
        else:
            # otherwise, adjust time step according to error
            dt_factor = 0.9 * error_rel.item() ** -0.2
            dt *= max(dt_factor, 0.1)  # torch.clamp(dt_factor, 0.1, 10)

        # limit time step to permissible bracket
        if dt > self.dt_max:
            dt[...] = self.dt_max
        elif dt < self.dt_min:
            if torch.isnan(error_rel):
                raise RuntimeError(self._dt_min_nan_err)
            raise RuntimeError(self._dt_min_err)

        return dt

    def forward(
        self, state_data: Tensor, t_start: Tensor, t_end: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Advance the state from ``t_start`` to ``t_end`` adaptively.

        Args:
            state_data (:class:`Tensor`):
                The initial state.
            t_start (:class:`Tensor`):
                The initial time.
            t_end (:class:`Tensor`):
                The final time.

        Returns:
            tuple:
                A tuple ``(state, t)`` containing the final state and the reached final
                time.
        """
        raise NotImplementedError


class TorchAdaptiveEulerSolver(TorchAdaptiveSolverBase):
    """Adaptive time stepper for the explicit Euler scheme."""

    def __init__(
        self,
        rhs: TorchRHSType,
        dt_init: Tensor,
        post_step_hook: StepperHook | None,
        post_step_data: Any,
        *,
        tolerance: float,
        dt_min: float,
        dt_max: float,
        dtype: DTypeLike,
    ):
        """Initialize an adaptive Euler stepper.

        Args:
            rhs (callable):
                Function evaluating the deterministic time derivative.
            dt_init (:class:`Tensor`):
                Initial time-step size.
            post_step_hook (callable):
                Optional hook applied after each accepted step.
            post_step_data (Any):
                Mutable data passed to the post-step hook.
            tolerance (float):
                Target error tolerance for adaptive stepping.
            dt_min (float):
                Minimum allowed time-step size.
            dt_max (float):
                Maximum allowed time-step size.
            dtype:
                The data type of the field using the numpy convention
        """
        super().__init__(
            dt_init,
            post_step_hook,
            post_step_data,
            tolerance=tolerance,
            dt_min=dt_min,
            dt_max=dt_max,
            dtype=dtype,
        )
        self.rhs = rhs

    def _eval_rhs(self, state_data: Tensor, t: Tensor) -> Tensor:
        """Evaluate the right-hand side with time on the correct device."""
        return self.rhs(state_data, t)

    def forward(
        self, state_data: Tensor, t_start: Tensor, t_end: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Advance the state from ``t_start`` to ``t_end`` adaptively."""
        dt_step = self.dt

        state_cur = state_data
        rate = self._eval_rhs(state_cur, t_start)

        t = t_start
        while True:
            # use a smaller (but not too small) time step if close to t_end
            if self.dt < self.dt_min:
                dt_step[...] = self.dt_min
            elif self.dt > t_end - t + self.atol:
                dt_step[...] = t_end - t + self.atol
            else:
                dt_step[...] = self.dt

            # do single step with dt
            step_large = state_cur + dt_step * rate
            # do double step with half the time step
            step_small = state_cur + 0.5 * dt_step * rate

            try:
                # calculate rate at the midpoint of the double step
                rate_midpoint = self._eval_rhs(step_small, t + 0.5 * dt_step)
            except Exception:
                # an exception likely signals that rate could not be calculated
                error_rel = torch.tensor(float("nan"), device=state_cur.device)
            else:
                # advance to end of double step
                step_small = step_small + 0.5 * dt_step * rate_midpoint

                # calculate maximal error
                error = torch.max(torch.abs(step_large - step_small))
                error_rel = error / self.tolerance

            if error_rel <= 1:
                try:
                    # calculate the rate at the putative new step
                    rate = self._eval_rhs(step_small, t + dt_step)
                except Exception:
                    # calculating the rate failed => retry with smaller dt
                    error_rel = torch.tensor(float("nan"), device=state_cur.device)
                else:
                    self.steps += 1
                    t = t + dt_step

                    if self.post_step_hook is not None:
                        state_cur, self.post_step_data[...] = self.post_step_hook(
                            step_small, t.item(), self.post_step_data
                        )
                    else:
                        state_cur = step_small

                    self.dt_stats.add(dt_step.item())

            if t < t_end:
                self.dt = self.adjust_dt(dt_step, error_rel)
            else:
                break

        return state_cur, t


class TorchAdaptiveRungeKuttaSolver(TorchAdaptiveSolverBase):
    """Adaptive Runge-Kutta-Fehlberg 4(5) time stepper."""

    def __init__(
        self,
        rhs: TorchRHSType,
        dt_init: Tensor,
        post_step_hook: StepperHook | None,
        post_step_data: Any,
        *,
        tolerance: float,
        dt_min: float,
        dt_max: float,
        dtype: DTypeLike,
    ):
        """Initialize the adaptive Runge-Kutta-Fehlberg stepper."""
        super().__init__(
            dt_init,
            post_step_hook,
            post_step_data,
            tolerance=tolerance,
            dt_min=dt_min,
            dt_max=dt_max,
            dtype=dtype,
        )
        self.rhs = rhs

    def _eval_rhs(self, state_data: Tensor, t: Tensor) -> Tensor:
        """Evaluate the right-hand side."""
        return self.rhs(state_data, t)

    def _single_step_error_estimate(
        self,
        state_data: Tensor,
        t: Tensor,
        dt: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Perform one RKF4(5) trial step and estimate its local error.

        Returns:
            A tuple ``(state_new, error)`` containing the fourth-order
            state estimate and the maximum absolute local error.
        """
        # Fehlberg tableau: RK4(5), formula 2, Table III.
        k1 = dt * self._eval_rhs(state_data, t)

        s2 = 1 / 4 * k1
        t2 = t + 1 / 4 * dt
        k2 = dt * self._eval_rhs(state_data + s2, t2)

        s3 = 3 / 32 * k1 + 9 / 32 * k2
        t3 = t + 3 / 8 * dt
        k3 = dt * self._eval_rhs(state_data + s3, t3)

        s4 = 1932 / 2197 * k1 - 7200 / 2197 * k2 + 7296 / 2197 * k3
        t4 = t + 12 / 13 * dt
        k4 = dt * self._eval_rhs(state_data + s4, t4)

        s5 = 439 / 216 * k1 - 8 * k2 + 3680 / 513 * k3 - 845 / 4104 * k4
        t5 = t + dt
        k5 = dt * self._eval_rhs(state_data + s5, t5)

        s6 = -8 / 27 * k1 + 2 * k2 - 3544 / 2565 * k3 + 1859 / 4104 * k4 - 11 / 40 * k5
        t6 = t + 1 / 2 * dt
        k6 = dt * self._eval_rhs(state_data + s6, t6)

        # Difference between the embedded fourth- and fifth-order estimates.
        error_local = (
            1 / 360 * k1
            - 128 / 4275 * k3
            - 2197 / 75240 * k4
            + 1 / 50 * k5
            + 2 / 55 * k6
        )
        error = torch.amax(torch.abs(error_local))

        # Fourth-order Fehlberg solution.
        s_final = 25 / 216 * k1 + 1408 / 2565 * k3 + 2197 / 4104 * k4 - 1 / 5 * k5
        state_new = state_data + s_final

        return state_new, error

    def forward(
        self,
        state_data: Tensor,
        t_start: Tensor,
        t_end: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Advance the state from ``t_start`` to ``t_end`` adaptively."""
        state_cur = state_data
        t = t_start

        # Keep a separate tensor since dt_step may be temporarily shortened
        # near t_end.
        dt_step = self.dt.clone()

        scalar_dtype = state_data.real.dtype

        while True:
            # Do not step beyond t_end. The `atol` offset avoids a very small
            # final step caused by floating-point roundoff.
            if self.dt < self.dt_min:
                dt_step[...] = self.dt_min
            elif self.dt > t_end - t + self.atol:
                dt_step[...] = t_end - t + self.atol
            else:
                dt_step[...] = self.dt

            try:
                state_new, error = self._single_step_error_estimate(
                    state_cur,
                    t,
                    dt_step,
                )
            except Exception:
                # A failure of rhs evaluation is interpreted as an invalid
                # trial step. `adjust_dt` will decrease dt accordingly.
                error_rel = torch.full(
                    (),
                    float("nan"),
                    dtype=scalar_dtype,
                    device=state_cur.device,
                )
            else:
                error_rel = error / self.tolerance

            # Accept a trial step only if its estimated error is acceptable.
            if error_rel <= 1:
                self.steps += 1
                t = t + dt_step

                if self.post_step_hook is not None:
                    state_cur, self.post_step_data[...] = self.post_step_hook(
                        state_new,
                        t.item(),
                        self.post_step_data,
                    )
                else:
                    state_cur = state_new

                self.dt_stats.add(dt_step.item())

            if t < t_end:
                self.dt = self.adjust_dt(dt_step, error_rel)
            else:
                break

        return state_cur, t


class TorchAdaptiveGeneralSolver(TorchAdaptiveSolverBase):
    """General adaptive time integrator."""

    def __init__(
        self,
        stepper: TorchStepper,
        dt_init: Tensor,
        post_step_hook: StepperHook | None,
        post_step_data: Any,
        *,
        tolerance: float,
        dt_min: float,
        dt_max: float,
        dtype: DTypeLike,
    ):
        """Initialize an adaptive time integrator.

        Args:
            stepper (:class:`TorchStepper`):
                Compiled single-step module performing individual updates.
            dt_init (:class:`Tensor`):
                Initial time-step size.
            post_step_hook (callable):
                Optional hook applied after each accepted step.
            post_step_data (Any):
                Mutable data passed to the post-step hook.
            tolerance (float):
                Target error tolerance for adaptive stepping.
            dt_min (float):
                Minimum allowed time-step size.
            dt_max (float):
                Maximum allowed time-step size.
            dtype:
                The data type of the field using the numpy convention
        """
        super().__init__(
            dt_init,
            post_step_hook,
            post_step_data,
            tolerance=tolerance,
            dt_min=dt_min,
            dt_max=dt_max,
            dtype=dtype,
        )
        self.stepper = stepper

    def forward(
        self, state_data: Tensor, t_start: Tensor, t_end: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Advance the state from ``t_start`` to ``t_end`` adaptively.

        Args:
            state_data (:class:`Tensor`):
                The initial state.
            t_start (:class:`Tensor`):
                The initial time.
            t_end (:class:`Tensor`):
                The final time.

        Returns:
            tuple:
                A tuple ``(state, t)`` containing the final state and the reached
                final time.
        """
        dt_step = self.dt

        t = t_start
        while True:
            # use a smaller (but not too small) time step if close to t_end
            if self.dt < self.dt_min:
                dt_step[...] = self.dt_min
            elif self.dt > t_end - t + self.atol:
                dt_step[...] = t_end - t + self.atol
            else:
                dt_step[...] = self.dt

            # try two different step sizes to estimate errors
            new_state, error = self.stepper.single_step_error_estimate(
                state_data, t, dt_step
            )

            error_rel = error / self.tolerance  # normalize error to given tolerance

            # do the step if the error is sufficiently small
            if error_rel <= 1:
                self.steps += 1
                t = t + dt_step

                if self.post_step_hook is not None:  # apply to post-step hook
                    state_data, self.post_step_data[...] = self.post_step_hook(
                        new_state, t.item(), self.post_step_data
                    )
                else:
                    state_data = new_state  # simply set new state to current state

                self.dt_stats.add(dt_step.item())

            if t < t_end:
                # adjust the time step and continue (happens in every MPI process)
                self.dt[...] = self.adjust_dt(dt_step, error_rel)
            else:
                break  # return to the controller

        return state_data, t


def _make_adaptive_stepper_general(
    solver: AdaptiveSolverBase, state: TField
) -> TorchInnerStepperType:
    """Return a backend-level stepping function for adaptive time stepping.

    Args:
        solver (:class:`~pde.solvers.base.AdaptiveSolverBase`):
            The solver instance, which determines how the stepper is constructed
        state (:class:`~pde.fields.base.FieldBase`):
            Example field from which grid and other information is read

    Returns:
        Function that can be called to advance the `state` from time `t_start` to
        time `t_end`. The function call signature is `(state: Tensor,
        t_start: float, t_end: float)`
    """
    assert isinstance(solver.backend, TorchBackend)

    if solver.pde.is_sde:
        msg = "Adaptive stepping does not support stochastic equations"
        raise RuntimeError(msg)

    # create subfunctions
    rhs = solver.backend.make_pde_rhs(solver.pde, state)
    rhs = solver.backend.compile_function(rhs)
    post_step_hook = _make_post_step_hook(solver, state, backend=solver.backend)

    if isinstance(solver, EulerSolver):
        # define an optimized integrator for the Euler single-step module
        inner_solver: TorchAdaptiveSolverBase = TorchAdaptiveEulerSolver(
            rhs,
            dt_init=solver.backend.numpy_to_native(solver.info["dt"]),
            post_step_hook=post_step_hook,
            post_step_data=solver.info["post_step_data"],
            tolerance=float(solver.tolerance),
            dt_min=float(solver.dt_min),
            dt_max=float(solver.dt_max),
            dtype=solver.backend.get_numpy_dtype(state.data.dtype),
        )

    elif isinstance(solver, RungeKuttaSolver):
        # define an adaptive runge-kutta solver
        inner_solver = TorchAdaptiveRungeKuttaSolver(
            rhs,
            dt_init=solver.backend.numpy_to_native(solver.info["dt"]),
            post_step_hook=post_step_hook,
            post_step_data=solver.info["post_step_data"],
            tolerance=float(solver.tolerance),
            dt_min=float(solver.dt_min),
            dt_max=float(solver.dt_max),
            dtype=solver.backend.get_numpy_dtype(state.data.dtype),
        )

    else:
        # get a compiled single-step module
        msg = f"Solver {solver} is not supported by torch backend."
        raise NotImplementedError(msg)
        # stepper.to(solver.backend.device)

        # # define the adaptive integrator module
        # inner_solver = TorchAdaptiveGeneralSolver(
        #     stepper,
        #     dt_init=float(solver.info["dt"]),
        #     post_step_hook=post_step_hook,
        #     post_step_data=solver.info["post_step_data"],
        #     tolerance=float(solver.tolerance),
        #     dt_min=float(solver.dt_min),
        #     dt_max=float(solver.dt_max),
        # )
    inner_solver.to(solver.backend.device)

    # add extra information
    solver.info["dt_adaptive"] = solver.adaptive
    solver.info["dt_statistics"] = inner_solver.dt_stats

    def adaptive_stepper(
        state_data: Tensor, t_start: float, t_end: float
    ) -> tuple[Tensor, float]:
        """Advance `state` from `t_start` to `t_end` using adaptive steps."""
        # we need to wrap time in a tensor to prevent re-compilation of RHS
        t_start_device = solver.backend.numpy_to_native(t_start)
        t_end_device = solver.backend.numpy_to_native(t_end)

        state_data, t_final = inner_solver(state_data, t_start_device, t_end_device)
        # save some data for the solver
        solver.info["dt"] = inner_solver.dt
        solver.info["steps"] = inner_solver.steps
        if post_step_hook is not None:
            solver.info["post_step_data"] = inner_solver.post_step_data.cpu()
        return state_data, t_final.item()

    return adaptive_stepper


def make_inner_stepper(solver: SolverBase, state: TField) -> TorchInnerStepperType:
    """Return the backend-level stepping function for the torch backend.

    Args:
        solver (:class:`~pde.solvers.base.SolverBase`):
            The solver instance, which determines how the stepper is constructed
        state (:class:`~pde.fields.base.FieldBase`):
            Example field from which grid and other information is read

    Returns:
        callable:
            Function that can be called to advance the state from ``t_start`` to
            ``t_end``.
    """
    # get the backend-level stepping function
    if isinstance(solver, AdaptiveSolverBase) and solver.adaptive:
        return _make_adaptive_stepper_general(solver, state)

    # dealing with a solver configured for fixed time stepping
    return _make_fixed_stepper(solver, state)
