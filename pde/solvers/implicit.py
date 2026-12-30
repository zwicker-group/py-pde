"""Defines an implicit Euler solver.

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..tools.misc import get_array_namespace
from .base import ConvergenceError, SolverBase
from .euler import _DUMMY_FUNCTION, _DUMMY_FUNCTION_2ARGS

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..backends.base import BackendBase
    from ..pdes.base import PDEBase
    from ..tools.typing import TField, TNativeArray


class ImplicitSolver(SolverBase):
    """Implicit (backward) Euler PDE solver."""

    name = "implicit"

    def __init__(
        self,
        pde: PDEBase,
        *,
        maxiter: int = 100,
        maxerror: float = 1e-4,
        backend: str | BackendBase = "auto",
    ):
        """
        Args:
            pde (:class:`~pde.pdes.base.PDEBase`):
                The partial differential equation that should be solved
            maxiter (int):
                Maximum number of iterations for the implicit solver
            maxerror (float):
                Maximum error tolerance for the implicit solver
            backend (str):
                The backend used for numerical operations
        """
        super().__init__(pde, backend=backend)
        self.maxiter = maxiter
        self.maxerror = maxerror

    def _make_single_step_fixed_dt_deterministic(
        self, state: TField, dt: float
    ) -> Callable[[TNativeArray, float], TNativeArray]:
        """Return a function doing a deterministic step with an implicit Euler scheme.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted
            dt (float):
                Time step of the implicit step
        """
        if self.pde.is_sde:
            msg = "Deterministic implicit Euler does not support stochastic equations"
            raise RuntimeError(msg)

        self.info["function_evaluations"] = 0
        self.info["stochastic"] = False

        rhs = self.backend.make_pde_rhs(self.pde, state)
        maxiter = int(self.maxiter)
        maxerror2 = self.maxerror**2
        real_type = state.data.real.dtype.type
        dt = real_type(dt)  # convert to dtype of state data

        # handle deterministic version of the pde
        def implicit_step(state_data: TNativeArray, t: float) -> TNativeArray:
            """Compiled inner loop for speed."""
            # support any backend following Python Array API
            nx = get_array_namespace(state_data)

            nfev = 0  # count function evaluations

            # save state at current time point t for stepping
            state_t = state_data

            # estimate state at next time point
            state_data = state_t + dt * rhs(state_data, t)
            state_prev = nx.empty_like(state_data)

            # fixed point iteration for improving state after dt
            for n in range(maxiter):
                state_prev = state_data  # keep previous state to judge convergence
                # another iteration to improve estimate
                state_data = state_t + dt * rhs(state_data, t + dt)

                # calculate mean squared error to judge convergence
                diff = state_data - state_prev
                err = nx.linalg.norm(diff) / state_data.size

                if err < maxerror2:
                    # fix point iteration converged
                    break
            else:
                msg = "Implicit Euler step did not converge. Try a smaller `dt`."
                raise ConvergenceError(msg)
            nfev += n + 1
            return state_data

        self._logger.info("Initialize implicit Euler single-step update with dt=%g", dt)
        return implicit_step

    def _make_single_step_fixed_dt_stochastic(
        self, state: TField, dt: float
    ) -> Callable[[TNativeArray, float], TNativeArray]:
        """Return a function doing a step for a SDE with an implicit Euler scheme.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted
            dt (float):
                Time step of the implicit step
        """
        if self.pde.use_noise_realization:
            msg = "Implicit stepper cannot handle `make_noise_realization` interface"
            raise NotImplementedError(msg)

        self.info["function_evaluations"] = 0
        self.info["stochastic"] = True

        # get the function that calculates the noise
        rhs = self.backend.make_pde_rhs(self.pde, state)
        noise_drift_factor = self.pde._noise_drift_factor
        has_noise_drift_term = noise_drift_factor != 0
        if use_noise_variance := self.pde.use_noise_variance:
            noise_var = self.pde.make_noise_variance(  # type: ignore
                state, backend=self.backend, ret_diff=has_noise_drift_term
            )
            gaussian_noise = self.backend.make_gaussian_noise(state, rng=self.pde.rng)
        else:
            noise_var = _DUMMY_FUNCTION_2ARGS
            gaussian_noise = self.backend.compile_function(_DUMMY_FUNCTION)
        noise_var = self.backend.compile_function(noise_var)
        # noise variance scales with inverse cell volumes
        inv_cell = 1 / state.grid.cell_volumes

        maxiter = int(self.maxiter)
        maxerror2 = self.maxerror**2

        # handle deterministic version of the pde
        def implicit_step(state_data: TNativeArray, t: float) -> TNativeArray:
            """Compiled inner loop for speed."""
            nx = get_array_namespace(state_data)
            nfev = 0  # count function evaluations

            # save state at current time point t for stepping
            state_t = state_data
            state_prev = nx.empty_like(state_data)

            # evaluate deterministic part and variance without modifying field, yet
            evolution_rate = rhs(state_data, t)

            # add the noise to the reference state at the current time point and
            # adept the state at the next time point iterat ively below
            if use_noise_variance:
                # The variance or its derivative can be a view of state_data.
                # Compute both coefficients before the first in-place update.
                if has_noise_drift_term:
                    noise_var_field, noise_var_diff_field = noise_var(state_data, t)
                    noise_drift = (
                        0.5 * dt * noise_drift_factor * noise_var_diff_field * inv_cell
                    )
                else:
                    noise_var_field = noise_var(state_data, t)
                noise_scale = nx.sqrt(dt * noise_var_field * inv_cell)
                state_t += noise_scale * gaussian_noise()

                # add a drift term if the interpretation is not Itô
                if has_noise_drift_term:
                    state_t += noise_drift
            state_data = state_t + dt * evolution_rate  # estimated new state

            # fixed point iteration for improving state after dt
            for n in range(maxiter):
                state_prev = state_data  # keep previous state to judge convergence
                # another iteration to improve estimate
                state_data = state_t + dt * rhs(state_data, t + dt)

                # calculate mean squared error to judge convergence
                diff = state_data - state_prev
                err = nx.linalg.norm(diff) / state_data.size

                if err < maxerror2:
                    # fix point iteration converged
                    break
            else:
                msg = (
                    "Semi-implicit Euler-Maruyama step did not converge. "
                    "Try a smaller `dt`."
                )
                raise ConvergenceError(msg)
            nfev += n + 1
            return state_data

        self._logger.info(
            "Initialize semi-implicit Euler-Maruyama single-step update with dt=%g",
            dt,
        )
        return implicit_step

    def _make_single_step_fixed_dt(
        self, state: TField, dt: float
    ) -> Callable[[TNativeArray, float], TNativeArray]:
        """Return a function doing a single step with an implicit Euler scheme.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted
            dt (float):
                Time step of the implicit step
        """
        if self.pde.is_sde:
            return self._make_single_step_fixed_dt_stochastic(state, dt)
        return self._make_single_step_fixed_dt_deterministic(state, dt)
