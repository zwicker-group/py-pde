"""Defines a Crank-Nicolson solver.

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..tools.misc import get_array_namespace
from .base import ConvergenceError, SolverBase

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..backends.base import BackendBase
    from ..pdes.base import PDEBase
    from ..tools.typing import TField, TNativeArray


class CrankNicolsonSolver(SolverBase):
    """Crank-Nicolson solver."""

    name = "crank-nicolson"
    supported_modes = {"fixed"}

    def __init__(
        self,
        pde: PDEBase,
        *,
        maxiter: int = 100,
        maxerror: float = 1e-4,
        explicit_fraction: float = 0,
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
            explicit_fraction (float):
                Fraction of explicit time stepping (0 for fully implicit)
            backend (str):
                The backend used for numerical operations
        """
        super().__init__(pde, backend=backend)
        self.maxiter = maxiter
        self.maxerror = maxerror
        self.explicit_fraction = explicit_fraction

    def _make_single_step_fixed_dt(
        self, state: TField, dt: float
    ) -> Callable[[TNativeArray, float], TNativeArray]:
        """Return a function performing one Crank–Nicolson step.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted
            dt (float):
                Time step of the implicit step.
        """
        if self.pde.is_sde:
            msg = "Deterministic Crank-Nicolson does not support stochastic equations"
            raise RuntimeError(msg)

        self.info["function_evaluations"] = 0
        self.info["stochastic"] = False

        rhs = self.backend.make_pde_rhs(self.pde, state)
        maxiter = int(self.maxiter)
        maxerror2 = self.maxerror**2
        # convert values to dtype of state data
        real_type = state.data.real.dtype.type
        α1 = real_type(self.explicit_fraction)
        α2 = real_type(1 - self.explicit_fraction)
        dt = real_type(dt)
        half_dt = real_type(0.5 * dt)

        # handle deterministic version of the pde
        def crank_nicolson_step(state_data: TNativeArray, t: float) -> TNativeArray:
            """Compilable inner loop for speed."""
            # support any backend following Python Array API
            nx = get_array_namespace(state_data)
            nfev = 0  # count function evaluations

            # keep values at the current time t point used in iteration
            state_t = state_data
            rate_t = rhs(state_t, t)
            state_cur: TNativeArray = state_data

            # fixed point iteration for improving state after dt
            for n in range(maxiter):
                state_prev = state_cur  # keep previous state to judge convergence

                # new state is weighted average of explicit and Crank-Nicolson steps
                state_cn = state_t + half_dt * (rhs(state_cur, t + dt) + rate_t)
                state_cur = α1 * state_cur + α2 * state_cn

                # calculate mean squared error
                diff = state_cur - state_prev
                err = nx.linalg.norm(diff) / state_data.size

                if err < maxerror2:
                    # fix point iteration converged; this breaks the control flow and
                    # will thus not work for some backends, which then need to
                    # implement their own specific implementation.
                    break
            else:
                msg = "Crank-Nicolson step did not converge. Try a smaller `dt`."
                raise ConvergenceError(msg)
            nfev += n + 2
            return state_cur  # type: ignore

        return crank_nicolson_step
