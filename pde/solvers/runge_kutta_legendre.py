"""Defines a stabilized explicit solver using a Runge-Kutta-Legendre method.

.. autosummary::
   :nosignatures:

   RungeKuttaLegendreSolver

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..tools.misc import get_array_namespace
from .base import AdaptiveSolverBase

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..backends.base import BackendBase
    from ..pdes.base import PDEBase
    from ..tools.typing import TField, TNativeArray


class RungeKuttaLegendreSolver(AdaptiveSolverBase):
    r"""Stabilized explicit Runge-Kutta-Legendre PDE solver of second order.

    The method is explicit, but it allows large time steps for diffusive equations. A
    step with :math:`s` stages evaluates the right hand side :math:`s` times and is
    stable for

    .. math::
        \Delta t \le \frac{s^2 + s - 2}{4} \Delta t_\mathrm{Euler}

    where :math:`\Delta t_\mathrm{Euler}` is the largest stable time step of the
    explicit Euler method. The solver is thus useful when the time step is limited by
    stability and not by accuracy. It should not be used for equations that describe
    oscillations or waves, like the Schrödinger equation, since the larger steps are
    only stable for processes that decay.

    The method is known as RKL2 and described in `C. D. Meyer, D. S. Balsara, and T. D.
    Aslam, J. Comput. Phys. 257, 594 (2014)
    <https://doi.org/10.1016/j.jcp.2013.08.021>`_.
    """

    name = "runge-kutta-legendre"
    supported_modes = {"fixed", "adaptive"}

    def __init__(
        self,
        pde: PDEBase,
        *,
        stages: int = 9,
        backend: str | BackendBase = "auto",
        adaptive: bool = False,
        tolerance: float = 1e-4,
    ):
        """
        Args:
            pde (:class:`~pde.pdes.base.PDEBase`):
                The partial differential equation that should be solved
            stages (int):
                Number of stages in each step. It must be an odd number larger than 1.
                More stages allow larger time steps.
            backend (str):
                The backend used for numerical operations
            adaptive (bool):
                Whether to use adaptive time stepping
            tolerance (float):
                Error tolerance for adaptive time stepping
        """
        super().__init__(pde, backend=backend, adaptive=adaptive, tolerance=tolerance)
        if stages < 3 or stages % 2 != 1:
            msg = f"`stages` must be an odd number larger than 1, not {stages}"
            raise ValueError(msg)
        self.stages = int(stages)

    def _make_increment(
        self, state: TField
    ) -> Callable[[TNativeArray, float, float], tuple[TNativeArray, TNativeArray]]:
        """Make a function calculating how much the state changes in a single step.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted

        Returns:
            Function that returns the change of the state and the rate at the beginning
            of the step multiplied by `dt`. The function call signature is
            `(state_data: numpy.ndarray, t: float, dt: float)`.
        """
        if self.pde.is_sde:
            msg = "Runge-Kutta-Legendre solver does not support stochastic equations"
            raise RuntimeError(msg)

        self.info["stages"] = stages = self.stages
        rhs = self.backend.make_pde_rhs(self.pde, state)

        # calculate the coefficients of the method; the array index denotes the stage
        idx = np.arange(2, stages + 1)
        weight = 4 / (stages**2 + stages - 2)
        b = np.full(stages + 1, 1 / 3)
        b[2:] = (idx**2 + idx - 2) / (2 * idx * (idx + 1))
        ratio = (2 * idx - 1) / idx * b[2:] / b[1:-1]
        μ, ν, η, γ = np.zeros((4, stages + 1), dtype=state.data.real.dtype)
        μ[2:] = ratio
        ν[2:] = (1 - idx) / idx * b[2:] / b[:-2]
        η[1] = weight / 3
        η[2:] = weight * ratio
        γ[2:] = weight * ratio * (b[1:-1] - 1)
        # times of the stages relative to the time step
        times: list[float] = (weight / 4 * (idx**2 + idx - 2)).tolist()
        c = (0.0, times[0] / 3, *times)

        # convert to native arrays
        μ = self.backend.numpy_to_native(μ)
        ν = self.backend.numpy_to_native(ν)
        η = self.backend.numpy_to_native(η)
        γ = self.backend.numpy_to_native(γ)

        def increment(
            state_data: TNativeArray, t: float, dt: float
        ) -> tuple[TNativeArray, TNativeArray]:
            """Calculate change of the state in a single step."""
            # support any backend following Python Array API
            nx = get_array_namespace(state_data)

            # use the differences to the initial state for all stages
            rate = dt * rhs(state_data, t)
            diff_prev = nx.zeros_like(rate)
            diff = η[1] * rate
            for j in range(2, stages + 1):
                rate_j = dt * rhs(state_data + diff, t + c[j - 1] * dt)
                diff_next = μ[j] * diff + ν[j] * diff_prev + η[j] * rate_j + γ[j] * rate
                diff_prev = diff
                diff = diff_next
            return diff, rate

        return self.backend.compile_function(increment)

    def _make_single_step_fixed_dt(
        self, state: TField, dt: float
    ) -> Callable[[TNativeArray, float], TNativeArray]:
        """Make a function performing a single Runge-Kutta-Legendre step.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted
            dt (float):
                Time step of the explicit stepping.

        Returns:
            Function that updates the state by one time step. The function call
            signature is `(state_data: numpy.ndarray, t: float)`.
        """
        increment = self._make_increment(state)
        dt = state.data.real.dtype.type(dt)  # convert to dtype of state data

        def single_step(state_data: TNativeArray, t: float) -> TNativeArray:
            """Perform a single step."""
            diff, _ = increment(state_data, t, dt)
            return state_data + diff

        self._logger.info(
            "Initialize Runge-Kutta-Legendre single-step update with dt=%g", dt
        )
        return single_step

    def _make_single_step_error_estimate(
        self, state: TField
    ) -> Callable[[TNativeArray, float, float], tuple[TNativeArray, float]]:
        """Make a function performing a single step and estimating its error.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted

        Returns:
            Function that returns the state after a step and the estimated error. The
            function call signature is `(state_data: numpy.ndarray, t: float,
            dt: float)`.
        """
        increment = self._make_increment(state)
        rhs = self.backend.make_pde_rhs(self.pde, state)

        # The local error is proportional to the difference between the actual change of
        # the state and the trapezoidal rule. The factor is exact for linear equations.
        s = self.stages
        ratio = 2 * (s - 2) * (s + 3) / (3 * (s - 1) * (s + 2))
        factor = (1 - ratio) / (3 - 2 * ratio)

        def single_step_error_estimate(
            state_data: TNativeArray, t: float, dt: float
        ) -> tuple[TNativeArray, float]:
            """Perform a single step and estimate the local truncation error."""
            # support any backend following Python Array API
            nx = get_array_namespace(state_data)

            diff, rate = increment(state_data, t, dt)
            state_new = state_data + diff
            rate_new = dt * rhs(state_new, t + dt)
            error = nx.abs(factor * (rate + rate_new - 2 * diff)).max()
            return state_new, error

        self._logger.info("Initialize adaptive Runge-Kutta-Legendre error estimator")
        return single_step_error_estimate
