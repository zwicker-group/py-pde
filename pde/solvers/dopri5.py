"""Defines an explicit solver using the Dormand-Prince method.

.. autosummary::
   :nosignatures:

   DormandPrinceSolver

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..tools.misc import get_array_namespace
from .base import AdaptiveSolverBase

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..tools.typing import TField, TNativeArray


class DormandPrinceSolver(AdaptiveSolverBase):
    """Explicit Dormand-Prince PDE solver of order 5(4)."""

    name = "dopri5"
    supported_modes = {"fixed", "adaptive"}

    def _make_single_step_fixed_dt(
        self, state: TField, dt: float
    ) -> Callable[[TNativeArray, float], TNativeArray]:
        """Make a function performing a fifth-order Dormand-Prince step.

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
        if self.pde.is_sde:
            msg = "Deterministic Dormand-Prince does not support stochastic equations"
            raise RuntimeError(msg)

        # obtain functions determining how the PDE is evolved
        rhs = self.backend.make_pde_rhs(self.pde, state)

        # Dormand-Prince 5(4) coefficients. The fixed-step implementation only
        # needs the first six stages, since the seventh stage is only necessary
        # for the embedded fourth-order error estimate.
        a2 = 1 / 5
        a3 = 3 / 10
        a4 = 4 / 5
        a5 = 8 / 9
        a6 = 1

        b21 = 1 / 5

        b31 = 3 / 40
        b32 = 9 / 40

        b41 = 44 / 45
        b42 = -56 / 15
        b43 = 32 / 9

        b51 = 19372 / 6561
        b52 = -25360 / 2187
        b53 = 64448 / 6561
        b54 = -212 / 729

        b61 = 9017 / 3168
        b62 = -355 / 33
        b63 = 46732 / 5247
        b64 = 49 / 176
        b65 = -5103 / 18656

        # Fifth-order solution coefficients
        c1 = 35 / 384
        c3 = 500 / 1113
        c4 = 125 / 192
        c5 = -2187 / 6784
        c6 = 11 / 84

        def single_step(state_data: TNativeArray, t: float) -> TNativeArray:
            """Compiled inner loop for speed."""
            k1 = dt * rhs(state_data, t)

            k2 = dt * rhs(
                state_data + b21 * k1,
                t + a2 * dt,
            )

            k3 = dt * rhs(
                state_data + b31 * k1 + b32 * k2,
                t + a3 * dt,
            )

            k4 = dt * rhs(
                state_data + b41 * k1 + b42 * k2 + b43 * k3,
                t + a4 * dt,
            )

            k5 = dt * rhs(
                state_data + b51 * k1 + b52 * k2 + b53 * k3 + b54 * k4,
                t + a5 * dt,
            )

            k6 = dt * rhs(
                state_data + b61 * k1 + b62 * k2 + b63 * k3 + b64 * k4 + b65 * k5,
                t + a6 * dt,
            )

            state_data += c1 * k1 + c3 * k3 + c4 * k4 + c5 * k5 + c6 * k6
            return state_data

        self._logger.info(
            "Initialize fixed-step Dormand-Prince 5 solver with dt=%g", dt
        )
        return single_step

    def _make_single_step_error_estimate(
        self, state: TField
    ) -> Callable[[TNativeArray, float, float], tuple[TNativeArray, float]]:
        """Make a single-step error estimator using Dormand-Prince 5(4).

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted

        Returns:
            Function that can be called to advance the `state` from time `t_start` to
            time `t_end`. The function call signature is `(state: numpy.ndarray,
            t_start: float, t_end: float)`.
        """
        if self.pde.is_sde:
            msg = "Deterministic Dormand-Prince does not support stochastic equations"
            raise RuntimeError(msg)

        # obtain functions determining how the PDE is evolved
        rhs = self.backend.make_pde_rhs(self.pde, state)

        # Dormand-Prince 5(4) tableau
        a2 = 1 / 5
        a3 = 3 / 10
        a4 = 4 / 5
        a5 = 8 / 9
        a6 = 1
        a7 = 1

        b21 = 1 / 5

        b31 = 3 / 40
        b32 = 9 / 40

        b41 = 44 / 45
        b42 = -56 / 15
        b43 = 32 / 9

        b51 = 19372 / 6561
        b52 = -25360 / 2187
        b53 = 64448 / 6561
        b54 = -212 / 729

        b61 = 9017 / 3168
        b62 = -355 / 33
        b63 = 46732 / 5247
        b64 = 49 / 176
        b65 = -5103 / 18656

        # b71 = 35 / 384
        # b73 = 500 / 1113
        # b74 = 125 / 192
        # b75 = -2187 / 6784
        # b76 = 11 / 84

        # Fifth-order solution coefficients
        c51 = 35 / 384
        c53 = 500 / 1113
        c54 = 125 / 192
        c55 = -2187 / 6784
        c56 = 11 / 84

        # Embedded fourth-order solution coefficients
        c41 = 5179 / 57600
        c43 = 7571 / 16695
        c44 = 393 / 640
        c45 = -92097 / 339200
        c46 = 187 / 2100
        c47 = 1 / 40

        def single_step_error_estimate(
            state_data: TNativeArray, t: float, dt: float
        ) -> tuple[TNativeArray, float]:
            """Basic helper used to estimate the local truncation error."""
            # support any backend following Python Array API
            nx = get_array_namespace(state_data)

            # Calculate the first six stages.
            k1 = dt * rhs(state_data, t)

            k2 = dt * rhs(
                state_data + b21 * k1,
                t + a2 * dt,
            )

            k3 = dt * rhs(
                state_data + b31 * k1 + b32 * k2,
                t + a3 * dt,
            )

            k4 = dt * rhs(
                state_data + b41 * k1 + b42 * k2 + b43 * k3,
                t + a4 * dt,
            )

            k5 = dt * rhs(
                state_data + b51 * k1 + b52 * k2 + b53 * k3 + b54 * k4,
                t + a5 * dt,
            )

            k6 = dt * rhs(
                state_data + b61 * k1 + b62 * k2 + b63 * k3 + b64 * k4 + b65 * k5,
                t + a6 * dt,
            )

            # Fifth-order estimate. This is also the seventh stage state due
            # to the FSAL property of the Dormand-Prince tableau.
            state_5 = state_data + c51 * k1 + c53 * k3 + c54 * k4 + c55 * k5 + c56 * k6

            # The seventh stage is required for the fourth-order estimate.
            k7 = dt * rhs(state_5, t + a7 * dt)

            state_4 = (
                state_data
                + c41 * k1
                + c43 * k3
                + c44 * k4
                + c45 * k5
                + c46 * k6
                + c47 * k7
            )

            # The difference of the embedded fifth- and fourth-order solutions
            # estimates the local truncation error.
            error_local = state_5 - state_4
            error = nx.abs(error_local).max()

            return state_5, error

        self._logger.info("Initialize adaptive Dormand-Prince 5(4) error estimator")
        return single_step_error_estimate
