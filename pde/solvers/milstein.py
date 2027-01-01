"""Defines an explicit Milstein solver for stochastic differential equations.

.. autosummary::
   :nosignatures:

   MilsteinSolver

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ..tools.misc import get_array_namespace
from .euler import EulerSolver

if TYPE_CHECKING:
    from collections.abc import Callable

    from pde.tools.typing import TField, TNativeArray


class MilsteinSolver(EulerSolver):
    """Milstein method for stochastic differential equations.

    Deterministic equations use an Euler step.
    """

    name = "milstein"
    supported_modes = {"fixed", "adaptive", "sde_variance"}

    def _make_single_step_fixed_dt_stochastic(
        self, state: TField, dt: float
    ) -> Callable[[TNativeArray, float], TNativeArray]:
        """Make a Euler-Milstein single-step update with fixed time step.

        Info:
            This solver should only be used for problems with multiplicative noise.
            While the solver works for additive noise, the extra corrections might slow
            down calculations.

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
        from ..pdes.base import SDEBase

        assert isinstance(self.pde, SDEBase)
        implementation = self.pde._get_noise_implementation()
        if implementation != "variance":
            msg = f"Milstein solver does not support noise {implementation!r}."
            raise NotImplementedError(msg)

        # create deterministic part
        rhs_pde = self.backend.make_pde_rhs(self.pde, state)

        noise_drift_factor = self.pde._noise_drift_factor
        fn = self.pde.make_noise_variance(state, backend=self.backend, ret_diff=True)
        noise_var = self.backend.compile_function(fn)
        gaussian_noise = self.backend.make_gaussian_noise(state, rng=self.pde.rng)

        # noise increment scales with square root of time step
        dt_sqrt = math.sqrt(dt)
        # noise variance scales with inverse cell volumes
        inv_cell = 1 / state.grid.cell_volumes

        def single_step(state_data: TNativeArray, t: float) -> TNativeArray:
            """Perform a single Euler-Milstein step."""
            # support any backend following Python Array API
            nx = get_array_namespace(state_data)

            # evaluate deterministic part and variance without modifying field, yet
            evolution_rate = rhs_pde(state_data, t)
            noise_var_field, noise_var_diff_field = noise_var(state_data, t)

            # apply the deterministic part and the additive noise
            dW = dt_sqrt * gaussian_noise()
            state_data += (
                dt * evolution_rate
                + 0.5 * dt * noise_drift_factor * noise_var_diff_field * inv_cell
                + nx.sqrt(noise_var_field * inv_cell) * dW
                + 0.25 * noise_var_diff_field * inv_cell * (dW**2 - dt)
            )

            return state_data

        self._logger.info(
            "Initialize explicit Euler-Milstein single-step update with dt=%g", dt
        )
        return single_step
