"""Package that contains base classes for solvers.

Beside the abstract base class :class:`~pde.solvers.base.SolverBase` defining the
interfaces, we also provide :class:`~pde.solvers.base.AdaptiveSolverBase`, which
contains methods for adaptive solvers.

.. autosummary::
   :nosignatures:

   SolverBase
   AdaptiveSolverBase
   ConvergenceError

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

import logging
import warnings
from inspect import isabstract
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ..tools.math import OnlineStatistics

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..backends.base import BackendBase
    from ..pdes.base import PDEBase
    from ..tools.typing import (
        InnerStepperType,
        NumericArray,
        StepperHook,
        StepperType,
        TField,
        TNativeArray,
    )


_base_logger = logging.getLogger(__name__.rsplit(".", 1)[0])
""":class:`logging.Logger`: Base logger for solvers."""


class ConvergenceError(RuntimeError):
    """Indicates that an implicit step did not converge."""


type SolverMode = Literal["fixed", "adaptive", "sde_variance", "sde_realization"]


class SolverBase:
    """Base class for persistent PDE solver strategy objects."""

    name: str
    """str: Name of the solver for convenient specification."""
    supported_modes: set[SolverMode]
    """set: The modes this solver in principle supports. Note that support might vary
    by backend."""

    dt_default: float = 1e-3
    """float: default time step used when no initial value was specified"""

    mpi_run: bool = False
    """bool: Whether this solver runs using MPI"""

    _use_post_step_hook: bool = True
    """bool: flag choosing whether the post-step hook of the PDE is called"""

    _mpi_synchronization: bool = False
    """bool: Flag indicating whether MPI synchronization is required. This is never the
    case for serial solvers and even parallelized solvers might set this flag to False
    if no synchronization between nodes is required"""

    _subclasses: dict[str, type[SolverBase]] = {}
    """dict: dictionary of all inheriting classes"""

    _logger: logging.Logger
    _backend: str | BackendBase

    def __init__(
        self,
        pde: PDEBase,
        *,
        backend: BackendBase[TNativeArray] | str = "auto",
    ):
        """
        Args:
            pde (:class:`~pde.pdes.base.PDEBase`):
                The partial differential equation that should be solved
            backend (str or :class:`~pde.backends.base.BackendBase`):
                The backend used for numerical operations
        """
        self.pde = pde
        self._check_sde_type()
        self.info: dict[str, Any] = {"class": self.__class__.__name__}
        if self.pde:
            self.info["pde_class"] = self.pde.__class__.__name__
        self._backend = backend

    def _check_sde_type(self) -> None:
        """Check that stochastic equations use the stochastic equation interface."""
        from ..pdes.base import SDEBase

        pde = self.pde
        if isinstance(pde, SDEBase):
            # pde inherits from SDEBase and could thus be an SDE
            if pde.is_sde and pde._get_noise_implementation() == "none":
                msg = "A stochastic equation must select a noise implementation."
                raise ValueError(msg)

        elif (
            getattr(pde, "is_sde", False)
            or getattr(pde, "use_noise_variance", False)
            or getattr(pde, "use_noise_realization", False)
            or getattr(pde, "noise_implementation", "none") != "none"
        ):
            # pde looks like an SDE, but does not inherit from SDEBase
            msg = "Stochastic equations must inherit from SDEBase."
            raise TypeError(msg)

    def __init_subclass__(cls, **kwargs):
        """Initialize class-level attributes of subclasses."""
        super().__init_subclass__(**kwargs)

        # create logger for this specific field class
        cls._logger = _base_logger.getChild(cls.__qualname__)

        # register all subclasses to reconstruct them later
        if not isabstract(cls):
            if cls.__name__ in cls._subclasses:
                warnings.warn(f"Redefining class {cls.__name__}", stacklevel=2)
            cls._subclasses[cls.__name__] = cls
        if hasattr(cls, "name") and cls.name:
            if cls.name in {"auto", "config", "default"}:
                cls._logger.warning("Solver name `%s` is reserved", cls.name)
            else:
                if cls.name in cls._subclasses:
                    _base_logger.warning("Solver `%s` is already registered", cls.name)
                cls._subclasses[cls.name] = cls

    @classmethod
    def from_name(cls, name: str, pde: PDEBase, **kwargs) -> SolverBase:
        r"""Create a solver object from its registered name.

        Solver classes are automatically registered when they inherit from
        :class:`~pde.solvers.base.SolverBase`. Note that this also requires that the
        respective python module containing the solver has been loaded before it is
        attempted to be used.

        Args:
            name (str):
                The name of the solver to construct
            pde (:class:`~pde.pdes.base.PDEBase`):
                The partial differential equation that should be solved
            **kwargs:
                Additional arguments for the constructor of the solver

        Returns:
            An instance of a subclass of :class:`~pde.solvers.base.SolverBase`
        """
        try:
            # obtain the solver class associated with `name`
            solver_class = cls._subclasses[name]
        except KeyError:
            # solver was not registered
            solvers = (
                f"'{solver}'"
                for solver in sorted(cls._subclasses)
                if not solver.endswith("Solver")
            )
            raise ValueError(
                f"Unknown solver method '{name}'. Registered solvers are "
                + ", ".join(solvers)
            ) from None

        return solver_class(pde, **kwargs)

    @property
    def backend_name(self) -> str:
        """str: The name of the backend used for this solver."""
        # this property is deprecated since 2026-12-12
        warnings.warn(
            "`backend_name` is deprecated. Use `backend.name` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if isinstance(self._backend, str):
            return self._backend
        return self._backend.name

    @property
    def backend(self) -> BackendBase:
        """:class:`~pde.backends.base.BackendBase`: The backend for this solver."""
        if isinstance(self._backend, str):
            if self._backend == "auto":
                msg = "Automatic backend selection did not happen, yet."
                raise RuntimeError(msg)

            from ..backends import get_backend

            self._backend = get_backend(self._backend)
        return self._backend

    def _make_post_step_hook(self, state: TField) -> StepperHook:
        """Create a function that calls the post-step hook of the PDE.

        If :attr:`~pde.solvers.base.SolverBase._use_post_step_hook == False`` or the PDE
        does not provide :meth:`~pde.pdes.base.PDEBase.make_post_step_hook`, a no-op
        function is returned.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted.

        Returns:
            callable: The function that calls the post-step hook
        """
        post_step_hook: StepperHook | None = None

        if self._use_post_step_hook:
            try:
                # try to get hook function and initial data from PDE instance
                post_step_hook, self.info["post_step_data"] = (
                    self.pde.make_post_step_hook(state, backend=self.backend)
                )
                self._logger.info("Created post-step hook from PDE")

            except NotImplementedError:
                pass  # no hook function defined on the PDE

        if post_step_hook is None:
            # hook function is not necessary or was not supplied -> provide no-op

            def post_step_hook(
                state_data: TNativeArray, t: float, post_step_data: Any
            ) -> tuple[TNativeArray, Any]:
                """Default hook function does nothing."""
                return (state_data, post_step_data)

            self.info["post_step_data"] = None  # no data for absent hook
            self._logger.debug("No post-step hook defined")

        assert "post_step_data" in self.info
        return post_step_hook  # type: ignore

    def _make_single_step_fixed_dt(
        self, state: TField, dt: float
    ) -> Callable[[TNativeArray, float], TNativeArray]:
        """Return a callable performing one fixed-size update step.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted
            dt (float):
                Time step of the update.
        """
        msg = "A fixed-step update rule has not been defined"
        raise NotImplementedError(msg)

    def _make_inner_stepper(self, state: TField) -> InnerStepperType:
        """Create the backend-level stepping function for fixed time stepping.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted
        """
        dt = float(self.info["dt"])
        single_step = self._make_single_step_fixed_dt(state, dt)
        post_step_hook = self._make_post_step_hook(state)

        def fixed_stepper(
            state_data: NumericArray, t_start: float, t_end: float
        ) -> float:
            """Perform `steps` steps with fixed time steps."""
            state = state_data
            # calculate number of steps that lead to an end time closest to t_end
            steps = max(1, round((t_end - t_start) / dt))
            for i in range(steps):
                t = t_start + i * dt  # get current time
                # perform single time step
                state = single_step(state, t)
                # do post step calculations
                state, self.info["post_step_data"] = post_step_hook(
                    state, t, self.info["post_step_data"]
                )
            self.info["steps"] += steps
            state_data[:] = state  # need to copy since post_step_hook could change data
            return t + dt

        return fixed_stepper

    def _select_backend(self, state: TField, *, use_mpi: bool = False):
        """Select backend automatically based on implemented PDE.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted.
            use_mpi (bool):
                Request backend with MPI support for parallel simulation.

        """
        if isinstance(self._backend, str):
            self._backend = self.pde.determine_backend(
                state, self._backend, use_mpi=use_mpi
            )
        self.info["backend"] = self.backend.info

    def make_stepper(self, state: TField, dt: float | None = None) -> StepperType:
        """Create the executable stepping function produced by this solver.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted
            dt (float):
                Initial time step used (Uses
                :attr:`~pde.solvers.base.SolverBase.dt_default` if `None`)

        Returns:
            Function that can be called to advance the `state` from time `t_start` to
            time `t_end`. The function call signature is `(state: numpy.ndarray,
            t_start: float, t_end: float)`
        """
        # Support `None` as a default value, so the controller can signal that the
        # solver should use a default time step.
        if dt is None:
            dt = self.dt_default
            self._logger.warning(
                "Solver did not receive any initial value for `dt` when constructing "
                "the stepping function. Using dt=%g, but specifying a value or "
                "enabling adaptive stepping is advisable.",
                dt,
            )

        # initialize data used by the solver and the stepping function it creates
        self.info["dt"] = float(dt)  # explicit casting to help type checking
        self.info["steps"] = 0
        self.info["dt_adaptive"] = False
        self.info["stochastic"] = getattr(self.pde, "is_sde", False)

        # create the backend-specific stepping function
        self._select_backend(state)
        return self.backend.make_stepper(self, state)


class AdaptiveSolverBase(SolverBase):
    """Base class for solvers that can produce adaptive stepping functions."""

    dt_min: float = 1e-10
    """float: minimal time step that the adaptive solver will use"""
    dt_max: float = 1e10
    """float: maximal time step that the adaptive solver will use"""

    def __init__(
        self,
        pde: PDEBase,
        *,
        backend: str | BackendBase[TNativeArray] = "auto",
        adaptive: bool = False,
        tolerance: float = 1e-4,
    ):
        """
        Args:
            pde (:class:`~pde.pdes.base.PDEBase`):
                The partial differential equation that should be solved
            backend (str):
                The backend used for numerical operations
            adaptive (bool):
                Whether to use adaptive time stepping
            tolerance (float):
                Error tolerance for adaptive time stepping
        """
        super().__init__(pde, backend=backend)
        self.adaptive = adaptive
        self.tolerance = tolerance

    def _make_single_step_variable_dt(
        self, state: TField
    ) -> Callable[[TNativeArray, float, float], TNativeArray]:
        """Return a function doing a single step with a variable time step.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted

        Returns:
            Function that can be called to advance the `state` from time `t_start` to
            time `t_end`. The function call signature is
            `(state: numpy.ndarray, t_start: float, t_end: float)`
        """
        if self.pde.is_sde:
            msg = "Adaptive stepping does not support stochastic equations"
            raise RuntimeError(msg)

        rhs_pde = self.backend.make_pde_rhs(self.pde, state)

        def single_step(state_data: TNativeArray, t: float, dt: float) -> TNativeArray:
            """Basic implementation of Euler scheme."""
            return state_data + dt * rhs_pde(state_data, t)  # type: ignore

        return self.backend.compile_function(single_step)

    def _make_single_step_error_estimate(
        self, state: TField
    ) -> Callable[[TNativeArray, float, float], tuple[TNativeArray, float]]:
        """Make a helper that advances the state and estimates the local error.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted
        """
        if self.pde.is_sde:
            msg = "Cannot use adaptive stepping with stochastic equation"
            raise RuntimeError(msg)

        single_step = self._make_single_step_variable_dt(state)

        def single_step_error_estimate(
            state_data: TNativeArray, t: float, dt: float
        ) -> tuple[TNativeArray, float]:
            """Basic helper used to estimate the local truncation error."""
            # single step with dt
            k1 = single_step(state_data, t, dt)

            # double step with half the time step
            k2a = single_step(state_data, t, 0.5 * dt)
            k2 = single_step(k2a, t + 0.5 * dt, 0.5 * dt)

            # calculate maximal error
            error = np.abs(k1 - k2).max()

            return k2, error

        return single_step_error_estimate

    def _make_inner_stepper(
        self,
        state: TField,  # , *, adjust_dt: Callable[[float, float], float] | None = None
    ) -> InnerStepperType:
        """Create the backend-level stepping function for adaptive time stepping.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted

        Returns:
            Function that can be called to advance the `state` from time `t_start` to
            time `t_end`. The function call signature is `(state: numpy.ndarray,
            t_start: float, t_end: float)`
        """
        if not self.adaptive:
            # create a stepping function with fixed steps
            return super()._make_inner_stepper(state)
        if self.pde.is_sde:
            msg = "Cannot use adaptive stepping with stochastic equation"
            raise RuntimeError(msg)

        # obtain functions determining how the PDE is evolved
        single_step_error = self._make_single_step_error_estimate(state)
        post_step_hook = self._make_post_step_hook(state)
        sync_errors = self.backend.make_mpi_synchronizer(operator="MAX")

        # obtain auxiliary functions
        adjust_dt = _make_dt_adjuster(self.dt_min, self.dt_max)
        tolerance = self.tolerance
        dt_min = self.dt_min

        # add extra information
        self.info["dt_adaptive"] = self.adaptive
        self.info["dt_statistics"] = OnlineStatistics()

        def adaptive_stepper(
            state_data: NumericArray, t_start: float, t_end: float
        ) -> float:
            """Adaptive stepping function that advances the state in time."""
            dt_opt = self.info["dt"]  # time step from last step
            t = t_start
            steps = 0
            while True:
                # use a smaller (but not too small) time step if close to t_end
                dt_step = max(min(dt_opt, t_end - t), dt_min)

                # try two different step sizes to estimate errors
                new_state, error = single_step_error(state_data, t, dt_step)

                error_rel = error / tolerance  # normalize error to given tolerance
                # synchronize the error between all processes (necessary for MPI)
                error_rel = sync_errors(error_rel)

                # do the step if the error is sufficiently small
                if error_rel <= 1:
                    steps += 1
                    t += dt_step
                    # copy new state into state_data to accept it
                    state_data[...], self.info["post_step_data"] = post_step_hook(
                        new_state, t, self.info["post_step_data"]
                    )

                    if self.info.get("dt_statistics"):
                        self.info["dt_statistics"].add(dt_step)

                if t < t_end:
                    # adjust the time step and continue (happens in every MPI process)
                    dt_opt = adjust_dt(dt_step, error_rel)
                else:
                    break  # return to the controller

            self.info["dt"] = dt_opt  # save last optimal time step
            self.info["steps"] += steps
            return t

        self._logger.info("Initialized adaptive stepping function")
        return adaptive_stepper

    def make_stepper(self, state: TField, dt: float | None = None) -> StepperType:
        """Create the executable stepping function produced by this solver.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted
            dt (float):
                Time step used (Uses :attr:`~pde.solvers.base.SolverBase.dt_default` if
                `None`). This sets the initial time step for adaptive solvers.

        Returns:
            Function that can be called to advance the `state` from time `t_start` to
            time `t_end`. The function call signature is `(state: numpy.ndarray,
            t_start: float, t_end: float)`
        """
        if dt is None and self.adaptive:
            # always set a default initial step for adaptive stepping
            dt = self.dt_default
        return super().make_stepper(state, dt=dt)


def _make_dt_adjuster(dt_min: float, dt_max: float) -> Callable[[float, float], float]:
    """Return a function that can be used to adjust time steps.

    The returned function adjust_dt(dt, error_rel) adjusts the current time step
    `dt` based on the normalized error estimate `error_rel` with the goal of
    keeping `error_rel` close to 1.

    Behavior:
    - If the error is very small the time step is increased (up to a factor 4).
    - If the error is NaN the time step is reduced strongly.
    - Otherwise the time step is scaled according to error_rel**-0.2 with a
      conservative lower bound for the scaling factor.
    - The adjusted time step is clamped to the interval [dt_min, dt_max].
    - If the adjusted time step falls below dt_min a RuntimeError is raised.

    Args:
        dt_min (float): Minimal allowed time step.
        dt_max (float): Maximal allowed time step.

    Returns:
        Callable[[float, float], float]:
            Function that takes (dt, error_rel) and returns the adjusted dt.
    """
    dt_min_nan_err = f"Encountered NaN even though dt < {dt_min}"
    dt_min_err = f"Time step below {dt_min}"

    def adjust_dt(dt: float, error_rel: float) -> float:
        """Helper function that adjust the time step.

        The goal is to keep the relative error `error_rel` close to 1.

        Args:
            dt (float): Current time step
            error_rel (float): Current (normalized) error estimate

        Returns:
            float: Time step of the next iteration
        """
        # adjust the time step
        if error_rel < 0.00057665:
            # error was very small => maximal increase in dt
            # The constant on the right hand side of the comparison is chosen to
            # agree with the equation for adjusting dt below
            dt *= 4.0
        elif np.isnan(error_rel):
            # state contained NaN => decrease time step strongly
            dt *= 0.25
        else:
            # otherwise, adjust time step according to error
            dt *= max(0.9 * error_rel**-0.2, 0.1)

        # limit time step to permissible bracket
        if dt > dt_max:
            dt = dt_max
        elif dt < dt_min:
            if np.isnan(error_rel):
                raise RuntimeError(dt_min_nan_err)
            raise RuntimeError(dt_min_err)

        return dt

    return adjust_dt


def registered_solvers() -> dict[str, type[SolverBase]]:
    """Returns all solvers that are currently registered.

    Returns:
        dict: a dictionary with the names of the solvers and the associated class
    """
    return {
        name: cls
        for name, cls in SolverBase._subclasses.items()
        if not (name.endswith("Base"))
    }


__all__ = ["AdaptiveSolverBase", "ConvergenceError", "SolverBase", "registered_solvers"]
