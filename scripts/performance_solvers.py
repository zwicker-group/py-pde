#!/usr/bin/env python3
"""This script tests the performance of different solvers."""

from __future__ import annotations

import sys
from pathlib import Path

# determine path of the `py-pde` package
PACKAGE_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_PATH))

# determine path of the cache for the ground truth of simulations
GROUND_TRUTH_CACHE = Path(__file__).resolve().parent / "_cache" / "solver_ground_truth"

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import numpy as np

from pde import Controller, ScalarField, UnitGrid, get_backend
from pde.pdes import CahnHilliardPDE, DiffusionPDE, PDEBase
from pde.solvers import (
    AdamsBashforthSolver,
    CrankNicolsonSolver,
    DormandPrinceSolver,
    EulerSolver,
    RungeKuttaLegendreSolver,
    RungeKuttaSolver,
    ScipySolver,
    SolverBase,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pde.backends.base import BackendBase
    from pde.tools.typing import TField


BACKENDS = ["numba", "jax", "jax:gpu", "torch", "torch:cuda", "torch:mps", "mlx"]


class CahnHilliardEulerSolver(SolverBase):
    """Explicit Euler solvers for the 2D Cahn-Hilliard equation."""

    def _make_stepper_numba(
        self, state: TField, dt: float
    ) -> Callable[[TField, float, float], float]:
        """Create a fixed-step explicit Euler stepper."""

        def stepper(state: TField, t_start: float, t_end: float) -> float:
            """Advance the field from ``t_start`` toward ``t_end``."""
            if state.data.ndim != 2:
                msg = "Expected a two-dimensional scalar field"
                raise ValueError(msg)

            duration = float(t_end - t_start)
            steps = max(1, round(duration / dt))

            def laplace_2d(data: np.ndarray, out: np.ndarray) -> None:
                """Calculate a 2D Laplacian with homogeneous Neumann boundaries.

                The grid spacing is one. At a boundary, the ghost-cell value equals the
                adjacent boundary value, corresponding to a zero normal derivative.
                """
                nx, ny = data.shape

                for i in range(nx):
                    i_minus = i - 1 if i > 0 else 0
                    i_plus = i + 1 if i < nx - 1 else nx - 1

                    for j in range(ny):
                        j_minus = j - 1 if j > 0 else 0
                        j_plus = j + 1 if j < ny - 1 else ny - 1

                        out[i, j] = (
                            data[i_minus, j]
                            + data[i_plus, j]
                            + data[i, j_minus]
                            + data[i, j_plus]
                            - 4 * data[i, j]
                        )

            laplace_2d = self.backend.compile_function(laplace_2d, inline="always")

            @self.backend.compile_function
            def cahn_hilliard_euler_stepper(
                state_initial: np.ndarray, steps: int, dt: float
            ) -> np.ndarray:
                """Advance the 2D Cahn-Hilliard equation using explicit Euler steps."""
                state_cur = state_initial.copy()
                state_new = np.empty_like(state_cur)

                laplace_c = np.empty_like(state_cur)
                mu = np.empty_like(state_cur)
                rhs = np.empty_like(state_cur)

                for _ in range(steps):
                    # mu = c³ - c - ∇²c
                    laplace_2d(state_cur, laplace_c)

                    for i in range(state_cur.shape[0]):
                        for j in range(state_cur.shape[1]):
                            c = state_cur[i, j]
                            mu[i, j] = c * c * c - c - laplace_c[i, j]

                    # ∂t c = ∇²mu
                    laplace_2d(mu, rhs)

                    for i in range(state_cur.shape[0]):
                        for j in range(state_cur.shape[1]):
                            state_new[i, j] = state_cur[i, j] + dt * rhs[i, j]

                    # Swap the two working arrays without copying data.
                    state_cur, state_new = state_new, state_cur

                return state_cur

            # This triggers Numba compilation on the first invocation for each
            # array dtype/layout combination. Later calls reuse compiled code.
            state.data[...] = cahn_hilliard_euler_stepper(state.data, steps, dt)

            return float(t_start + steps * dt)

        return stepper

    def _make_stepper_jax(
        self, state: TField, dt: float
    ) -> Callable[[TField, float, float], float]:
        """Create a fixed-step explicit Euler stepper."""
        import jax
        import jax.numpy as jnp

        if state.grid.num_axes != 2 or state.data.ndim != 2:
            msg = "This solver only supports scalar fields on two-dimensional grids"
            raise ValueError(msg)

        dx = np.asarray(state.grid.discretization)
        if not np.allclose(dx, 1):
            msg = "This minimal implementation assumes unit grid discretization"
            raise ValueError(msg)

        dt = float(dt)
        self.info["dt"] = dt

        def laplace_2d(data: jax.Array) -> jax.Array:
            """Calculate the 2D Laplacian with homogeneous Neumann boundaries.

            The virtual ghost cells are copies of the closest interior cells,
            corresponding to zero normal derivative on all four boundaries.
            """
            # Add ghost cells along the first axis.
            data_full = jnp.concatenate((data[:1, :], data, data[-1:, :]), axis=0)

            # Add ghost cells along the second axis.
            data_full = jnp.concatenate(
                (data_full[:, :1], data_full, data_full[:, -1:]), axis=1
            )

            return (
                data_full[:-2, 1:-1]
                + data_full[2:, 1:-1]
                + data_full[1:-1, :-2]
                + data_full[1:-1, 2:]
                - 4 * data_full[1:-1, 1:-1]
            )

        @self.backend.compile_function
        def cahn_hilliard_euler_stepper(
            state_initial: jax.Array,
            steps: jax.Array,
            dt_step: jax.Array,
        ) -> jax.Array:
            """Advance the Cahn-Hilliard equation using Euler steps."""

            def single_step(_n: jax.Array, state_cur: jax.Array) -> jax.Array:
                # mu = c³ - c - gamma ∇²c
                laplace_c = laplace_2d(state_cur)
                mu = state_cur**3 - state_cur - laplace_c

                # ∂t c = ∇²mu
                rhs = laplace_2d(mu)

                return state_cur + dt_step * rhs

            return jax.lax.fori_loop(0, steps, single_step, state_initial)

        def stepper(state: TField, t_start: float, t_end: float) -> float:
            """Advance the field from ``t_start`` toward ``t_end``."""
            duration = float(t_end - t_start)
            steps = max(1, round(duration / dt))

            # JAX receives scalar arrays for dynamic numerical arguments.
            # This avoids specializing the compiled function on each dt or
            # number of steps.
            state_jax = jnp.asarray(state.data)
            steps_jax = jnp.asarray(steps, dtype=jnp.int32)
            dt_jax = jnp.asarray(dt, dtype=state_jax.real.dtype)

            result = cahn_hilliard_euler_stepper(state_jax, steps_jax, dt_jax)

            # JAX can execute asynchronously, particularly on accelerators.
            # Ensure the result is ready before converting it to NumPy.
            result.block_until_ready()

            state.data[...] = np.asarray(result)

            return float(t_start + steps * dt)

        return stepper

    def _make_stepper_torch(
        self, state: TField, dt: float
    ) -> Callable[[TField, float, float], float]:
        """Create a fixed-step explicit Euler stepper."""
        import torch

        def laplace_2d(data: torch.Tensor) -> torch.Tensor:
            """Calculate the 2D Laplacian with homogeneous Neumann boundaries.

            The ghost values are copies of the nearest boundary values,
            corresponding to zero normal derivative at each outer boundary.

            This implementation is functional: it does not mutate ``data`` or
            any module buffers. This makes it compatible with torch.compile
            and torch.while_loop.
            """
            # Add ghost cells along the first coordinate direction.
            data_full = torch.cat((data[:1, :], data, data[-1:, :]), dim=0)

            # Add ghost cells along the second coordinate direction.
            data_full = torch.cat(
                (data_full[:, :1], data_full, data_full[:, -1:]), dim=1
            )

            return (
                data_full[:-2, 1:-1]
                + data_full[2:, 1:-1]
                + data_full[1:-1, :-2]
                + data_full[1:-1, 2:]
                - 4.0 * data_full[1:-1, 1:-1]
            ).contiguous()

        def single_euler_step(
            state_cur: torch.Tensor, dt_step: torch.Tensor
        ) -> torch.Tensor:
            """Perform one explicit Euler step."""
            laplace_c = laplace_2d(state_cur)
            mu = state_cur**3 - state_cur - laplace_c
            rhs = laplace_2d(mu)

            # Ensure a standard contiguous layout for torch.while_loop.
            return (state_cur + dt_step * rhs).contiguous()

        @self.backend.compile_function
        def cahn_hilliard_euler_stepper(
            state_initial: torch.Tensor,
            steps: torch.Tensor,
            dt_step: torch.Tensor,
        ) -> torch.Tensor:
            """Advance the state using a dynamic number of Euler steps."""
            n0 = torch.zeros((), dtype=torch.int64, device=state_initial.device)

            def condition(n: torch.Tensor, state_cur: torch.Tensor) -> torch.Tensor:
                return n < steps

            def body(
                n: torch.Tensor, state_cur: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                state_new = single_euler_step(state_cur, dt_step)
                return n + 1, state_new

            _n, state_final = torch.while_loop(
                condition, body, (n0, state_initial.contiguous())
            )

            return state_final

        def stepper(state: TField, t_start: float, t_end: float) -> float:
            """Advance the field from ``t_start`` toward ``t_end``."""
            if state.data.ndim != 2:
                msg = "Expected a two-dimensional scalar field"
                raise ValueError(msg)

            duration = float(t_end - t_start)
            steps = max(1, round(duration / dt))

            # Convert once at the public NumPy -> Torch boundary.
            #
            # `numpy_to_native` should preserve the configured Torch dtype
            # and place the result on the backend device, e.g. CPU or MPS.
            state_torch = self.backend.numpy_to_native(state.data)

            scalar_dtype = state_torch.real.dtype

            steps_torch = torch.tensor(
                steps, dtype=torch.int64, device=state_torch.device
            )
            dt_torch = torch.tensor(dt, dtype=scalar_dtype, device=state_torch.device)

            result = cahn_hilliard_euler_stepper(state_torch, steps_torch, dt_torch)

            # `native_to_numpy` should synchronize an accelerator device
            # before producing the NumPy representation.
            state.data[...] = self.backend.native_to_numpy(result)

            return float(t_start + steps * dt)

        return stepper

    def _make_stepper_mlx(
        self, state: TField, dt: float
    ) -> Callable[[TField, float, float], float]:
        """Create a fixed-step explicit Euler stepper using MLX.

        This implementation uses MLX arrays internally and copies the final
        result back to the NumPy array managed by the py-pde field.

        Note:
            MLX generally performs best with float32 on Apple Silicon. Thus,
            this minimal implementation converts field data to float32 while
            calculating the step, even if ``state.data`` is float64.
        """
        import mlx.core as mx

        def laplace_2d(data: mx.array) -> mx.array:
            """Calculate the 2D Laplacian with homogeneous Neumann boundaries.

            Virtual ghost cells copy the closest interior values, corresponding
            to zero normal derivative at all outer boundaries.
            """
            # Add one ghost layer in the first direction.
            data_full = mx.concatenate((data[:1, :], data, data[-1:, :]), axis=0)

            # Add one ghost layer in the second direction.
            data_full = mx.concatenate(
                (data_full[:, :1], data_full, data_full[:, -1:]), axis=1
            )

            return (
                data_full[:-2, 1:-1]
                + data_full[2:, 1:-1]
                + data_full[1:-1, :-2]
                + data_full[1:-1, 2:]
                - 4.0 * data_full[1:-1, 1:-1]
            )

        @mx.compile
        def single_euler_step(state_cur: mx.array, dt_step: mx.array) -> mx.array:
            """Perform one explicit Euler step."""
            laplace_c = laplace_2d(state_cur)
            chemical_potential = state_cur**3 - state_cur - laplace_c
            rhs = laplace_2d(chemical_potential)

            return state_cur + dt_step * rhs

        def stepper(state: TField, t_start: float, t_end: float) -> float:
            """Advance the field from ``t_start`` toward ``t_end``."""
            if state.data.ndim != 2:
                msg = "Expected a two-dimensional scalar field"
                raise ValueError(msg)

            duration = float(t_end - t_start)
            steps = max(1, round(duration / dt))

            # This is the public NumPy -> MLX boundary. Avoid conversions inside
            # the compiled function.
            state_mlx = mx.array(
                np.asarray(state.data, dtype=np.float32), dtype=mx.float32
            )
            dt_mlx = mx.array(dt, dtype=mx.float32)

            state_mlx = mx.array(state.data, dtype=mx.float32)
            for _ in range(steps):
                state_mlx = single_euler_step(state_mlx, dt_mlx)

            mx.eval(state_mlx)

            state.data[...] = np.asarray(state_mlx)

            return float(t_start + steps * dt)

        return stepper

    def make_stepper(
        self, state: TField, dt: float
    ) -> Callable[[TField, float, float], float]:
        """Create a fixed-step explicit Euler stepper."""
        if state.grid.num_axes != 2 or state.data.ndim != 2:
            msg = "This solver only supports scalar fields on two-dimensional grids"
            raise ValueError(msg)
        dx = np.asarray(state.grid.discretization)
        if not np.allclose(dx, 1):
            msg = "This minimal implementation assumes unit grid discretization"
            raise ValueError(msg)

        dt = float(dt)
        self.info["dt"] = dt

        if self.backend.implementation == "numba":
            return self._make_stepper_numba(state, dt)
        if self.backend.implementation == "jax":
            return self._make_stepper_jax(state, dt)
        if self.backend.implementation == "torch":
            return self._make_stepper_torch(state, dt)
        if self.backend.implementation == "mlx":
            return self._make_stepper_mlx(state, dt)

        msg = f"Backend {self.backend.implementation} not supported"
        raise NotImplementedError(msg)


def get_problem(
    equation: Literal["diffusion", "cahn-hilliard"] = "cahn-hilliard", size: int = 32
) -> tuple[PDEBase, ScalarField]:
    """Define the problem we're trying to solve.

    Args:
        equation (str):
            Chooses the equation to consider
        size (int):
            The number of grid points along each axis

    Returns:
        A scalar field
    """
    # initialize the grid and random field
    rng = np.random.default_rng(0)
    grid = UnitGrid([size, size], periodic=False)
    field = ScalarField.random_uniform(grid, rng=rng)

    # determine the equation to solve
    if equation == "diffusion":
        eq = DiffusionPDE()
    elif equation == "cahn-hilliard":
        eq = CahnHilliardPDE()
    else:
        msg = f"Undefined equation `{equation}`"
        raise ValueError(msg)
    return eq, field


def get_backends(*names: str) -> list[BackendBase]:
    """Return list of available backends from the given list"""
    available = []
    unavailable = []
    for name in names:
        try:
            backend = get_backend(name)
        except Exception:
            unavailable.append(name)
        else:
            available.append(backend)

    if unavailable:
        print(f"The following backends are unavailable: {', '.join(unavailable)}")
    return available


def get_ground_truth(
    equation: Literal["diffusion", "cahn-hilliard"] = "cahn-hilliard",
    t_range: float = 100,
    size: int = 32,
) -> ScalarField:
    """Generate the ground truth for the setup.

    Args:
        equation (str):
            Chooses the equation to consider
        t_range (float):
            Sets the total duration that should be solved for
        size (int):
            The number of grid points along each axis
    """
    cache_file = GROUND_TRUTH_CACHE / f"{equation}_{t_range}_{size}.hdf"

    if cache_file.exists():
        # read ground truth to cache
        print(f"Loading ground truth from cache: {cache_file}")
        expected = ScalarField.from_file(cache_file)

    else:
        # calculate ground truth
        print("Determine ground truth...")
        eq, field = get_problem(equation, size)
        expected = eq.solve(field, t_range=t_range, dt=1e-4, tracker=["progress"])

        # write ground truth to cache
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        expected.to_file(cache_file)

    return expected


def main(
    equation: Literal["diffusion", "cahn-hilliard"] = "cahn-hilliard",
    t_range: float = 100,
    size: int = 32,
    *,
    backends: tuple[str | BackendBase] = ("auto",),
) -> None:
    """Main routine testing the performance.

    Args:
        equation (str):
            Chooses the equation to consider
        t_range (float):
            Sets the total duration that should be solved for
        size (int):
            The number of grid points along each axis
        backend (str):
            The backend to use
    """
    print("Reports duration in seconds (smaller is better)\n")

    # determine grid, initial state, and the PDE
    eq, field = get_problem(equation, size)
    print(f"GRID: {field.grid}")
    print(f"EQUATION: ∂c/∂t = {eq.expression}")
    print(f"TIME RANGE: t_range={t_range}\n")

    # determine the ground truth
    expected = get_ground_truth(equation, t_range, size)

    for backend in backends:
        backend = get_backend(backend)
        print(f"\nBACKEND = {backend.name}")

        # define all solvers to be tested
        solvers = {
            "Euler, fixed": (1e-3, EulerSolver(eq, adaptive=False, backend=backend)),
            "Euler, adaptive": (1e-3, EulerSolver(eq, adaptive=True, backend=backend)),
            "Runge-Kutta, fixed": (
                1e-2,
                RungeKuttaSolver(eq, adaptive=False, backend=backend),
            ),
            "Runge-Kutta, adaptive": (
                1e-2,
                RungeKuttaSolver(eq, adaptive=True, backend=backend),
            ),
            "Dopri5, fixed": (
                1e-2,
                DormandPrinceSolver(eq, adaptive=False, backend=backend),
            ),
            "Dopri5, adaptive": (
                1e-2,
                DormandPrinceSolver(eq, adaptive=True, backend=backend),
            ),
            # "Implicit": (1e-2, ImplicitSolver(eq, backend=backend)),
            "Runge-Kutta-Legendre, fixed": (
                1e-2,
                RungeKuttaLegendreSolver(eq, adaptive=False, backend=backend),
            ),
            "Runge-Kutta-Legendre, adaptive": (
                1e-2,
                RungeKuttaLegendreSolver(eq, adaptive=True, backend=backend),
            ),
            "Adams-Bashforth": (1e-2, AdamsBashforthSolver(eq, backend=backend)),
            "Crank-Nicolson": (1e-2, CrankNicolsonSolver(eq, backend=backend)),
            "Scipy": (None, ScipySolver(eq, backend=backend)),
        }
        if equation == "cahn-hilliard":
            solvers["Optimized"] = (1e-3, CahnHilliardEulerSolver(eq, backend=backend))

        for name, (dt, solver) in solvers.items():
            # run the simulation with the given solver
            controller = Controller(solver, t_range=t_range, tracker=None)
            try:
                result = controller.run(field, dt=dt)
            except NotImplementedError:
                continue

            # determine the deviation from the ground truth
            error = np.linalg.norm(result.data - expected.data)
            error_str = f"{error:.4g}"

            # report the runtime
            runtime_str = f"{controller.info['profiler']['solver']:.3g}"

            # report information about the time step
            if solver.info.get("dt_adaptive", False):
                stats = solver.info["dt_statistics"]
                dt_str = f"{stats['min']:.3g} .. {stats['max']:.3g}"
            elif solver.info["dt"] is None:
                dt_str = "automatic"
            else:
                dt_str = f"{solver.info['dt']:.3g}"

            print(
                f"{name:>32s}: runtime={runtime_str:8} error={error_str:11} dt={dt_str}"
            )


if __name__ == "__main__":
    main(
        equation="cahn-hilliard",
        t_range=10,
        size=512,
        backends=get_backends(*BACKENDS),
    )


# REFERENCE MEASUREMENTS
#
# The following measurements were done on a Macbook with Apple M4 Pro CPU
#
# GRID: UnitGrid(shape=(512, 512), periodic=[False, False])
# EQUATION: ∂c/∂t = ∇²(c³ - c - ∇²c)
# TIME RANGE: t_range=10
#
# BACKEND = numba
#            Euler, fixed: runtime=25.5     error=0.001197    dt=0.001
#         Euler, adaptive: runtime=2.18     error=0.02341     dt=0.000444 .. 0.116
#      Runge-Kutta, fixed: runtime=11.8     error=0.0001644   dt=0.01
#   Runge-Kutta, adaptive: runtime=4.48     error=0.0002322   dt=0.01 .. 0.0741
#         Adams-Bashforth: runtime=5.55     error=0.00881     dt=0.01
#          Crank-Nicolson: runtime=9.98     error=0.001185    dt=0.01
#                   Scipy: runtime=6.39     error=0.1001      dt=automatic
#               Optimized: runtime=3.96     error=0.001197    dt=0.001
#
# BACKEND = jax
#            Euler, fixed: runtime=11.1     error=0.007732    dt=0.001
#         Euler, adaptive: runtime=1.71     error=0.02276     dt=0.000444 .. 0.122
#      Runge-Kutta, fixed: runtime=4.02     error=0.000173    dt=0.01
#   Runge-Kutta, adaptive: runtime=2.56     error=0.0001873   dt=0.01 .. 0.0741
#         Adams-Bashforth: runtime=3.7      error=0.00881     dt=0.01
#          Crank-Nicolson: runtime=3.48     error=0.001201    dt=0.01
#                   Scipy: runtime=7.06     error=0.09993     dt=automatic
#               Optimized: runtime=6.47     error=0.007568    dt=0.001
#
# BACKEND = torch
#            Euler, fixed: runtime=68.9     error=0.001197    dt=0.001
#         Euler, adaptive: runtime=6        error=0.0234      dt=0.000444 .. 0.116
#      Runge-Kutta, fixed: runtime=31       error=0.0001646   dt=0.01
#   Runge-Kutta, adaptive: runtime=13.9     error=0.0002316   dt=0.01 .. 0.0741
#         Adams-Bashforth: runtime=15.7     error=0.00881     dt=0.01
#          Crank-Nicolson: runtime=40.8     error=0.001185    dt=0.01
#                   Scipy: runtime=12       error=0.1001      dt=automatic
#               Optimized: runtime=38.6     error=0.001197    dt=0.001
#
# BACKEND = torch:mps
#  mps device doesn't support float64, so we use float32 instead
#            Euler, fixed: runtime=0.756    error=0.007871    dt=0.001
#         Euler, adaptive: runtime=0.236    error=0.02411     dt=0.000444 .. 0.131
#      Runge-Kutta, fixed: runtime=0.204    error=0.0001837   dt=0.01
#   Runge-Kutta, adaptive: runtime=0.206    error=0.000247    dt=0.01 .. 0.0741
#         Adams-Bashforth: runtime=0.106    error=0.008811    dt=0.01
#          Crank-Nicolson: runtime=1.03     error=0.001195    dt=0.01
#                   Scipy: runtime=4.61     error=0.1002      dt=automatic
#               Optimized: runtime=1.45     error=0.007579    dt=0.001
