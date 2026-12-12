#!/usr/bin/env python3
"""This script tests the performance of different solvers."""

import sys
from pathlib import Path
from typing import Literal

# determine path of the `py-pde` package
PACKAGE_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_PATH))

# determine path of the cache for the ground truth of simulations
GROUND_TRUTH_CACHE = Path(__file__).resolve().parent / "_cache" / "solver_ground_truth"

import numpy as np

from pde import (
    CahnHilliardPDE,
    Controller,
    DiffusionPDE,
    PDEBase,
    ScalarField,
    UnitGrid,
)
from pde.backends.base import BackendBase
from pde.solvers import (
    AdamsBashforthSolver,
    CrankNicolsonSolver,
    EulerSolver,
    RungeKuttaSolver,
    ScipySolver,
)


def get_problem(
    equation: Literal["diffusion", "cahn-hilliard"] = "cahn-hilliard",
    t_range: float = 100,
    size: int = 32,
) -> tuple[PDEBase, ScalarField]:
    """Define the problem we're trying to solve.

    Args:
        equation (str):
            Chooses the equation to consider
        t_range (float):
            Sets the total duration that should be solved for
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
        eq, field = get_problem(equation, t_range, size)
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
    eq, field = get_problem(equation, t_range, size)
    print(f"GRID: {field.grid}")
    print(f"EQUATION: ∂c/∂t = {eq.expression}")
    print(f"TIME RANGE: t_range={t_range}\n")

    # determine the ground truth
    expected = get_ground_truth(equation, t_range, size)

    for backend in backends:
        backend_name = backend.name if isinstance(backend, BackendBase) else backend
        print(f"\nBACKEND = {backend_name}")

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
            # "Implicit": (1e-2, ImplicitSolver(eq, backend=backend)),
            "Adams-Bashforth": (1e-2, AdamsBashforthSolver(eq, backend=backend)),
            "Crank-Nicolson": (1e-2, CrankNicolsonSolver(eq, backend=backend)),
            "Scipy": (None, ScipySolver(eq, backend=backend)),
        }

        for name, (dt, solver) in solvers.items():
            # run the simulation with the given solver
            controller = Controller(solver, t_range=t_range, tracker=None)
            result = controller.run(field, dt=dt)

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
                f"{name:>23s}: runtime={runtime_str:8} error={error_str:11} dt={dt_str}"
            )


if __name__ == "__main__":
    main(
        equation="cahn-hilliard",
        t_range=10,
        size=512,
        backends=["numba", "jax", "torch", "torch:mps"],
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
#            Euler, fixed: runtime=25.3     error=0.001197    dt=0.001
#         Euler, adaptive: runtime=2.15     error=0.02341     dt=0.000444 .. 0.116
#      Runge-Kutta, fixed: runtime=11.5     error=0.0001644   dt=0.01
#   Runge-Kutta, adaptive: runtime=4.4      error=0.0002322   dt=0.01 .. 0.0741
#         Adams-Bashforth: runtime=5.3      error=0.00881     dt=0.01
#          Crank-Nicolson: runtime=9.69     error=0.001185    dt=0.01
#                   Scipy: runtime=6.36     error=0.1001      dt=automatic

# BACKEND = jax
#            Euler, fixed: runtime=10.4     error=0.007732    dt=0.001
#         Euler, adaptive: runtime=1.69     error=0.02276     dt=0.000444 .. 0.122
#      Runge-Kutta, fixed: runtime=3.95     error=0.000173    dt=0.01
#   Runge-Kutta, adaptive: runtime=2.5      error=0.0001873   dt=0.01 .. 0.0741
#         Adams-Bashforth: runtime=3.23     error=0.00881     dt=0.01
#          Crank-Nicolson: runtime=3.21     error=0.001201    dt=0.01
#                   Scipy: runtime=5.91     error=0.09993     dt=automatic

# BACKEND = torch
#            Euler, fixed: runtime=68       error=0.001197    dt=0.001
#         Euler, adaptive: runtime=5.98     error=0.0234      dt=0.000444 .. 0.116
#      Runge-Kutta, fixed: runtime=30.5     error=0.0001646   dt=0.01
#   Runge-Kutta, adaptive: runtime=13.7     error=0.0002316   dt=0.01 .. 0.0741
#         Adams-Bashforth: runtime=15.5     error=0.00881     dt=0.01
#          Crank-Nicolson: runtime=39.4     error=0.001185    dt=0.01
#                   Scipy: runtime=11.4     error=0.1001      dt=automatic

# BACKEND = torch:mps
#  mps device doesn't support float64, so we use float32 instead
#            Euler, fixed: runtime=0.838    error=0.007871    dt=0.001
#         Euler, adaptive: runtime=0.252    error=0.02411     dt=0.000444 .. 0.131
#      Runge-Kutta, fixed: runtime=0.22     error=0.0001837   dt=0.01
#   Runge-Kutta, adaptive: runtime=0.253    error=0.000247    dt=0.01 .. 0.0741
#         Adams-Bashforth: runtime=0.108    error=0.008811    dt=0.01
#          Crank-Nicolson: runtime=0.989    error=0.001195    dt=0.01
#                   Scipy: runtime=4.08     error=0.1002      dt=automatic
