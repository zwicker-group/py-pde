"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import numpy as np
import pytest

from pde import PDE, CartesianGrid, DiffusionPDE, ScalarField, UnitGrid
from pde.backends.numba.utils import random_seed
from pde.solvers import Controller, CrankNicolsonSolver, ImplicitSolver
from pde.solvers.base import ConvergenceError
from pde.tools import mpi


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_implicit_solvers_simple_fixed(backend):
    """Test implicit solvers."""
    grid = UnitGrid([4])
    xs = grid.axes_coords[0]
    field = ScalarField.from_expression(grid, "x")
    eq = PDE({"c": "c"})

    dt = 0.01
    solver = ImplicitSolver(eq, backend=backend)
    controller = Controller(solver, t_range=10.0, tracker=None)
    res = controller.run(field, dt=dt)

    if mpi.is_main:
        np.testing.assert_allclose(res.data, xs * np.exp(10), rtol=0.1)
        assert solver.info["steps"] == pytest.approx(10 / dt, abs=1)
        assert not solver.info.get("dt_adaptive", False)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_implicit_stochastic_solvers(backend, rng):
    """Test simple version of the stochastic implicit solver."""
    field = ScalarField.random_uniform(UnitGrid([16]), -1, 1, rng=rng)
    eq = DiffusionPDE()
    seq = DiffusionPDE(noise=1e-10)

    solver1 = ImplicitSolver(eq, backend=backend)
    c1 = Controller(solver1, t_range=1, tracker=None)
    s1 = c1.run(field, dt=1e-3)

    solver2 = ImplicitSolver(seq, backend=backend)
    c2 = Controller(solver2, t_range=1, tracker=None)
    s2 = c2.run(field, dt=1e-3)

    np.testing.assert_allclose(s1.data, s2.data, rtol=1e-4, atol=1e-4)
    assert not solver1.info["stochastic"]
    assert solver2.info["stochastic"]

    assert not solver1.info.get("dt_adaptive", False)
    assert not solver2.info.get("dt_adaptive", False)


@pytest.mark.parametrize(
    "backend", ["numpy", "numba", "jax-cpu", "torch-cpu"], indirect=True
)
def test_implicit_rejects_noise_realization(backend):
    """Reject the realization interface across implicit solver backends."""
    eq = DiffusionPDE()
    eq.noise_implementation = "realization"
    field = ScalarField(UnitGrid([4]))
    with pytest.raises(NotImplementedError, match="realization"):
        eq.solve(field, t_range=0.1, dt=0.1, solver="implicit", backend=backend)


@pytest.mark.parametrize("backend", ["jax-cpu", "torch-cpu"], indirect=True)
def test_accelerated_implicit_euler_uses_end_time(backend):
    """Evaluate a nonautonomous equation at the end of the implicit step."""
    dt = 0.125
    field = ScalarField(UnitGrid([4]), [1.0, 0.5, 0.0, -0.5])
    solver = ImplicitSolver(PDE({"u": "-0.5*u+t"}), backend=backend)
    result = Controller(solver, t_range=(0.25, 0.375), tracker=None).run(field, dt=dt)
    expected = (field.data + dt * 0.375) / (1 + 0.5 * dt)
    np.testing.assert_allclose(result.data, expected, rtol=1e-5, atol=1e-6)
    assert solver.info["steps"] == 1
    assert solver.info["function_evaluations"] > 1


@pytest.mark.parametrize("backend", ["jax-cpu", "torch-cpu"], indirect=True)
def test_accelerated_implicit_euler_reports_nonconvergence(backend):
    """Raise the same solver error as the NumPy implementation."""
    field = ScalarField(UnitGrid([4]), 1.0)
    solver = ImplicitSolver(PDE({"u": "16*u"}), backend=backend, maxiter=2)
    control = Controller(solver, t_range=0.125, tracker=None)
    with pytest.raises(ConvergenceError, match="Implicit Euler step did not converge"):
        control.run(field, dt=0.125)
    np.testing.assert_array_equal(field.data, 1.0)


@pytest.mark.parametrize(
    ("backend", "solver_class", "noise"),
    [
        ("numpy", ImplicitSolver, 0),
        ("numpy", ImplicitSolver, 1),
        ("numpy", CrankNicolsonSolver, 0),
        ("jax-cpu", ImplicitSolver, 1),
        ("torch-cpu", ImplicitSolver, 1),
    ],
    indirect=["backend"],
)
def test_implicit_solvers_large_time_step(backend, solver_class, noise, rng):
    """Suggest a smaller time step when the iteration does not converge."""
    field = ScalarField.random_uniform(UnitGrid([8]), rng=rng)
    solver = solver_class(DiffusionPDE(noise=noise, rng=rng), backend=backend)
    control = Controller(solver, t_range=1, tracker=None)
    with pytest.raises(ConvergenceError, match="Try a smaller `dt`"):
        control.run(field, dt=1)


@pytest.mark.parametrize("backend", ["jax-cpu", "torch-cpu"], indirect=True)
def test_accelerated_implicit_euler_stochastic_replays_seed(backend):
    """Apply one stochastic increment per step without mutating the input field."""
    field = ScalarField(UnitGrid([8]), 1.0)
    results = []
    for seed in (9, 9, 10):
        equation = DiffusionPDE(
            diffusivity=0.25, noise=0.125, rng=np.random.default_rng(seed)
        )
        solver = ImplicitSolver(equation, backend=backend)
        control = Controller(solver, t_range=0.125, tracker=None)
        results.append(control.run(field, dt=0.03125).data)
        assert solver.info["stochastic"]
        assert solver.info["steps"] == 4
    np.testing.assert_array_equal(results[0], results[1])
    assert np.any(results[0] != results[2])
    np.testing.assert_array_equal(field.data, 1.0)


@pytest.mark.parametrize(
    "backend", ["numpy", "numba", "jax-cpu", "torch-cpu"], indirect=True
)
@pytest.mark.parametrize(
    ("interpretation", "alpha"), [("stratonovich", 0.5), ("anti-ito", 1)]
)
def test_implicit_euler_noise_interpretation(backend, interpretation, alpha):
    """Add the drift term of the noise interpretation to the implicit step."""
    dt = 0.25
    field = ScalarField(CartesianGrid([[0, 2]], 4), [1.0, 1.5, 2.0, 2.5])
    results = []
    for name in ("ito", interpretation):
        random_seed(42)  # the numba backend uses its own random numbers
        equation = PDE(
            {"u": 0},
            noise={"u": "u**2"},
            noise_interpretation=name,
            rng=np.random.default_rng(42),
        )
        solver = ImplicitSolver(equation, backend=backend)
        control = Controller(solver, t_range=dt, tracker=None)
        results.append(control.run(field, dt=dt).data)

    # Both runs use the same random numbers, so only the drift term is different
    expected = alpha * dt * field.data / field.grid.cell_volumes
    np.testing.assert_allclose(results[1] - results[0], expected, rtol=1e-5)
