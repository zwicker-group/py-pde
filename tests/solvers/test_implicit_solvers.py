"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import numpy as np
import pytest

from pde import PDE, DiffusionPDE, ScalarField, UnitGrid
from pde.solvers import Controller, ImplicitSolver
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
