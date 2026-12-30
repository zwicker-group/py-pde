"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import numpy as np
import pytest

from pde import PDE, CahnHilliardPDE, DiffusionPDE, ScalarField, UnitGrid
from pde.solvers import Controller, RungeKuttaLegendreSolver


@pytest.mark.parametrize("stages", [3, 9])
def test_rkl_order(stages):
    """Test whether the solver is of second order for a nonautonomous equation."""
    field = ScalarField(UnitGrid([3]), [1, 0.5, -0.3])
    eq = PDE({"u": "sin(3 * t) * u - u**2 + cos(t)"})

    def solve(dt):
        solver = RungeKuttaLegendreSolver(eq, stages=stages, backend="numpy")
        return Controller(solver, t_range=1, tracker=None).run(field, dt=dt).data

    args = {"method": "DOP853", "rtol": 1e-12, "atol": 1e-12}
    expect = eq.solve(field, t_range=1, solver="scipy", tracker=None, **args).data
    errors = [np.abs(solve(dt) - expect).max() for dt in (1 / 32, 1 / 64)]
    assert errors[1] < 1e-4
    assert errors[0] / errors[1] == pytest.approx(4, rel=0.15)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("stages", [3, 9, 15])
def test_rkl_stability(backend, stages, rng):
    """Test whether the solver is stable up to the expected time step."""
    field = ScalarField.random_uniform(UnitGrid([16], periodic=True), rng=rng)
    dt_euler = 0.5  # largest stable time step of the explicit Euler method
    dt = 0.99 * dt_euler * (stages**2 + stages - 2) / 4

    solver = RungeKuttaLegendreSolver(DiffusionPDE(), stages=stages, backend=backend)
    controller = Controller(solver, t_range=1000 * dt, tracker=None)
    result = controller.run(field, dt=dt)

    np.testing.assert_allclose(result.data, field.average, rtol=1e-6)
    assert solver.info["steps"] == 1000


@pytest.mark.parametrize("stages", [3, 9])
def test_rkl_error_estimate(stages):
    """Compare the estimate of the local error to the analytical solution."""
    grid = UnitGrid([32], periodic=True)
    field = ScalarField.from_expression(grid, "sin(2 * pi * x / 8)")
    rate = 4 * np.sin(np.pi / 8) ** 2  # rate at which the discretized mode decays
    dt = 0.1

    solver = RungeKuttaLegendreSolver(DiffusionPDE(), stages=stages, backend="numpy")
    solver._select_backend(field)
    step = solver._make_single_step_error_estimate(field)
    result, error = step(field.data, 0, dt)

    expect = np.abs(result - field.data * np.exp(-rate * dt)).max()
    assert error == pytest.approx(expect, rel=0.05)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_rkl_adaptive(backend, rng):
    """Test adaptive time steps for a stiff equation."""
    field = ScalarField.random_uniform(UnitGrid([32], periodic=True), -1, 1, rng=rng)
    eq = CahnHilliardPDE()
    args = {"t_range": 100, "backend": backend, "tracker": None, "ret_info": True}

    expect, _ = eq.solve(field, solver="runge-kutta", tolerance=1e-6, **args)
    _, info_rk = eq.solve(field, solver="runge-kutta", **args)
    result, info = eq.solve(field, solver="runge-kutta-legendre", **args)

    np.testing.assert_allclose(result.data, expect.data, atol=1e-3)
    assert info["solver"]["dt_adaptive"]
    assert info["solver"]["steps"] < info_rk["solver"]["steps"] / 3


@pytest.mark.parametrize("stages", [1, 4])
def test_rkl_wrong_stages(stages):
    """Test whether a wrong number of stages raises an error."""
    with pytest.raises(ValueError, match="odd number"):
        RungeKuttaLegendreSolver(DiffusionPDE(), stages=stages)


@pytest.mark.parametrize("adaptive", [True, False])
def test_rkl_stochastic(adaptive):
    """Test whether stochastic equations raise an error."""
    eq = DiffusionPDE(noise=1)
    solver = RungeKuttaLegendreSolver(eq, adaptive=adaptive, backend="numpy")
    with pytest.raises(RuntimeError, match="stochastic"):
        solver.make_stepper(ScalarField(UnitGrid([4])), dt=0.1)
