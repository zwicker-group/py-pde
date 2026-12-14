"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import numpy as np
import pytest
from scipy import stats

from pde import (
    CartesianGrid,
    DiffusionPDE,
    MemoryStorage,
    ScalarField,
    UnitGrid,
    get_backend,
)
from pde.solvers import EulerSolver, MilsteinSolver
from pde.tools.misc import module_available

ALL_BACKENDS = [
    "numpy",
    "numba",
    "jax-cpu",
    "jax-cuda",
    "torch-cpu",
    "torch-mps",
    "torch-cuda",
    "mlx",
]


def test_diffusion_single(rng):
    """Test some methods of the simple diffusion model."""
    eq = DiffusionPDE()
    assert isinstance(str(eq), str)
    assert isinstance(repr(eq), str)
    assert not eq.explicit_time_dependence

    grid = UnitGrid([4, 4])
    state = ScalarField.random_uniform(grid, rng=rng)

    field = eq.evolution_rate(state)
    assert isinstance(field, ScalarField)
    assert field.grid == grid


def test_simple_diffusion_value(rng):
    """Test a simple diffusion equation with constant boundaries."""
    grid = CartesianGrid([[0, 1]], [16])
    c = ScalarField.random_uniform(grid, 0, 1, rng=rng)
    eq = DiffusionPDE(bc={"x-": {"value": 0}, "x+": {"value": 1}})
    sol, info = eq.solve(c, t_range=1, dt=0.001, tracker=None, ret_info=True)
    assert isinstance(info, dict)
    np.testing.assert_allclose(sol.data, grid.axes_coords[0], rtol=5e-3)


def test_simple_diffusion_flux_right(rng):
    """Test a simple diffusion equation with flux boundary on the right."""
    grid = CartesianGrid([[0, 1]], [16])
    c = ScalarField.random_uniform(grid, 0, 1, rng=rng)
    eq = DiffusionPDE(bc={"x-": {"value": 0}, "x+": {"derivative": 3}})
    sol = eq.solve(c, t_range=5, dt=0.001, tracker=None)
    np.testing.assert_allclose(sol.data, 3 * grid.axes_coords[0], rtol=5e-3)


def test_simple_diffusion_flux_left(rng):
    """Test a simple diffusion equation with flux boundary on the left."""
    grid = CartesianGrid([[0, 1]], [16])
    c = ScalarField.random_uniform(grid, 0, 1, rng=rng)
    eq = DiffusionPDE(bc={"x-": {"derivative": 2}, "x+": {"value": 0}})
    sol = eq.solve(c, t_range=5, dt=0.001, tracker=None)
    np.testing.assert_allclose(sol.data, 2 - 2 * grid.axes_coords[0], rtol=5e-3)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_diffusion_time_dependent_bcs(backend):
    """Test PDE with time-dependent BCs."""
    field = ScalarField(UnitGrid([3]))

    eq = DiffusionPDE(bc={"value_expression": "Heaviside(t - 1.5)"})

    storage = MemoryStorage()
    eq.solve(
        field,
        t_range=10,
        dt=1e-2,
        adaptive=True,
        backend=backend,
        tracker=storage.tracker(1),
    )

    np.testing.assert_allclose(storage[1].data, 0)
    np.testing.assert_allclose(storage[-1].data, 1, rtol=1e-3)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_diffusion_sde(backend, rng):
    """Test scaling of noise using a stochastic diffusion equation."""
    # we disable diffusivity to have a simple analytical solution
    var_local, t_range = 0.35, 0.1
    eq = DiffusionPDE(diffusivity=0, noise=var_local, rng=rng)
    grid = CartesianGrid([[0, 1000]], 3700)
    field = ScalarField(grid)
    sol = eq.solve(field, t_range=t_range, dt=1e-4, backend=backend, tracker=None)
    var_expected = var_local * t_range / grid.typical_discretization
    dist = stats.norm(scale=np.sqrt(var_expected)).cdf
    if backend.implementation in {"torch", "mlx"}:
        # seem to have weak RNG, so random numbers are not very independent
        assert stats.kstest(np.ravel(sol.data), dist).pvalue > 1e-4
    else:
        assert stats.kstest(np.ravel(sol.data), dist).pvalue > 0.1


@pytest.mark.parametrize("backend", ["mlx"], indirect=True)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("solver_class", [EulerSolver, MilsteinSolver])
def test_mlx_stochastic_stepper_rng(backend, compiled, solver_class, monkeypatch):
    """Test independent, reproducible noise across compiled steps and steppers."""
    monkeypatch.setitem(backend.config, "compile", compiled)
    grid = UnitGrid([4096])
    fields = [ScalarField(grid), ScalarField(grid)]
    steppers = []
    for field in fields:
        eq = DiffusionPDE(diffusivity=0, noise=0.35, rng=np.random.default_rng(42))
        steppers.append(solver_class(eq, backend=backend).make_stepper(field, dt=0.01))

    steppers[0](fields[0], 0, 0.1)
    first_half = fields[0].data.copy()
    steppers[1](fields[1], 0, 0.2)
    steppers[0](fields[0], 0.1, 0.2)

    np.testing.assert_allclose(fields[0].data, fields[1].data, atol=1e-6)
    second_half = fields[0].data - first_half
    assert abs(np.corrcoef(first_half, second_half)[0, 1]) < 0.1
    assert np.var(fields[0].data) == pytest.approx(0.35 * 0.2, rel=0.1)


@pytest.mark.skipif(not module_available("rocket_fft"), reason="requires `rocket-fft`")
@pytest.mark.parametrize("ndim", [1, 2])
def test_diffusion_spectral(ndim, rng):
    """Test spectral operators for simple diffusion model."""
    eq = DiffusionPDE()
    backend = get_backend("numba")
    cur_value = backend.config["use_spectral"]

    backend.config["use_spectral"] = False
    grid1 = CartesianGrid([[0, 1]] * ndim, 128, periodic=True)
    state1 = ScalarField.random_normal(grid1, correlation="gaussian", rng=rng)
    field1 = eq.evolution_rate(state1)

    backend.config["use_spectral"] = True
    grid2 = CartesianGrid([[0, 1]] * ndim, 128, periodic=True)
    state2 = ScalarField(grid2, state1.data)
    field2 = eq.evolution_rate(state2)

    backend.config["use_spectral"] = cur_value

    # results should be close
    thresh = 0.1 * ndim
    np.testing.assert_allclose(
        field1.data, field2.data, atol=thresh * field1.fluctuations, rtol=thresh
    )
    # but not identical!
    assert not np.allclose(field1.data, field2.data)
