"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import logging
import platform

import numpy as np
import pytest

from pde import CartesianGrid, ScalarField, SDEBase, UnitGrid, get_backend, pdes
from pde.solvers import EulerSolver
from pde.tools.misc import module_available


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize(
    "pde_class",
    [
        pdes.AllenCahnPDE,
        pdes.CahnHilliardPDE,
        pdes.DiffusionPDE,
        pdes.KPZInterfacePDE,
        pdes.KuramotoSivashinskyPDE,
        pdes.SwiftHohenbergPDE,
    ],
)
def test_pde_consistency(pde_class, dim, rng):
    """Test some methods of generic PDE models."""
    eq = pde_class()
    assert isinstance(str(eq), str)
    assert isinstance(repr(eq), str)

    # get ground truth from numpy implementation
    grid = UnitGrid([4] * dim)
    state = ScalarField.random_uniform(grid, rng=rng)
    field = eq.evolution_rate(state)
    assert field.grid == grid

    # compare numba to numpy implementation
    if module_available("numba"):
        rhs = eq.make_pde_rhs(state, backend="numba")
        res = rhs(state.data, 0)
        # use reduced tolerance to support potential float32 devices
        np.testing.assert_allclose(field.data, res, rtol=5e-6)

    # compare torch to numpy implementation
    if module_available("torch") and platform.system() != "Windows":
        rhs = eq.make_pde_rhs(state, backend="torch")
        res = get_backend("torch")._apply_function(rhs, state.data, 0)
        # use reduced tolerance to support potential float32 devices
        np.testing.assert_allclose(field.data, res, rtol=5e-6)

    # compare jax to numpy implementation
    if module_available("jax"):
        rhs = eq.make_pde_rhs(state, backend="jax")
        res = get_backend("jax")._apply_function(rhs, state.data, 0)
        # use reduced tolerance to support potential float32 devices
        np.testing.assert_allclose(field.data, res, rtol=5e-6)

    # compare to generic implementation
    assert isinstance(eq.expression, str)
    eq2 = pdes.PDE({"c": eq.expression})
    np.testing.assert_allclose(field.data, eq2.evolution_rate(state).data)


def test_kpz_interface_exact_solution():
    """Compare the KPZ equation to the solution of the Cole–Hopf transformation."""
    nu, lmbda = 0.5, 1.5
    grid = CartesianGrid([[0, 2 * np.pi]], 64, periodic=True)
    x = grid.axes_coords[0]

    def height(t):
        # exp(lmbda * h / (2 * nu)) obeys the diffusion equation
        return 2 * nu / lmbda * np.log(2 + np.cos(x) * np.exp(-nu * t))

    eq = pdes.KPZInterfacePDE(nu=nu, lmbda=lmbda)
    result = eq.solve(ScalarField(grid, height(0)), t_range=1, dt=1e-3, tracker=None)
    np.testing.assert_allclose(result.data, height(1), atol=1e-3)


@pytest.mark.parametrize("backend", ["numba", "torch", "jax"], indirect=True)
def test_kuramoto_sivashinsky_inhomogeneous_bc(backend):
    """Test that `bc_lap` is applied to the Laplacian of the field."""
    eq = pdes.KuramotoSivashinskyPDE(bc={"value": 0}, bc_lap={"value": 1})
    state = ScalarField(UnitGrid([4]))
    # the Laplacian of the zero field vanishes, so only the boundary values of
    # `bc_lap` contribute to `-laplace(laplace(c))`
    expected = [-2, 0, 0, -2]
    np.testing.assert_allclose(eq.evolution_rate(state).data, expected)

    rhs = eq.make_pde_rhs(state, backend=backend)
    res = backend._apply_function(rhs, state.data, 0)
    np.testing.assert_allclose(res, expected)


def test_pde_automatic_adaptive_solver():
    """Test whether adaptive solver is enabled as expected."""
    eq = pdes.DiffusionPDE()
    state = ScalarField(UnitGrid([2]))
    args = {"state": state, "t_range": 0.01, "backend": "numpy", "tracker": None}

    eq.solve(**args)
    assert eq.diagnostics["solver"]["dt_adaptive"]

    eq.solve(dt=0.01, **args)
    assert not eq.diagnostics["solver"]["dt_adaptive"]

    eq.solve(solver=EulerSolver, **args)
    assert not eq.diagnostics["solver"]["dt_adaptive"]

    eq.solve(solver="implicit", **args)
    assert not eq.diagnostics["solver"]["dt_adaptive"]


def test_unavailable_noise_drift(caplog):
    """Test whether we detect problematic noise interpretations."""

    class MySDE(SDEBase):
        use_noise_realization = True

        def evolution_rate(state, t):
            return state

    with caplog.at_level(logging.WARNING):
        MySDE(noise_interpretation="stratonovich")
    assert "drift term" in caplog.text
