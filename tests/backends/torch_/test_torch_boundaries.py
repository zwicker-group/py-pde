"""Test boundary conditions in the `torch` backend."""

import platform

import numpy as np
import pytest

pytest.importorskip("torch")
if platform.system() == "Windows":
    pytest.skip("Skip torch tests on Windows", allow_module_level=True)

from pde import PDE, ScalarField, UnitGrid


@pytest.mark.parametrize(
    "bc",
    [
        {"value": np.arange(5.0)},
        {"derivative": np.arange(5.0)},
        {"type": "mixed", "value": np.arange(5.0), "const": np.arange(5.0)},
    ],
)
def test_torch_inhomogeneous_bcs(bc, rng):
    """Test boundary conditions that vary along the boundary."""
    state = ScalarField.random_uniform(UnitGrid([4, 5]), rng=rng)
    eq = PDE({"c": "laplace(c)"}, bc={"x": bc, "y": {"derivative": 0}})
    res = eq.solve(state, 0.05, dt=0.01, backend="torch", tracker=None)
    expect = eq.solve(state, 0.05, dt=0.01, backend="numpy", tracker=None)
    np.testing.assert_allclose(res.data, expect.data, rtol=1e-5)
