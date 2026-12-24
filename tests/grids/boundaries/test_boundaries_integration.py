"""Test general boundary conditions in multiple backend."""

import numpy as np
import pytest

from pde import PDE, ScalarField, UnitGrid

ALL_BACKENDS = [
    "numba",
    "jax-cpu",
    "jax-gpu",
    "torch-cpu",
    "torch-mps",
    "torch-cuda",
    "mlx",
]


@pytest.mark.parametrize(
    "bc",
    [
        {"value": np.arange(5.0)},
        {"derivative": np.arange(5.0)},
        {"type": "mixed", "value": np.arange(5.0), "const": np.arange(5.0)},
    ],
)
@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_inhomogeneous_bcs(bc, backend, rng):
    """Test boundary conditions that vary along the boundary."""
    state = ScalarField.random_uniform(UnitGrid([4, 5]), rng=rng)
    eq = PDE({"c": "laplace(c)"}, bc={"x": bc, "y": {"derivative": 0}})
    res = eq.solve(state, 0.05, dt=0.01, backend=backend, tracker=None)
    expect = eq.solve(state, 0.05, dt=0.01, backend="numpy", tracker=None)
    np.testing.assert_allclose(res.data, expect.data, rtol=1e-5)
