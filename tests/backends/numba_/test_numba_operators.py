"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import numba as nb
import numpy as np

from pde import CartesianGrid, ScalarField, UnitGrid


def test_numba_no_bc_operator():
    """Test applying an operator without bcs."""
    grid = UnitGrid(4)
    op = grid.make_operator_no_bc("laplace", backend="numba")
    field = ScalarField.random_uniform(grid)

    @nb.njit
    def f(arr):
        return op(arr)

    assert not any(np.isnan(f(field._data_full)))


def test_numba_operator_cache_bounds():
    """Test that cached operators are not reused for grids with other bounds."""
    data = np.array([0.0, 1.0, 0.0, 0.0])
    for x_min in [-1, -2]:
        grid = CartesianGrid([[x_min, 0]], 4)
        op = grid.make_operator("laplace", bc="derivative", backend="numba")
        dx = grid.discretization[0]
        np.testing.assert_allclose(op(data), np.array([1, -2, 1, 0]) / dx**2)


def test_numba_operator_cache_value_cell():
    """Test that cached operators are not reused for another `value_cell`."""
    data = np.array([1.0, 2.0, 4.0])
    for value_cell in [-1, -2, -1]:
        # set the virtual points to the value of the chosen cell
        bc = {"type": "virtual_point", "value": "value", "value_cell": value_cell}
        op = UnitGrid([3]).make_operator("laplace", bc={"x": bc}, backend="numba")
        ghost = data[value_cell]
        np.testing.assert_allclose(op(data), np.diff(np.r_[ghost, data, ghost], 2))
