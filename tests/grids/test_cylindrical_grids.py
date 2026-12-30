"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import itertools

import numpy as np
import pytest

from pde import CartesianGrid, CylindricalSymGrid, GridBase
from pde.fields import ScalarField, Tensor2Field, VectorField
from pde.grids.boundaries.local import NeumannBC


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("r_inner", [0, 2])
def test_cylindrical_grid(periodic, r_inner, rng):
    """Test simple cylindrical grid."""
    grid = CylindricalSymGrid((r_inner, 4), (-1, 2), (8, 9), periodic_z=periodic)
    if r_inner == 0:
        assert grid == CylindricalSymGrid(4, (-1, 2), (8, 9), periodic_z=periodic)
    rs, zs = grid.axes_coords

    assert grid.dim == 3
    assert grid.shape == (8, 9)
    assert grid.length == pytest.approx(3)
    assert grid.discretization[1] == pytest.approx(1 / 3)
    assert grid.face_area == pytest.approx(np.pi * (4**2 - r_inner**2))
    assert grid.volume == pytest.approx(3 * np.pi * (4**2 - r_inner**2))
    assert not grid.uniform_cell_volumes
    assert grid.volume == pytest.approx(grid.integrate(1))
    np.testing.assert_allclose(zs, np.linspace(-1 + 1 / 6, 2 - 1 / 6, 9))

    if r_inner == 0:
        assert grid.discretization[0] == pytest.approx(0.5)
        np.testing.assert_array_equal(grid.discretization, np.array([0.5, 1 / 3]))
        np.testing.assert_allclose(rs, np.linspace(0.25, 3.75, 8))
    else:
        assert grid.discretization[0] == pytest.approx(0.25)
        np.testing.assert_array_equal(grid.discretization, np.array([0.25, 1 / 3]))
        np.testing.assert_allclose(rs, np.linspace(2.125, 3.875, 8))

    assert grid.contains_point(grid.get_random_point(coords="cartesian", rng=rng))
    ps = [grid.get_random_point(coords="cartesian", rng=rng) for _ in range(2)]
    assert all(grid.contains_point(ps))
    ps = grid.get_random_point(coords="cartesian", boundary_distance=1.49, rng=rng)
    assert grid.contains_point(ps)
    assert "laplace" in grid.operators


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("r_inner", [0, 2])
def test_cylindrical_grid_from_bounds(periodic, r_inner):
    """Test creating cylindrical grids with and without a hole from bounds."""
    grid = CylindricalSymGrid((r_inner, 4), (-1, 2), (8, 9), periodic_z=periodic)
    grid2 = CylindricalSymGrid.from_bounds(grid.axes_bounds, grid.shape, grid.periodic)
    assert grid2 == grid
    assert grid2.has_hole == (r_inner > 0)


def test_cylindrical_to_cartesian():
    """Test conversion of cylindrical grid to Cartesian."""
    expr_cyl = "cos(z / 2) / (1 + r**2)"
    expr_cart = expr_cyl.replace("r**2", "(x**2 + y**2)")

    z_range = (-np.pi, 2 * np.pi)
    grid_cyl = CylindricalSymGrid(10, z_range, (16, 33))
    pf_cyl = ScalarField.from_expression(grid_cyl, expression=expr_cyl)

    grid_cart = CartesianGrid([[-7, 7], [-6, 7], z_range], [16, 16, 16])
    pf_cart1 = pf_cyl.interpolate_to_grid(grid_cart)
    pf_cart2 = ScalarField.from_expression(grid_cart, expression=expr_cart)
    np.testing.assert_allclose(pf_cart1.data, pf_cart2.data, atol=0.1)


def test_setting_boundary_conditions():
    """Test various versions of settings bcs for cylindrical grids."""
    grid = CylindricalSymGrid(1, [0, 1], [2, 2], periodic_z=False)
    grid.get_boundary_conditions("auto_periodic_neumann")
    grid.get_boundary_conditions({"r": "derivative", "z": "derivative"})
    with pytest.raises(RuntimeError):
        grid.get_boundary_conditions({"r": "derivative", "z": "periodic"})

    b_inner = NeumannBC(grid, 0, upper=False)
    assert grid.get_boundary_conditions("auto_periodic_neumann")[0].low == b_inner
    assert grid.get_boundary_conditions({"value": 2})[0].low != b_inner

    grid = CylindricalSymGrid(1, [0, 1], [2, 2], periodic_z=True)
    grid.get_boundary_conditions("auto_periodic_neumann")
    grid.get_boundary_conditions({"r": "derivative", "z": "periodic"})
    with pytest.raises(RuntimeError):
        grid.get_boundary_conditions({"r": "derivative", "z": "derivative"})


def test_mixed_derivatives():
    """Test mixed derivatives of scalar fields."""
    grid = CylindricalSymGrid(1, [-1, 0.5], [7, 9])
    field = ScalarField.random_normal(grid, label="c")

    res1 = field.apply("d_dz(d_dr(c))")
    res2 = field.apply("d_dr(d_dz(c))")
    np.testing.assert_allclose(res1.data, res2.data)


def test_coordinate_labels():
    """Test whether components are labeled correctly."""
    grid = CylindricalSymGrid(3, (0, 3), [2, 3])
    vf = VectorField(grid)
    assert vf["r"].label == "r component"
    assert vf["z"].label == "z component"
    assert vf["φ"].label == "φ component"

    tf = Tensor2Field(grid)
    for i, j in itertools.product("rzφ", repeat=2):
        assert tf[i, j].label == f"{i}{j} component"


@pytest.mark.parametrize("radius", [3, (1, 3)])
def test_cylindrical_grid_serialization(radius):
    """Test whether the grid is restored from its state, including an inner radius."""
    grid = CylindricalSymGrid(radius, (0, 2), (8, 4))
    for restored in [grid.copy(), GridBase.from_state(grid.state_serialized)]:
        assert restored == grid
        assert restored.volume == pytest.approx(grid.volume)


@pytest.mark.parametrize(("periodic_z", "dz"), [(False, 2.5), (True, -0.5)])
def test_cylindrical_difference_vector(periodic_z, dz):
    """Test that periodicity wraps z and leaves transverse displacements intact."""
    grid = CylindricalSymGrid(2, (0, 3), (4, 6), periodic_z=periodic_z)
    p1 = np.array([0.0, -1.0, 0.25])
    p2 = np.array([0.0, 1.0, 2.75])
    diff = grid.difference_vector(p1, p2, coords="cartesian")
    np.testing.assert_allclose(diff, [0, 2, dz])
    assert grid.distance([1, 0.25], [1, 2.75]) == pytest.approx(abs(dz))


def test_cylindrical_mirror_points():
    """Test that mirror points are shifted along the z-axis."""
    grid = CylindricalSymGrid(2, (0, 3), (2, 2), periodic_z=True)
    ps = list(grid.iter_mirror_points([1, 2, 1]))
    np.testing.assert_allclose(ps, [[1, 2, -2], [1, 2, 4]])
    ps = list(grid.iter_mirror_points([1, 2, 1], with_self=True))
    np.testing.assert_allclose(ps, [[1, 2, 1], [1, 2, -2], [1, 2, 4]])


@pytest.mark.parametrize("r_inner", [0, 1])
def test_cylindrical_line_projection(r_inner):
    """Test the averages returned by `get_line_data`."""
    grid = CylindricalSymGrid((r_inner, 3), (0, 2), [8, 4])
    field = ScalarField.from_expression(grid, "r**2 + z")

    line_z = field.get_line_data(extract="project_z")
    expected = field.project("r", method="average")
    assert isinstance(line_z["data_y"], np.ndarray)
    np.testing.assert_allclose(line_z["data_y"], expected.data)

    line_r = field.get_line_data(extract="project_r")
    expected = field.project("z", method="average")
    assert isinstance(line_r["data_y"], np.ndarray)
    np.testing.assert_allclose(line_r["data_y"], expected.data)

    field.plot(kind="line", extract="project_z")
    field.plot(kind="line", extract="project_r")
