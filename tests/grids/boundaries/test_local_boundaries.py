"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from collections import namedtuple

import numpy as np
import pytest

from pde import (
    CartesianGrid,
    DiffusionPDE,
    PolarSymGrid,
    ScalarField,
    UnitGrid,
    get_backend,
)
from pde.grids._mesh import GridMesh
from pde.grids.boundaries.local import (
    _MPIBC,
    BCBase,
    BCDataError,
    ExpressionValueBC,
    _get_arr_1d,
    registered_boundary_condition_classes,
    registered_boundary_condition_names,
)
from pde.tools.typing import TimeArgs


def test_get_arr_1d():
    """Test the _get_arr_1d function."""
    # 1D
    a = np.arange(3)
    arr_1d, i, bc_idx = _get_arr_1d(a, [1], 0)
    assert i == 1
    assert bc_idx == (...,)
    np.testing.assert_equal(arr_1d, a)

    # 2D
    a = np.arange(4).reshape(2, 2)
    arr_1d, i, bc_idx = _get_arr_1d(a, [0, 0], 0)
    assert i == 0
    assert bc_idx == (..., 0)
    np.testing.assert_equal(arr_1d, a[:, 0])

    arr_1d, i, bc_idx = _get_arr_1d(a, [1, 1], 1)
    assert i == 1
    assert bc_idx == (..., 1)
    np.testing.assert_equal(arr_1d, a[1, :])

    # 3d
    a = np.arange(8).reshape(2, 2, 2)
    arr_1d, i, bc_idx = _get_arr_1d(a, [0, 0, 0], 0)
    assert i == 0
    assert bc_idx == (..., 0, 0)
    np.testing.assert_equal(arr_1d, a[:, 0, 0])

    arr_1d, i, bc_idx = _get_arr_1d(a, [1, 1, 0], 1)
    assert i == 1
    assert bc_idx == (..., 1, 0)
    np.testing.assert_equal(arr_1d, a[1, :, 0])

    arr_1d, i, bc_idx = _get_arr_1d(a, [1, 1, 0], 2)
    assert i == 0
    assert bc_idx == (..., 1, 1)
    np.testing.assert_equal(arr_1d, a[1, 1, :])


def test_match_data_shape():
    """Test `_match_data_shape` method."""
    grid = UnitGrid([3, 3])
    bc = BCBase.from_data(grid, 0, upper=False, rank=1, data="value")
    assert bc._match_data_shape(1).shape == (1, 1)
    assert bc._match_data_shape([1]).shape == (1, 1)
    assert bc._match_data_shape([[1]]).shape == (1, 1)
    assert bc._match_data_shape([1, 2]).shape == (2, 1)  # interpret as vector
    assert bc._match_data_shape([1, 2, 3]).shape == (1, 3)  # interpret as spatial
    assert bc._match_data_shape(np.ones((2, 3))).shape == (2, 3)  # interpret fully
    with pytest.raises(RuntimeError):
        bc._match_data_shape([[1, 2]])  # wrong spatial axis
    with pytest.raises(RuntimeError):
        bc._match_data_shape([[1], [2], [3]])  # wrong vector dim


def test_individual_boundaries():
    """Test setting individual boundaries."""
    g = UnitGrid([2])
    for data in [
        "value",
        {"value": 1},
        {"type": "value", "value": 1},
        "derivative",
        {"derivative": 1},
        {"type": "derivative", "value": 1},
        {"mixed": 1},
        {"type": "mixed", "value": 1},
        "extrapolate",
    ]:
        bc = BCBase.from_data(g, 0, upper=True, data=data, rank=0)

        assert isinstance(str(bc), str)
        assert isinstance(repr(bc), str)
        assert "field" in bc.get_mathematical_representation("field")
        assert bc.rank == 0
        assert bc.homogeneous
        bc.check_value_rank(0)
        with pytest.raises(RuntimeError):
            bc.check_value_rank(1)

        for bc_copy in [BCBase.from_data(g, 0, upper=True, data=bc, rank=0), bc.copy()]:
            assert bc == bc_copy


def test_individual_boundaries_multidimensional():
    """Test setting individual boundaries in 2D."""
    g2 = UnitGrid([2, 3])
    bc = BCBase.from_data(g2, 0, True, {"type": "value", "value": [1, 2]}, rank=1)

    assert isinstance(str(bc), str)
    assert isinstance(repr(bc), str)
    assert "field" in bc.get_mathematical_representation("field")
    assert bc.rank == 1
    assert bc.homogeneous
    assert bc.axis_coord == 2
    bc.check_value_rank(1)
    with pytest.raises(RuntimeError):
        bc.check_value_rank(0)

    for bc_copy in [BCBase.from_data(g2, 0, upper=True, data=bc, rank=1), bc.copy()]:
        assert bc == bc_copy


def test_virtual_points():
    """Test the calculation of virtual points."""
    g = UnitGrid([2])
    data = np.array([1, 2])

    # test constant boundary conditions
    bc = BCBase.from_data(g, 0, False, {"type": "value", "value": 1})
    assert bc.get_virtual_point(data) == pytest.approx(1)
    assert not bc.value_is_linked
    bc = BCBase.from_data(g, 0, True, {"type": "value", "value": 1})
    assert bc.get_virtual_point(data) == pytest.approx(0)
    assert not bc.value_is_linked

    # test derivative boundary conditions (wrt to outwards derivative)
    for up, b, val in [
        (False, {"type": "derivative", "value": -1}, 0),
        (True, {"type": "derivative", "value": 1}, 3),
        (False, "extrapolate", 0),
        (True, "extrapolate", 3),
        (False, {"type": "mixed", "value": 4, "const": 1}, 0),
        (True, {"type": "mixed", "value": 2, "const": 4}, 2),
    ]:
        bc = BCBase.from_data(g, 0, up, b)
        assert bc.upper == up
        assert bc.get_virtual_point(data) == pytest.approx(val)
        assert not bc.value_is_linked

    # test curvature for y = 4 * x**2
    data = np.array([1, 9])
    bc = BCBase.from_data(g, 0, False, {"type": "curvature", "value": 8})
    assert bc.get_virtual_point(data) == pytest.approx(1)
    assert not bc.value_is_linked
    bc = BCBase.from_data(g, 0, True, {"type": "curvature", "value": 8})
    assert bc.get_virtual_point(data) == pytest.approx(25)
    assert not bc.value_is_linked


@pytest.mark.parametrize("upper", [False, True])
def test_virtual_points_linked_data(upper):
    """Test the calculation of virtual points with linked_data."""
    g = UnitGrid([2, 2])
    point = (1, 1) if upper else (0, 0)
    data = np.zeros(g.shape)

    # test constant boundary conditions
    bc_data = np.array([1, 1])
    bc = BCBase.from_data(g, 0, upper, {"type": "value", "value": bc_data})
    assert not bc.value_is_linked
    bc.link_value(bc_data)
    assert bc.value_is_linked
    bc_data[:] = 3
    assert bc.get_virtual_point(data, point) == pytest.approx(6)

    # test derivative boundary conditions (wrt to outwards derivative)
    bc = BCBase.from_data(g, 0, upper, {"type": "derivative", "value": bc_data})
    assert not bc.value_is_linked
    bc.link_value(bc_data)
    assert bc.value_is_linked
    bc_data[:] = 4
    assert bc.get_virtual_point(data, point) == pytest.approx(4)


@pytest.mark.parametrize("value", [0, [1, 2]])
def test_mixed_condition_rejects_linked_value(value):
    """Test mixed boundary values cannot be linked."""
    grid = UnitGrid([2, 2])
    bc = BCBase.from_data(grid, 0, False, {"type": "mixed", "value": value, "const": 3})
    original_value = bc.value.copy()
    original_const = bc.const.copy()

    with pytest.raises(NotImplementedError, match="mixed boundary conditions"):
        bc.link_value(np.array([3, 4]))

    assert not bc.value_is_linked
    np.testing.assert_array_equal(bc.value, original_value)
    np.testing.assert_array_equal(bc.const, original_const)


def test_mixed_condition():
    """Test the calculation of virtual points."""
    g = UnitGrid([2])
    data = np.array([1, 2])

    for upper in [True, False]:
        bc1 = BCBase.from_data(g, 0, upper, {"type": "mixed", "value": 0, "const": 2})
        bc2 = BCBase.from_data(g, 0, upper, {"derivative": 2})
        assert bc1.get_virtual_point(data) == pytest.approx(bc2.get_virtual_point(data))

    bc = BCBase.from_data(g, 0, False, {"type": "mixed", "value": np.inf})
    assert bc.get_virtual_point(data) == pytest.approx(-1)
    bc = BCBase.from_data(g, 0, True, {"type": "mixed", "value": np.inf})
    assert bc.get_virtual_point(data) == pytest.approx(-2)

    g = UnitGrid([2, 2])
    data = np.ones(g.shape)
    bc = BCBase.from_data(
        g, 0, False, {"type": "mixed", "value": [1, 2], "const": [3, 4]}
    )
    assert bc.get_virtual_point(data, (0, 0)) == pytest.approx(2 + 1 / 3)
    assert bc.get_virtual_point(data, (0, 1)) == pytest.approx(2)


def test_inhomogeneous_bcs_1d():
    """Test inhomogeneous boundary conditions in 1D grids."""
    g = UnitGrid([2])
    data = np.ones((2,))  # field is 1 everywhere

    # first order bc
    bc_x = BCBase.from_data(g, 0, True, {"value": "x**2"})
    assert isinstance(str(bc_x), str)
    assert bc_x.rank == 0
    assert bc_x.axis_coord == 2
    assert bc_x.get_virtual_point(data, (1,)) == pytest.approx(7.0)

    # test lower bc
    bc_x = BCBase.from_data(g, 0, False, {"value": "x**2"})
    assert bc_x.rank == 0
    assert bc_x.axis_coord == 0
    assert bc_x.get_virtual_point(data, (0,)) == pytest.approx(-1.0)


def test_inhomogeneous_bcs_2d():
    """Test inhomogeneous boundary conditions in 2D grids."""
    g = UnitGrid([2, 2])
    data = np.ones((2, 2))

    # first order bc
    bc_x = BCBase.from_data(g, 0, True, {"value": "y"})
    assert isinstance(str(bc_x), str)
    assert bc_x.rank == 0
    assert bc_x.axis_coord == 2
    assert bc_x.get_virtual_point(data, (1, 0)) == pytest.approx(0)
    assert bc_x.get_virtual_point(data, (1, 1)) == pytest.approx(2)

    # second order bc
    bc_x = BCBase.from_data(g, 0, True, {"curvature": "y"})
    assert isinstance(str(bc_x), str)
    assert bc_x.rank == 0
    assert bc_x.axis_coord == 2
    assert bc_x.get_virtual_point(data, (1, 0)) == pytest.approx(1.5)
    assert bc_x.get_virtual_point(data, (1, 1)) == pytest.approx(2.5)

    # test lower bc
    bc_x = BCBase.from_data(g, 0, False, {"curvature": "y"})
    assert bc_x.axis_coord == 0


@pytest.mark.slow
@pytest.mark.parametrize("expr", ["1", "x + y**2"])
def test_expression_bc_setting_value(expr, rng):
    """Test boundary conditions that use an expression."""
    grid = CartesianGrid([[0, 1], [0, 1]], 4)

    if expr == "1":

        def func(adjacent_value, dx, x, y, t):
            return 1

    elif expr == "x + y**2":

        def func(adjacent_value, dx, x, y, t):
            return x + y**2

    bc1 = grid.get_boundary_conditions({"value": expr})
    bc2 = grid.get_boundary_conditions({"value_expression": expr})
    bc3 = grid.get_boundary_conditions({"value_expression": func})
    bc4 = grid.get_boundary_conditions({"virtual_point": f"2 * ({expr}) - value"})
    bcs = [bc1, bc2, bc3, bc4]

    field = ScalarField.random_uniform(grid, rng=rng)
    f_ref = field.copy()
    f_ref.set_ghost_cells(bc1)

    for bc in bcs:
        f1 = field.copy()
        f1.set_ghost_cells(bc)
        np.testing.assert_almost_equal(f_ref._data_full, f1._data_full)

        f2 = field.copy()
        get_backend("numba").make_ghost_cell_setter(bc)(f2._data_full)
        np.testing.assert_almost_equal(f_ref._data_full, f2._data_full)


@pytest.mark.parametrize("expr", ["1", "x + y**2"])
def test_expression_bc_setting_derivative(expr, rng):
    """Test boundary conditions that use an expression."""
    grid = CartesianGrid([[0, 1], [0, 1]], 4)

    if expr == "1":

        def func(adjacent_value, dx, x, y, t):
            return 1

    elif expr == "x + y**2":

        def func(adjacent_value, dx, x, y, t):
            return x + y**2

    bc1 = grid.get_boundary_conditions({"derivative": expr})
    bc2 = grid.get_boundary_conditions({"derivative_expression": expr})
    bc3 = grid.get_boundary_conditions({"derivative_expression": func})
    bcs = [bc1, bc2, bc3]

    field = ScalarField.random_uniform(grid, rng=rng)
    f_ref = field.copy()
    f_ref.set_ghost_cells(bc1)

    for bc in bcs:
        f1 = field.copy()
        f1.set_ghost_cells(bc)
        np.testing.assert_almost_equal(f_ref._data_full, f1._data_full)

        f2 = field.copy()
        get_backend("numba").make_ghost_cell_setter(bc)(f2._data_full)
        np.testing.assert_almost_equal(f_ref._data_full, f2._data_full)


@pytest.mark.parametrize(("value_expr", "const_expr"), [("1", "1"), ("x", "y**2")])
def test_expression_bc_setting_mixed(value_expr, const_expr, rng):
    """Test boundary conditions that use an expression."""
    grid = CartesianGrid([[0, 1], [0, 1]], 4)

    if value_expr == "1":

        def value_func(adjacent_value, dx, x, y, t):
            return 1

    elif value_expr == "x":

        def value_func(adjacent_value, dx, x, y, t):
            return x

    if const_expr == "1":

        def const_func(adjacent_value, dx, x, y, t):
            return 1

    elif const_expr == "y**2":

        def const_func(adjacent_value, dx, x, y, t):
            return y**2

    bc1 = grid.get_boundary_conditions(
        {"type": "mixed", "value": value_expr, "const": const_expr}
    )
    bc2 = grid.get_boundary_conditions(
        {"type": "mixed_expr", "value": value_expr, "const": const_expr}
    )
    bc3 = grid.get_boundary_conditions(
        {"type": "mixed_expr", "value": value_func, "const": const_func}
    )
    bcs = [bc1, bc2, bc3]

    field = ScalarField.random_uniform(grid, rng=rng)
    f_ref = field.copy()
    f_ref.set_ghost_cells(bc1)

    for bc in bcs:
        f1 = field.copy()
        f1.set_ghost_cells(bc)
        np.testing.assert_almost_equal(f_ref._data_full, f1._data_full)

        f2 = field.copy()
        get_backend("numba").make_ghost_cell_setter(bc)(f2._data_full)
        np.testing.assert_almost_equal(f_ref._data_full, f2._data_full)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_expression_bc_operator(dim):
    """Test boundary conditions that use an expression in an operator."""
    grid = CartesianGrid([[0, 1]] * dim, 4)
    bc1 = grid.get_boundary_conditions({"value": 1})
    bc2 = grid.get_boundary_conditions({"virtual_point": "2 - value"})
    assert "field" in bc2.get_mathematical_representation("field")

    field = ScalarField(grid, 1)

    result = field.laplace(bc1)
    np.testing.assert_allclose(result.data, 0.0)
    result = field.laplace(bc2)
    np.testing.assert_allclose(result.data, 0.0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_expression_bc_value(dim):
    """Test boundary conditions that use an expression to calculate the value."""

    def unity(*args):
        return 1

    grid = CartesianGrid([[0, 1]] * dim, 4)
    bc1 = grid.get_boundary_conditions({"value": 1})
    bc2 = grid.get_boundary_conditions({"value_expression": "1"})
    bc3 = grid.get_boundary_conditions({"value_expression": unity})
    assert "field" in bc2.get_mathematical_representation("field")

    field = ScalarField(grid, 1)

    result = field.laplace(bc1)
    np.testing.assert_allclose(result.data, 0.0)
    result = field.laplace(bc2)
    np.testing.assert_allclose(result.data, 0.0)
    result = field.laplace(bc3)
    np.testing.assert_allclose(result.data, 0.0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_expression_bc_derivative(dim):
    """Test boundary conditions that use an expression to calculate the derivative."""

    def zeros(*args):
        return 0

    grid = CartesianGrid([[0, 1]] * dim, 4)
    bc1 = grid.get_boundary_conditions({"derivative": 0})
    bc2 = grid.get_boundary_conditions({"derivative_expression": "0"})
    bc3 = grid.get_boundary_conditions({"derivative_expression": zeros})
    assert "field" in bc2.get_mathematical_representation("field")

    field = ScalarField(grid, 1)

    result = field.laplace(bc1)
    np.testing.assert_allclose(result.data, 0.0)
    result = field.laplace(bc2)
    np.testing.assert_allclose(result.data, 0.0)
    result = field.laplace(bc3)
    np.testing.assert_allclose(result.data, 0.0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_expression_bc_mixed(dim):
    """Test boundary conditions that use an expression to calculate the derivative."""

    def zeros(*args):
        return 0

    grid = CartesianGrid([[0, 1]] * dim, 4)
    bc1 = grid.get_boundary_conditions({"mixed": 0})
    bc2 = grid.get_boundary_conditions({"mixed_expression": "0"})
    bc3 = grid.get_boundary_conditions({"mixed_expression": zeros})
    assert "field" in bc2.get_mathematical_representation("field")

    field = ScalarField(grid, 1)

    result = field.laplace(bc1)
    np.testing.assert_allclose(result.data, 0.0)
    result = field.laplace(bc2)
    np.testing.assert_allclose(result.data, 0.0)
    result = field.laplace(bc3)
    np.testing.assert_allclose(result.data, 0.0)


def test_expression_invalid_args():
    """Test boundary conditions use an expression with invalid data."""
    grid = CartesianGrid([[0, 1]], 4)
    with pytest.raises(BCDataError):
        grid.get_boundary_conditions({"derivative_expression": "unknown(x)"})


def test_expression_bc_polar_grid():
    """Test whether expression BCs work on polar grids."""
    grid = PolarSymGrid(radius=1, shape=8)
    bc = {"r-": {"value": 1}, "r+": {"value_expression": "1"}}
    bcs = grid.get_boundary_conditions(bc)

    state = ScalarField.from_expression(grid, "0")
    bcs.set_ghost_cells(state._data_full)
    np.testing.assert_allclose(state.data, 0)
    assert state._data_full[0] == state._data_full[-1] == 2

    state._data_full[...] = 0
    bc_setter = get_backend("numba").make_ghost_cell_setter(bcs)
    bc_setter(state._data_full)
    np.testing.assert_allclose(state.data, 0)
    assert state._data_full[0] == state._data_full[-1] == 2


@pytest.mark.parametrize(
    ("bc1", "bc2"),
    [
        ({"value_expression": "x"}, {"value_expression": "2 * x"}),
        (
            {"type": "value_expression", "value": "value", "value_cell": -1},
            {"type": "value_expression", "value": "value", "value_cell": -2},
        ),
        ({"type": "user_value"}, {"type": "user_derivative"}),
    ],
)
def test_bc_equality_without_const_value(bc1, bc2):
    """Test comparing boundary conditions that do not store a constant value."""
    grid = UnitGrid([4])
    bcs = grid.get_boundary_conditions(bc1)
    assert bcs == grid.get_boundary_conditions(bc1)
    assert bcs != grid.get_boundary_conditions(bc2)
    assert bcs != grid.get_boundary_conditions("value")


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("compiled", [True, False])
def test_expression_bc_specific_value(dim, compiled):
    """Test boundary conditions that use a value at a different position."""
    n = 2
    grid = CartesianGrid([[0, 1]] * dim, n)

    for i in range(-n - 1, n + 1):
        bc = {"type": "value_expression", "value": "value", "value_cell": i}

        bcs = {"x-": bc, "x+": "value"}
        if dim == 2:
            bcs["y"] = "value"
        bcs = grid.get_boundary_conditions(bcs)

        assert isinstance(bcs["left"], ExpressionValueBC)
        assert "field" in bcs["left"].get_mathematical_representation("field")
        assert "value_cell" in repr(bcs["left"])

        # set linearly increasing field
        field = ScalarField(grid, np.arange(n))
        field.data = field.data.T

        # determine function that sets the ghost cells
        if compiled:

            def set_bcs():
                get_backend("numba").make_ghost_cell_setter(bcs)(field._data_full)  # noqa: B023

        else:

            def set_bcs():
                field.set_ghost_cells(bcs)  # noqa: B023

        if i < -n or i > n - 1:
            # check ut-of-bounds errors
            with pytest.raises(IndexError):
                set_bcs()
        else:
            set_bcs()
            if dim == 1:
                np.testing.assert_allclose(field._data_full[0], field.data[i])
            else:
                np.testing.assert_allclose(field._data_full[0, 1:-1], field.data[i, :])


def test_expression_bc_user_func():
    """Test user functions in boundary expressions."""
    grid = UnitGrid([2])
    bc1 = grid.get_boundary_conditions({"virtual_point": "sin(value)"})
    bc2 = grid.get_boundary_conditions(
        {
            "type": "virtual_point",
            "value": "func(value)",
            "user_funcs": {"func": np.sin},
        }
    )
    for bc in [bc1, bc2]:
        field = ScalarField(grid, [1, 2])
        field.set_ghost_cells(bc)
        assert field._data_full[0] == pytest.approx(np.sin(1)), bc
        assert field._data_full[-1] == pytest.approx(np.sin(2)), bc


@pytest.mark.parametrize("dim", [1, 2])
def test_expression_bc_user_func_nojit(dim):
    """Test user functions in boundary expressions that cannot be compiled."""
    grid = UnitGrid([3] * dim)

    class C:
        def __call__(self, value):
            return value

    if dim == 1:

        def func(value, dx, x, t):
            return C()(value)

    elif dim == 2:

        def func(value, dx, x, y, t):
            return C()(value)

    bc = {"value_expression": func}

    # check setting boundary conditions using compiled setup
    bcs = grid.get_boundary_conditions(bc)
    field = ScalarField(grid, 1)
    get_backend("numba").make_ghost_cell_setter(bcs)(field._data_full)
    if dim == 1:
        np.testing.assert_allclose(field._data_full, 1)
    else:
        np.testing.assert_allclose(field._data_full[1:-1, :], 1)
        np.testing.assert_allclose(field._data_full[:, 1:-1], 1)

    # simulate a simple PDE
    field = ScalarField(grid, 1)
    eq = DiffusionPDE(bc=bc)
    res = eq.solve(field, 1, tracker=None)
    np.testing.assert_allclose(res.data, 1)


@pytest.mark.xfail
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_expression_bc_user_expr_nojit(dim):
    """Test user expressions in boundary expressions that cannot be compiled."""
    grid = UnitGrid([3] * dim)

    class C:
        factor = 2

        def __call__(self, value):
            return value**self.factor

    def func(value):
        return C()(value)

    bc = {
        "type": "value_expression",
        "value": "func(value)",
        "user_funcs": {"func": func},
    }

    # check setting boundary conditions using compiled setup
    bcs = grid.get_boundary_conditions(bc)
    field = ScalarField(grid, 1)
    get_backend("numpy").make_ghost_cell_setter(bcs)(field._data_full)
    if dim == 1:
        np.testing.assert_allclose(field._data_full, 1)
    elif dim == 2:
        np.testing.assert_allclose(field._data_full[1:-1, :], 1)
        np.testing.assert_allclose(field._data_full[:, 1:-1], 1)
    else:
        np.testing.assert_allclose(field._data_full[1:-1, 1:-1, :], 1)
        np.testing.assert_allclose(field._data_full[1:-1, :, 1:-1], 1)
        np.testing.assert_allclose(field._data_full[:, 1:-1, 1:-1], 1)

    # simulate a simple PDE
    field = ScalarField(grid, 1)
    eq = DiffusionPDE(bc=bc)
    res = eq.solve(field, 1, tracker=None)
    np.testing.assert_allclose(res.data, 1)


def test_getting_registered_bcs():
    """Test the functions that return the registered BCs."""
    assert isinstance(registered_boundary_condition_classes(), dict)
    assert isinstance(registered_boundary_condition_names(), dict)


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("target", ["value", "derivative"])
def test_user_bcs_numpy(dim, target):
    """Test setting user BCs."""
    value = np.arange(3) if dim == 2 else 1
    grid = UnitGrid([3] * dim)
    bcs = grid.get_boundary_conditions({"type": f"user_{target}"})

    # use normal method to set BCs
    f1 = ScalarField(grid)
    f1.set_ghost_cells(bc={target: value})

    # use user method to set BCs
    f2 = ScalarField(grid)

    # test whether normal call is a no-op
    f2._data_full = 3
    f2.set_ghost_cells(bc=bcs)
    np.testing.assert_allclose(f2._data_full, 3)
    f2.set_ghost_cells(bc=bcs, args=TimeArgs(t=1))
    np.testing.assert_allclose(f2._data_full, 3)
    f2._data_full = 0

    # test whether calling setter with user data works properly
    Args = namedtuple("Args", [target])  # noqa: PYI024
    bcs.set_ghost_cells(f2._data_full, args=Args(value))

    np.testing.assert_allclose(f1._data_full, f2._data_full)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("target", ["value", "derivative"])
def test_user_bcs_numba(dim, target):
    """Test setting user BCs."""
    if dim == 1:
        value = 1
    elif dim == 2:
        value = np.arange(3)
    elif dim == 3:
        value = np.arange(9).reshape(3, 3)
    grid = UnitGrid([3] * dim)
    bcs = grid.get_boundary_conditions({"type": f"user_{target}"})

    # use normal method to set BCs
    f1 = ScalarField(grid)
    f1.set_ghost_cells(bc={target: value})

    # use user method to set BCs
    f2 = ScalarField(grid)
    setter = get_backend("numba").make_ghost_cell_setter(bcs)

    # test whether normal call is a no-op
    f2._data_full = 3
    setter(f2._data_full)
    np.testing.assert_allclose(f2._data_full, 3)
    setter(f2._data_full, args=TimeArgs(t=1))
    np.testing.assert_allclose(f2._data_full, 3)
    f2._data_full = 0

    # test whether calling setter with user data works properly
    Args = namedtuple("Args", [target, "t"])  # noqa: PYI024
    setter(f2._data_full, args=Args(value, 0))
    np.testing.assert_allclose(f1._data_full, f2._data_full)


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("target", ["virtual_point", "value", "derivative"])
def test_user_bcs_comparison(dim, target, rng):
    """Compare user BCs between numpy and numba."""
    value = np.arange(3) if dim == 2 else 1
    grid = UnitGrid([3] * dim)
    bcs = grid.get_boundary_conditions({"type": f"user_{target}"})
    field = ScalarField.random_uniform(grid, rng=rng)

    # define boundary arguments
    Args = namedtuple("Args", [target])  # noqa: PYI024
    args = Args(value)

    # compare ghost cell setters
    f1, f2 = field.copy(), field.copy()
    f1.set_ghost_cells(bc=bcs, args=args)
    setter = get_backend("numba").make_ghost_cell_setter(bcs=bcs)
    setter(f2._data_full, args=args)
    np.testing.assert_allclose(f1._data_full, f2._data_full)

    # compare operators
    f1, f2 = field.copy(), field.copy()
    l1 = f1.laplace(bc=bcs, args=args)
    laplace = get_backend("numba").make_operator(grid, "laplace", bcs=bcs)
    l2_data = laplace(f2.data, args=args)
    np.testing.assert_allclose(l1.data, l2_data)


def test_mpi_bc():
    """Test some basic methods of _MPIBC."""
    grid = UnitGrid([4], periodic=True)
    mesh = GridMesh.from_grid(grid, decomposition=[2])
    assert len(mesh) == 2

    bc = _MPIBC(mesh, axis=0, upper=True)
    assert isinstance(bc.get_mathematical_representation(), str)
    assert bc == _MPIBC(mesh, axis=0, upper=True, node_id=0)
    assert bc != _MPIBC(mesh, axis=0, upper=True, node_id=1)


def test_setting_array_boundaries():
    """Try the general interface of setting boundary conditions"""
    field = ScalarField(UnitGrid([8, 8]))
    field.set_ghost_cells(
        {"x+": {"value": 0}, "x-": {"value": np.arange(8)}, "y": "derivative"}
    )
    bc_data = field.get_boundary_values(0, False, bc=None)
    np.testing.assert_allclose(bc_data, np.arange(8))


@pytest.mark.parametrize(
    ("rank", "value", "const"),
    [
        (0, 2, "sin(y)"),
        (0, 2, np.arange(4)),
        (1, 2, np.arange(8).reshape(2, 4)),
        (1, np.arange(8).reshape(2, 4), [1, 3]),
    ],
)
def test_mixed_condition_partly_inhomogeneous(rank, value, const, rng):
    """Test mixed conditions where only `value` or only `const` varies in space."""
    grid = UnitGrid([3, 4])
    data = {"type": "mixed", "value": value, "const": const}
    bc = BCBase.from_data(grid, 0, True, data, rank=rank)

    data_full = rng.random((2,) * rank + (5, 6))
    bc.set_ghost_cells(data_full)

    if isinstance(const, str):
        const = np.sin(grid.axes_coords[1])
    elif rank == 1 and np.ndim(const) == 1:
        const = np.reshape(const, (2, 1))
    if rank == 1 and np.ndim(value) == 0:
        value = np.full((2, 1), value)

    # normal derivative + value * boundary value == const
    inner, ghost = data_full[..., -2, 1:-1], data_full[..., -1, 1:-1]
    np.testing.assert_allclose(
        (ghost - inner) + value * (ghost + inner) / 2 - const, 0, atol=1e-12
    )
    assert bc == bc.copy()
