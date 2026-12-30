"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import numba as nb
import numpy as np
import pytest
from scipy import ndimage

from fixtures.fields import FIELDS, GRIDS
from pde.fields import FieldCollection, ScalarField, Tensor2Field, VectorField
from pde.fields.base import FieldBase
from pde.fields.datafield_base import DataFieldBase, _symmetrize_vmin_vmax
from pde.grids import (
    CartesianGrid,
    CylindricalSymGrid,
    PolarSymGrid,
    SphericalSymGrid,
    UnitGrid,
)
from pde.grids.boundaries.local import BCDataError
from pde.tools.misc import module_available


@pytest.mark.parametrize("field_class", [ScalarField, VectorField, Tensor2Field])
def test_set_label(field_class):
    """Test setting the field labels."""
    grid = UnitGrid([2])
    assert field_class(grid).label is None
    f = field_class(grid, label="a")
    assert f.label == "a"
    f.label = "b"
    assert f.label == "b"
    f.label = None
    assert f.label is None

    with pytest.raises(TypeError):
        f.label = 3
    with pytest.raises(TypeError):
        field_class(grid, label=1)


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("field_class", [ScalarField, Tensor2Field])
def test_interpolation_natural(grid, field_class, rng):
    """Test some interpolation for auto_periodic_neumann boundary conditions."""
    msg = f"grid={grid}, field={field_class}"
    f = field_class.random_uniform(grid, rng=rng)

    def get_point():
        if isinstance(grid, CartesianGrid):
            return grid.get_random_point(boundary_distance=0.5, coords="grid", rng=rng)
        return grid.get_random_point(
            boundary_distance=1, avoid_center=True, coords="grid", rng=rng
        )

    # interpolate at cell center
    c = (1,) * len(grid.axes)
    p = f.grid.cell_coords[c]
    val = f.interpolate(p)
    np.testing.assert_allclose(val, f.data[(Ellipsis, *c)], err_msg=msg)


@pytest.mark.parametrize("num", [1, 3])
@pytest.mark.parametrize("grid", GRIDS)
def test_shapes_nfields(num, grid, rng):
    """Test single component field."""
    fields = [ScalarField.random_uniform(grid, rng=rng) for _ in range(num)]
    field = FieldCollection(fields)
    data_shape = (num, *grid.shape)
    np.testing.assert_equal(field.data.shape, data_shape)
    for pf_single in field:
        np.testing.assert_equal(pf_single.data.shape, grid.shape)

    field_c = field.copy()
    np.testing.assert_allclose(field.data, field_c.data)
    assert field.grid == field_c.grid


@pytest.mark.parametrize("field_class", [ScalarField, VectorField, Tensor2Field])
def test_arithmetics(field_class):
    """Test simple arithmetics for fields."""
    grid = UnitGrid([2, 2])
    f1 = field_class(grid, data=1)
    f2 = field_class(grid, data=2)
    assert isinstance(str(f1), str)
    np.testing.assert_allclose(f1.data, 1)

    np.testing.assert_allclose((-f1).data, -1)

    # test addition
    np.testing.assert_allclose((f1 + 1).data, 2)
    np.testing.assert_allclose((1 + f1).data, 2)
    f1 += 1
    np.testing.assert_allclose(f1.data, 2)
    np.testing.assert_allclose((f1 + f2).data, 4)

    # test subtraction
    np.testing.assert_allclose((f1 - 1).data, 1)
    np.testing.assert_allclose((1 - f1).data, -1)
    f1 -= 1
    np.testing.assert_allclose(f1.data, 1)
    np.testing.assert_allclose((f1 - f2).data, -1)

    # test multiplication
    np.testing.assert_allclose((f1 * 2).data, 2)
    np.testing.assert_allclose((2 * f1).data, 2)
    f1 *= 2
    np.testing.assert_allclose(f1.data, 2)

    # test division
    np.testing.assert_allclose((f1 / 2).data, 1)
    f1.data = 4
    np.testing.assert_allclose((2 / f1).data, 0.5)
    f1 /= 2
    np.testing.assert_allclose(f1.data, 2)

    # test power
    f1.data = 2
    np.testing.assert_allclose((f1**3).data, 8)
    f1 **= 3
    np.testing.assert_allclose(f1.data, 8)

    # test applying a function
    f1.data = 2
    np.testing.assert_allclose(f1.apply(lambda x: x**3).data, 8)
    np.testing.assert_allclose(f1.apply("c**3").data, 8)
    f1_out = f1.copy()
    f1.apply(lambda x: x**3, out=f1_out)
    np.testing.assert_allclose(f1_out.data, 8)
    f1_out = f1.copy()
    f1.apply("c**3", out=f1_out)
    np.testing.assert_allclose(f1_out.data, 8)


@pytest.mark.parametrize("field_class", [ScalarField, VectorField, Tensor2Field])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64])
def test_apply_callable_complex_result_single_field(field_class, dtype):
    """Default output must retain complex results and evaluate the callable once."""
    grid = UnitGrid([3, 4])
    field = field_class(grid, 0.5, dtype=dtype, label="input")
    original = field.data.copy()
    calls = []

    def transform(data):
        calls.append(data)
        return np.exp(1j * data)

    expected = np.exp(1j * original)
    result = field.apply(transform, label="result")
    assert len(calls) == 1
    assert result.dtype == expected.dtype
    assert result.label == "result"
    np.testing.assert_allclose(result.data, expected)
    np.testing.assert_array_equal(field.data, original)
    assert not np.shares_memory(result.data, field.data)

    out = field.copy(dtype=expected.dtype)
    assert field.apply(transform, out=out) is out
    assert len(calls) == 2
    np.testing.assert_allclose(out.data, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_apply_callable_complex_result_collection(dtype):
    """Default output must retain complex results and evaluate the callable once."""
    grid = UnitGrid([3, 4])
    field = ScalarField(grid, 0.5, dtype=dtype, label="input")
    field = FieldCollection([field, field.copy(label="other")], dtype=dtype)
    original = field.data.copy()
    calls = []

    def transform(data):
        calls.append(data)
        return np.exp(1j * data)

    expected = np.exp(1j * original)
    result = field.apply(transform, label="result")
    assert len(calls) == 1
    assert result.dtype == expected.dtype
    assert result.label == "result"
    np.testing.assert_allclose(result.data, expected)
    np.testing.assert_array_equal(field.data, original)
    assert not np.shares_memory(result.data, field.data)

    out = VectorField(grid, dtype=expected.dtype)
    assert field.apply(transform, out=out) is out
    assert len(calls) == 2
    np.testing.assert_allclose(out.data, expected)


@pytest.mark.parametrize("field_class", [ScalarField, VectorField, Tensor2Field])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_apply_expression_single_field_complex_result(field_class, dtype):
    """Default output must retain complex results and evaluate the callable once."""
    grid = UnitGrid([3, 4])
    field = field_class(grid, 0.5, dtype=dtype, label="input")
    original = field.data.copy()

    expected = np.exp(1j * original)
    result = field.apply("exp(1j * c)", label="result")
    if dtype == np.float32:
        assert result.dtype == np.complex128
    else:
        assert result.dtype == expected.dtype
    assert result.label == "result"
    np.testing.assert_allclose(result.data, expected)
    np.testing.assert_array_equal(field.data, original)
    assert not np.shares_memory(result.data, field.data)

    out = field.copy(dtype=expected.dtype)
    assert field.apply("exp(1j * c)", out=out) is out
    np.testing.assert_allclose(out.data, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_apply_expression_collection_complex_result(dtype):
    """Default output must retain complex results and evaluate the callable once."""
    grid = UnitGrid([3, 4])
    scalar = ScalarField(grid, 0.5, dtype=dtype, label="input")
    field = FieldCollection({"a": scalar, "b": scalar.copy(label="other")}, dtype=dtype)
    original = field.data.copy()

    expected = np.exp(1j * scalar.data)
    result = field.apply("exp(1j * a)", label="result")
    assert isinstance(result, ScalarField)
    assert result.dtype == expected.dtype
    assert result.label == "result"
    np.testing.assert_allclose(result.data, expected)
    np.testing.assert_array_equal(field.data, original)
    assert not np.shares_memory(result.data, field.data)

    out = scalar.copy(dtype=expected.dtype)
    assert field.apply("exp(1j * a)", out=out) is out
    np.testing.assert_allclose(out.data, expected)


def test_scalar_arithmetics(rng):
    """Test simple arithmetics involving scalar fields."""
    grid = UnitGrid([3, 4])
    s = ScalarField(grid, data=2)
    v = VectorField.random_uniform(grid, rng=rng)

    for f in [v, FieldCollection([v])]:
        f.data = s
        assert f.data.shape == (2, 3, 4)
        np.testing.assert_allclose(f.data, 2)

        f += s
        np.testing.assert_allclose(f.data, 4)
        np.testing.assert_allclose((f + s).data, 6)
        np.testing.assert_allclose((s + f).data, 6)
        f -= s
        np.testing.assert_allclose((f - s).data, 0)
        np.testing.assert_allclose((s - f).data, 0)

        f *= s
        np.testing.assert_allclose(f.data, 4)
        np.testing.assert_allclose((f * s).data, 8)
        np.testing.assert_allclose((s * f).data, 8)
        f /= s
        np.testing.assert_allclose((f / s).data, 1)
        with pytest.raises(TypeError):
            s / f
        with pytest.raises(TypeError):
            s /= f
        with pytest.raises(TypeError):
            s *= f


@pytest.mark.parametrize("field_class", [ScalarField, VectorField, Tensor2Field])
def test_data_management(field_class):
    """Test how data is set."""
    grid = UnitGrid([2, 2])
    s1 = field_class(grid, data=1)
    np.testing.assert_allclose(s1.data, 1)

    s2 = field_class(grid)
    np.testing.assert_allclose(s2.data, 0)

    c = FieldCollection([s1, s2])
    c[0] = 0
    np.testing.assert_allclose(c.data, 0)

    c.data = 2
    c.data += 1
    np.testing.assert_allclose(c.data, 3)

    c[0].data += 2  # reference to s1
    c[1].data *= 2  # reference to s2
    np.testing.assert_allclose(c[0].data, 5)
    np.testing.assert_allclose(c[1].data, 6)

    c[0] = s2
    np.testing.assert_allclose(c[0].data, 0)
    np.testing.assert_allclose(c[1].data, 6)

    s1.data = 16
    c = FieldCollection([s1, s2])
    s1.data = 17
    np.testing.assert_allclose(c.data[0], 16)

    # nested collections
    with pytest.raises(TypeError):
        FieldCollection([c])


@pytest.mark.parametrize("field_class", [ScalarField, VectorField, Tensor2Field])
def test_complex_fields(field_class, rng):
    """Test operations on complex fields."""
    grid = UnitGrid([3])

    field = field_class.random_uniform(grid, 0, 1 + 1j, rng=rng)
    assert field.is_complex
    assert field.dtype == np.dtype("complex")

    field_copy = field.copy()
    assert field_copy.is_complex
    assert field_copy.dtype == np.dtype("complex")


@pytest.mark.skipif(not module_available("h5py"), reason="requires `h5py` module")
def test_hdf_input_output(tmp_path, rng):
    """Test writing and reading files."""
    import h5py

    grid = UnitGrid([4, 4])
    s = ScalarField.random_uniform(grid, label="scalar", rng=rng)
    v = VectorField.random_uniform(grid, label="vector", rng=rng)
    t = Tensor2Field.random_uniform(grid, label="tensor", rng=rng)
    col = FieldCollection([s, v, t], label="collection")

    path = tmp_path / "test_hdf_input_output.hdf5"
    for f in [s, v, t, col]:
        f.to_file(path)
        f2 = FieldBase.from_file(path)
        assert f == f2
        assert f.label == f2.label
        assert isinstance(str(f), str)
        assert isinstance(repr(f), str)

    with h5py.File(path, "r") as fp:
        assert "class" in fp.attrs
        assert "field_0" in fp

    col.to_file(path, key="snapshot")
    with h5py.File(path, "r") as fp:
        assert "class" not in fp.attrs
        assert "field_0" in fp["snapshot"]
    assert FieldBase.from_file(path) == col


def test_writing_images(tmp_path, rng):
    """Test writing and reading files."""
    from matplotlib.pyplot import imread

    grid = UnitGrid([4, 4])
    s = ScalarField.random_uniform(grid, label="scalar", rng=rng)
    v = VectorField.random_uniform(grid, label="vector", rng=rng)
    t = Tensor2Field.random_uniform(grid, label="tensor", rng=rng)

    path = tmp_path / "test_writing_images.png"
    for f in [s, v, t]:
        f.to_file(path)
        # try reading the file
        with path.open("br") as fp:
            imread(fp)


@pytest.mark.parametrize("ndim", [1, 2])
def test_interpolation_to_grid_fields(ndim):
    """Test whether data is interpolated correctly for different fields."""
    grid = CartesianGrid([[0, 2 * np.pi]] * ndim, 6)
    grid2 = CartesianGrid([[0, 2 * np.pi]] * ndim, 8)
    fc = FieldCollection.from_scalar_expressions(grid, ["cos(x)", "sin(x)"])

    for f in [fc[0], fc]:
        # test self-interpolation
        f0 = f.interpolate_to_grid(grid)
        np.testing.assert_allclose(f.data, f0.data, atol=1e-15)

        # test interpolation to finer grid and back
        f2 = f.interpolate_to_grid(grid2)
        f3 = f2.interpolate_to_grid(grid)
        np.testing.assert_allclose(f.data, f3.data, atol=0.2, rtol=0.2)


@pytest.mark.parametrize("field_cls", [ScalarField, VectorField, Tensor2Field])
def test_interpolation_values(field_cls, rng):
    """Test whether data is interpolated correctly for different fields."""
    grid = UnitGrid([3, 4])
    f = field_cls.random_uniform(grid, rng=rng)
    f.set_ghost_cells("auto_periodic_neumann")

    intp = f.make_interpolator()
    c = f.grid.cell_coords[2, 2]
    np.testing.assert_allclose(intp(c), f.data[..., 2, 2])

    intp = f.make_interpolator(with_ghost_cells=True)
    c = f.grid.cell_coords[2, 2]
    np.testing.assert_allclose(intp(c, f._data_full), f.data[..., 2, 2])

    with pytest.raises((ValueError, IndexError)):
        intp(np.array([100, -100]))

    res = f.make_interpolator(fill=45)(np.array([100, -100]))
    np.testing.assert_almost_equal(res, np.full(f.data_shape, 45))


def test_interpolation_ghost_cells():
    """Test whether data is interpolated correctly with or without ghost cells."""
    grid = UnitGrid([3])
    f = ScalarField(grid, [1, 2, 3])
    f.set_ghost_cells({"value": 0})

    intp = f.make_interpolator()
    res = intp(np.c_[0:4])
    np.testing.assert_allclose(res, np.array([1.0, 1.5, 2.5, 3.0]))

    intp = f.make_interpolator(with_ghost_cells=True)
    res = intp(np.c_[0:4])
    np.testing.assert_allclose(res, np.array([0, 1.5, 2.5, 0]))

    grid = UnitGrid([3], periodic=True)
    f = ScalarField(grid, [1, 2, 3])
    f.set_ghost_cells("periodic")

    intp = f.make_interpolator()
    res = intp(np.c_[0:4])
    np.testing.assert_allclose(res, np.array([2.0, 1.5, 2.5, 2.0]))

    intp = f.make_interpolator(with_ghost_cells=True)
    res = intp(np.c_[0:4])
    np.testing.assert_allclose(res, np.array([2.0, 1.5, 2.5, 2.0]))


@pytest.mark.parametrize(
    "grid",
    [
        UnitGrid((6,)),
        PolarSymGrid(6, 4),
        SphericalSymGrid(7, 4),
        CylindricalSymGrid(6, (0, 8), (7, 8)),
    ],
)
def test_interpolation_to_cartesian(grid):
    """Test whether data is interpolated correctly to Cartesian grid."""
    dim = grid.dim
    sf = ScalarField(grid, 2)
    fc = FieldCollection([sf, sf])

    # subset
    grid_cart = UnitGrid([4] * dim)
    for f in [sf, fc]:
        res = f.interpolate_to_grid(grid_cart)
        np.testing.assert_allclose(res.data, 2)

    # superset
    grid_cart = UnitGrid([8] * dim)
    for f in [sf, fc]:
        res = f.interpolate_to_grid(grid_cart, fill=0)
        assert res.data.min() == 0
        assert res.data.max() == pytest.approx(2)


@pytest.mark.parametrize(
    "grid",
    [PolarSymGrid(6, 4), SphericalSymGrid(7, 4), CylindricalSymGrid(6, (0, 8), (7, 8))],
)
def test_get_cartesian_grid(grid):
    """Test whether Cartesian grids can be created."""
    cart = grid.get_cartesian_grid(mode="valid")
    assert cart.volume < grid.volume
    cart = grid.get_cartesian_grid(mode="full")
    assert cart.volume > grid.volume


@pytest.mark.parametrize("grid", GRIDS)
def test_simple_plotting(grid, rng):
    """Test simple plotting of various fields on various grids."""
    vf = VectorField.random_uniform(grid, rng=rng)
    tf = Tensor2Field.random_uniform(grid, rng=rng)
    sf = tf[0, 0]  # test extraction of fields
    fc = FieldCollection([sf, vf])
    for f in [sf, vf, tf, fc]:
        f.plot(action="close")
        f.plot(kind="line", action="close")
        if grid.dim >= 2:
            f.plot(kind="image", action="close")
        if isinstance(f, VectorField) and grid.dim == 2:
            f.plot(kind="quiver", action="close")
            f.plot(kind="streamplot", action="close")


@pytest.mark.parametrize("field_cls", [ScalarField, VectorField, Tensor2Field])
def test_random_uniform(field_cls, rng):
    """Test whether random uniform fields behave correctly."""
    grid = UnitGrid([256, 256])
    a = rng.random()
    b = 2 + rng.random()
    f = field_cls.random_uniform(grid, a, b, rng=rng)
    assert np.mean(f.average) == pytest.approx((a + b) / 2, rel=0.02)
    assert np.std(f.data) == pytest.approx(0.288675 * (b - a), rel=0.1)

    np.testing.assert_allclose(f.real.data, f.data)
    np.testing.assert_allclose(f.imag.data, 0)


def test_random_uniform_types(rng):
    """Test whether random uniform fields behave correctly for different types."""
    grid = UnitGrid([8])
    for dtype in [bool, int, float, complex]:
        field = VectorField.random_uniform(grid, dtype=dtype, rng=rng)
        assert field.dtype == np.dtype(dtype)
        assert isinstance(field.data.flat[0].item(), dtype)

    assert ScalarField.random_uniform(grid, 0, 1, rng=rng).dtype == np.dtype(float)
    assert ScalarField.random_uniform(grid, vmin=0 + 0j, rng=rng).dtype == np.dtype(
        complex
    )
    assert ScalarField.random_uniform(grid, vmax=1 + 0j, rng=rng).dtype == np.dtype(
        complex
    )
    assert ScalarField.random_uniform(grid, 0 + 0j, 1 + 0j, rng=rng).dtype == np.dtype(
        complex
    )


@pytest.mark.parametrize("field_cls", [ScalarField, VectorField, Tensor2Field])
def test_random_normal(field_cls, rng):
    """Test whether random normal fields behave correctly."""
    grid = UnitGrid([256, 256])
    m = rng.random()
    s = 1 + rng.random()
    for scaling in ["none", "physical"]:
        f = field_cls.random_normal(grid, mean=m, std=s, scaling=scaling, rng=rng)
        assert np.mean(f.average) == pytest.approx(m, rel=0.1, abs=0.1)
        assert np.std(f.data) == pytest.approx(s, rel=0.1, abs=0.1)


def test_random_normal_types(rng):
    """Test whether random normal fields behave correctly for different types."""
    grid = UnitGrid([8])
    for dtype in [bool, int, float, complex]:
        field = VectorField.random_normal(grid, dtype=dtype, rng=rng)
        assert field.dtype == np.dtype(dtype)
        assert isinstance(field.data.flat[0].item(), dtype)

    assert ScalarField.random_normal(grid, 0, 1, rng=rng).dtype == np.dtype(float)
    assert ScalarField.random_normal(grid, mean=0 + 0j, rng=rng).dtype == np.dtype(
        complex
    )
    assert ScalarField.random_normal(grid, std=1 + 0j, rng=rng).dtype == np.dtype(
        complex
    )
    assert ScalarField.random_normal(grid, 0 + 0j, 1 + 0j, rng=rng).dtype == np.dtype(
        complex
    )

    m = complex(rng.random(), rng.random())
    s = complex(1 + rng.random(), 1 + rng.random())
    grid = UnitGrid([256, 256])
    field = field.random_normal(grid, m, s, rng=rng)
    assert np.mean(field.average) == pytest.approx(m, rel=0.1, abs=0.1)
    assert np.std(field.data.real) == pytest.approx(s.real, rel=0.1, abs=0.1)
    assert np.std(field.data.imag) == pytest.approx(s.imag, rel=0.1, abs=0.1)


def test_random_rng():
    """Test whether the random number generator arguments are accepted."""
    grid = UnitGrid([2, 2])
    for create_random_field in [
        ScalarField.random_harmonic,
        ScalarField.random_normal,
        ScalarField.random_uniform,
    ]:
        f1 = create_random_field(grid, rng=np.random.default_rng(0))
        f2 = create_random_field(grid, rng=np.random.default_rng(0))
        np.testing.assert_allclose(f1.data, f2.data)


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("size", [256, 512])
def test_fluctuations(dim, size, rng):
    """Test the scaling of fluctuations."""
    if dim == 1:
        size **= 2
    grid = CartesianGrid([[0, 1]] * dim, [size] * dim)
    std = 1 + rng.random()
    for field_cls in [ScalarField, VectorField, Tensor2Field]:
        s = field_cls.random_normal(
            grid, mean=rng.random(), std=std, scaling="physical", rng=rng
        )
        expect = np.full([dim] * field_cls.rank, std)
        np.testing.assert_allclose(s.fluctuations, expect, rtol=0.1)


def test_smoothing(rng):
    """Test smoothing on different grids."""
    for grid in [
        CartesianGrid([[-2, 3]], 4),
        UnitGrid(7, periodic=False),
        UnitGrid(7, periodic=True),
    ]:
        f1 = ScalarField.random_uniform(grid, rng=rng)
        sigma = 0.5 + rng.random()

        # this assumes that the grid periodicity is the same for all axes
        mode = "wrap" if grid.periodic[0] else "reflect"
        s = sigma / grid.typical_discretization
        expected = ndimage.gaussian_filter(f1.data, sigma=s, mode=mode)

        out = f1.smooth(sigma)
        np.testing.assert_allclose(out.data, expected)

        out.data = 0  # reset data
        f1.smooth(sigma, out=out)
        np.testing.assert_allclose(out.data, expected)

    # test one simple higher order smoothing
    tf = Tensor2Field.random_uniform(grid, rng=rng)
    assert tf.data.shape == tf.smooth(1).data.shape

    # test in-place smoothing
    g = UnitGrid([8, 8])
    f1 = ScalarField.random_normal(g, rng=rng)
    f2 = f1.smooth(3)
    f1.smooth(3, out=f1)
    np.testing.assert_allclose(f1.data, f2.data)


def test_vector_from_scalars():
    """Test how to compile vector fields from scalar fields."""
    g = UnitGrid([1, 2])
    s1 = ScalarField(g, [[0, 1]])
    s2 = ScalarField(g, [[2, 3]])
    v = VectorField.from_scalars([s1, s2], label="test")
    assert v.label == "test"
    np.testing.assert_equal(v.data, [[[0, 1]], [[2, 3]]])

    with pytest.raises(ValueError):
        VectorField.from_scalars([s1, s2, s1])


@pytest.mark.parametrize(
    "grid", [UnitGrid([3, 2]), UnitGrid([3]), CylindricalSymGrid(1, (0, 2), 3)]
)
def test_dot_product(grid, rng):
    """Test dot products between vectors and tensors."""
    vf = VectorField.random_normal(grid, rng=rng)
    tf = Tensor2Field.random_normal(grid, rng=rng)
    dot = vf.make_dot_operator()

    expected = np.einsum("i...,i...->...", vf.data, vf.data)
    np.testing.assert_allclose((vf @ vf).data, expected)
    np.testing.assert_allclose(dot(vf.data, vf.data), expected)

    expected = np.einsum("i...,i...->...", vf.data, tf.data)
    np.testing.assert_allclose((vf @ tf).data, expected)
    np.testing.assert_allclose(dot(vf.data, tf.data), expected)

    expected = np.einsum("ji...,i...->j...", tf.data, vf.data)
    np.testing.assert_allclose((tf @ vf).data, expected)
    np.testing.assert_allclose(dot(tf.data, vf.data), expected)

    expected = np.einsum("ij...,jk...->ik...", tf.data, tf.data)
    np.testing.assert_allclose((tf @ tf).data, expected)
    np.testing.assert_allclose(dot(tf.data, tf.data), expected)

    # test non-sensical dot product
    sf = ScalarField.random_normal(grid, rng=rng)
    # vector dot
    with pytest.raises(TypeError):
        vf @ sf
    with pytest.raises(TypeError):
        tf @ sf
    with pytest.raises(TypeError):
        sf @ vf
    with pytest.raises(TypeError):
        sf @ tf
    with pytest.raises((TypeError, nb.errors.TypingError)):
        dot(vf.data, sf.data)
    with pytest.raises((TypeError, nb.errors.TypingError)):
        dot(sf.data, vf.data)
    with pytest.raises((TypeError, nb.errors.TypingError)):
        dot(tf.data, sf.data)
    with pytest.raises((TypeError, nb.errors.TypingError)):
        dot(sf.data, tf.data)


@pytest.mark.parametrize("grid", GRIDS)
def test_complex_operator(grid, rng):
    """Test using a complex operator on grid."""
    r = ScalarField.random_normal(grid, rng=rng)
    i = ScalarField.random_normal(grid, rng=rng)
    c = r + 1j * i
    assert c.is_complex
    assert np.iscomplexobj(c)

    c_lap = c.laplace("auto_periodic_neumann").data
    np.testing.assert_allclose(c_lap.real, r.laplace("auto_periodic_neumann").data)
    np.testing.assert_allclose(c_lap.imag, i.laplace("auto_periodic_neumann").data)


def test_get_field_class_by_rank():
    """Test _get_field_class_by_rank function."""
    assert DataFieldBase.get_class_by_rank(0) is ScalarField
    assert DataFieldBase.get_class_by_rank(1) is VectorField
    assert DataFieldBase.get_class_by_rank(2) is Tensor2Field
    with pytest.raises(RuntimeError):
        DataFieldBase.get_class_by_rank(3)


@pytest.mark.skipif(
    not module_available("modelrunner", strict=True), reason="requires `py-modelrunner`"
)
@pytest.mark.parametrize("field", FIELDS)
def test_field_modelrunner_storage(field, tmp_path):
    """Test storing fields in modelrunner storages."""
    from modelrunner import open_storage

    path = tmp_path / "field.json"

    with open_storage(path, mode="truncate") as storage:
        storage["field"] = field

    with open_storage(path, mode="read") as storage:
        assert storage["field"] == field


def test_symmetrize_vmin_vmax():
    """Test the _symmetrize_vmin_vmax function."""
    assert _symmetrize_vmin_vmax(-1, 2) == (-1, 2)
    assert _symmetrize_vmin_vmax(-1, "symmetric") == (-1, 1)
    assert _symmetrize_vmin_vmax("symmetric", 2) == (-2, 2)

    assert _symmetrize_vmin_vmax("symmetric", None, [-3, 2]) == (-3, 3)
    assert _symmetrize_vmin_vmax(None, "symmetric", [-3, 2]) == (-3, 3)
    assert _symmetrize_vmin_vmax("symmetric", "symmetric", [-3, 2]) == (-3, 3)

    assert _symmetrize_vmin_vmax(-1, None, [-3, 2]) == (-1, None)
    assert _symmetrize_vmin_vmax(None, 2, [-3, 2]) == (None, 2)
    assert _symmetrize_vmin_vmax(None, None, [-3, 2]) == (None, None)

    with pytest.raises(TypeError):
        _symmetrize_vmin_vmax("symmetric", "symmetric")


@pytest.mark.parametrize("field_class", [ScalarField, VectorField, Tensor2Field])
@pytest.mark.parametrize("correlation", ["none", "gaussian"])
@pytest.mark.parametrize("dtype", [None, complex])
def test_complex_random_fields(field_class, correlation, dtype, rng):
    """Test generating complex random fields."""
    grid = UnitGrid([30, 50])
    field = field_class.random_normal(
        grid, mean=1 + 2j, std=3 + 4j, correlation=correlation, dtype=dtype, rng=rng
    )

    # rough checks
    assert 0.5 < field.data.real.mean() < 1.5
    assert 1.5 < field.data.imag.mean() < 2.5
    assert 2.5 < field.data.real.std() < 3.5
    assert 3.5 < field.data.imag.std() < 4.5

    with pytest.raises(TypeError):
        field_class.random_normal(grid, mean=1 + 1j, dtype=float)


@pytest.mark.parametrize("dtype", [bool, np.uint8, int])
def test_operators_integer_fields(dtype):
    """Test whether operators of integer fields return the same as for float fields."""
    data = [1, 0, 0, 1, 1]
    field_int = ScalarField(UnitGrid([5]), data, dtype=dtype)
    field_float = ScalarField(UnitGrid([5]), data, dtype=float)
    for operator in ["laplace", "gradient", "gradient_squared"]:
        result = field_int.apply_operator(operator, bc={"value": 0.25})
        expected = field_float.apply_operator(operator, bc={"value": 0.25})
        np.testing.assert_allclose(result.data, expected.data)
    assert field_int.dtype == np.dtype(dtype)


@pytest.mark.parametrize(
    ("field_class", "method"),
    [
        (ScalarField, "laplace"),
        (ScalarField, "gradient"),
        (ScalarField, "gradient_squared"),
        (VectorField, "laplace"),
        (VectorField, "gradient"),
        (VectorField, "divergence"),
        (Tensor2Field, "divergence"),
    ],
)
def test_operator_auto_boundary_conditions(field_class, method, rng):
    """Default operators use periodic boundaries only on fully periodic grids."""
    field = field_class.random_normal(UnitGrid([4, 5], periodic=True), rng=rng)
    operator = getattr(field, method)
    backend = "numba" if method == "gradient_squared" else "scipy"
    expected = operator("periodic", backend=backend)
    np.testing.assert_allclose(operator(backend=backend).data, expected.data)
    np.testing.assert_allclose(operator("auto", backend=backend).data, expected.data)

    field.set_ghost_cells("periodic")
    np.testing.assert_allclose(operator(None, backend=backend).data, expected.data)
    field._data_full[..., 0, :] = 7
    ghost_cells = field._data_full.copy()
    result = operator(None, backend=backend)
    np.testing.assert_array_equal(field._data_full, ghost_cells)
    assert not np.allclose(result.data, expected.data)

    field = field_class(UnitGrid([4, 5], periodic=[True, False]))
    with pytest.raises(BCDataError, match=r"boundary conditions.*y"):
        getattr(field, method)(backend=backend)
    if field_class is ScalarField and method == "laplace":
        with pytest.raises(BCDataError, match=r"boundary conditions.*y"):
            field.apply_operator("laplace", backend=backend)


@pytest.mark.parametrize("backend", ["numba", "scipy"])
@pytest.mark.parametrize("dtype", [int, np.float32, float, complex])
def test_operators_integer_fields_out(backend, dtype):
    """Test whether operators of integer fields support all types of output fields."""
    grid = UnitGrid([5])
    field = ScalarField(grid, [1, 2, 4, 9, 3], dtype=int)
    out = VectorField(grid, dtype=dtype)
    result = field.gradient({"derivative": 0}, backend=backend, out=out)
    assert result is out
    assert out.dtype == np.dtype(dtype)
    expected = np.array([[0.5, 1.5, 3.5, -0.5, -3]]).astype(dtype)
    np.testing.assert_allclose(out.data, expected)
