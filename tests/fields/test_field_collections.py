"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import numpy as np
import pytest

from fixtures.fields import GRIDS
from pde import (
    CylindricalSymGrid,
    FieldCollection,
    PolarSymGrid,
    ScalarField,
    Tensor2Field,
    UnitGrid,
    VectorField,
)
from pde.fields.base import FieldBase
from pde.tools.misc import module_available


@pytest.mark.parametrize("grid", GRIDS)
def test_shapes_nfields(grid, rng):
    """Test single component field."""
    for num in [1, 3]:
        fields = [ScalarField.random_uniform(grid, rng=rng) for _ in range(num)]
        field = FieldCollection(fields)
        data_shape = (num, *grid.shape)
        np.testing.assert_equal(field.data.shape, data_shape)
        for pf_single in field:
            np.testing.assert_equal(pf_single.data.shape, grid.shape)

        field_c = field.copy()
        np.testing.assert_allclose(field.data, field_c.data)
        assert field.grid == field_c.grid


def test_collections(rng):
    """Test field collections."""
    grid = UnitGrid([3, 4])
    sf = ScalarField.random_uniform(grid, label="sf", rng=rng)
    vf = VectorField.random_uniform(grid, label="vf", rng=rng)
    tf = Tensor2Field.random_uniform(grid, label="tf", rng=rng)
    fields = FieldCollection([sf, vf, tf])
    assert fields.data.shape == (7, 3, 4)
    assert isinstance(str(fields), str)

    fields2 = FieldCollection({"s": sf, "v": vf, "t": tf})
    assert fields == fields2
    assert fields2.labels == ["s", "v", "t"]
    assert not np.shares_memory(fields[0].data, fields2[0].data)

    copy = fields[:2]
    assert isinstance(copy, FieldCollection)
    assert len(copy) == 2
    np.testing.assert_equal(copy[0].data, sf.data)
    assert not np.may_share_memory(copy[0].data, sf.data)
    np.testing.assert_equal(copy[1].data, vf.data)
    assert not np.may_share_memory(copy[1].data, vf.data)

    copy = fields[2:]
    assert isinstance(copy, FieldCollection)
    assert len(copy) == 1
    np.testing.assert_equal(copy[0].data, tf.data)
    assert not np.may_share_memory(copy[0].data, tf.data)

    assert fields[0] is fields["sf"]
    assert fields[1] is fields["vf"]
    assert fields[2] is fields["tf"]
    assert fields[np.int64(1)] is fields["vf"]
    with pytest.raises(KeyError):
        fields["42"]

    assert sf.data.shape == (3, 4)
    assert vf.data.shape == (2, 3, 4)
    assert tf.data.shape == (2, 2, 3, 4)

    c2 = FieldBase.from_state(fields.attributes, data=fields.data)
    assert c2 == fields
    assert c2.grid is grid

    attrs = FieldCollection.unserialize_attributes(fields.attributes_serialized)
    c2 = FieldCollection.from_state(attrs, data=fields.data)
    assert c2 == fields
    assert c2.grid is not grid

    fields["sf"] = 2.0
    np.testing.assert_allclose(fields[0].data, 2)
    fields[np.int64(0)] = 3.0
    np.testing.assert_allclose(fields[0].data, 3)
    with pytest.raises(KeyError):
        fields["42"] = 0

    refs = fields.plot(subplot_args=[{}, {"scale": 1}, {"colorbar": False}])
    fields._update_plot(refs)


def test_collections_copy():
    """Test copying data of collections."""
    grid = UnitGrid([2, 2])
    sf = ScalarField(grid, 0)
    vf = VectorField(grid, 1)
    fc = FieldCollection([sf, vf])

    data = np.r_[np.zeros(4), np.ones(8)]
    np.testing.assert_allclose(fc.data.flat, data)

    fc2 = fc.copy()
    assert fc.data is not fc2.data
    assert fc[0].data is not fc2[0].data
    assert fc[1].data is not fc2[1].data

    sf.data = 1
    np.testing.assert_allclose(fc[0].data, 0)
    np.testing.assert_allclose(fc[1].data, 1)
    np.testing.assert_allclose(fc2.data.flat, data)

    # special case
    fc = FieldCollection([sf, sf])
    fc[0] = 2
    np.testing.assert_allclose(fc[0].data, 2)
    np.testing.assert_allclose(fc[1].data, 1)


def test_collections_append():
    """Test append data to collections."""
    grid = UnitGrid([2, 2])
    sf = ScalarField(grid, 0)
    vf = VectorField(grid, 1, label="vector")
    c1 = FieldCollection([sf], labels=["scalar"])

    c2 = c1.append(vf)
    assert len(c2) == 2
    assert len(c1) == 1
    data = np.r_[np.zeros(4), np.ones(8)]
    np.testing.assert_allclose(c2.data.flat, data)

    assert c1.data is not c2.data
    assert c1[0].data is not c2[0].data
    assert vf.data is not c2[1].data
    assert list(c2.labels) == ["scalar", "vector"]

    c3 = c1.append(c1, label="new")
    assert len(c3) == 2
    assert len(c1) == 1
    np.testing.assert_allclose(c3.data.flat, np.zeros(8))

    assert c1.data is not c3.data
    assert c1[0].data is not c3[0].data
    assert vf.data is not c3[1].data
    assert c3.label == "new"

    c4 = c1.append(c1, vf)
    assert len(c4) == 3
    assert len(c1) == 1
    data = np.r_[np.zeros(8), np.ones(8)]
    np.testing.assert_allclose(c4.data.flat, data)


def test_collections_operators():
    """Test field collections."""
    grid = UnitGrid([3, 4])
    sf = ScalarField(grid, 1)
    vf = VectorField(grid, 1)
    fields = FieldCollection([sf, vf])

    fields += fields
    np.testing.assert_allclose(fields.data, 2)
    np.testing.assert_allclose(sf.data, 1)
    np.testing.assert_allclose(vf.data, 1)

    fields = fields - 1
    np.testing.assert_allclose(fields.data, 1)

    fields = fields + fields
    np.testing.assert_allclose(fields.data, 2)

    fields *= 2
    np.testing.assert_allclose(fields.data, 4)


def test_smoothing_collection(rng):
    """Test smoothing of a FieldCollection."""
    grid = UnitGrid([3, 4], periodic=[True, False])
    sf = ScalarField.random_uniform(grid, rng=rng)
    vf = VectorField.random_uniform(grid, rng=rng)
    tf = Tensor2Field.random_uniform(grid, rng=rng)
    fields = FieldCollection([sf, vf, tf])
    sgm = 0.5 + rng.random()

    out = fields.smooth(sigma=sgm)
    for i in range(3):
        np.testing.assert_allclose(out[i].data, fields[i].smooth(sgm).data)

    out.data = 0
    fields.smooth(sigma=sgm, out=out)
    for i in range(3):
        np.testing.assert_allclose(out[i].data, fields[i].smooth(sgm).data)


@pytest.mark.parametrize(
    "method",
    [FieldCollection.scalar_random_uniform, FieldCollection.scalar_random_normal],
)
def test_scalar_random_fields(method):
    """Test creating collections of scalar random fields."""
    grid = UnitGrid([3, 4], periodic=[True, False])
    fc = method(2, grid, label="c", labels=["a", "b"])
    assert fc.label == "c"
    assert fc[0].label == "a"
    assert fc[1].label == "b"
    assert fc[0].grid is grid
    assert fc[1].grid is grid
    assert not np.allclose(fc[0].data, fc[1].data)


def test_from_scalar_expressions():
    """Test creating field collections from scalar expressions."""
    grid = UnitGrid([3])
    expressions = ["x**2", "1"]
    fc = FieldCollection.from_scalar_expressions(
        grid, expressions=expressions, label="c", labels=["a", "b"]
    )
    assert fc.label == "c"
    assert fc[0].label == "a"
    assert fc[1].label == "b"
    assert fc[0].grid is grid
    assert fc[1].grid is grid
    np.testing.assert_allclose(fc[0].data, (np.arange(3) + 0.5) ** 2)
    np.testing.assert_allclose(fc[1].data, 1)


@pytest.mark.skipif(not module_available("napari"), reason="requires `napari` module")
@pytest.mark.interactive
def test_interactive_collection_plotting(rng):
    """Test the interactive plotting."""
    grid = UnitGrid([3, 3])
    sf = ScalarField.random_uniform(grid, 0.1, 0.9, rng=rng)
    vf = VectorField.random_uniform(grid, 0.1, 0.9, rng=rng)
    field = FieldCollection([sf, vf])
    field.plot_interactive(viewer_args={"show": False, "close": True})


def test_field_labels():
    """Test the FieldCollection.labels property."""
    grid = UnitGrid([5])
    s1 = ScalarField(grid, label="s1")
    s2 = ScalarField(grid)
    fc = FieldCollection([s1, s2])

    assert fc.labels == ["s1", None]
    assert len(fc.labels) == 2
    assert fc.labels[0] == "s1"
    assert fc.labels.index("s1") == 0
    assert fc.labels.index(None) == 1
    with pytest.raises(ValueError):
        fc.labels.index("a")

    fc.labels = ["a", "b"]
    assert fc.labels == ["a", "b"]
    fc.labels[0] = "c"
    assert fc.labels == ["c", "b"]
    assert str(fc.labels) == str(["c", "b"])
    assert repr(fc.labels) == repr(["c", "b"])

    assert fc.labels[0:1] == ["c"]
    assert fc.labels[:] == ["c", "b"]
    fc.labels[0:1] = "d"
    assert fc.labels == ["d", "b"]
    fc.labels[np.int64(1)] = "e"
    assert fc.labels[np.int64(1)] == "e"

    fc.labels[:] = "a"
    assert fc.labels == ["a", "a"]

    labels = fc.labels[:]
    labels[0] = "e"
    assert fc.labels == ["a", "a"]

    fc = FieldCollection([s1, s2], labels=[None, "b"])
    assert fc.labels == [None, "b"]
    fc = FieldCollection([s1, s2], labels=["a", "b"])
    assert fc.labels == ["a", "b"]

    with pytest.raises(TypeError):
        fc.labels = [1, "b"]
    with pytest.raises(TypeError):
        fc.labels[0] = 1


def test_collection_1_field():
    """Test field collections with only one field."""
    grid = UnitGrid([3])
    s1 = ScalarField(grid, label="a")
    fc = FieldCollection([s1])
    assert fc.labels == ["a"]

    fc.plot()


def test_collection_plotting():
    """Test simple plotting of various fields on various grids."""
    grid = UnitGrid([5])
    s1 = ScalarField(grid, label="s1")
    s2 = ScalarField(grid)
    fc = FieldCollection([s1, s2])

    # test setting different figure sizes
    fc.plot(figsize="default")
    fc.plot(figsize="auto")
    fc.plot(figsize=(3, 3))

    # test different arrangements
    fc.plot(arrangement="horizontal")
    fc.plot(arrangement="vertical")


def test_from_data(rng):
    """Test the `from_data` method."""
    grid = UnitGrid([3, 5])
    s = ScalarField.random_uniform(grid, label="s1", rng=rng)
    v = VectorField.random_uniform(grid, label="v2", rng=rng)
    f1 = FieldCollection([s, v])

    f2 = FieldCollection.from_data(
        [ScalarField, VectorField],
        grid,
        data=f1.data,
        with_ghost_cells=False,
        labels=["a", "b"],
    )
    assert f2.labels == ["a", "b"]
    np.testing.assert_allclose(f1.data, f2.data)

    f3 = FieldCollection.from_data(
        [ScalarField, VectorField],
        grid,
        data=f1._data_full,
        with_ghost_cells=True,
        labels=["c", "d"],
    )
    assert f3.labels == ["c", "d"]
    np.testing.assert_allclose(f1.data, f2.data)


@pytest.mark.parametrize("with_ghost_cells", [True, False])
@pytest.mark.parametrize("factor", [1, 1 + 2j])
@pytest.mark.parametrize(
    "grid",
    [UnitGrid([3]), PolarSymGrid(2, 3), CylindricalSymGrid(2, [0, 2], [3, 4])],
)
def test_from_data_grids(grid, factor, with_ghost_cells, rng):
    """Test that from_data restores real and complex collections on all grids."""
    fields = [
        ScalarField.random_uniform(grid, rng=rng),
        VectorField.random_uniform(grid, rng=rng),
        Tensor2Field.random_uniform(grid, rng=rng),
    ]
    collection = factor * FieldCollection(fields)
    data = collection._data_full if with_ghost_cells else collection.data
    result = FieldCollection.from_data(
        [f.__class__ for f in fields],
        grid,
        data,
        with_ghost_cells=with_ghost_cells,
    )
    assert result.dtype == collection.dtype
    np.testing.assert_allclose(result.data, collection.data)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_collection_member_dtype(dtype):
    """Members share the collection buffer with its explicitly requested dtype."""
    grid = UnitGrid([3, 5])
    scalar = ScalarField(grid, 2, label="scalar")
    vector = VectorField(grid, np.array([1, 3])[:, None, None], label="vector")
    scalar.set_ghost_cells("auto_periodic_neumann", set_corners=True)
    vector.set_ghost_cells("auto_periodic_neumann", set_corners=True)
    collection = FieldCollection([scalar, vector], dtype=dtype)
    assert collection.dtype == np.dtype(dtype)
    for field in collection:
        assert field.dtype == collection.dtype
        assert np.shares_memory(field.data, collection.data)
    collection["scalar"].data = 7
    np.testing.assert_array_equal(collection.data[0], 7)
    np.testing.assert_array_equal(scalar.data, 2)
    copied = collection.copy(dtype=dtype)
    assert copied.dtype == collection.dtype
    np.testing.assert_array_equal(copied.data, collection.data)
    assert not np.shares_memory(copied.data, collection.data)


def test_collection_apply(rng):
    """Test the `apply` method."""
    grid = UnitGrid([3, 5])
    s = ScalarField(grid, 2, label="s1")
    v = VectorField.random_uniform(grid, label="v2", rng=rng)
    f1 = FieldCollection([s, v])

    res = f1.apply("s1 ** 2")
    assert isinstance(res, ScalarField)
    np.testing.assert_allclose(res.data, 4)

    res = f1.apply("s1 * v2")
    assert isinstance(res, VectorField)
    np.testing.assert_allclose(res.data, v.data * 2)


@pytest.mark.parametrize("num", [1, 2, 3, 4])
def test_merged_image_plotting(num):
    """Test plotting of collections as merged images."""
    grid = UnitGrid([16, 8])
    fc = FieldCollection([ScalarField.random_uniform(grid) for _ in range(num)])

    ref = fc._plot_merged_image()
    fc._update_merged_image_plot(ref)

    refs = fc.plot("merged")
    fc._update_plot(refs)

    # use some more fancy options
    fc.plot(
        "merged",
        colors=["viridis", "r", "inferno", "magma"],
        projection="mean",
        inverse_projection=True,
        background_color="g",
        transpose=True,
        vmin=-1,
        vmax=[1, 2, 3, 4],
    )


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"colors": ["r", "viridis"]},
        {"projection": "mean"},
        {"background_color": "k", "inverse_projection": True, "vmin": [0, None]},
    ],
)
def test_merged_image_plotting_update(args, rng):
    """Test that updating a merged image uses the original arguments."""
    grid = UnitGrid([6, 4])
    fc1 = FieldCollection.scalar_random_uniform(2, grid, rng=rng)
    fc2 = FieldCollection.scalar_random_uniform(2, grid, rng=rng)

    refs = fc1.plot("merged", **args)
    image1 = np.array(refs[0].element.get_array())
    fc2._update_plot(refs)
    image2 = np.array(refs[0].element.get_array())
    expected = fc2.plot("merged", **args)[0].element.get_array()
    np.testing.assert_allclose(image2, expected)

    # going back to the old data reproduces the original image
    assert not np.allclose(image1, image2)
    fc1._update_plot(refs)
    np.testing.assert_allclose(refs[0].element.get_array(), image1)


@pytest.mark.parametrize("num", [1, 2, 3, 4])
def test_merged_line_plotting(num):
    """Test plotting of collections as merged lines."""
    grid = UnitGrid([8])
    fc = FieldCollection([ScalarField.random_uniform(grid) for _ in range(num)])

    ref = fc._plot_merged_lines()
    fc._update_merged_line_plot(ref)

    refs = fc.plot("merged")
    fc._update_plot(refs)

    # use some more fancy options
    fc.plot(
        "merged",
        scalar="abs",
        extract="cut_0",
        ylabel="Summary",
        ylim=[0, 1],
        legend=True,
    )


@pytest.mark.parametrize("on_right_axes", [(), (1,)])
def test_merged_line_plotting_update_limits(on_right_axes):
    """Test that limits of merged line plots are adjusted when they are updated."""
    grid = UnitGrid([3])
    fc = FieldCollection([ScalarField(grid, [0, 1, 2]), ScalarField(grid, [1, 2, 3])])

    ref = fc.plot("merged", on_right_axes=on_right_axes)[0]
    (fc * 10)._update_plot([ref])
    expected = (fc * 10).plot("merged", on_right_axes=on_right_axes)[0]
    for line, line_expected in zip(ref.element, expected.element, strict=True):
        ylim = line_expected.axes.get_ylim()
        assert line.axes.get_ylim() == pytest.approx(ylim)

    # explicit limits are not changed
    ref = fc.plot("merged", ylim=(0, 1))[0]
    (fc * 10)._update_plot([ref])
    assert ref.ax.get_ylim() == (0, 1)


def test_collection_slice_project():
    """Test slicing and projection of field data."""
    grid = UnitGrid([8, 16])
    fc = FieldCollection.scalar_random_uniform(2, grid)

    f2 = fc.slice({"x": 0.5}, label="sliced")
    np.testing.assert_allclose(f2[0].data, fc[0].data[0, :])
    assert f2.label == "sliced"

    f3 = fc.project("x", label="projected")
    np.testing.assert_allclose(f3[0].data, fc[0].data.sum(axis=0))
    assert f3.label == "projected"

    f4 = fc.project("x", method="max")
    np.testing.assert_allclose(f4[0].data, fc[0].data.max(axis=0))


def test_collection_slice_project_wrong_type():
    """Test slicing and projection of field data."""
    grid = UnitGrid([8, 16])
    fc = FieldCollection([VectorField(grid)])

    with pytest.raises(TypeError):
        fc.slice({"x": 0.5})

    with pytest.raises(TypeError):
        fc.project("x")


def test_field_collection_plotting():
    """Test different arrangements of field plotting."""
    grid = UnitGrid([2])

    def get_panel_count(arrangement):
        ref = field.plot(arrangement=arrangement, action="none")
        return len(ref[0].ax.figure.get_axes())

    field = FieldCollection.scalar_random_uniform(4, grid)
    assert get_panel_count("horizontal") == 4
    assert get_panel_count("vertical") == 4
    assert get_panel_count("square") == 4
    assert get_panel_count((-1, 2)) == 4
    assert get_panel_count((2, -1)) == 4
    assert get_panel_count((-1, -1)) == 4

    field = FieldCollection.scalar_random_uniform(5, grid)
    assert get_panel_count("horizontal") == 5
    assert get_panel_count("vertical") == 5
    assert get_panel_count("square") == 9
    assert get_panel_count((3, 4)) == 12
    assert get_panel_count((2, -1)) == 6
    assert get_panel_count((-1, 3)) == 6
    assert get_panel_count((-1, -1)) == 9
    with pytest.raises(ValueError):
        get_panel_count((0, 4))
    with pytest.raises(ValueError):
        get_panel_count((4, 0))
    with pytest.raises(TypeError):
        get_panel_count(4)


def test_plotting_secondary_axes():
    """Test plotting involving a secondary axes"""
    grid = UnitGrid([4])
    fc = FieldCollection.scalar_random_uniform(3, grid)
    fc.plot("merged", on_right_axes=(0,), ylabel="left")
    fc.plot("merged", on_right_axes=(0, 1, 2), ylabel=("left", "right"))
