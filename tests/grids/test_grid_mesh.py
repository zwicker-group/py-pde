"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import numpy as np
import pytest

from pde import (
    DiffusionPDE,
    FieldCollection,
    ScalarField,
    Tensor2Field,
    VectorField,
    get_backend,
)
from pde.grids import CylindricalSymGrid, PolarSymGrid, SphericalSymGrid, UnitGrid
from pde.grids._mesh import GridMesh, _get_optimal_decomposition
from pde.grids.boundaries.local import BCDataError
from pde.tools import mpi

GRIDS = [
    (UnitGrid([3, 4]), [1, -1]),
    (PolarSymGrid(3, 4), [-1]),
    (SphericalSymGrid(3, 4), [-1]),
    (CylindricalSymGrid(3, (0, 3), 4, periodic_z=True), [1, -1]),
]


@pytest.mark.multiprocessing
def test_basic_mpi_methods():
    """Test very basic methods."""
    mesh = GridMesh.from_grid(UnitGrid([4]))

    value = mesh.broadcast(mpi.rank)
    assert value == 0

    value = mesh.gather(mpi.rank)
    if mpi.is_main:
        assert value == list(range(mpi.size))
    else:
        assert value is None

    value = mesh.allgather(mpi.rank)
    assert value == list(range(mpi.size))


@pytest.mark.parametrize(("grid", "decomposition"), GRIDS)
def test_generic_meshes(grid, decomposition):
    """Test generic functions of the grid mesh."""
    mesh = GridMesh.from_grid(grid, decomposition)
    assert len(mesh) == mpi.size
    mesh.plot(action="close")


@pytest.mark.parametrize("periodic", [[True, True], [True, False]])
def test_auto_boundary_conditions_on_mesh(periodic):
    """Automatic conditions use global rather than subgrid periodicity."""
    grid = UnitGrid([8, 8], periodic=periodic)
    mesh = GridMesh.from_grid(grid, [2, 1])
    subgrid = mesh.current_grid
    assert not subgrid.periodic[0]
    if all(periodic):
        assert subgrid.get_boundary_conditions(
            "auto"
        ) == subgrid.get_boundary_conditions("periodic")
    else:
        with pytest.raises(BCDataError, match=r"boundary conditions.*y"):
            subgrid.get_boundary_conditions("auto")


@pytest.mark.parametrize("decomp", ["auto", (1, 1), (2, 1), (1, 2), (2, 2)])
def test_split_fields(decomp, rng):
    """Test splitting and recombining fields."""
    grid = UnitGrid([8, 8])
    mesh = GridMesh.from_grid(grid, decomp)

    field = ScalarField(grid)
    field._data_full = rng.uniform(size=grid._shape_full)
    subfields = [mesh.extract_subfield(field, node_id) for node_id in range(len(mesh))]

    field_comb = mesh.combine_field_data([f.data for f in subfields])
    assert field == field_comb


@pytest.mark.parametrize("radius", [4, (1, 5)])
@pytest.mark.parametrize("decomp", [(2, 1), (1, 2), (2, 2)])
def test_split_cylindrical_grid(radius, decomp, rng):
    """Test splitting cylindrical grids, including along the radial axis."""
    grid = CylindricalSymGrid(radius, (0, 3), 8)
    mesh = GridMesh.from_grid(grid, decomp)
    assert mesh.shape == decomp
    assert sum(subgrid.volume for subgrid in mesh.subgrids.flat) == pytest.approx(
        grid.volume
    )

    field = ScalarField.random_uniform(grid, rng=rng)
    subfields = [mesh.extract_subfield(field, node_id) for node_id in range(len(mesh))]
    field_comb = mesh.combine_field_data([f.data for f in subfields])
    np.testing.assert_array_equal(field_comb, field.data)


@pytest.mark.multiprocessing
@pytest.mark.parametrize("decomp", ["auto", (-1,), (-1, 1), (1, -1)])
@pytest.mark.parametrize("dtype", [int, float, complex])
def test_split_fields_mpi(decomp, dtype, rng):
    """Test splitting and recombining fields using multiprocessing."""
    dim = len(decomp)
    grid = UnitGrid([8] * dim)
    mesh = GridMesh.from_grid(grid, decomp)

    field = ScalarField(grid, dtype=dtype)
    if dtype is int:
        field._data_full = rng.integers(0, 10, size=grid._shape_full)
    elif dtype is complex:
        field._data_full.real = rng.random(size=grid._shape_full)
        field._data_full.imag = rng.random(size=grid._shape_full)
    else:
        field._data_full = rng.random(size=grid._shape_full)

    # split without ghost cells
    subfield = mesh.split_field_mpi(field)
    field_data = mesh.combine_field_data_mpi(subfield.data)
    if mpi.is_main:
        assert subfield.label == field.label
        np.testing.assert_equal(field.data, field_data)
    else:
        assert field_data is None

    # split without ghost cells
    subfield_data = mesh.split_field_data_mpi(field.data, with_ghost_cells=False)
    np.testing.assert_equal(subfield.data, subfield_data)
    field_data = mesh.combine_field_data_mpi(subfield_data)
    if mpi.is_main:
        np.testing.assert_equal(field.data, field_data)
    else:
        assert field_data is None

    # split with ghost cells
    subfield_data = mesh.split_field_data_mpi(field._data_full, with_ghost_cells=True)
    np.testing.assert_equal(subfield._data_full, subfield_data)
    field_data = mesh.combine_field_data_mpi(
        subfield_data[(slice(1, -1),) * dim], with_ghost_cells=False
    )
    if mpi.is_main:
        np.testing.assert_equal(field.data, field_data)
    else:
        assert field_data is None


@pytest.mark.multiprocessing
@pytest.mark.parametrize("decomp", ["auto", (-1,), (-1, 1), (1, -1)])
def test_split_fieldcollections_mpi(decomp, rng):
    """Test splitting and recombining field collections using multiprocessing."""
    dim = len(decomp)
    grid = UnitGrid([8] * dim)
    mesh = GridMesh.from_grid(grid, decomp)

    sf = ScalarField.random_uniform(grid, rng=rng)
    vf = VectorField.random_uniform(grid, rng=rng)
    fc = FieldCollection([sf, vf], labels=["s", "v"])

    # split without ghost cells
    subfield = mesh.split_field_mpi(fc)
    sub_sf = mesh.split_field_mpi(sf)
    sub_vf = mesh.split_field_mpi(vf)
    sub_fc = FieldCollection([sub_sf, sub_vf], labels=["s", "v"])
    np.testing.assert_allclose(subfield.data, sub_fc.data)

    fc_data = mesh.combine_field_data_mpi(subfield.data)
    if mpi.is_main:
        assert subfield.labels == fc.labels
        np.testing.assert_equal(fc.data, fc_data)
    else:
        assert fc_data is None

    # split without ghost cells
    subfield_data = mesh.split_field_data_mpi(fc.data, with_ghost_cells=False)
    np.testing.assert_equal(subfield.data, subfield_data)
    fc_data = mesh.combine_field_data_mpi(subfield_data)
    if mpi.is_main:
        np.testing.assert_equal(fc.data, fc_data)
    else:
        assert fc_data is None

    # split with ghost cells
    subfield_data = mesh.split_field_data_mpi(fc._data_full, with_ghost_cells=True)
    np.testing.assert_equal(subfield._data_full, subfield_data)
    fc_data = mesh.combine_field_data_mpi(
        subfield_data[(...,) + (slice(1, -1),) * dim], with_ghost_cells=False
    )
    if mpi.is_main:
        np.testing.assert_equal(fc.data, fc_data)
    else:
        assert fc_data is None


@pytest.mark.multiprocessing
@pytest.mark.parametrize("bc", ["periodic", "value", "derivative", "curvature"])
def test_boundary_conditions_numpy(bc, rng):
    """Test setting boundary conditions using numpy."""
    grid = UnitGrid([8, 8], periodic=(bc == "periodic"))
    mesh = GridMesh.from_grid(grid)

    field = ScalarField.random_uniform(grid, rng=rng)

    # split without ghost cells
    f1 = mesh.split_field_mpi(field)
    f1.set_ghost_cells(bc)

    # split after setting ghost cells
    field.set_ghost_cells(bc)
    f2 = mesh.split_field_mpi(field)

    np.testing.assert_equal(f1._data_full[1:-1, :], f2._data_full[1:-1, :])
    np.testing.assert_equal(f1._data_full[:, 1:-1], f2._data_full[:, 1:-1])


@pytest.mark.multiprocessing
@pytest.mark.parametrize("bc", ["periodic", "value", "derivative", "curvature"])
def test_boundary_conditions_numba(bc, rng):
    """Test setting boundary conditions using numba."""
    grid = UnitGrid([8, 8], periodic=(bc == "periodic"))
    mesh = GridMesh.from_grid(grid)

    field = ScalarField.random_uniform(grid, rng=rng)

    # split without ghost cells
    f1 = mesh.split_field_mpi(field)
    bc1 = f1.grid.get_boundary_conditions(bc)
    get_backend("numba_mpi").make_ghost_cell_setter(bc1)(f1._data_full)

    # split after setting ghost cells
    bc2 = field.grid.get_boundary_conditions(bc)
    get_backend("numba_mpi").make_ghost_cell_setter(bc2)(field._data_full)
    f2 = mesh.split_field_mpi(field)

    np.testing.assert_equal(f1._data_full[1:-1, :], f2._data_full[1:-1, :])
    np.testing.assert_equal(f1._data_full[:, 1:-1], f2._data_full[:, 1:-1])


@pytest.mark.multiprocessing
def test_vector_boundary_conditions(rng):
    """Test setting vectorial boundary conditions."""
    grid = UnitGrid([8, 8])
    mesh = GridMesh.from_grid(grid)

    field = VectorField.random_uniform(grid, rng=rng)

    # split without ghost cells
    f1 = mesh.split_field_mpi(field)
    f1.set_ghost_cells({"value": [1, 2]})

    # split after setting ghost cells
    field.set_ghost_cells({"value": [1, 2]})
    f2 = mesh.split_field_mpi(field)

    np.testing.assert_equal(f1._data_full[:, 1:-1, :], f2._data_full[:, 1:-1, :])
    np.testing.assert_equal(f1._data_full[:, :, 1:-1], f2._data_full[:, :, 1:-1])


@pytest.mark.multiprocessing
@pytest.mark.parametrize(("grid", "decomposition"), GRIDS)
def test_noncartesian_grids(grid, decomposition, rng):
    """Test whether we can deal with non-cartesian grids."""
    field = ScalarField.random_uniform(grid, rng=rng)
    eq = DiffusionPDE()

    args = {
        "state": field,
        "t_range": 1,
        "dt": 0.1,
        "backend": "numba_mpi",
        "tracker": None,
    }
    res = eq.solve(solver="explicit_mpi", decomposition=decomposition, **args)

    if mpi.is_main:
        # check results in the main process
        expect = eq.solve(solver="euler", **args)
        np.testing.assert_allclose(res.data, expect.data)


@pytest.mark.multiprocessing
@pytest.mark.parametrize(("grid", "decomposition"), GRIDS)
@pytest.mark.parametrize("rank", [0, 2])
def test_integration_parallel(grid, decomposition, rank):
    """Test integration of fields over grids."""
    mesh = GridMesh.from_grid(grid, decomposition=decomposition)
    if rank == 0:
        field = ScalarField(grid, 1)
        expected = grid.volume
    else:
        field = Tensor2Field(grid, 1)
        expected = np.full((grid.dim,) * 2, grid.volume)
    subfield = mesh.extract_subfield(field)

    # numpy version
    np.testing.assert_allclose(field.integral, expected)
    np.testing.assert_allclose(subfield.integral, expected)

    # numba version
    res = subfield.grid.make_integrator(backend="numba_mpi")(subfield.data)
    assert rank > 0 or np.isscalar(res)
    np.testing.assert_allclose(res, expected)

    mean = subfield.grid.make_integrator(backend="numba_mpi", method="average")
    np.testing.assert_allclose(mean(subfield.data), expected / grid.volume)


def test_get_optimal_decomposition():
    """Test _get_optimal_decomposition function."""
    assert _get_optimal_decomposition([1], 1) == [1]
    assert _get_optimal_decomposition([1], 2) == [1]

    assert _get_optimal_decomposition([1, 2], 1) == [1, 1]
    assert _get_optimal_decomposition([1, 2], 2) == [1, 2]
    assert _get_optimal_decomposition([1, 2], 3) == [1, 2]
    assert _get_optimal_decomposition([100, 2], 1) == [1, 1]
    assert _get_optimal_decomposition([100, 2], 2) == [2, 1]
    assert _get_optimal_decomposition([100, 2], 3) == [3, 1]
    assert _get_optimal_decomposition([100, 2], 200) == [100, 2]
    assert _get_optimal_decomposition([2, 100], 1) == [1, 1]
    assert _get_optimal_decomposition([2, 100], 2) == [1, 2]
    assert _get_optimal_decomposition([2, 100], 3) == [1, 3]
    assert _get_optimal_decomposition([2, 100], 200) == [2, 100]

    assert _get_optimal_decomposition([4, 8, 2], 2) == [1, 2, 1]
    assert _get_optimal_decomposition([4, 8, 2], 8) == [2, 4, 1]
    assert _get_optimal_decomposition([4, 8, 2], 6) == [2, 3, 1]
    assert _get_optimal_decomposition([3, 8, 2], 6) == [1, 6, 1]
