"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import numpy as np
import pytest

import pde
from pde import DiffusionPDE, FileStorage, ScalarField, UnitGrid
from pde.tools.misc import module_available


@pytest.mark.skipif(not module_available("h5py"), reason="requires `h5py` module")
@pytest.mark.parametrize("collection", [True, False])
def test_storage_persistence(collection, tmp_path):
    """Test writing to persistent trackers."""
    dim = 5
    grid = UnitGrid([dim])
    scalar = ScalarField(grid)
    vector = pde.VectorField(grid)
    if collection:
        state = pde.FieldCollection([scalar, vector])
    else:
        state = scalar

    def assert_storage_content(storage, expect):
        """Helper function testing storage content."""
        if collection:
            for i in range(2):
                field_data = storage.extract_field(i).data
                np.testing.assert_array_equal(np.ravel(field_data), expect)
        else:
            np.testing.assert_array_equal(np.ravel(storage.data), expect)

    path = tmp_path / f"test_storage_persistence_{collection}.hdf5"

    # write some data
    for write_mode in ["append", "truncate_once", "truncate"]:
        with FileStorage(path, info={"a": 1}, write_mode=write_mode) as writer:
            # first batch
            writer.start_writing(state, info={"b": 2})
            state.data[:] = np.arange(dim)
            writer.append(state, 0)
            state.data[:] = np.arange(dim, 2 * dim)
            writer.append(state)
            writer.end_writing()

            # read first batch
            np.testing.assert_array_equal(writer.times, np.arange(2))
            assert_storage_content(writer, np.arange(10))
            assert {"a": 1, "b": 2}.items() <= writer.info.items()

            # second batch
            writer.start_writing(state, info={"c": 3})
            state.data[:] = np.arange(2 * dim, 3 * dim)
            writer.append(state, 2)
            writer.end_writing()

        # read the data
        with FileStorage(path) as reader:
            if write_mode == "truncate":
                np.testing.assert_array_equal(reader.times, np.array([2]))
                assert_storage_content(reader, np.arange(10, 15))
                assert reader.shape == (1, 2, 5) if collection else (1, 5)
                info = {"c": 3}
                assert info.items() <= reader.info.items()

            else:
                np.testing.assert_array_equal(reader.times, np.arange(3))
                assert_storage_content(reader, np.arange(15))
                assert reader.shape == (3, 2, 5) if collection else (3, 5)
                info = {"a": 1, "b": 2, "c": 3}
                assert info.items() <= reader.info.items()


@pytest.mark.skipif(not module_available("h5py"), reason="requires `h5py` module")
@pytest.mark.parametrize("compression", [True, False])
def test_simulation_persistence(compression, tmp_path, rng):
    """Test whether a tracker can accurately store information about simulation."""
    path = tmp_path / "test_simulation_persistence.hdf5"
    storage = FileStorage(path, compression=compression)

    # write some simulation data
    pde = DiffusionPDE()
    grid = UnitGrid([16, 16])  # generate grid
    state = ScalarField.random_uniform(grid, 0.2, 0.3, rng=rng)
    pde.solve(state, t_range=0.11, dt=0.001, tracker=storage.tracker(interrupts=0.05))
    storage.close()

    # read the data
    storage = FileStorage(path)
    np.testing.assert_almost_equal(storage.times, [0, 0.05, 0.1])
    data = np.array(storage.data)
    assert data.shape == (3, *state.data.shape)
    grid_res = storage.grid
    assert grid == grid_res
    grid_res = storage.grid
    assert grid == grid_res


@pytest.mark.skipif(not module_available("h5py"), reason="requires `h5py` module")
@pytest.mark.parametrize("compression", [True, False])
def test_storage_fixed_size(compression, tmp_path):
    """Test setting fixed size of FileStorage objects."""
    c = ScalarField(UnitGrid([2]), data=1)

    for fixed in [True, False]:
        path = tmp_path / f"test_storage_fixed_size_{fixed}.hdf5"
        storage = FileStorage(
            path, max_length=1 if fixed else None, compression=compression
        )
        assert len(storage) == 0

        storage.start_writing(c)
        assert len(storage) == 0
        storage.append(c, 0)
        assert len(storage) == 1

        if fixed:
            with pytest.raises((TypeError, ValueError, RuntimeError)):
                storage.append(c, 1)
            assert len(storage) == 1
            np.testing.assert_allclose(storage.times, [0])
        else:
            storage.append(c, 1)
            assert len(storage) == 2
            np.testing.assert_allclose(storage.times, [0, 1])


@pytest.mark.skipif(not module_available("h5py"), reason="requires `h5py` module")
def test_appending(tmp_path):
    """Test the appending data."""
    path = tmp_path / "test_appending.hdf5"

    c = ScalarField(UnitGrid([2]), data=1)
    storage = FileStorage(path)
    storage.start_writing(c)
    assert len(storage) == 0
    storage.append(c, 0)
    assert storage._file_state == "writing"
    assert len(storage) == 1
    storage.close()

    storage2 = FileStorage(path, write_mode="append")
    storage2.start_writing(c)
    storage2.append(c, 1)
    storage2.close()

    assert len(storage2) == 2


@pytest.mark.skipif(not module_available("h5py"), reason="requires `h5py` module")
def test_keep_opened(tmp_path):
    """Test the keep opened option."""
    path = tmp_path / "test_keep_opened.hdf5"

    c = ScalarField(UnitGrid([2]), data=1)
    storage = FileStorage(path, keep_opened=False)
    storage.start_writing(c)
    assert len(storage) == 0
    storage.append(c, 0)
    assert storage._file_state == "closed"
    assert len(storage) == 1
    assert storage._file_state == "reading"
    storage.append(c, 1)
    assert len(storage) == 2

    storage2 = FileStorage(path, write_mode="append")
    assert storage.times == storage2.times
    assert storage.data == storage2.data
    storage.close()  # close the old storage to enable writing here
    storage2.start_writing(c)
    storage2.append(c, 2)
    storage2.close()

    assert len(storage2) == 3
    np.testing.assert_allclose(storage2.times, np.arange(3))


@pytest.mark.skipif(not module_available("h5py"), reason="requires `h5py` module")
@pytest.mark.parametrize("dtype", [bool, float, complex])
@pytest.mark.parametrize("compression", [True, False])
def test_write_types(dtype, compression, tmp_path, rng):
    """Test whether complex data can be written."""
    path = tmp_path / "test_type_writing.hdf5"

    grid = UnitGrid([32])
    c = ScalarField.random_uniform(grid, rng=rng).copy(dtype=dtype)
    if dtype is complex:
        c += 1j * ScalarField.random_uniform(grid, rng=rng)

    storage = FileStorage(path, keep_opened=False, compression=compression)
    storage.start_writing(c)
    assert len(storage) == 0
    storage.append(c, 0)
    assert storage._file_state == "closed"
    assert len(storage) == 1
    assert storage._file_state == "reading"
    storage.append(c, 1)
    assert len(storage) == 2
    assert storage.dtype == np.dtype(dtype)

    storage2 = FileStorage(path, write_mode="append", compression=compression)
    assert storage.times == storage2.times
    assert storage.data == storage2.data
    storage.close()  # close the old storage to enable writing here
    storage2.start_writing(c)
    storage2.append(c, 2)
    storage2.close()

    assert len(storage2) == 3
    np.testing.assert_allclose(storage2.times, np.arange(3))
    assert storage2.dtype == np.dtype(dtype)

    storage3 = FileStorage(path, write_mode="reading", compression=compression)
    assert len(storage3) == 3
    for field in storage3:
        np.testing.assert_allclose(field.data, c.data)
    assert storage3.dtype == np.dtype(dtype)


@pytest.mark.skipif(not module_available("h5py"), reason="requires `h5py` module")
@pytest.mark.parametrize("max_length", [None, 8])
def test_keep_closed_finalization(max_length, tmp_path):
    """Finalize a storage whose last append already closed the file."""
    state = ScalarField(UnitGrid([3]), data=1)
    path = tmp_path / "closed.hdf5"
    storage = FileStorage(
        path, keep_opened=False, max_length=max_length, info={"stage": "initial"}
    )
    storage.start_writing(state)
    storage.append(state, 0)
    assert storage._file_state == "closed"
    storage.info["stage"] = "finished"
    storage.end_writing()
    assert storage._file_state == "closed"
    storage.end_writing()  # finalization is idempotent
    with FileStorage(path) as reader:
        assert len(reader) == 1
        assert reader.info["stage"] == "finished"
        np.testing.assert_array_equal(reader[0].data, state.data)


@pytest.mark.skipif(not module_available("h5py"), reason="requires `h5py` module")
@pytest.mark.parametrize("max_length", [None, 8])
def test_keep_closed_appending(max_length, tmp_path):
    """Persist the new length before another reader or append opens the file."""
    state = ScalarField(UnitGrid([3]))
    path = tmp_path / "appending.hdf5"
    initial = FileStorage(path, max_length=max_length)
    initial.start_writing(state)
    for time in [0, 1]:
        state.data[:] = time
        initial.append(state, time)
    initial.end_writing()

    storage = FileStorage(path, keep_opened=False, write_mode="append")
    storage.start_writing(state)
    for time in [2, 3, 4]:
        state.data[:] = time
        storage.append(state, time)
        assert storage._file_state == "closed"
        with FileStorage(path) as reader:
            assert len(reader) == time + 1
            for i, frame in enumerate(reader):
                np.testing.assert_array_equal(frame.data, np.full(3, i))
    storage.end_writing()


@pytest.mark.skipif(not module_available("h5py"), reason="requires `h5py` module")
@pytest.mark.parametrize("keep_opened", [True, False])
def test_empty_preallocated_storage(keep_opened, tmp_path):
    """Finalization must preserve zero written frames in a reserved file."""
    path = tmp_path / "empty.hdf5"
    storage = FileStorage(path, max_length=8, keep_opened=keep_opened)
    storage.start_writing(ScalarField(UnitGrid([3])))
    storage.end_writing()
    with FileStorage(path) as reader:
        assert len(reader) == 0
        assert list(reader) == []


@pytest.mark.skipif(not module_available("h5py"), reason="requires `h5py` module")
@pytest.mark.parametrize("max_length", [None, 3, 8])
@pytest.mark.parametrize("compression", [True, False])
def test_extract_preallocated_storage(max_length, compression, tmp_path):
    """Extract only written frames, including from partially filled files."""
    grid = UnitGrid([4, 5])
    state = pde.FieldCollection(
        [ScalarField(grid, label="scalar"), pde.VectorField(grid, label="vector")]
    )
    path = tmp_path / "preallocated.hdf5"
    writer = FileStorage(
        path,
        max_length=max_length,
        compression=compression,
    )
    writer.start_writing(state)
    expected = []
    for time in [1, 2, 3]:
        state.data[:] = time + np.arange(state.data.size).reshape(state.data.shape)
        writer.append(state, time)
        expected.append(state.copy())
    writer.end_writing()

    with FileStorage(path, write_mode="readonly") as storage:
        assert len(storage) == 3
        np.testing.assert_array_equal(storage.times, [1, 2, 3])
        for t_range, indices in [
            (None, [0, 1, 2]),
            (2, [0, 1]),
            ((2, None), [1, 2]),
            ((1.5, 2.5), [1]),
            ((4, 5), []),
        ]:
            extracted = storage.extract_time_range(t_range)
            np.testing.assert_array_equal(extracted.times, np.array([1, 2, 3])[indices])
            assert len(extracted) == len(indices)
            for frame, i in zip(extracted, indices, strict=True):
                np.testing.assert_array_equal(frame.data, expected[i].data)

        for field_index, label in enumerate(["scalar", "vector"]):
            extracted = storage.extract_field(label)
            np.testing.assert_array_equal(extracted.times, [1, 2, 3])
            assert len(extracted) == 3
            for frame, reference in zip(extracted, expected, strict=True):
                np.testing.assert_array_equal(frame.data, reference[field_index].data)
            extracted.data[0][...] = -1
            np.testing.assert_array_equal(storage[0].data, expected[0].data)


@pytest.mark.skipif(not module_available("h5py"), reason="requires `h5py` module")
@pytest.mark.parametrize("keep_opened", [True, False])
def test_times_of_preallocated_storage(keep_opened, tmp_path):
    """Times of a partially filled, preallocated storage."""
    field = ScalarField(UnitGrid([4]))
    path = tmp_path / "preallocated.hdf5"
    writer = FileStorage(path, max_length=5, keep_opened=keep_opened)
    writer.start_writing(field)
    for _ in range(3):
        writer.append(field)  # time points are chosen automatically
    np.testing.assert_array_equal(writer.times, [0, 1, 2])
    writer.end_writing()
    np.testing.assert_array_equal(writer.times, [0, 1, 2])
