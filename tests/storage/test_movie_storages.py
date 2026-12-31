"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import logging
from pathlib import Path

import numpy as np
import pytest

import pde
from pde import MovieStorage
from pde.tools.ffmpeg import formats
from pde.tools.misc import module_available

RESOURCES_PATH = (
    Path(__file__).resolve().parents[1] / "resources" / "MovieStorage" / "legacy_errors"
)


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
@pytest.mark.parametrize("clear_data_shape", [False, True])
def test_movie_storage_clear(clear_data_shape, tmp_path):
    """Test whether clearing also resets the shape and dtype when requested."""
    path = tmp_path / "test_clear.avi"
    field = pde.ScalarField(pde.UnitGrid([4]), 0.5)
    storage = MovieStorage(path)
    storage.start_writing(field)
    storage.append(field, 0)
    storage.end_writing()

    storage.clear(clear_data_shape=clear_data_shape)
    assert not path.exists()
    if clear_data_shape:
        assert storage._data_shape is None
        assert storage._dtype is None
    else:
        assert storage.data_shape == field.data.shape
        assert storage.dtype == field.dtype


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
@pytest.mark.parametrize("grid_shape", [(16,), (16, 16), (5, 9)])
def test_movie_storage_scalar(grid_shape, tmp_path, rng):
    """Test storing scalar field as movie."""
    path = tmp_path / "test_movie_storage_scalar.avi"

    grid = pde.UnitGrid(grid_shape)
    field = pde.ScalarField.random_uniform(grid, rng=rng)
    eq = pde.DiffusionPDE()
    writer = MovieStorage(path)
    storage = pde.MemoryStorage()
    eq.solve(
        field,
        t_range=3.5,
        dt=0.1,
        backend="numpy",
        tracker=[storage.tracker(2), writer.tracker(2)],
    )

    reader = MovieStorage(path)
    assert len(reader) == 2
    np.testing.assert_allclose(reader.times, [0, 2])
    for i, field in enumerate(reader):
        assert field.grid == grid
        np.testing.assert_allclose(field.data, storage[i].data, atol=0.01)


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
@pytest.mark.parametrize("suffix", [".avi", ".mkv", ".mov"])
@pytest.mark.parametrize("write_times", [False, True])
@pytest.mark.parametrize("bits", [8, 16])
def test_movie_storage_container_roundtrip(suffix, write_times, bits, tmp_path):
    """Test the documented container formats."""
    path = tmp_path / f"test_container{suffix}"
    grid = pde.UnitGrid([4, 3])
    times = [0, 0.5, 2] if write_times else [0, 1, 2]

    writer = MovieStorage(
        path, bits_per_channel=bits, write_times=write_times, info={"payload": "x"}
    )
    if not write_times:
        writer.info.update({"t_start": 0, "dt": 1})
    writer.start_writing(pde.ScalarField(grid, 0))
    for t in times:
        writer.append(pde.ScalarField(grid, 0.1 + t / 4), t)
    writer.end_writing()

    reader = MovieStorage(path)
    assert len(reader) == 3
    np.testing.assert_allclose(reader.times, times)
    assert reader.info["payload"] == "x"
    assert formats[reader.info["video_format"]].bits_per_channel == bits
    for t, field in zip(times, reader, strict=True):
        np.testing.assert_allclose(field.data, 0.1 + t / 4, atol=1 / 2**bits * 2)


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("num_fields", [1, 2, 3])
def test_movie_storage_collection(dim, num_fields, tmp_path):
    """Test storing field collection as movie."""
    path = tmp_path / f"test_movie_storage_collection_{dim}_{num_fields}.avi"

    grid = pde.UnitGrid([8] * dim)
    field = pde.FieldCollection([pde.ScalarField(grid)] * num_fields)
    eq = pde.PDE(dict([("a", "1"), ("b", "2"), ("c", "3")][:num_fields]))
    writer = MovieStorage(path, vmax=[5, 10, 15])
    eq.solve(field, t_range=3.5, dt=0.1, backend="numpy", tracker=writer.tracker(1))

    reader = MovieStorage(path)
    assert len(reader) == 4
    assert reader.vmax == [5, 10, 15]
    for t, fields in enumerate(reader):
        assert fields.grid == grid
        for i, field in enumerate(fields):
            np.testing.assert_allclose(field.data, (i + 1) * t, atol=0.02, rtol=0.02)


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
@pytest.mark.parametrize("dim", [1, 2])
def test_movie_storage_vector(dim, tmp_path, rng):
    """Test storing scalar field as movie."""
    path = tmp_path / "test_movie_storage_vector.avi"

    grid = pde.UnitGrid([16] * dim)
    field = pde.VectorField.random_uniform(grid, rng=rng)
    eq = pde.PDE({"a": "-0.5 * a"})
    writer = MovieStorage(path)
    storage = pde.MemoryStorage()
    eq.solve(
        field,
        t_range=3.5,
        dt=0.1,
        backend="numpy",
        tracker=[storage.tracker(2), writer.tracker(2)],
    )
    assert len(writer._norms) == dim

    reader = MovieStorage(path)
    assert len(reader) == 2
    np.testing.assert_allclose(reader.times, [0, 2])
    for i, field in enumerate(reader):
        assert field.grid == grid
        assert isinstance(field, pde.VectorField)
        assert field.data.shape == (dim, *grid.shape)
        np.testing.assert_allclose(field.data, storage[i].data, atol=0.01)


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
@pytest.mark.parametrize("ext", [".mov", ".avi", ".mkv"])
def test_movie_storage_containers(ext, tmp_path, rng):
    """Test storing scalar field as movie with different extensions."""
    path = tmp_path / f"test_movie_storage_scalar{ext}"

    grid = pde.UnitGrid([16])
    field = pde.ScalarField.random_uniform(grid, rng=rng)
    eq = pde.DiffusionPDE()
    writer = MovieStorage(path)
    storage = pde.MemoryStorage()
    eq.solve(
        field,
        t_range=3.5,
        dt=0.1,
        backend="numpy",
        tracker=[storage.tracker(2), writer.tracker(2)],
    )

    reader = MovieStorage(path)
    assert len(reader) == 2
    np.testing.assert_allclose(reader.times, [0, 2])
    for i, field in enumerate(reader):
        assert field.grid == grid
        np.testing.assert_allclose(field.data, storage[i].data, atol=0.01)


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
@pytest.mark.parametrize(("name", "video_format"), formats.items())
@pytest.mark.parametrize("ext", [".avi", ".mov"])
def test_video_format(name, video_format, ext, tmp_path, rng):
    """Test all video_formats."""
    if np.issubdtype(video_format.dtype, np.integer):
        assert video_format.max_value == np.iinfo(video_format.dtype).max
    assert np.dtype(video_format.dtype).itemsize == video_format.bytes_per_channel

    path = tmp_path / f"test_movie_storage_{name}{ext}"

    field = pde.ScalarField.random_uniform(pde.UnitGrid([16]), rng=rng)
    writer = MovieStorage(path, video_format=name)
    storage = pde.MemoryStorage()
    pde.DiffusionPDE().solve(
        field,
        t_range=3.5,
        dt=0.1,
        backend="numpy",
        tracker=[storage.tracker(2), writer.tracker(2)],
    )

    atol = {8: 1e-2, 16: 1e-4, 32: 1e-8, 64: 1e-15}[video_format.bits_per_channel]
    reader = MovieStorage(path)
    for i, field in enumerate(reader):
        np.testing.assert_allclose(field.data, storage[i].data, atol=atol)


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
def test_too_many_channels(tmp_path, rng):
    """Test that data with too many channels throws an error."""
    path = tmp_path / "test_movie_complex.avi"

    field = pde.FieldCollection.scalar_random_uniform(5, pde.UnitGrid([16]), rng=rng)
    writer = MovieStorage(path)
    eq = pde.PDE(dict.fromkeys("abcde", "0"))
    with pytest.raises(RuntimeError):
        eq.solve(field, t_range=3.5, backend="numpy", tracker=writer.tracker(2))


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
def test_complex_data(tmp_path, rng):
    """Test that complex data throws an error."""
    path = tmp_path / "test_movie_complex.avi"

    field = pde.ScalarField.random_uniform(pde.UnitGrid([16]), dtype=complex, rng=rng)
    writer = MovieStorage(path)
    with pytest.raises(NotImplementedError):
        pde.DiffusionPDE().solve(
            field, t_range=3.5, backend="numpy", tracker=writer.tracker(2)
        )


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
def test_wrong_format():
    """Test how wrong files are dealt with."""
    import av

    reader = MovieStorage(RESOURCES_PATH / "does_not_exist.avi")
    with pytest.raises(OSError):
        print(reader.times)

    reader = MovieStorage(RESOURCES_PATH / "empty.avi")
    with pytest.raises(av.FFmpegError):
        print(reader.times)

    reader = MovieStorage(RESOURCES_PATH / "no_metadata.avi")
    np.testing.assert_allclose(reader.times, [0, 1])
    with pytest.raises(RuntimeError):
        reader[0]


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
@pytest.mark.parametrize(
    ("interrupt", "expected"),
    [
        (pde.FixedInterrupts([0.5, 0.7, 1.4]), [0.5, 0.7, 1.4]),
        (pde.ConstantInterrupts(1, t_start=1), [1, 2]),
        (2, [0, 2]),
        (pde.LogarithmicInterrupts(0.5, 2), [0, 0.5, 1.5]),
    ],
)
def test_stored_times(interrupt, expected, tmp_path):
    """Test how times are stored."""
    path = tmp_path / "test_movie_times.avi"

    field = pde.ScalarField(pde.UnitGrid([3]))
    writer = MovieStorage(path, write_times=True)
    eq = pde.DiffusionPDE()
    eq.solve(
        field, t_range=2.1, dt=0.1, backend="numpy", tracker=writer.tracker(interrupt)
    )

    assert writer._filename_times.exists()

    reader = MovieStorage(path, write_mode="reading")
    np.testing.assert_allclose(reader.times, expected, atol=0.01)


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
def test_unequal_spaced_times(tmp_path, caplog):
    """Test whether a warning is generated for unequally spaced times."""
    path = tmp_path / "test_movie_unequal_times.avi"

    field = pde.ScalarField(pde.UnitGrid([3]))
    writer = MovieStorage(path, write_times=False)
    tracker = writer.tracker(pde.FixedInterrupts([0.5, 0.7, 1.4]))
    eq = pde.DiffusionPDE()
    with caplog.at_level(logging.WARNING):
        eq.solve(field, t_range=2.1, dt=0.1, backend="numpy", tracker=tracker)

    assert "write_times=True" in caplog.text
    assert "Time mismatch" in caplog.text

    reader = MovieStorage(path, write_mode="reading")
    np.testing.assert_allclose(reader.times, [0.5, 1.5, 2.5], atol=0.01)


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("field_cls", [pde.ScalarField, pde.VectorField])
def test_movie_data_shape(dim, field_cls, tmp_path, rng):
    """Test that the data of movie storages has the same shape as that of others."""
    grid = pde.UnitGrid([8, 6][:dim])
    field = field_cls.random_uniform(grid, rng=rng)
    path = tmp_path / "test_movie_data_shape.avi"
    writer = MovieStorage(path)
    writer.start_writing(field)
    writer.append(field, 0)
    writer.append(field, 1)
    writer.end_writing()

    storage = MovieStorage(path)
    assert storage.data.shape == (2, *field.data.shape)
    np.testing.assert_allclose(storage.data[1], field.data, atol=0.01)
    extracted = storage.extract_time_range()
    np.testing.assert_allclose(extracted[1].data, field.data, atol=0.01)


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
def test_movie_storage_single_time(tmp_path):
    """Test reading a movie with a single time stamp."""
    path = tmp_path / "test_movie_single_time.avi"
    field = pde.ScalarField(pde.UnitGrid([4]), 0.5)
    writer = pde.MovieStorage(path, write_times=True)
    writer.start_writing(field)
    writer.append(field, 0.5)
    writer.end_writing()

    reader = pde.MovieStorage(path)
    np.testing.assert_allclose(reader.times, [0.5])
    assert [t for t, _ in reader.items()] == [0.5]


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
@pytest.mark.parametrize("write_times", [False, True])
@pytest.mark.parametrize("t_start", [None, 6])
@pytest.mark.parametrize("adaptive", [False, True])
def test_movie_storage_start_time(write_times, t_start, adaptive, tmp_path, caplog):
    """Test the times of simulations that do not start at t=0."""
    path = tmp_path / "test_movie_start_time.avi"
    field = pde.ScalarField(pde.UnitGrid([4]), 0.5)
    writer = MovieStorage(path, write_times=write_times)
    tracker = writer.tracker(pde.ConstantInterrupts(1, t_start=t_start))
    pde.DiffusionPDE().solve(
        field,
        t_range=(5, 8),
        dt=0.1,
        backend="numpy",
        adaptive=adaptive,
        tracker=tracker,
    )

    times = np.arange(5 if t_start is None else t_start, 9)
    np.testing.assert_allclose(writer.times, times)
    np.testing.assert_allclose(MovieStorage(path).times, times)
    assert "Time mismatch" not in caplog.text


@pytest.mark.skipif(not module_available("av"), reason="requires `av`")
def test_movie_storage_interrupt_warning(tmp_path, caplog):
    """Test the warning about interrupts that are not equidistant."""
    storage = MovieStorage(tmp_path / "test_movie_interrupts.avi")
    storage.tracker(pde.ConstantInterrupts(1))
    assert "write_times" not in caplog.text
    storage.tracker(pde.LogarithmicInterrupts(1, 2))
    assert "write_times" in caplog.text
