"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import os
import pickle
from unittest import mock

import numpy as np
import pytest

from pde import (
    PDE,
    Controller,
    EulerSolver,
    FieldCollection,
    MemoryStorage,
    ScalarField,
    UnitGrid,
)
from pde.pdes import AllenCahnPDE, CahnHilliardPDE, DiffusionPDE
from pde.tools.misc import module_available
from pde.trackers import registered_trackers, trackers
from pde.trackers.base import TrackerBase
from pde.trackers.interrupts import ConstantInterrupts
from pde.visualization.movies import Movie


def test_plot_tracker(tmp_path, rng):
    """Test whether the plot tracker creates files without errors."""
    output_file = tmp_path / "img.png"

    def get_title(state, t):
        return f"{state.integral:g} at {t:g}"

    grid = UnitGrid([4, 4])
    state = ScalarField.random_uniform(grid, rng=rng)
    eq = DiffusionPDE()
    tracker = trackers.PlotTracker(
        output_file=output_file,
        title=get_title,
        interrupts=0.1,
        show=False,
        tight_layout=True,
    )

    eq.solve(state, t_range=0.5, dt=0.005, tracker=tracker, backend="numpy")

    assert output_file.stat().st_size > 0


@pytest.mark.skipif(not Movie.is_available(), reason="no ffmpeg")
def test_plot_movie_tracker(tmp_path, rng):
    """Test whether the plot tracker creates files without errors."""
    output_file = tmp_path / "movie.mov"

    grid = UnitGrid([4, 4])
    state = ScalarField.random_uniform(grid, rng=rng)
    eq = DiffusionPDE()
    tracker = trackers.PlotTracker(
        movie=output_file, interrupts=0.1, show=False, tight_layout=True
    )

    eq.solve(state, t_range=0.5, dt=0.005, tracker=tracker, backend="numpy")

    assert output_file.stat().st_size > 0


@pytest.mark.skipif(not Movie.is_available(), reason="no ffmpeg")
def test_plot_tracker_movie_instance(tmp_path):
    """Test whether plots are hidden when they are written to a movie instance."""
    output_file = tmp_path / "movie.mp4"
    with Movie(output_file) as movie:
        assert not trackers.PlotTracker(movie=movie).show
        assert trackers.PlotTracker(movie=movie, show=True).show

        # all frames need to be written, independent of the frame rate for the display
        tracker = trackers.PlotTracker(movie=movie, interrupts=0.1, max_fps=1e-3)
        with mock.patch.object(movie, "add_figure") as add_figure:
            DiffusionPDE().solve(
                ScalarField(UnitGrid([4, 4])),
                t_range=0.5,
                dt=0.005,
                tracker=tracker,
                backend="numpy",
            )
        assert add_figure.call_count == 6


def test_simple_progress():
    """Simple test for basic progress bar."""
    pbar = trackers.ProgressTracker(interrupts=1)
    field = ScalarField(UnitGrid([3]))
    pbar.initialize(field)
    pbar.update(field, 2)
    pbar.finalize(field, 2)


def test_trackers(rng):
    """Test whether simple trackers can be used."""
    times = []

    def store_time(state, t):
        times.append(t)

    def get_sparse_matrix_data(state):
        return {"integral": state.integral}

    with open(os.devnull, "w") as devnull:  # noqa: PTH123
        data = trackers.DataTracker(get_sparse_matrix_data, interrupts=0.1)
        tracker_list = [
            trackers.PrintTracker(interrupts=0.1, stream=devnull),
            trackers.CallbackTracker(store_time, interrupts=0.1),
            None,  # should be ignored
            data,
        ]
        tracker_list.append(trackers.PlotTracker(interrupts=0.1, show=False))

        grid = UnitGrid([16, 16])
        state = ScalarField.random_uniform(grid, 0.2, 0.3, rng=rng)
        eq = DiffusionPDE()
        eq.solve(state, t_range=1, dt=0.005, tracker=tracker_list)

    assert times == data.times
    if module_available("pandas"):
        df = data.dataframe
        np.testing.assert_allclose(df["time"], times)
        np.testing.assert_allclose(df["integral"], state.integral)


def test_callback_tracker(rng):
    """Test trackers that support a callback."""
    data = []

    def store_mean_data(state):
        data.append(state.average)

    def get_mean_data(state):
        return state.average

    grid = UnitGrid([4, 4])
    state = ScalarField.random_uniform(grid, 0.2, 0.3, rng=rng)
    eq = DiffusionPDE()
    data_tracker = trackers.DataTracker(get_mean_data, interrupts=0.1)
    callback_tracker = trackers.CallbackTracker(store_mean_data, interrupts=0.1)
    tracker_list = [data_tracker, callback_tracker]
    eq.solve(state, t_range=0.5, dt=0.005, tracker=tracker_list, backend="numpy")

    np.testing.assert_array_equal(data, data_tracker.data)

    data = []

    def store_time(state, t):
        data.append(t)

    def get_time(state, t):
        return t

    grid = UnitGrid([4, 4])
    state = ScalarField.random_uniform(grid, 0.2, 0.3, rng=rng)
    eq = DiffusionPDE()
    data_tracker = trackers.DataTracker(get_time, interrupts=0.1)
    tracker_list = [trackers.CallbackTracker(store_time, interrupts=0.1), data_tracker]
    eq.solve(state, t_range=0.5, dt=0.005, tracker=tracker_list, backend="numpy")

    ts = np.arange(0, 0.55, 0.1)
    np.testing.assert_allclose(data, ts, atol=1e-2)
    np.testing.assert_allclose(data_tracker.data, ts, atol=1e-2)


def test_data_tracker(tmp_path):
    """Test the DataTracker."""
    field = ScalarField(UnitGrid([4, 4]))
    eq = DiffusionPDE()

    path = tmp_path / "test_data_tracker.pickle"
    data1 = trackers.DataTracker(lambda f: f.average, filename=path)
    data2 = trackers.DataTracker(lambda f: {"avg": f.average, "int": f.integral})
    eq.solve(field, 10, tracker=[data1, data2])

    with path.open("br") as fp:
        time, data = pickle.load(fp)
    np.testing.assert_allclose(time, np.arange(11))
    assert isinstance(data, list)
    assert len(data) == 11

    assert path.stat().st_size > 0


def test_steady_state_tracker():
    """Test the SteadyStateTracker."""
    storage = MemoryStorage()
    c0 = ScalarField.from_expression(UnitGrid([5]), "sin(x)")
    eq = DiffusionPDE()

    # use basic form
    tracker = trackers.SteadyStateTracker(atol=0.05, rtol=0.05, progress=True)
    eq.solve(c0, 1e4, dt=0.1, tracker=[tracker, storage.tracker(interrupts=1e2)])
    assert len(storage) < 20  # finished early

    # use form with the evolution rate supplied
    tracker = trackers.SteadyStateTracker(
        atol=0.05,
        rtol=0.05,
        progress=True,
        evolution_rate=eq.make_pde_rhs(c0, backend="numpy"),
    )
    eq.solve(c0, 1e4, dt=0.1, tracker=[tracker, storage.tracker(interrupts=1e2)])
    assert len(storage) < 20  # finished early


def test_steady_state_tracker_reuse():
    """Test that SteadyStateTracker does not compare states of two simulations."""
    tracker = trackers.SteadyStateTracker(interrupts=1)
    state = ScalarField(UnitGrid([4]), 1)
    state = DiffusionPDE().solve(state, t_range=5, dt=0.1, tracker=tracker)

    # continue with an equation that changes the state
    result = PDE({"c": "1"}).solve(state, t_range=5, dt=0.1, tracker=tracker)
    np.testing.assert_allclose(result.data, 6)

    # use a state with a different shape
    state = ScalarField(UnitGrid([8]), 1)
    result = PDE({"c": "1"}).solve(state, t_range=5, dt=0.1, tracker=tracker)
    np.testing.assert_allclose(result.data, 6)


def test_small_tracker_dt(rng):
    """Test the case where the dt of the tracker is smaller than the dt of the
    simulation."""
    storage = MemoryStorage()
    eq = DiffusionPDE()
    c0 = ScalarField.random_uniform(UnitGrid([4, 4]), 0.1, 0.2, rng=rng)
    eq.solve(
        c0, 1e-2, dt=1e-3, solver="euler", tracker=storage.tracker(interrupts=1e-4)
    )
    assert len(storage) == 11


def test_maxruntime_tracker(rng):
    """Test the MaxRuntimeTracker."""
    s = ScalarField.random_uniform(UnitGrid([128]), rng=rng)
    tracker = trackers.MaxRuntimeTracker("0:01")
    sol = EulerSolver(DiffusionPDE())
    con = Controller(sol, t_range=1e4, tracker=tracker)
    con.run(s, dt=1e-3)


def test_walltime_tracker(rng):
    """Test the WalltimeTracker."""
    state = ScalarField.random_uniform(UnitGrid([16]), rng=rng)
    eq = DiffusionPDE()
    tracker = trackers.WalltimeTracker(2)
    eq.solve(state, t_range=11, tracker=tracker)
    data = np.asarray(tracker.data)
    np.testing.assert_allclose(data[:, 0], np.arange(0, 11, 2))
    assert all(np.diff(data[:, 1]) > 0)


def test_consistency_tracker(rng):
    """Test the ConsistencyTracker."""
    s = ScalarField.random_uniform(UnitGrid([128]), rng=rng)
    sol = EulerSolver(DiffusionPDE(1e3))
    con = Controller(sol, t_range=1e5, tracker=["consistency"])
    with np.errstate(all="ignore"):
        con.run(s, dt=1)
    assert con.info["t_final"] < con.info["t_end"]


def test_material_conservation_tracker(rng):
    """Test the MaterialConservationTracker."""
    state = ScalarField.random_uniform(UnitGrid([8, 8]), 0, 1, rng=rng)

    solver = EulerSolver(CahnHilliardPDE())
    controller = Controller(solver, t_range=1, tracker=["material_conservation"])
    controller.run(state, dt=1e-3)
    assert controller.info["t_final"] >= 1

    solver = EulerSolver(AllenCahnPDE())
    controller = Controller(solver, t_range=1, tracker=["material_conservation"])
    controller.run(state, dt=1e-3)
    assert controller.info["t_final"] <= 1


def test_registered_trackers():
    """Test the registered_trackers function."""
    for name, cls in registered_trackers().items():
        assert isinstance(name, str)
        tracker = TrackerBase.from_data(name)
        assert isinstance(tracker, cls)


def test_double_tracker(rng):
    """Simple test for using a custom tracker twice."""
    interrupts = ConstantInterrupts(1)
    times1, times2 = [], []
    t1 = trackers.CallbackTracker(lambda s, t: times1.append(t), interrupts=interrupts)
    t2 = trackers.CallbackTracker(lambda s, t: times2.append(t), interrupts=interrupts)

    field = ScalarField.random_uniform(UnitGrid([3]), rng=rng)
    DiffusionPDE().solve(field, t_range=4, dt=0.1, tracker=[t1, t2])

    np.testing.assert_allclose(times1, np.arange(5))
    np.testing.assert_allclose(times2, np.arange(5))


def test_plot_tracker_transformation(tmp_path, rng):
    """Test whether the plot tracker works with transformations."""
    output_file = tmp_path / "img.png"

    def get_title(state, t):
        return f"{state.integrals} at {t:g}"

    def add_square(field, t):
        return FieldCollection([field + t, field**2])

    grid = UnitGrid([4, 4])
    state = ScalarField.random_uniform(grid, rng=rng)
    eq = DiffusionPDE()
    tracker = trackers.PlotTracker(
        output_file=output_file,
        title=get_title,
        interrupts=0.1,
        show=False,
        transformation=add_square,
    )

    eq.solve(state, t_range=0.5, dt=0.005, tracker=tracker, backend="numpy")

    assert output_file.stat().st_size > 0


def test_plot_tracker_transformation_warning(rng):
    """Test whether the plot tracker warns when wrong transformation is used."""
    grid = UnitGrid([4, 4])
    state = ScalarField.random_uniform(grid, rng=rng)
    eq = DiffusionPDE()
    tracker = trackers.PlotTracker(interrupts=0.1, transformation=lambda state: None)

    with (
        pytest.raises(AttributeError),
        pytest.warns(UserWarning, match="did not return a field"),
    ):
        eq.solve(state, t_range=0.5, dt=0.005, tracker=tracker, backend="numpy")
