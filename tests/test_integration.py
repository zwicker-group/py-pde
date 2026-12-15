"""Integration tests that use multiple modules together.

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import platform
import time
from pathlib import Path

import numpy as np
import pytest

from pde import (
    CallbackTracker,
    CartesianGrid,
    DiffusionPDE,
    FileStorage,
    MemoryStorage,
    PDEBase,
    ScalarField,
    UnitGrid,
)
from pde.tools import misc, mpi
from pde.tools.misc import get_array_namespace, module_available

ALL_BACKENDS = [
    "numpy",
    "numba",
    "jax-cpu",
    "jax-cuda",
    "torch-cpu",
    "torch-mps",
    "torch-cuda",
    "mlx",
]


@pytest.mark.skipif(not misc.module_available("h5py"), reason="requires `h5py` module")
def test_writing_to_storage(tmp_path, rng):
    """Test whether data is written to storage."""
    state = ScalarField.random_uniform(UnitGrid([3]), rng=rng)
    pde = DiffusionPDE()
    path = tmp_path / "test_writing_to_storage.hdf5"
    data = FileStorage(filename=path)
    pde.solve(state, t_range=1.1, dt=0.1, tracker=[data.tracker(0.5)])

    assert len(data) == 3


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_inhomogeneous_bcs_1(backend):
    """Test simulation with inhomogeneous boundary conditions."""
    grid = CartesianGrid([[0, 2 * np.pi], [0, 1]], [32, 2], periodic=[True, False])
    state = ScalarField(grid)
    eq = DiffusionPDE(bc={"x": "auto_periodic_neumann", "y": {"value": "sin(x)"}})
    sol = eq.solve(state, t_range=1e1, dt=1e-2, backend=backend, tracker=None)
    data = sol.get_line_data(extract="project_x")
    np.testing.assert_almost_equal(
        data["data_y"], 0.9 * np.sin(data["data_x"]), decimal=2
    )


def test_inhomogeneous_bcs_2():
    """Test simulation with inhomogeneous boundary conditions."""
    grid = CartesianGrid([[0, 1], [0, 1]], [8, 8], periodic=False)
    state = ScalarField(grid)
    eq = DiffusionPDE(bc={"value": "x + y"})
    sol = eq.solve(state, t_range=1e1, dt=1e-3, backend="numba", tracker=None)
    expect = ScalarField.from_expression(grid, "x + y")
    np.testing.assert_almost_equal(sol.data, expect.data)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_inhomogeneous_bcs_func(backend):
    """Test simulation with inhomogeneous boundary conditions."""
    grid = CartesianGrid([[-5, 5], [-5, 5]], 32)
    field = ScalarField(grid)

    def bc_value(adjacent_value, dx, x, y, t):
        return np.sign(x)

    bc = {"x": "derivative", "y-": "derivative", "y+": {"value_expression": bc_value}}
    eq = DiffusionPDE(bc=bc)
    res = eq.solve(
        field, t_range=10, dt=0.01, adaptive=True, backend=backend, tracker=None
    )
    assert np.all(res.data[:16] < 0)
    assert np.all(res.data[16:] > 0)


@pytest.mark.multiprocessing
def test_custom_pde_mpi(rng):
    """Test a custom PDE using the parallelized solver."""

    class TestPDE(PDEBase):
        def make_post_step_hook(self, state, backend):
            def post_step_hook(state_data, t, post_step_data):
                for i in range(state_data.size):
                    if state_data.flat[i] > 1:
                        state_data.flat[i] -= 1
                        post_step_data += 2
                return state_data, post_step_data

            return post_step_hook, 0.0

        def evolution_rate(self, state, t=0):
            return ScalarField(state.grid, 1)

        def make_evolution_rate(self, state, backend):
            def pde_rhs(state_data, t):
                return np.ones_like(state_data)

            return pde_rhs

    grid = UnitGrid([16, 16])
    field = ScalarField.random_uniform(grid, rng=rng)
    eq = TestPDE()

    args = {
        "state": field,
        "t_range": 1.01,
        "dt": 0.1,
        "tracker": None,
        "ret_info": True,
    }

    # res1, info1 = eq.solve(backend="numpy", solver="explicit_mpi", **args)
    # if mpi.is_main:
    #     assert all(v > 0 for v in info1["solver"]["post_step_data_list"])

    res2, info2 = eq.solve(backend="numba_mpi", solver="explicit_mpi", **args)
    if mpi.is_main:
        assert all(v > 0 for v in info2["solver"]["post_step_data_list"])

    if mpi.is_main:
        # check results in the main process
        expect, info3 = eq.solve(backend="numpy", solver="euler", **args)

        # np.testing.assert_allclose(res1.data, expect.data)
        np.testing.assert_allclose(res2.data, expect.data)
        assert info3["solver"]["post_step_data"] > 0

        for info in [info2["solver"]]:  # [info1["solver"], info2["solver"]]:
            assert info["steps"] == 11
            assert info["use_mpi"]
            assert sum(info["post_step_data_list"]) == info3["solver"]["post_step_data"]


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
@pytest.mark.parametrize("adaptive", [False])
def test_stop_iteration_hook(backend, adaptive):
    """Test a custom PDE raising StopIteration in a hook."""

    if backend.implementation == "torch":
        # backend.compile_options["fullgraph"] = False
        backend.config["compile"] = False

    class TestPDE(PDEBase):
        def make_post_step_hook(self, state, backend):
            def post_step_hook(state_data, t, post_step_data):
                if state_data.mean() > 0.7:
                    raise StopIteration
                post_step_data += 1
                return state_data, post_step_data

            return post_step_hook, 0

        def evolution_rate(self, state, t=0):
            return ScalarField(state.grid, 1)

        def make_evolution_rate(self, state, backend):
            def pde_rhs(state_data, t):
                nx = get_array_namespace(state_data)
                return nx.ones_like(state_data)

            return pde_rhs

    grid = UnitGrid([16])
    field = ScalarField(grid)
    storage = MemoryStorage()
    eq = TestPDE()

    args = {
        "state": field,
        "t_range": 1,
        "dt": 0.01,
        "adaptive": adaptive,
        "tracker": [
            storage.tracker(0.5),
            CallbackTracker(lambda state, time: None, 0.1),
        ],
        "ret_info": True,
    }
    res, info = eq.solve(backend=backend, solver="euler", **args)

    np.testing.assert_array_less(storage.data[-1], res.data)
    assert info["controller"]["stop_reason"] == "Tracker raised StopIteration"


@pytest.mark.parametrize(
    "backend", ["numpy", "numba", "torch-cpu", "torch-mps", "torch-cuda"], indirect=True
)
@pytest.mark.parametrize("adaptive", [True, False])
def test_custom_data_hook(backend, adaptive):
    """Test a custom PDE keeping track of data."""

    class TestPDE(PDEBase):
        def make_post_step_hook(self, state, backend):
            def post_step_hook(state_data, t, post_step_data):
                post_step_data = state_data.mean()
                return state_data, post_step_data

            return post_step_hook, 0.0

        def evolution_rate(self, state, t=0):
            return ScalarField(state.grid, 1)

        def make_evolution_rate(self, state, backend):
            def pde_rhs(state_data, t):
                nx = get_array_namespace(state_data)
                return nx.ones_like(state_data)

            return pde_rhs

    grid = UnitGrid([16])
    field = ScalarField(grid)
    eq = TestPDE()

    args = {
        "state": field,
        "t_range": 1,
        "dt": 0.1,
        "tracker": None,
        "ret_info": True,
        "adaptive": adaptive,
    }
    res, info = eq.solve(backend=backend, solver="euler", **args)

    np.testing.assert_allclose(res.data, 1.0, rtol=1e-5)
    assert info["solver"]["post_step_data"] == pytest.approx(res.data.mean())


@pytest.mark.parametrize("backend", ["numpy", "numba"], indirect=True)
def test_array_data_hook(backend):
    """Test a custom PDE keeping track of array data."""

    class TestPDE(PDEBase):
        def make_post_step_hook(self, state, backend):
            def post_step_hook(state_data, t, post_step_data):
                post_step_data += state_data
                return state_data, post_step_data

            return post_step_hook, np.zeros_like(state.data)

        def evolution_rate(self, state, t=0):
            return ScalarField(state.grid, 1)

        def make_evolution_rate(self, state, backend):
            def pde_rhs(state_data, t):
                nx = get_array_namespace(state_data)
                return nx.ones_like(state_data)

            return pde_rhs

    grid = UnitGrid([16])
    field = ScalarField(grid)
    eq = TestPDE()

    args = {"state": field, "t_range": 1, "dt": 0.1, "tracker": None, "ret_info": True}
    res, info = eq.solve(backend=backend, solver="euler", **args)

    np.testing.assert_allclose(res.data, 1.0, rtol=1e-6)
    value = np.linspace(0, 1, 11).sum()
    np.testing.assert_allclose(info["solver"]["post_step_data"], value)


@pytest.mark.skipif(
    platform.system() == "Windows", reason="submit_job has issues on windows"
)
@pytest.mark.skipif(
    not module_available("modelrunner", strict=True), reason="requires `py-modelrunner`"
)
def test_modelrunner_storage_one(tmp_path, capsys):
    """Test how modelrunner storage can be used."""
    import modelrunner as mr

    SCRIPT_PATH = Path(__file__).parent / "resources"
    assert SCRIPT_PATH.is_dir()
    output = tmp_path / "result.yaml"  # TODO: Change back to JSON
    assert not output.is_file()

    outs, errs = mr.submit_job(
        SCRIPT_PATH / "run_pde.py",
        output=output,
        # log_folder=tmp_path,
        parameters={"t_range": 1.5},
        method="foreground",
        overwrite_strategy="error",
    )
    assert outs == errs == ""
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
    assert output.is_file()

    # read storage manually
    with mr.open_storage(output, mode="read") as storage_obj:
        np.testing.assert_allclose(storage_obj["storage/trajectory"].times, [0, 1])
        assert isinstance(storage_obj["storage/initial_state"], ScalarField)

    # read storage using `Result` class
    result = mr.Result.from_file(output)
    assert isinstance(result.result["field"], ScalarField)
    assert isinstance(result.storage["initial_state"], ScalarField)
    np.testing.assert_allclose(result.storage["trajectory"].times, [0, 1])

    # delete temporary files
    for path in tmp_path.iterdir():
        path.unlink()


@pytest.mark.skipif(
    platform.system() == "Windows", reason="submit_jobs has issues on windows"
)
@pytest.mark.skipif(
    not module_available("modelrunner", strict=True), reason="need `py-modelrunner`"
)
@pytest.mark.skipif(not module_available("h5py"), reason="need `h5py`")
def test_modelrunner_storage_many(tmp_path):
    """Test how modelrunner storage can be used."""
    import modelrunner as mr

    SCRIPT_PATH = Path(__file__).parent / "resources"
    assert SCRIPT_PATH.is_dir()

    num_jobs = mr.submit_jobs(
        SCRIPT_PATH / "run_pde.py",
        output_folder=tmp_path,
        parameters={"t_range": [1.5, 2.5]},
        log_folder=tmp_path,
        method="foreground",
        overwrite_strategy="error",
    )
    assert num_jobs == 2

    # temporary fix of problem where storage was not immediately available for reading
    time.sleep(1)

    # read storage manually
    count = 0
    msg = "Files in tmpdir: " + ",".join(path.name for path in tmp_path.iterdir())
    for path in tmp_path.iterdir():
        if not path.is_file():
            pass  # skip other files
        if path.name.endswith("txt"):
            # read results of log files for debugging purposes
            with path.open() as f:
                msg += f"\n\nContent of {path.name}: " + f.read()
        else:
            # read actually stored results
            with mr.open_storage(path, mode="read") as storage:
                assert "initial_state" in storage["storage"]
                assert "trajectory" in storage["storage"]
                assert "result" in storage
                count += 1
    assert count == 2, msg  # found two files in the folder

    # read result using ResultCollection
    results = mr.ResultCollection.from_folder(tmp_path)
    assert len(results) == 2, msg  # found two results in the collection
    for result in results:
        t_range = result.model.parameters["t_range"]
        assert isinstance(result.result["field"], ScalarField)
        assert isinstance(result.storage["initial_state"], ScalarField)
        np.testing.assert_allclose(
            result.storage["trajectory"].times, range(int(t_range) + 1)
        )

    # delete temporary files
    for path in tmp_path.iterdir():
        path.unlink()


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_pde_with_bc_setter(backend):
    """Test a PDE with boundary conditions controlled by an explicit setter."""

    if backend.implementation == "jax":

        def setter(data, args=None):
            data = data.at[0, :].set(data[1, :])  # Neumann
            data = data.at[-1, :].set(2 * args.t - data[-2, :])  # Dirichlet ~ t
            data = data.at[:, 0].set(data[:, -2])  # periodic
            data = data.at[:, -1].set(data[:, 1])  # periodic
            return data

    else:  # torch, numpy, and numba backends

        def setter(data, args=None):
            data[0, :] = data[1, :]  # Neumann
            data[-1, :] = 2 * args.t - data[-2, :]  # Dirichlet ~ t
            data[:, 0] = data[:, -2]  # periodic
            data[:, -1] = data[:, 1]  # periodic
            return data

    field = ScalarField.random_normal(UnitGrid([4, 4], periodic=[False, True]))

    eq1 = DiffusionPDE(bc=setter)
    res1 = eq1.solve(field, t_range=1.01, dt=0.1, backend=backend, tracker=None)

    bc = {"x-": "neumann", "x+": {"value_expression": "t"}, "y": "periodic"}
    eq2 = DiffusionPDE(bc=bc)
    res2 = eq2.solve(field, t_range=1.01, dt=0.1, backend=backend, tracker=None)

    np.testing.assert_allclose(res1.data, res2.data)
