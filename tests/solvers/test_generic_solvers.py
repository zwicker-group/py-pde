"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import logging

import numpy as np
import pytest

from pde import (
    PDE,
    CartesianGrid,
    DiffusionPDE,
    FieldCollection,
    MemoryStorage,
    ScalarField,
    UnitGrid,
)
from pde.solvers import (
    AdamsBashforthSolver,
    Controller,
    CrankNicolsonSolver,
    DormandPrinceSolver,
    EulerSolver,
    ExplicitMPISolver,
    ImplicitSolver,
    MilsteinSolver,
    RungeKuttaLegendreSolver,
    RungeKuttaSolver,
    ScipySolver,
    registered_solvers,
)

SOLVER_CLASSES = [
    AdamsBashforthSolver,
    CrankNicolsonSolver,
    DormandPrinceSolver,
    EulerSolver,
    ImplicitSolver,
    MilsteinSolver,
    RungeKuttaLegendreSolver,
    RungeKuttaSolver,
    ScipySolver,
]

ADAPTIVE_SOLVER_CLASSES = [
    solver for solver in SOLVER_CLASSES if "adaptive" in solver.supported_modes
]

NOT_SUPPORTED = {
    "mlx": {ImplicitSolver, RungeKuttaLegendreSolver},
    "torch": {RungeKuttaLegendreSolver, DormandPrinceSolver},
}

ALL_BACKENDS = [
    "numpy",
    "numba",
    "jax-cpu",
    "jax-gpu",
    "torch-cpu",
    "torch-mps",
    "torch-cuda",
    "mlx",
]


def test_solver_registration():
    """Test solver registration."""
    solvers = registered_solvers()
    assert "euler" in solvers
    assert "implicit" in solvers
    assert "crank-nicolson" in solvers
    assert "scipy" in solvers


@pytest.mark.parametrize("solver_class", [EulerSolver, ImplicitSolver, MilsteinSolver])
def test_unknown_noise_implementation_after_solver_creation(solver_class, monkeypatch):
    """Stochastic solvers reject unknown noise implementations."""
    eq = DiffusionPDE(noise=1)
    solver = solver_class(eq, backend="numpy")
    monkeypatch.setattr(eq, "_get_noise_implementation", lambda: "future-noise")
    with pytest.raises(NotImplementedError, match="future-noise"):
        solver.make_stepper(ScalarField(UnitGrid([4])), dt=0.1)


def test_unknown_noise_implementation_mpi(monkeypatch):
    """The MPI solver's Euler step rejects unknown noise implementations."""
    eq = DiffusionPDE(noise=1)
    solver = ExplicitMPISolver(eq, backend="numpy")
    monkeypatch.setattr(eq, "_get_noise_implementation", lambda: "future-noise")
    with pytest.raises(NotImplementedError, match="future-noise"):
        solver._make_single_step_fixed_dt(ScalarField(UnitGrid([4])), dt=0.1)


@pytest.mark.parametrize("base", [EulerSolver, ImplicitSolver, MilsteinSolver])
def test_custom_solver_accepts_future_noise_implementation(base, monkeypatch):
    """A solver can implement a new interface without a central registry."""
    monkeypatch.setattr(base, "_subclasses", base._subclasses.copy())

    class FutureSolver(base):
        name = f"future-noise-test-{base.name}"

        def _make_single_step_fixed_dt_stochastic(self, state, dt):
            assert self.pde._get_noise_implementation() == "future-noise"
            return lambda state_data, t: state_data

    eq = DiffusionPDE(noise=1)
    monkeypatch.setattr(eq, "_get_noise_implementation", lambda: "future-noise")
    solver = FutureSolver(eq, backend="numpy")
    field = ScalarField(UnitGrid([4]), 1)
    result = Controller(solver, t_range=0.1, tracker=None).run(field, dt=0.1)
    np.testing.assert_equal(result.data, field.data)


@pytest.mark.parametrize(
    ("solver_class", "backend"),
    [
        (EulerSolver, "numpy"),
        (EulerSolver, "numba"),
        (EulerSolver, "jax-cpu"),
        (EulerSolver, "torch-cpu"),
        (ImplicitSolver, "numpy"),
        (ImplicitSolver, "numba"),
        (ImplicitSolver, "jax-cpu"),
        (ImplicitSolver, "torch-cpu"),
        (MilsteinSolver, "numpy"),
        (MilsteinSolver, "numba"),
        (MilsteinSolver, "torch-cpu"),
    ],
    indirect=["backend"],
)
def test_unknown_noise_implementation_at_stepper_creation(
    solver_class, backend, monkeypatch
):
    """Reject implementations changed after the solver has been created."""
    eq = DiffusionPDE(noise=1)
    solver = solver_class(eq, backend=backend)
    monkeypatch.setattr(eq, "_get_noise_implementation", lambda: "future-noise")
    field = ScalarField(UnitGrid([4]), 1.0)
    with pytest.raises(NotImplementedError, match="future-noise"):
        Controller(solver, t_range=0.1, tracker=None).run(field, dt=0.1)


@pytest.mark.parametrize(
    ("solver_class", "backend"),
    [
        (AdamsBashforthSolver, "numpy"),
        (AdamsBashforthSolver, "numba"),
        (AdamsBashforthSolver, "jax-cpu"),
        (AdamsBashforthSolver, "torch-cpu"),
        (CrankNicolsonSolver, "numpy"),
        (CrankNicolsonSolver, "jax-cpu"),
        (CrankNicolsonSolver, "torch-cpu"),
        (RungeKuttaSolver, "numpy"),
        (RungeKuttaSolver, "torch-cpu"),
        (RungeKuttaLegendreSolver, "numpy"),
        (ScipySolver, "numpy"),
    ],
    indirect=["backend"],
)
@pytest.mark.parametrize("noise", [0, 1])
def test_deterministic_solver_checks_is_sde(solver_class, backend, noise, monkeypatch):
    """Deterministic solvers decide whether to reject based on is_sde."""
    eq = DiffusionPDE(noise=noise)
    solver = solver_class(eq, backend=backend)
    monkeypatch.setattr(eq, "_get_noise_implementation", lambda: "future-noise")
    field = ScalarField(UnitGrid([4]), 1.0)
    if noise:
        with pytest.raises(RuntimeError, match="stochastic"):
            solver.make_stepper(field, dt=0.1)
    else:
        solver.make_stepper(field, dt=0.1)


@pytest.mark.parametrize("solver_class", [EulerSolver, RungeKuttaSolver])
@pytest.mark.parametrize(
    "backend", ["numpy", "numba", "jax-cpu", "torch-cpu"], indirect=True
)
@pytest.mark.parametrize("noise", [0, 1])
def test_adaptive_solver_checks_is_sde(solver_class, backend, noise, monkeypatch):
    """Adaptive solvers decide whether to reject based on is_sde."""
    eq = DiffusionPDE(noise=noise)
    solver = solver_class(eq, backend=backend, adaptive=True)
    monkeypatch.setattr(eq, "_get_noise_implementation", lambda: "future-noise")
    field = ScalarField(UnitGrid([4]))
    if noise:
        with pytest.raises(RuntimeError, match="stochastic"):
            solver.make_stepper(field, dt=0.1)
    else:
        solver.make_stepper(field, dt=0.1)


@pytest.mark.parametrize("solver_class", SOLVER_CLASSES)
@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_solvers_complex(solver_class, backend):
    """Test solvers with a complex PDE."""
    r = FieldCollection.scalar_random_uniform(2, UnitGrid([3]), labels=["a", "b"])
    c = r["a"] + 1j * r["b"]
    assert c.is_complex

    # assume c = a + i * b
    eq_c = PDE({"c": "-I * laplace(c)"})
    eq_r = PDE({"a": "laplace(b)", "b": "-laplace(a)"})
    res_r = eq_r.solve(r, t_range=1e-2, dt=1e-3, backend="numpy", tracker=None)
    exp_c = res_r[0].data + 1j * res_r[1].data

    solver = solver_class(eq_c, backend=backend)
    controller = Controller(solver, t_range=1e-2, tracker=None)
    res_c = controller.run(c, dt=1e-3)
    np.testing.assert_allclose(res_c.data, exp_c, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize(
    "solver_class", [EulerSolver, RungeKuttaSolver, DormandPrinceSolver]
)
def test_basic_adaptive_solver(solver_class):
    """Test basic adaptive solvers."""
    grid = UnitGrid([4])
    y0 = np.array([1e-3, 1e-3, 1e3, 1e3])
    field = ScalarField(grid, y0)
    eq = PDE({"c": "c"})

    dt = 0.1

    solver = solver_class(eq, adaptive=True, tolerance=1e-1)
    storage = MemoryStorage()
    controller = Controller(solver, t_range=10.1, tracker=storage.tracker(1.0))
    res = controller.run(field, dt=dt)

    np.testing.assert_allclose(res.data, y0 * np.exp(10.1), rtol=0.02)
    assert solver.info["steps"] != pytest.approx(10.1 / dt, abs=1)
    assert solver.info["dt_adaptive"]
    if solver_class is EulerSolver:
        assert solver.info["dt_statistics"]["min"] < 0.0005
    elif solver_class in {RungeKuttaSolver, DormandPrinceSolver}:
        assert solver.info["dt_statistics"]["min"] < 0.05
    else:
        raise
    assert np.allclose(storage.times, np.arange(11))
    assert "adaptive" in solver.supported_modes


@pytest.mark.parametrize("solver", SOLVER_CLASSES)
@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_deterministic_solver_backend_support(solver, backend, caplog):
    """Test all backends for all deterministic solvers with fixed dt."""
    eq = DiffusionPDE(noise=0)
    grid = CartesianGrid([[-6, 6]], 32)
    field = ScalarField.from_expression(grid, "heaviside(x)")

    args = {"t_range": 1, "solver": solver, "backend": backend, "tracker": None}

    if solver in NOT_SUPPORTED.get(backend.implementation, set()):
        # solver is not supported by backend
        with (
            caplog.at_level(logging.WARNING),
            pytest.raises((NotImplementedError, TypeError)) as exc_info,
        ):
            result = eq.solve(field, **args)
        if exc_info.type is not NotImplementedError:
            # if a random error is raised,
            assert "not supported by backend" in caplog.text

    else:
        # solver is supported by backend
        result = eq.solve(field, **args)
        expect = ScalarField.from_expression(grid, "0.5 + 0.5 * erf(x/2)")
        np.testing.assert_allclose(result.data, expect.data, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("solver", ADAPTIVE_SOLVER_CLASSES)
@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_adaptive_solver_backend_support(solver, backend, caplog):
    """Test all backends for all deterministic solvers with adaptive dt."""
    eq = DiffusionPDE(noise=0)
    grid = CartesianGrid([[-6, 6]], 32)
    field = ScalarField.from_expression(grid, "heaviside(x)")

    args = {
        "t_range": 1,
        "adaptive": True,
        "solver": solver,
        "backend": backend,
        "tracker": None,
    }

    if solver in NOT_SUPPORTED.get(backend.implementation, set()):
        # solver is not supported by backend
        with (
            caplog.at_level(logging.WARNING),
            pytest.raises((NotImplementedError, TypeError)) as exc_info,
        ):
            result = eq.solve(field, **args)
        if exc_info.type is not NotImplementedError:
            # if a random error is raised,
            assert "not supported by backend" in caplog.text

    else:
        # solver is supported by backend
        result = eq.solve(field, **args)
        expect = ScalarField.from_expression(grid, "0.5 + 0.5 * erf(x/2)")
        np.testing.assert_allclose(result.data, expect.data, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("solver", [EulerSolver, MilsteinSolver, ImplicitSolver])
@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_stochastic_solver_backend_support(solver, backend, caplog, rng):
    """Test all backends for all deterministic solvers with fixed dt."""
    eq = DiffusionPDE(noise=1e-4, rng=rng)
    grid = CartesianGrid([[-6, 6]], 32)
    field = ScalarField.from_expression(grid, "heaviside(x)")

    args = {
        "t_range": 1,
        "dt": 1e-3,
        "solver": solver,
        "backend": backend,
        "tracker": None,
    }

    if solver in NOT_SUPPORTED.get(backend.implementation, set()):
        # solver is not supported by backend
        with (
            caplog.at_level(logging.WARNING),
            pytest.raises((NotImplementedError, TypeError)) as exc_info,
        ):
            result = eq.solve(field, **args)
        if exc_info.type is not NotImplementedError:
            # if a random error is raised,
            assert "not supported by backend" in caplog.text

    else:
        # solver is supported by backend
        result = eq.solve(field, **args)
        expect = ScalarField.from_expression(grid, "0.5 + 0.5 * erf(x/2)")
        np.testing.assert_allclose(result.data, expect.data, atol=0.1, rtol=1e-2)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
@pytest.mark.parametrize("solver_class", SOLVER_CLASSES)
@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.complex128])
def test_solver_dtypes(backend, solver_class, dtype):
    """Test solvers for simple PDE with different dtypes."""
    if solver_class in NOT_SUPPORTED.get(backend.implementation, set()):
        pytest.skip(f"{backend} does not support {solver_class}")

    grid = UnitGrid([16, 7])
    data = np.linspace(0.3, 0.5, grid.num_cells).reshape(grid.shape)
    state = ScalarField(grid, data, dtype=dtype)

    eq = PDE({"c": "laplace(c)"})
    field = eq.solve(
        state, t_range=1, dt=0.1, solver=solver_class, backend=backend, tracker=None
    )
    assert field.dtype == np.dtype(dtype)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
@pytest.mark.parametrize("solver_class", ADAPTIVE_SOLVER_CLASSES)
@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.complex128])
def test_adaptive_solver_dtypes(backend, solver_class, dtype, rng):
    """Test solvers for simple PDE with different dtypes."""
    if solver_class in NOT_SUPPORTED.get(backend.implementation, set()):
        pytest.skip(f"{backend} does not support {solver_class}")

    eq = PDE({"c": "laplace(c)"})
    grid = UnitGrid([16, 7])
    state = ScalarField.random_normal(grid, rng=rng, dtype=dtype)
    assert state.dtype == dtype
    field = eq.solve(
        state,
        t_range=1,
        dt=0.1,
        adaptive=True,
        solver=solver_class,
        backend=backend,
        tracker=None,
    )
    assert field.dtype == dtype


@pytest.mark.parametrize(
    "backend", ["numpy", "numba", "jax-cpu", "jax-gpu", "mlx"], indirect=True
)
@pytest.mark.parametrize(
    ("solver", "args"),
    [
        ("euler", {}),
        ("adams-bashforth", {}),
        ("euler", {"adaptive": True}),
        ("runge-kutta", {"adaptive": True}),
    ],
)
def test_post_step_hook_new_array(backend, solver, args):
    """Test post-step hooks that return a new array."""

    def post_step_hook(state_data, t):
        return 0 * state_data + 2

    eq = PDE({"c": "c"}, post_step_hook=post_step_hook)
    res = eq.solve(
        ScalarField(UnitGrid([2]), 1),
        t_range=1,
        dt=0.125,
        solver=solver,
        backend=backend,
        tracker=None,
        **args,
    )
    # the hook is called after the last step, so the result is the value it returns
    np.testing.assert_allclose(res.data, 2)
