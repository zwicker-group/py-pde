"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import logging

import numpy as np
import pytest
from scipy import stats

from pde import PDE, CartesianGrid, DiffusionPDE, MemoryStorage, ScalarField, UnitGrid
from pde.pdes import PDEBase
from pde.solvers import (
    Controller,
    EulerSolver,
    ExplicitMPISolver,
    MilsteinSolver,
    RungeKuttaSolver,
)
from pde.tools import mpi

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


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_solvers_simple_fixed(backend):
    """Test explicit solvers."""
    grid = UnitGrid([4])
    xs = grid.axes_coords[0]
    field = ScalarField.from_expression(grid, "x")
    eq = PDE({"c": "c"})

    dt = 0.001

    solver = EulerSolver(eq, backend=backend, adaptive=False)
    controller = Controller(solver, t_range=10.0, tracker=None)
    res = controller.run(field, dt=dt)

    if mpi.is_main:
        np.testing.assert_allclose(res.data, xs * np.exp(10), rtol=0.1)
        assert solver.info["steps"] == pytest.approx(10 / dt, abs=1)
        assert not solver.info.get("dt_adaptive", False)


@pytest.mark.multiprocessing
def test_solvers_simple_fixed_mpi():
    """Test explicit solvers with MPI."""
    grid = UnitGrid([4])
    xs = grid.axes_coords[0]
    field = ScalarField.from_expression(grid, "x")
    eq = PDE({"c": "c"})

    dt = 0.001

    solver = ExplicitMPISolver(eq, adaptive=False)
    controller = Controller(solver, t_range=10.0, tracker=None)
    res = controller.run(field, dt=dt)

    if mpi.is_main:
        np.testing.assert_allclose(res.data, xs * np.exp(10), rtol=0.1)
        assert solver.info["steps"] == pytest.approx(10 / dt, abs=1)
        assert not solver.info.get("dt_adaptive", False)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_solvers_simple_adaptive(backend):
    """Test explicit solvers."""
    grid = UnitGrid([4])
    y0 = np.array([1e-3, 1e-3, 1e3, 1e3])
    field = ScalarField(grid, y0)
    eq = PDE({"c": "c"})
    dt = 0.1

    args = {"backend": backend, "adaptive": True, "tolerance": 1e-1}
    solver = EulerSolver(eq, **args)
    storage = MemoryStorage()
    controller = Controller(solver, t_range=10.1, tracker=storage.tracker(1.0))
    res = controller.run(field, dt=dt)

    if mpi.is_main:
        np.testing.assert_allclose(res.data, y0 * np.exp(10.1), rtol=0.02)
        assert solver.info["steps"] != pytest.approx(10.1 / dt, abs=1)
        assert solver.info["dt_adaptive"]
        assert solver.info["dt_statistics"]["min"] < 0.0005
        assert np.allclose(storage.times, np.arange(11))


@pytest.mark.multiprocessing
def test_solvers_simple_adaptive_mpi():
    """Test explicit solvers."""
    grid = UnitGrid([4])
    y0 = np.array([1e-3, 1e-3, 1e3, 1e3])
    field = ScalarField(grid, y0)
    eq = PDE({"c": "c"})
    dt = 0.1

    args = {"adaptive": True, "tolerance": 1e-1}
    solver = ExplicitMPISolver(eq, **args)
    storage = MemoryStorage()
    controller = Controller(solver, t_range=10.1, tracker=storage.tracker(1.0))
    res = controller.run(field, dt=dt)

    if mpi.is_main:
        np.testing.assert_allclose(res.data, y0 * np.exp(10.1), rtol=0.02)
        assert solver.info["steps"] != pytest.approx(10.1 / dt, abs=1)
        assert solver.info["dt_adaptive"]
        assert solver.info["dt_statistics"]["min"] < 0.0005
        assert np.allclose(storage.times, np.arange(11))


@pytest.mark.parametrize("solver", [EulerSolver, RungeKuttaSolver])
@pytest.mark.parametrize("adaptive", [True, False])
def test_solvers_time_dependent(solver, adaptive):
    """Test explicit solvers with a simple ODE."""
    grid = UnitGrid([1])
    field = ScalarField(grid, 1)
    eq = PDE({"y": "2*sin(t) - y"})

    dt = 1e-3 if solver is EulerSolver else 1e-2

    storage = MemoryStorage()
    solver = solver(eq, adaptive=adaptive)
    controller = Controller(solver, t_range=20.0, tracker=storage.tracker(1))
    controller.run(field, dt=dt)

    ts = np.ravel(storage.times)
    expect = 2 * np.exp(-ts) - np.cos(ts) + np.sin(ts)
    np.testing.assert_allclose(np.ravel(storage.data), expect, atol=0.05)

    if adaptive:
        assert solver.info["steps"] < 20 / dt
    else:
        assert solver.info["steps"] == pytest.approx(20 / dt, abs=1)
    assert solver.info.get("dt_adaptive", False) == adaptive


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_adaptive_euler_time_dependent_rate(backend):
    """Test whether the adaptive Euler solver evaluates rates at the correct time."""
    field = ScalarField(UnitGrid([1]))
    eq = PDE({"u": "t"})

    # the large tolerance implies two accepted steps, each consisting of two half steps
    solver = EulerSolver(eq, backend=backend, adaptive=True, tolerance=1)
    result = Controller(solver, t_range=1, tracker=None).run(field, dt=0.5)

    assert solver.info["steps"] == 2
    ts = np.array([0, 0.25, 0.5, 0.75])  # times at which the rate is evaluated
    np.testing.assert_allclose(result.data, 0.25 * ts.sum(), rtol=1e-5)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
@pytest.mark.parametrize("solver", [EulerSolver, MilsteinSolver])
def test_stochastic_solvers(backend, solver, rng):
    """Test simple version of the stochastic solver."""
    field = ScalarField.random_uniform(UnitGrid([16]), -1, 1, rng=rng)
    eq = DiffusionPDE()
    seq = DiffusionPDE(noise=1e-10)

    solver1 = solver(eq, backend=backend)
    c1 = Controller(solver1, t_range=1, tracker=None)
    s1 = c1.run(field, dt=1e-3)

    solver2 = solver(seq, backend=backend)
    c2 = Controller(solver2, t_range=1, tracker=None)
    s2 = c2.run(field, dt=1e-3)

    np.testing.assert_allclose(s1.data, s2.data, rtol=1e-4, atol=1e-4)
    assert not solver1.info["stochastic"]
    assert solver2.info["stochastic"]

    assert not solver1.info["dt_adaptive"]
    assert not solver2.info["dt_adaptive"]


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
@pytest.mark.parametrize("solver", [EulerSolver, MilsteinSolver])
def test_stochastic_solvers_geometric_brownian_motion(backend, solver, rng):
    """Compare stochastic solvers to the analytical GBM moments."""

    class GeometricBrownianMotion(PDE):
        """Simple geometric Brownian motion with multiplicative noise."""

        def __init__(self, mu: float, sigma: float, *, rng):
            # Use a non-zero noise flag so the stochastic solver path is enabled.
            super().__init__({"c": f"{mu} * c"}, noise=1, rng=rng)
            self.mu = float(mu)
            self.sigma = float(sigma)

        def make_noise_variance(self, state, *, backend, ret_diff=False):
            sigma2 = self.sigma**2

            if ret_diff:

                def noise_variance(state_data, t):
                    variance = sigma2 * state_data**2
                    return variance, 2 * sigma2 * state_data

                return noise_variance

            def noise_variance(state_data, t):
                return sigma2 * state_data**2

            return noise_variance

    mu = 0.35
    sigma = 0.25
    initial_value = 1.4
    t_range = 0.5
    dt = 5e-4
    num_realizations = 8192

    eq = GeometricBrownianMotion(mu, sigma, rng=rng)
    field = ScalarField(UnitGrid([num_realizations]), data=initial_value)
    result = eq.solve(
        field,
        t_range=t_range,
        dt=dt,
        solver=solver,
        backend=backend,
        tracker=None,
    )

    data = np.ravel(result.data)
    mean_expected = initial_value * np.exp(mu * t_range)
    var_expected = (
        initial_value**2 * np.exp(2 * mu * t_range) * (np.exp(sigma**2 * t_range) - 1)
    )

    np.testing.assert_allclose(data.mean(), mean_expected, rtol=0.03)
    np.testing.assert_allclose(data.var(), var_expected, rtol=0.1)
    assert eq.diagnostics["solver"]["stochastic"]


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
@pytest.mark.parametrize("solver_cls", [EulerSolver, MilsteinSolver])
@pytest.mark.parametrize("mobility_factor", [0.0, 1.0])
@pytest.mark.parametrize("interpretation", ["ito", "anti-ito"])
def test_stochastic_solver_equilibrium(
    backend, solver_cls, mobility_factor, interpretation, rng
):
    """Test wether conversion to Itô representation is correct."""
    size_scale = 2.3  # cell volume
    k_val = 0.5  # stiffness of the potential

    class MultiplicativeNoise(PDE):
        """Simple example with potential multiplicative noise."""

        def __init__(self, k: float, *, rng, noise_interpretation):
            # Use a non-zero noise flag so the stochastic solver path is enabled.
            super().__init__(
                {"c": f"-(1 + {mobility_factor} * c**2) * {k} * c"},
                noise=1,
                rng=rng,
                noise_interpretation=noise_interpretation,
            )

        def make_noise_variance(self, state, *, backend, ret_diff=False):
            if ret_diff:

                def noise_variance(state_data, t):
                    mobility = 1 + mobility_factor * state_data**2
                    mobility_diff = 2 * mobility_factor * state_data
                    return 2 * mobility, 2 * mobility_diff  # kBT=1

                return noise_variance

            def noise_variance(state_data, t):
                mobility = 1 + mobility_factor * state_data**2
                return 2 * mobility  # kBT=1

            return noise_variance

    # define a simple test case without spatial diffusivity
    eq = MultiplicativeNoise(k=k_val, rng=rng, noise_interpretation=interpretation)

    # simulate an independent ensemble of points
    field = ScalarField(CartesianGrid([[0, 2048 * size_scale]], 2048))
    solver = solver_cls(eq, backend=backend)
    controller = Controller(solver, t_range=5, tracker=None)
    result = controller.run(field, dt=1e-3)

    # check whether the points exhibit the expected distribution
    sigma = 1 / np.sqrt(k_val * size_scale)
    test_res = stats.kstest(result.data, stats.norm(loc=0, scale=sigma).cdf)
    if interpretation == "ito" and mobility_factor != 0:
        assert test_res.pvalue < 0.04  # expect different distribution
    else:
        assert test_res.pvalue > 0.04  # expect Gaussian distribution


def test_stochastic_adaptive_solver(caplog, rng):
    """Test using an adaptive, stochastic solver."""
    field = ScalarField.random_uniform(UnitGrid([16]), -1, 1, rng=rng)
    eq = DiffusionPDE(noise=1e-6)

    solver = EulerSolver(eq, backend="numpy", adaptive=True)
    c = Controller(solver, t_range=1, tracker=None)
    with pytest.raises(RuntimeError):
        c.run(field, dt=1e-2)


@pytest.mark.parametrize("base", [DiffusionPDE, PDE])
def test_custom_variance_without_noise_parameter(base, caplog):
    """Actually apply custom noise even when the inherited noise parameter is zero."""

    class CustomNoise(base):
        def make_noise_variance(self, state, *, backend, ret_diff=False):
            return lambda state_data, t: 1.0

    args = ({"u": 0},) if base is PDE else ()
    eq = CustomNoise(*args, rng=np.random.default_rng(42))
    field = ScalarField(UnitGrid([4]), 0)
    with caplog.at_level(logging.WARNING):
        result = eq.solve(
            field, t_range=0.25, dt=0.25, solver="euler", backend="numpy", tracker=None
        )
    assert "is_sde" in caplog.text
    expected = 0.5 * np.random.default_rng(42).standard_normal(field.data.shape)
    np.testing.assert_allclose(result.data, expected)
    assert eq.diagnostics["solver"]["stochastic"]


@pytest.mark.parametrize(("variance", "derivative"), [("u", 1), ("u**2 / 2", 2)])
@pytest.mark.parametrize("implementation", ["legacy", "variance"])
def test_euler_noise_at_start_of_step(variance, derivative, implementation):
    """Evaluate the variance and its derivative before updating the field."""
    field = ScalarField(UnitGrid([4]), 2.0)
    eq = PDE(
        {"u": 4},
        noise={"u": variance},
        noise_interpretation="stratonovich",
        rng=np.random.default_rng(42),
    )
    eq.noise_implementation = implementation
    dt = 0.25
    result = eq.solve(
        field, t_range=dt, dt=dt, solver="euler", backend="numpy", tracker=None
    )

    # At u = 2 both variances are 2, but their Stratonovich corrections differ.
    dW = np.sqrt(dt) * np.random.default_rng(42).standard_normal(field.data.shape)
    expected = 2 + 4 * dt + np.sqrt(2) * dW + 0.25 * dt * derivative
    np.testing.assert_allclose(result.data, expected)


@pytest.mark.parametrize("backend", ["numpy", "numba"], indirect=True)
def test_euler_drift_with_noise_realization(backend):
    """Evaluate the drift and the noise realization at the same initial state."""

    class MultiplicativeNoisePDE(PDE):
        noise_implementation = "realization"

        def make_noise_realization(self, state, backend):
            def realization(state_data, t):
                # Fix the random draw to one so the noise equals the initial field.
                return state_data

            return realization

    field = ScalarField(UnitGrid([4]), 2.0)
    eq = MultiplicativeNoisePDE({"u": "u"})
    dt = 0.25
    result = eq.solve(
        field, t_range=dt, dt=dt, solver="euler", backend=backend, tracker=None
    )
    np.testing.assert_allclose(result.data, 2 + dt * 2 + np.sqrt(dt) * 2)


def test_euler_noise_realization_none():
    """A missing noise realization leaves only the deterministic increment."""

    class NoNoiseRealization(PDE):
        noise_implementation = "realization"

        def make_noise_realization(self, state, backend):
            def realization(state_data, t):
                return None

            return realization

    eq = NoNoiseRealization({"u": "u"})
    field = ScalarField(UnitGrid([4]), 2.0)
    result = eq.solve(
        field, t_range=0.25, dt=0.25, solver="euler", backend="numpy", tracker=None
    )
    np.testing.assert_allclose(result.data, 2.5)


@pytest.mark.parametrize("backend", ["numpy", "numba"], indirect=True)
def test_legacy_noise_realization(backend):
    """Run an SDE using the deprecated realization flags."""

    class LegacyNoisePDE(PDE):
        use_noise_variance = False
        use_noise_realization = True

        def make_noise_realization(self, state, backend):
            def realization(state_data, t):
                return state_data

            return realization

    field = ScalarField(UnitGrid([4]), 2.0)
    with pytest.warns(DeprecationWarning, match="noise_implementation"):
        eq = LegacyNoisePDE({"u": "u"})
    with pytest.warns(DeprecationWarning, match="noise_implementation"):
        result = eq.solve(
            field, t_range=0.25, dt=0.25, solver="euler", backend=backend, tracker=None
        )
    np.testing.assert_allclose(result.data, 2 + 0.25 * 2 + np.sqrt(0.25) * 2)


def test_milstein_rejects_realization():
    """Milstein requires the variance interface."""
    eq = DiffusionPDE()
    eq.noise_implementation = "realization"
    state = ScalarField(UnitGrid([3]))
    with pytest.raises(RuntimeError):
        eq.solve(state, t_range=1, solver=MilsteinSolver, backend="numpy")


def test_legacy_disabled_noise_solves_deterministically():
    """Disabling both legacy interfaces preserves deterministic stepping."""
    eq = PDE({"u": "u"}, noise=1)
    eq.use_noise_variance = False
    eq.use_noise_realization = False
    field = ScalarField(UnitGrid([4]), 2.0)
    with pytest.warns(DeprecationWarning, match="noise_implementation"):
        result = eq.solve(
            field, t_range=0.25, dt=0.25, solver="euler", backend="numpy", tracker=None
        )
    np.testing.assert_allclose(result.data, 2.5)


@pytest.mark.parametrize(
    "backend", ["numpy", "numba", "jax-cpu", "torch-cpu"], indirect=True
)
@pytest.mark.parametrize("solver", ["euler", "implicit", "milstein"])
def test_noise_implementation_none(backend, solver):
    """Disable custom noise and solve deterministically on each backend."""
    if backend.implementation == "jax" and solver == "milstein":
        pytest.skip("The JAX backend does not support the Milstein solver")

    class CustomNoise(PDE):
        noise_implementation = "none"

        def make_noise_variance(self, state, *, backend, ret_diff=False):
            msg = "Noise variance must not be evaluated"
            raise AssertionError(msg)

        def make_noise_realization(self, state, *, backend):
            msg = "Noise realization must not be evaluated"
            raise AssertionError(msg)

    eq = CustomNoise({"u": 0}, noise={"u": "u**2"})
    assert not eq.is_sde
    field = ScalarField(UnitGrid([4]), 2.0)
    result = eq.solve(
        field, t_range=0.25, dt=0.25, solver=solver, backend=backend, tracker=None
    )
    np.testing.assert_allclose(result.data, field.data)
    assert not eq.diagnostics["solver"]["stochastic"]


@pytest.mark.parametrize("backend", ["torch-cpu"], indirect=True)
def test_milstein_torch_deterministic_variance(backend):
    """Use deterministic Euler when a custom variance reports no noise."""

    class DeterministicNoise(PDE):
        noise_implementation = "variance"

        @property
        def is_sde(self):
            return False

        def make_noise_variance(self, state, *, backend, ret_diff=False):
            msg = "Noise variance must not be evaluated"
            raise AssertionError(msg)

    eq = DeterministicNoise({"u": "u"})
    field = ScalarField(UnitGrid([4]), 2.0)
    result = eq.solve(
        field, t_range=0.25, dt=0.25, solver="milstein", backend=backend, tracker=None
    )
    np.testing.assert_allclose(result.data, 2.5)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_stochastic_solvers_two_interfaces(backend, rng):
    """Compare the two noise interfaces of stochastic solvers."""

    class DiffusionNoisePDE(DiffusionPDE):
        custom_noise = 0.1
        noise_implementation = "realization"

        def make_noise_realization(self, state, backend):
            data_shape = state.data.shape
            scale = np.sqrt(float(self.custom_noise) / state.grid.cell_volumes)

            def noise_realization(state_data, t):
                """Helper function returning a noise realization."""
                return scale * np.random.randn(*data_shape)

            return noise_realization

    eq1 = DiffusionNoisePDE(rng=rng)
    eq2 = DiffusionPDE(noise=0.1, rng=rng)

    field = ScalarField(UnitGrid([16]))
    args = {
        "t_range": 1,
        "dt": 1e-2,
        "solver": "euler",
        "backend": backend,
        "tracker": None,
    }
    if backend.implementation == "torch":
        with pytest.raises(NotImplementedError):
            eq1.solve(field, **args)
        return

    res1 = eq1.solve(field, **args)
    res2 = eq2.solve(field, **args)

    assert res1.fluctuations > 0.1
    assert res2.fluctuations > 0.1

    assert eq1.diagnostics["solver"]["stochastic"]
    assert eq2.diagnostics["solver"]["stochastic"]


@pytest.mark.parametrize(
    "solver", ["adams-bashforth", "crank-nicolson", "runge-kutta", "scipy"]
)
def test_unsupported_stochastic_solvers(solver, rng):
    """Test some solvers that do not support stochasticity."""
    field = ScalarField.random_uniform(UnitGrid([16]), -1, 1, rng=rng)
    eq = DiffusionPDE(noise=1)

    with pytest.raises(RuntimeError):
        eq.solve(field, 1, solver=solver, tracker=None)


@pytest.mark.parametrize("solver", ["euler", "runge-kutta"])
def test_adaptive_solver_nan(solver):
    """Test whether the adaptive solver can treat nans."""
    # Note for programmer: A similar test for the `numba` backend is difficult to
    # implement, since we only want to fail very rarely. We tried doing it with random
    # failure, but this often resulted in hitting the minimal time step.

    class MockPDE(PDEBase):
        """Simple PDE which returns NaN every 5 evaluations."""

        evaluations = 0

        def evolution_rate(self, state, t):
            MockPDE.evaluations += 1
            if MockPDE.evaluations == 2:
                return ScalarField(state.grid, data=np.nan)
            return state.copy()

    field = ScalarField(UnitGrid([2]))
    eq = MockPDE()
    sol, info = eq.solve(
        field,
        1,
        dt=0.1,
        solver=solver,
        backend="numpy",
        tracker=None,
        adaptive=True,
        ret_info=True,
    )

    np.testing.assert_allclose(sol.data, 0)
    assert info["solver"]["dt_statistics"]["max"] > 0.1
    assert info["solver"]["dt_adaptive"]
