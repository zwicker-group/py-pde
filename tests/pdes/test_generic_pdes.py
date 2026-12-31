"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import logging
import platform
import warnings

import numpy as np
import pytest

from pde import CartesianGrid, ScalarField, SDEBase, UnitGrid, get_backend, pdes
from pde.solvers import EulerSolver
from pde.tools.misc import module_available


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize(
    "pde_class",
    [
        pdes.AllenCahnPDE,
        pdes.CahnHilliardPDE,
        pdes.DiffusionPDE,
        pdes.KPZInterfacePDE,
        pdes.KuramotoSivashinskyPDE,
        pdes.SwiftHohenbergPDE,
    ],
)
def test_pde_consistency(pde_class, dim, rng):
    """Test some methods of generic PDE models."""
    eq = pde_class()
    assert isinstance(str(eq), str)
    assert isinstance(repr(eq), str)

    # get ground truth from numpy implementation
    grid = UnitGrid([4] * dim)
    state = ScalarField.random_uniform(grid, rng=rng)
    field = eq.evolution_rate(state)
    assert field.grid == grid

    # compare numba to numpy implementation
    if module_available("numba"):
        rhs = eq.make_pde_rhs(state, backend="numba")
        res = rhs(state.data, 0)
        # use reduced tolerance to support potential float32 devices
        np.testing.assert_allclose(field.data, res, rtol=5e-6)

    # compare torch to numpy implementation
    if module_available("torch") and platform.system() != "Windows":
        rhs = eq.make_pde_rhs(state, backend="torch")
        res = get_backend("torch")._apply_function(rhs, state.data, 0)
        # use reduced tolerance to support potential float32 devices
        np.testing.assert_allclose(field.data, res, rtol=5e-6)

    # compare jax to numpy implementation
    if module_available("jax"):
        rhs = eq.make_pde_rhs(state, backend="jax")
        res = get_backend("jax")._apply_function(rhs, state.data, 0)
        # use reduced tolerance to support potential float32 devices
        np.testing.assert_allclose(field.data, res, rtol=5e-6)

    # compare to generic implementation
    assert isinstance(eq.expression, str)
    eq2 = pdes.PDE({"c": eq.expression})
    np.testing.assert_allclose(field.data, eq2.evolution_rate(state).data)


def test_kpz_interface_exact_solution():
    """Compare the KPZ equation to the solution of the Cole–Hopf transformation."""
    nu, lmbda = 0.5, 1.5
    grid = CartesianGrid([[0, 2 * np.pi]], 64, periodic=True)
    x = grid.axes_coords[0]

    def height(t):
        # exp(lmbda * h / (2 * nu)) obeys the diffusion equation
        return 2 * nu / lmbda * np.log(2 + np.cos(x) * np.exp(-nu * t))

    eq = pdes.KPZInterfacePDE(nu=nu, lmbda=lmbda)
    result = eq.solve(ScalarField(grid, height(0)), t_range=1, dt=1e-3, tracker=None)
    np.testing.assert_allclose(result.data, height(1), atol=1e-3)


@pytest.mark.parametrize("backend", ["numba", "torch", "jax"], indirect=True)
def test_kuramoto_sivashinsky_inhomogeneous_bc(backend):
    """Test that `bc_lap` is applied to the Laplacian of the field."""
    eq = pdes.KuramotoSivashinskyPDE(bc={"value": 0}, bc_lap={"value": 1})
    state = ScalarField(UnitGrid([4]))
    # the Laplacian of the zero field vanishes, so only the boundary values of
    # `bc_lap` contribute to `-laplace(laplace(c))`
    expected = [-2, 0, 0, -2]
    np.testing.assert_allclose(eq.evolution_rate(state).data, expected)

    rhs = eq.make_pde_rhs(state, backend=backend)
    res = backend._apply_function(rhs, state.data, 0)
    np.testing.assert_allclose(res, expected)


def test_pde_automatic_adaptive_solver():
    """Test whether adaptive solver is enabled as expected."""
    eq = pdes.DiffusionPDE()
    state = ScalarField(UnitGrid([2]))
    args = {"state": state, "t_range": 0.01, "backend": "numpy", "tracker": None}

    eq.solve(**args)
    assert eq.diagnostics["solver"]["dt_adaptive"]

    eq.solve(dt=0.01, **args)
    assert not eq.diagnostics["solver"]["dt_adaptive"]

    eq.solve(solver=EulerSolver, **args)
    assert not eq.diagnostics["solver"]["dt_adaptive"]

    eq.solve(solver="implicit", **args)
    assert not eq.diagnostics["solver"]["dt_adaptive"]


def test_unavailable_noise_drift(caplog):
    """Test whether we detect problematic noise interpretations."""

    class MySDE(SDEBase):
        noise_implementation = "realization"

        def evolution_rate(state, t):
            return state

    with caplog.at_level(logging.WARNING):
        MySDE(noise_interpretation="stratonovich")
    assert "drift term" in caplog.text


@pytest.mark.parametrize(
    ("implementation", "noise", "expected"),
    [
        ("variance", 0, False),
        ("variance", 1, True),
        ("realization", 0, True),
        ("none", 0, False),
        ("none", 1, False),
    ],
)
def test_noise_implementation(implementation, noise, expected):
    """Test stochastic detection for explicit noise implementations."""
    eq = pdes.DiffusionPDE(noise=noise)
    eq.noise_implementation = implementation
    assert eq._get_noise_implementation() == implementation
    assert eq.is_sde is expected


@pytest.mark.parametrize(
    ("base", "noise"),
    [(SDEBase, 0), (pdes.PDE, 0), (pdes.PDE, {"u": "0"})],
)
def test_custom_noise_variance_detection(base, noise, caplog):
    """Treat custom variance methods as stochastic even when noise is zero."""

    class CustomVariance(base):
        def evolution_rate(self, state, t=0):
            return state

        def make_noise_variance(self, state, *, backend, ret_diff=False):
            return lambda state_data, t: 1

    class InheritedVariance(CustomVariance):
        pass

    args = ({"u": "0"},) if base is pdes.PDE else ()
    eq = InheritedVariance(*args, noise=noise)
    with caplog.at_level(logging.WARNING):
        assert eq.is_sde
    assert "is_sde" in caplog.text


def test_custom_noise_variance_is_sde_override():
    """Custom stochastic detection can mark a zero-noise equation deterministic."""

    class CustomVariance(pdes.DiffusionPDE):
        @property
        def is_sde(self):
            return False

        def make_noise_variance(self, state, *, backend, ret_diff=False):
            return lambda state_data, t: 0

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert not CustomVariance().is_sde


def test_custom_variance_other_noise_modes():
    """Only apply conservative variance detection when variance noise is selected."""

    class CustomVariance(pdes.DiffusionPDE):
        def make_noise_variance(self, state, *, backend, ret_diff=False):
            return lambda state_data, t: 1

    eq = CustomVariance()
    eq.noise_implementation = "realization"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert eq.is_sde

    eq.noise_implementation = "none"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert not eq.is_sde

    eq.noise_implementation = "legacy"
    eq.use_noise_variance = False
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.warns(DeprecationWarning, match="noise_implementation"):
            assert not eq.is_sde


def test_none_noise_implementation_precedence():
    """Explicitly disabling noise overrides both legacy flags and noise expressions."""

    class NoNoise(pdes.PDE):
        noise_implementation = "none"
        use_noise_variance = True
        use_noise_realization = True

    with pytest.warns(DeprecationWarning, match="noise_implementation"):
        eq = NoNoise({"u": "0"}, noise={"u": "u**2"})
    with pytest.warns(DeprecationWarning, match="noise_implementation"):
        assert not eq.is_sde


def test_none_noise_with_inconsistent_is_sde():
    """Reject custom stochastic detection when noise is disabled."""

    class InconsistentNoise(pdes.DiffusionPDE):
        noise_implementation = "none"
        is_sde = True

    with pytest.raises(ValueError, match="noise implementation"):
        EulerSolver(InconsistentNoise(), backend="numpy")


@pytest.mark.parametrize(
    ("variance", "realization", "implementation", "expected"),
    [
        (True, False, "variance", True),
        (False, True, "realization", True),
        (False, False, "none", False),
    ],
)
def test_legacy_noise_flags(variance, realization, implementation, expected):
    """Resolve legacy flags, including instance-level changes."""
    eq = pdes.DiffusionPDE(noise=1)
    eq.use_noise_variance = variance
    eq.use_noise_realization = realization
    with pytest.warns(DeprecationWarning, match="noise_implementation"):
        assert eq._get_noise_implementation() == implementation
    with pytest.warns(DeprecationWarning, match="noise_implementation"):
        assert eq.is_sde is expected


def test_default_noise_flags_do_not_warn():
    """Unmodified inherited defaults do not emit deprecation warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert pdes.DiffusionPDE(noise=1).is_sde


def test_legacy_noise_conflict():
    """Reject simultaneous variance and realization noise."""

    class LegacyNoise(pdes.DiffusionPDE):
        use_noise_realization = True

    with (
        pytest.warns(DeprecationWarning, match="noise_implementation"),
        pytest.raises(ValueError, match="Both"),
    ):
        LegacyNoise()


def test_explicit_noise_overrides_legacy_flags():
    """Explicit selection takes precedence over deprecated flags."""

    class ExplicitNoise(pdes.DiffusionPDE):
        noise_implementation = "realization"
        use_noise_variance = True
        use_noise_realization = True

    with pytest.warns(DeprecationWarning, match="noise_implementation"):
        eq = ExplicitNoise()
    with pytest.warns(DeprecationWarning, match="noise_implementation"):
        assert eq.is_sde


def test_invalid_noise_implementation():
    """Reject invalid noise implementations."""
    eq = pdes.DiffusionPDE()
    eq.noise_implementation = "invalid"
    with pytest.raises(ValueError, match="noise_implementation"):
        _ = eq.is_sde


def test_inherited_legacy_noise_flags():
    """Resolve flags inherited from custom classes without requiring initialization."""

    class LegacyNoise(SDEBase):
        use_noise_variance = False
        use_noise_realization = True

        def __init__(self):
            pass

        def evolution_rate(self, state, t=0):
            return state

    class DerivedNoise(LegacyNoise):
        pass

    with pytest.warns(DeprecationWarning, match="noise_implementation"):
        assert DerivedNoise().is_sde


@pytest.mark.parametrize("selection", ["is_sde", "legacy", "implementation"])
def test_non_sde_stochastic_equation_rejected(selection):
    """Stochastic equations must inherit from SDEBase."""

    class OldSDE(pdes.PDEBase):
        def evolution_rate(self, state, t=0):
            return state

    if selection == "is_sde":
        OldSDE.is_sde = True
    elif selection == "legacy":
        OldSDE.use_noise_realization = True
    else:
        OldSDE.noise_implementation = "realization"

    eq = OldSDE()
    state = ScalarField(UnitGrid([3]))
    with pytest.raises(TypeError, match="SDEBase"):
        eq.solve(state, t_range=1, solver=EulerSolver, backend="numpy")
