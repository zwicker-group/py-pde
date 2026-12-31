"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import logging
import os

import numba as nb
import numpy as np
import pytest
import sympy as sp
from scipy import stats

from pde import PDE, MemoryStorage, SwiftHohenbergPDE, grids
from pde.backends import get_backend
from pde.fields import FieldCollection, ScalarField, VectorField
from pde.grids.boundaries.local import BCDataError

ALL_COMPILED_BACKENDS = [
    "numba",
    "jax-cpu",
    "jax-gpu",
    "torch-cpu",
    "torch-mps",
    "torch-cuda",
]
ALL_BACKENDS = ["numpy", *ALL_COMPILED_BACKENDS]


GRIDS = [
    grids.UnitGrid([2, 2], periodic=[True, False]),
    grids.CartesianGrid([[0, 1]], [2], periodic=[False]),
    grids.CylindricalSymGrid(2, (0, 2), (2, 2), periodic_z=True),
    grids.SphericalSymGrid(2, 2),
    grids.PolarSymGrid(2, 2),
]


def test_pde_name_exception():
    """Test whether field names are checked."""
    with pytest.raises(ValueError):
        PDE({"*": "1"})
    with pytest.raises(ValueError):
        PDE({"def": "1"})
    with pytest.raises(ValueError):
        PDE({"t": "1"})


def test_pde_critical_input(rng):
    """Test some wrong input and edge cases."""
    # test whether reserved symbols can be used as variables
    grid = grids.UnitGrid([4])
    eq = PDE({"E": 1})
    res = eq.solve(ScalarField(grid), t_range=2, tracker=None)
    t_final = eq.diagnostics["controller"]["t_final"]
    np.testing.assert_allclose(res.data, t_final)

    with pytest.raises(ValueError):
        PDE({"t": 1})

    eq = PDE({"u": 1})
    assert eq.expressions == {"u": "1.0"}
    with pytest.raises(ValueError):
        eq.evolution_rate(FieldCollection.scalar_random_uniform(2, grid))

    eq = PDE({"u": 1, "v": 2})
    assert eq.expressions == {"u": "1.0", "v": "2.0"}
    with pytest.raises(ValueError):
        eq.evolution_rate(ScalarField.random_uniform(grid, rng=rng))

    eq = PDE({"u": "a"})
    with pytest.raises(RuntimeError):
        eq.evolution_rate(ScalarField.random_uniform(grid, rng=rng))

    eq = PDE({"x": "x"})
    with pytest.raises(ValueError):
        eq.evolution_rate(ScalarField(grid))


def test_pde_scalar(rng):
    """Test PDE with a single scalar field."""
    eq = PDE({"u": "laplace(u) + exp(-t) + sin(t)"})
    assert eq.explicit_time_dependence
    assert not eq.complex_valued
    grid = grids.UnitGrid([8])
    field = ScalarField.random_normal(grid, rng=rng)

    res_a = eq.solve(field, t_range=1, dt=0.01, backend="numpy", tracker=None)
    res_b = eq.solve(field, t_range=1, dt=0.01, backend="numba", tracker=None)

    res_a.assert_field_compatible(res_b)
    np.testing.assert_allclose(res_a.data, res_b.data)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_pde_explicit_time(backend):
    """Test PDE with an explicit time dependence in rhs."""
    eq = PDE({"u": "t"})
    assert eq.explicit_time_dependence
    assert not eq.complex_valued
    grid = grids.UnitGrid([8])
    field = ScalarField(grid)

    res = eq.solve(field, t_range=1, dt=0.005, backend=backend, tracker=None)

    np.testing.assert_allclose(res.data, 0.5, atol=0.01)


@pytest.mark.parametrize("backend", ALL_COMPILED_BACKENDS, indirect=True)
def test_pde_vector_laplace(backend, rng):
    """Test PDE with a single vector field."""
    eq = PDE({"u": "vector_laplace(u)"})
    assert not eq.explicit_time_dependence
    assert not eq.complex_valued
    grid = grids.UnitGrid([8, 8])
    field = VectorField.random_normal(grid, rng=rng).smooth(1)

    res_a = eq.solve(field, t_range=1, dt=0.01, backend="numpy", tracker=None)
    res_b = eq.solve(field, t_range=1, dt=0.01, backend=backend, tracker=None)

    res_a.assert_field_compatible(res_b)
    # reduced accuracy to allow float32 dtypes
    np.testing.assert_allclose(res_a.data, res_b.data, rtol=2e-6)


@pytest.mark.parametrize("backend", ALL_COMPILED_BACKENDS, indirect=True)
def test_pde_vector_ops(backend, rng):
    """Test PDE with a single vector field."""
    if backend.name == "torch-mps":
        pytest.skip("mps device does not work for torch backend for some reason.")
    eq = PDE({"u": "tensor_divergence(vector_gradient(u))"})
    assert not eq.explicit_time_dependence
    assert not eq.complex_valued
    grid = grids.UnitGrid([8, 8])
    field = VectorField.random_normal(grid, rng=rng).smooth(1)

    res_a = eq.solve(field, t_range=1, dt=0.01, backend="numpy", tracker=None)
    res_b = eq.solve(field, t_range=1, dt=0.01, backend=backend, tracker=None)

    res_a.assert_field_compatible(res_b)
    # reduced accuracy to allow float32 dtypes
    np.testing.assert_allclose(res_a.data, res_b.data, rtol=1e-5)


@pytest.mark.parametrize("backend", ALL_COMPILED_BACKENDS, indirect=True)
def test_pde_2scalar(backend, rng):
    """Test PDE with two scalar fields."""
    eq = PDE({"u": "laplace(u) - u", "v": "- u * v"})
    assert not eq.explicit_time_dependence
    assert not eq.complex_valued
    grid = grids.UnitGrid([8])
    field = FieldCollection.scalar_random_uniform(2, grid, rng=rng)

    res_a = eq.solve(field, t_range=1, dt=0.01, backend="numpy", tracker=None)
    res_b = eq.solve(field, t_range=1, dt=0.01, backend=backend, tracker=None)

    res_a.assert_field_compatible(res_b)
    np.testing.assert_allclose(res_a.data, res_b.data, rtol=1e-6)


@pytest.mark.parametrize("mixed", [False, True])
def test_pde_numba_collection_rhs(mixed):
    """Compare compiled collection evolution rates with the Python implementation."""
    grid = grids.UnitGrid([3, 3])
    if mixed:
        state = FieldCollection(
            [
                ScalarField(grid, np.arange(9).reshape(3, 3)),
                VectorField(grid, np.array([2, 3])[:, None, None]),
                ScalarField(grid, 4),
            ]
        )
        eq = PDE({"a": "a + c + t", "b": "b + gradient(a)", "c": "a - c"})
    else:
        state = FieldCollection([ScalarField(grid, 2)])
        eq = PDE({"a": "a + t"})

    rhs = eq.make_evolution_rate(state, backend=get_backend("numba"))

    @nb.njit
    def apply_rhs(data, t):
        return rhs(data, t)

    for t in (0.0, 0.75):
        expected = eq.evolution_rate(state, t=t).data
        np.testing.assert_allclose(apply_rhs(state.data, t), expected)
    np.testing.assert_allclose(rhs(state.data), eq.evolution_rate(state).data)


def test_pde_numba_collection_noise_variance():
    """Test generated collection functions for noise variance and its derivative."""
    grid = grids.UnitGrid([3])
    state = FieldCollection(
        [ScalarField(grid, [1, 2, 3]), ScalarField(grid, [4, 5, 6])]
    )
    eq = PDE(
        {"a": 0, "b": 0},
        noise={"a": "a**2 + b", "b": "a + 2 * b**2"},
    )
    variance = eq.make_noise_variance(
        state, backend=get_backend("numba"), ret_diff=True
    )
    value, derivative = variance(state.data, 0.5)
    a, b = state.data
    np.testing.assert_allclose(value, [a**2 + b, a + 2 * b**2])
    np.testing.assert_allclose(derivative, [2 * a, 4 * b])


@pytest.mark.slow
@pytest.mark.parametrize("backend", ALL_COMPILED_BACKENDS, indirect=True)
def test_pde_vector_scalar(backend, rng):
    """Test PDE with a vector and a scalar field."""
    eq = PDE({"u": "vector_laplace(u) - u + gradient(v)", "v": "- divergence(u)"})
    assert not eq.explicit_time_dependence
    assert not eq.complex_valued
    grid = grids.UnitGrid([8, 8])
    field = FieldCollection(
        [
            VectorField.random_uniform(grid, rng=rng).smooth(1),
            ScalarField.random_uniform(grid, rng=rng).smooth(1),
        ]
    )

    res_a = eq.solve(field, t_range=1, dt=0.01, backend="numpy", tracker=None)
    res_b = eq.solve(field, t_range=1, dt=0.01, backend=backend, tracker=None)

    res_a.assert_field_compatible(res_b)
    np.testing.assert_allclose(res_a.data, res_b.data, rtol=1e-6)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
@pytest.mark.parametrize("grid", GRIDS)
def test_compare_swift_hohenberg(backend, grid, rng):
    """Compare custom class to Swift-Hohenberg class."""
    rate, kc2, delta = rng.uniform(0.5, 2, size=3)
    eq1 = SwiftHohenbergPDE(rate=rate, kc2=kc2, delta=delta)
    eq2 = PDE(
        {
            "u": f"({rate} - {kc2}**2) * u - 2 * {kc2} * laplace(u) "
            f"- laplace(laplace(u)) + {delta} * u**2 - u**3"
        }
    )
    assert eq1.explicit_time_dependence == eq2.explicit_time_dependence
    assert eq1.complex_valued == eq2.complex_valued

    field = ScalarField.random_uniform(grid, rng=rng)
    args = {
        "t_range": 1,
        "dt": 0.01,
        "adaptive": True,
        "backend": backend,
        "tracker": None,
    }
    res1 = eq1.solve(field, **args)
    res2 = eq2.solve(field, **args)

    res1.assert_field_compatible(res2)
    np.testing.assert_allclose(res1.data, res2.data, rtol=1e-6)


def test_custom_operator_numba(rng):
    """Test using a custom operator using the numba backend."""
    backend = get_backend("numba")
    grid = grids.UnitGrid([32])
    field = ScalarField.random_normal(grid, rng=rng)
    eq = PDE({"u": "undefined(u)"})

    with pytest.raises(NotImplementedError):
        eq.evolution_rate(field)

    def make_op(*args, **kwargs):
        def op(arr, out):
            out[:] = 2 * arr[1:-1]  # copy valid part of the array

        return op

    # register the function with the numba backend
    backend.register_operator(grids.UnitGrid, "undefined", make_op)

    eq._cache = {}  # reset cache to force recompilation
    rhs = eq.make_evolution_rate(field, backend=backend)
    res = rhs(field.data, 0)  # last argument is time
    np.testing.assert_allclose(2 * field.data, res.data)

    # reset original state
    del backend._operators[grids.UnitGrid]["undefined"]


@pytest.mark.parametrize(
    "backend", ["torch-cpu", "torch-mps", "torch-cuda"], indirect=True
)
def test_custom_operator_torch(backend, rng):
    """Test using a custom operator using the torch backend."""
    from pde.backends.torch.utils import TorchOperatorBase

    grid = grids.UnitGrid([32])
    field = ScalarField.random_normal(grid, rng=rng)
    eq = PDE({"u": "undefined(u)"})

    with pytest.raises(NotImplementedError):
        eq.evolution_rate(field)

    class MyOperator(TorchOperatorBase):
        def __init__(self, grid, bcs, *, dtype, **kwargs):
            super().__init__(dtype=dtype)

        def forward(self, arr, args=None):
            return 2 * arr  # multiply array by a constant factor

    # register the function with the torch backend
    backend.register_operator(grids.UnitGrid, "undefined", MyOperator)

    eq._cache = {}  # reset cache to force recompilation
    rhs = eq.make_evolution_rate(field, backend=backend)
    res = backend._apply_function(rhs, field.data, 0)  # second argument is time
    np.testing.assert_allclose(2 * field.data, res)

    # reset original state
    del backend._operators[grids.UnitGrid]["undefined"]


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_pde_noise(backend, rng):
    """Test noise operator on PDE class."""
    grid = grids.UnitGrid([128, 128])
    state = FieldCollection([ScalarField(grid), ScalarField(grid)])

    var_local = 0.5
    eq = PDE({"a": 0, "b": 0}, noise=var_local, rng=rng)
    res = eq.solve(state, t_range=1, backend=backend, dt=1, tracker=None)
    dist = stats.norm(scale=np.sqrt(var_local)).cdf
    assert stats.kstest(np.ravel(res.data), dist).pvalue > 0.001

    eq = PDE({"a": 0, "b": 0}, noise=[0.01, 2.0], rng=rng)
    res = eq.solve(state, t_range=1, backend=backend, dt=1, tracker=None)

    dist_a = stats.norm(scale=np.sqrt(0.01)).cdf
    dist_b = stats.norm(scale=np.sqrt(2)).cdf
    assert stats.kstest(np.ravel(res[0].data), dist_a).pvalue > 0.001
    assert stats.kstest(np.ravel(res[1].data), dist_b).pvalue > 0.001

    with pytest.raises(ValueError):
        eq = PDE({"a": 0}, noise=[0.01, 2.0])


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_pde_spatial_args(backend):
    """Test PDE with spatial dependence."""
    field = ScalarField(grids.UnitGrid([4]))

    eq = PDE({"a": "x"})
    rhs = eq.make_pde_rhs(field, backend=backend)
    res = backend._apply_function(rhs, field.data, 0)
    np.testing.assert_allclose(res, np.array([0.5, 1.5, 2.5, 3.5]))

    # test combination of spatial dependence and differential operators
    eq = PDE({"a": "dot(gradient(x), gradient(a))"})
    rhs = eq.make_pde_rhs(field, backend=backend)
    res = backend._apply_function(rhs, field.data, 0.0)
    np.testing.assert_allclose(res, np.array([0.0, 0.0, 0.0, 0.0]))

    # test invalid spatial dependence
    eq = PDE({"a": "x + y"})
    if backend == "numpy":
        with pytest.raises(RuntimeError):
            eq.evolution_rate(field)

    with pytest.raises(RuntimeError):  # noqa: PT012
        rhs = eq.make_pde_rhs(field, backend=backend)
        backend._apply_function(rhs, field.data, 0)


@pytest.mark.parametrize("backend", ALL_COMPILED_BACKENDS, indirect=True)
def test_pde_user_funcs(backend, rng):
    """Test user supplied functions."""
    # test a simple case
    eq = PDE(
        {"u": "get_x(gradient(u))"},
        user_funcs={"get_x": lambda arr: arr[0]},
        bc="auto_periodic_neumann",
    )
    field = ScalarField.random_normal(grids.UnitGrid([32, 32]), rng=rng)
    rhs = eq.evolution_rate(field)
    np.testing.assert_allclose(
        rhs.data, field.gradient("auto_periodic_neumann").data[0]
    )
    rhs = eq.make_evolution_rate(field, backend=backend)
    res = backend._apply_function(rhs, field.data, 0)  # last argument is time
    # Use larger tolerance since torch backends might only support float32
    np.testing.assert_allclose(
        res.data, field.gradient("auto_periodic_neumann").data[0], rtol=2e-5
    )


# FIXME: torch MPS backend does not support complex numbers correctly
@pytest.mark.parametrize(
    "backend",
    ["numba", "jax-cpu", "jax-gpu", "torch-cpu", "torch-cuda"],
    indirect=True,
)
def test_pde_complex_serial(backend, rng):
    """Test complex valued PDE."""
    eq = PDE({"p": "I * laplace(p)"})
    assert not eq.explicit_time_dependence
    assert eq.complex_valued

    field = ScalarField.random_uniform(grids.UnitGrid([4]), rng=rng)
    assert not field.is_complex
    res1 = eq.solve(field, t_range=1, dt=0.1, backend="numpy", tracker=None)
    assert res1.is_complex
    res2 = eq.solve(field, t_range=1, dt=0.1, backend=backend, tracker=None)
    assert res2.is_complex

    np.testing.assert_allclose(res1.data, res2.data, atol=1e-7)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_pde_product_operators(backend):
    """Test inner and outer products."""
    eq = PDE(
        {"p": "gradient(dot(p, p) + inner(p, p)) + tensor_divergence(outer(p, p))"}
    )
    assert not eq.explicit_time_dependence
    assert not eq.complex_valued
    field = VectorField(grids.UnitGrid([4]), 1)
    res = eq.solve(field, t_range=1, dt=0.1, backend=backend, tracker=None)
    np.testing.assert_allclose(res.data, field.data)


def test_pde_setting_noise():
    """Test setting the noise strength."""
    for noise in [[0, 1], {"b": 1}, {"b": 1, "a": 0}, {"b": 1, "c": 1}]:
        eq = PDE({"a": "0", "b": "0"}, noise=noise)
        assert eq.is_sde
        np.testing.assert_allclose(eq.noise, [0, 1])

    for noise in [0, [0, 0]]:
        eq = PDE({"a": "0", "b": "0"}, noise=noise)
        assert not eq.is_sde

    with pytest.raises(ValueError):
        PDE({"a": 0}, noise=[1, 2])


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_pde_multiplicative_noise(backend, rng):
    """Test noise variances given by expressions."""
    grid = grids.UnitGrid([128, 128])

    # multiplicative noise for a single field
    state = ScalarField(grid, 2)
    eq = PDE({"a": 0}, noise={"a": "0.25 * a**2"}, rng=rng)
    assert eq.is_sde
    assert eq.noise_expressions == {"a": "0.25*a**2"}
    res = eq.solve(state, t_range=1, backend=backend, dt=1, tracker=None)
    dist = stats.norm(loc=2, scale=np.sqrt(0.25 * 2**2)).cdf
    assert stats.kstest(np.ravel(res.data), dist).pvalue > 0.001

    # expressions and numbers can be mixed in a collection
    state = FieldCollection([ScalarField(grid, 2), ScalarField(grid)])
    eq = PDE({"a": 0, "b": 0}, noise={"a": "0.25 * a**2", "b": 0.01}, rng=rng)
    res = eq.solve(state, t_range=1, backend=backend, dt=1, tracker=None)
    dist_b = stats.norm(scale=np.sqrt(0.01)).cdf
    assert stats.kstest(np.ravel(res[0].data), dist).pvalue > 0.001
    assert stats.kstest(np.ravel(res[1].data), dist_b).pvalue > 0.001


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_pde_noise_variance_expression(backend):
    """Test the noise variance and its derivative determined from an expression."""
    grid = grids.UnitGrid([4])
    state = ScalarField(grid, [1, 2, 3, 4])
    eq = PDE({"c": 0}, noise={"c": "0.5 * c**2 + x"})

    make_var = eq.make_noise_variance(state, backend=backend, ret_diff=True)
    noise_variance = backend.compile_function(make_var)
    variance, variance_diff = noise_variance(backend.numpy_to_native(state.data), 0.0)

    x = grid.cell_coords[..., 0]
    np.testing.assert_allclose(
        backend.native_to_numpy(variance), 0.5 * state.data**2 + x
    )
    np.testing.assert_allclose(backend.native_to_numpy(variance_diff), state.data)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_pde_noise_expression_consts(backend):
    """Test noise expressions using constants and user functions."""
    grid = grids.UnitGrid([4])
    state = ScalarField(grid, [1, 2, 3, 4])
    field = ScalarField(grid, [4, 3, 2, 1])
    eq = PDE(
        {"c": 0},
        noise={"c": "D * f(c) + E"},
        consts={"D": field, "E": 0.5},
        user_funcs={"f": lambda c: c**2},
    )

    make_var = eq.make_noise_variance(state, backend=backend)
    noise_variance = backend.compile_function(make_var)
    variance = noise_variance(backend.numpy_to_native(state.data), 0.0)
    np.testing.assert_allclose(
        backend.native_to_numpy(variance), field.data * state.data**2 + 0.5
    )


def test_pde_noise_expression_setting():
    """Test setting the noise variance using expressions."""
    eq = PDE({"a": "0", "b": "0"}, noise={"a": "a**2"})
    assert eq.is_sde
    assert eq.noise_expressions == {"a": "a**2", "b": "0"}

    # the wildcard sets the variance of all fields that are not given explicitly
    eq = PDE({"a": "0", "b": "0"}, noise={"*": "a**2", "b": 0})
    assert eq.noise_expressions == {"a": "a**2", "b": "0"}

    # a single expression applies to all fields
    eq = PDE({"a": "0", "b": "0"}, noise="a**2")
    assert eq.noise_expressions == {"a": "a**2", "b": "a**2"}

    # expressions that vanish do not turn the PDE into an SDE
    eq = PDE({"a": "0"}, noise={"a": "0 * a"})
    assert not eq.is_sde
    assert eq.noise_expressions == {"a": "0"}
    eq.noise_implementation = "realization"
    assert eq.is_sde

    # constant noise is not described by expressions
    assert PDE({"a": "0"}, noise=1).noise_expressions == {}

    # noise expressions need to be local
    with pytest.raises(ValueError):
        PDE({"a": "0"}, noise={"a": "laplace(a)"})

    # noise expressions can only depend on the fields, the coordinates, and time
    eq = PDE({"a": "0"}, noise={"a": "undefined_variable"})
    with pytest.raises(RuntimeError):
        eq.make_noise_variance(
            ScalarField(grids.UnitGrid([2])), backend=get_backend("numpy")
        )


def test_pde_consts():
    """Test using the consts argument in PDE."""
    field = ScalarField(grids.UnitGrid([3]), 1)

    eq = PDE({"a": "b"}, consts={"b": 2})
    np.testing.assert_allclose(eq.evolution_rate(field).data, 2)

    eq = PDE({"a": "b**2"}, consts={"b": field})
    np.testing.assert_allclose(eq.evolution_rate(field).data, field.data)

    eq = PDE({"a": "laplace(b)"}, consts={"b": field})
    np.testing.assert_allclose(eq.evolution_rate(field).data, 0)

    eq = PDE({"a": "laplace(b)"}, consts={"b": field.data})
    np.testing.assert_allclose(eq.evolution_rate(field).data, 0)

    eq = PDE({"a": "laplace(b)"}, consts={"b": 3})
    with pytest.raises(
        AttributeError
        if os.environ.get("NUMBA_DISABLE_JIT", "0") == "1"
        else nb.TypingError
    ):
        eq.evolution_rate(field)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
@pytest.mark.parametrize("bc", ["auto_periodic_neumann", {"value": 1}])
def test_pde_bcs(backend, bc, rng):
    """Test PDE with boundary conditions."""
    eq = PDE({"u": "laplace(u)"}, bc=bc)
    assert not eq.explicit_time_dependence
    assert not eq.complex_valued
    grid = grids.UnitGrid([8])
    field = ScalarField.random_normal(grid, rng=rng)

    res_a = eq.solve(field, t_range=1, dt=0.01, backend="numpy", tracker=None)
    res_b = eq.solve(field, t_range=1, dt=0.01, backend=backend, tracker=None)

    res_a.assert_field_compatible(res_b)
    np.testing.assert_allclose(res_a.data, res_b.data, rtol=1e-6)


def test_pde_bcs_warning(caplog):
    """Test whether a warning is thrown correctly."""
    with caplog.at_level(logging.WARNING):
        eq = PDE({"u": "laplace(u)"}, bc_ops={"u:gradient": "value"})
        eq.evolution_rate(ScalarField(grids.UnitGrid([6])))
    assert "gradient" in caplog.text

    with caplog.at_level(logging.WARNING):
        eq = PDE({"u": "laplace(u)"}, bc_ops={"v:laplace": "value"})
        eq.evolution_rate(ScalarField(grids.UnitGrid([6])))
    assert "Unused" in caplog.text


def test_pde_bcs_wildcard(caplog):
    """Test general boundary conditions given by the wildcard in `bc_ops`."""
    field = ScalarField(grids.UnitGrid([3]))
    bc_general = {"value": 1}

    # the wildcard is used when `bc` is not given
    eq = PDE({"u": "laplace(u)"}, bc_ops={"*:*": bc_general})
    np.testing.assert_allclose(eq.evolution_rate(field).data, [2, 0, 2])

    # specialized conditions take precedence, independent of the order
    bc_ops = {"*:*": "derivative", "u:laplace": bc_general}
    eq = PDE({"u": "laplace(u)"}, bc_ops=bc_ops)
    np.testing.assert_allclose(eq.evolution_rate(field).data, [2, 0, 2])

    # the argument `bc` takes precedence, but there is a warning
    with caplog.at_level(logging.WARNING):
        eq = PDE({"u": "laplace(u)"}, bc="derivative", bc_ops={"*:*": bc_general})
    assert "Found default BCs" in caplog.text
    np.testing.assert_allclose(eq.evolution_rate(field).data, 0)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
@pytest.mark.parametrize("bc", ["asdf", [{"value": 1}] * 3])
def test_pde_bcs_error(backend, bc, rng):
    """Test PDE with wrong boundary conditions."""
    eq = PDE({"u": "laplace(u)"}, bc=bc)
    grid = grids.UnitGrid([8, 8])
    field = ScalarField.random_normal(grid, rng=rng)

    with pytest.raises(BCDataError):
        eq.solve(field, t_range=1, dt=0.01, backend=backend, tracker=None)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_pde_time_dependent_bcs(backend):
    """Test PDE with time-dependent BCs."""
    field = ScalarField(grids.UnitGrid([3]))

    eq = PDE({"c": "laplace(c)"}, bc={"value_expression": "Heaviside(t - 1.5)"})

    storage = MemoryStorage()
    eq.solve(field, t_range=10, dt=1e-2, backend=backend, tracker=storage.tracker(1))

    np.testing.assert_allclose(storage[1].data, 0)
    np.testing.assert_allclose(storage[-1].data, 1, rtol=1e-3)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
@pytest.mark.parametrize("method", ["scipy", "euler"])
def test_pde_integral(backend, method, rng):
    """Test PDE with integral."""
    grid = grids.UnitGrid([16])
    field = ScalarField.random_uniform(grid, rng=rng)
    eq = PDE({"c": "-integral(c)"})

    # test rhs
    rhs = eq.make_pde_rhs(field, backend=backend)
    res = backend._apply_function(rhs, field.data, 0)
    np.testing.assert_allclose(res, -field.integral)

    # test evolution
    res = eq.solve(field, t_range=100, solver=method, backend=backend, tracker=None)
    assert res.integral == pytest.approx(0, abs=1e-2)
    np.testing.assert_allclose(res.data, field.data - field.magnitude, atol=1e-3)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_pde_average(backend):
    """A average over radial cells weights each cell by its physical volume."""
    # A disk of area 16 gives the four annuli areas of 1, 3, 5, and 7.
    grid = grids.PolarSymGrid(4 / np.sqrt(np.pi), 4)
    field = ScalarField(grid, [1.0, 2.0, 3.0, 4.0])
    eq = PDE({"c": "c - average(c)"})
    rhs = eq.make_pde_rhs(field, backend=backend)
    res = backend._apply_function(rhs, field.data, 0)
    np.testing.assert_allclose(res, field.data - 50 / 16)


def test_anti_periodic_bcs():
    """Test a simulation with anti-periodic BCs."""
    grid = grids.CartesianGrid([[-10, 10]], 32, periodic=True)
    field = ScalarField.from_expression(grid, "0.01 * x**2")
    field -= field.average

    # test normal periodic BCs
    eq1 = PDE({"c": "laplace(c) + c - c**3"}, bc="periodic")
    res1 = eq1.solve(field, t_range=1e4, dt=1e-1, tracker=None)
    np.testing.assert_allclose(np.abs(res1.data), 1)
    assert res1.fluctuations == pytest.approx(0, abs=1e-5)

    # test normal anti-periodic BCs
    eq2 = PDE({"c": "laplace(c) + c - c**3"}, bc="anti-periodic")
    res2 = eq2.solve(field, t_range=1e3, dt=1e-3, adaptive=True, tracker=None)
    assert np.all(np.abs(res2.data) <= 1.0001)
    assert res2.fluctuations > 0.1


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_pde_heaviside(backend):
    """Test PDE with a heaviside right hand side."""
    field = ScalarField(grids.CartesianGrid([[-1, 1]], 2), [-1, 1])
    eq = PDE({"c": "Heaviside(x)"})
    res = eq.solve(field, 0.999, dt=0.1, backend=backend, tracker=None)
    np.testing.assert_allclose(res.data, np.array([-1.0, 2]), rtol=1e-6)


@pytest.mark.parametrize("backend", ["numba"], indirect=True)
def test_post_step_hook(backend):
    """Test simple post step hook function."""

    if backend.implementation == "jax":

        def post_step_hook(state_data, t):
            return state_data.at[:5, :].set(1)
    else:

        def post_step_hook(state_data, t):
            state_data[:5, :] = 1
            return state_data

    eq = PDE({"c": "laplace(c)"}, post_step_hook=post_step_hook)
    state = ScalarField(grids.UnitGrid([10, 10]), 0)
    result = eq.solve(state, dt=0.1, t_range=1, backend=backend, tracker=None)
    np.testing.assert_allclose(result.data[:5, :], 1)


@pytest.mark.parametrize("backend", ["numpy", "numba"], indirect=True)
def test_post_step_hook_stopiteration(backend):
    """Test simple post step hook function."""

    def post_step_hook(state_data, t):
        state_data[:5, :] = 1
        if t > 1:
            raise StopIteration
        return state_data

    eq = PDE({"c": "laplace(c)"}, post_step_hook=post_step_hook)
    state = ScalarField(grids.UnitGrid([10, 10]))
    result = eq.solve(state, dt=0.1, t_range=10, backend=backend, tracker=None)

    np.testing.assert_allclose(result.data[:5, :], 1)
    assert np.all(result.data[5:, :] > 0)
    assert np.all(result.data[5:, :] < 1)
    # Since the hook raises an exception the internal timer will not update and t_final
    # will be equal to the initial time
    assert eq.diagnostics["controller"]["t_final"] == 0
    assert eq.diagnostics["solver"]["backend"]["name"] == backend.name


def test_jacobian_spectral():
    """Test jacobian_spectral method."""
    eq = PDE({"c": "laplace(c**3 - c - laplace(c))"})
    expr = eq._jacobian_spectral(state_hom=1, ret_type="sympy")

    expected = "q**2*(-3*c**2 - q**2 + 1)"
    expected_expr = sp.parse_expr(expected).subs("c", 1)
    qs = sp.Symbol("q")
    assert expr(qs**2)[0, 0].equals(expected_expr)

    expr = eq._jacobian_spectral(state_hom=1, ret_type="numpy")
    np.testing.assert_equal(expr(1), np.array([[-3]]))

    # eq = PDE({"c": "divergence(c * gradient(c**3 - c - laplace(c)))"})
    # expected = "2*c*q**2*(-2*c**2 - q**2 + 1)"
    # expr = eq._jacobian_spectral()[0, 0]
    # assert expr.expand() == sp.parse_expr(expected).expand()
    # expr = eq._jacobian_spectral(state_hom=1)
    # np.testing.assert_equal(sp.matrix2numpy(expr.subs("q", 1)), np.array([[-4]]))

    eq = PDE({"a": "laplace(a) + (b - 1)**2", "b": "laplace(a + b**2)"})
    jac = eq._jacobian_spectral(state_hom=[0, 1], ret_type="sympy")(qs**2)
    assert jac[0, 0].equals(sp.parse_expr("-q**2"))
    assert jac[0, 1].equals(sp.parse_expr("0"))
    assert jac[1, 0].equals(sp.parse_expr("-q**2"))
    assert jac[1, 1].equals(sp.parse_expr("-2*q**2"))


def test_jacobian_spectral_state_order():
    """Test that the order of the fields in `state_hom` does not matter."""
    eq = PDE({"a": "2 * laplace(a) + 3 * b", "b": "laplace(b) + a"})
    expected = np.array([[-2, 3], [1, -1]])
    for state_hom in [[0, 0], {"a": 0, "b": 0}, {"b": 0, "a": 0}]:
        jac = eq._jacobian_spectral(state_hom=state_hom, ret_type="numpy")
        np.testing.assert_allclose(jac(1), expected)


def test_jacobian_spectral_consts():
    """Test jacobian_spectral method for equations with constants."""
    eq = PDE({"a": "k * laplace(a) - a"}, consts={"k": 2})
    jac = eq._jacobian_spectral(state_hom=0, ret_type="numpy")
    np.testing.assert_allclose(jac(3), [[-7]])


def test_jacobian_spectral_bad_input():
    """Test jacobian_spectral method with bad input."""
    with pytest.raises(TypeError):
        PDE({"a": "a"})._jacobian_spectral(state_hom="1")
    with pytest.raises(TypeError):
        PDE({"a": "a"})._jacobian_spectral(state_hom=[np.arange(3)])
    with pytest.raises(ValueError):
        PDE({"a": "a"})._jacobian_spectral(state_hom=np.arange(2))
    with pytest.raises(ValueError):
        PDE({"a": "a"})._jacobian_spectral(state_hom=0.1)
    with pytest.raises(ValueError):
        PDE({"a": "b"}, consts={"b": 1})._jacobian_spectral(state_hom=0)
    with pytest.raises(ValueError):
        PDE({"a": "a"})._jacobian_spectral(state_hom={"b": 0})


def test_dispersion_relation():
    """Test dispersion_relation method."""
    eq = PDE({"c": "laplace(c**3 - c - laplace(c))"})
    qs, evs = eq._dispersion_relation(state_hom=0, qs=[0, 0.5, 1])
    np.testing.assert_allclose(qs, np.array([0, 0.5, 1]))
    np.testing.assert_allclose(evs[:, 0], np.array([0, 3 / 16, 0]))

    eq = PDE({"a": "laplace(a) + (b - 1)**2", "b": "laplace(a + b**2)"})
    qs, evs = eq._dispersion_relation(state_hom=[0, 1], qs=[0, 0.5, 1])
    np.testing.assert_allclose(qs, np.array([0, 0.5, 1]))
    np.testing.assert_allclose(evs[0], np.array([0, 0]))
    np.testing.assert_allclose(np.sort(evs[1]), np.array([-0.5, -0.25]))
    np.testing.assert_allclose(np.sort(evs[2]), np.array([-2, -1]))
