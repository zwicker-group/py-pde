"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import logging

import numba as nb
import numpy as np
import pytest

from pde import FieldCollection, ScalarField, Tensor2Field, UnitGrid, VectorField
from pde.backends import get_backend
from pde.tools.expressions import (
    BCDataError,
    ScalarExpression,
    TensorExpression,
    evaluate,
    parse_expr_guarded,
    parse_number,
)

ALL_BACKENDS_NO_NUMBA = [
    "numpy",
    "jax-cpu",
    "jax-gpu",
    "torch-cpu",
    "torch-mps",
    "torch-cuda",
    "mlx",
]
ALL_BACKENDS = ["numba", *ALL_BACKENDS_NO_NUMBA]


def test_parse_number():
    """Test parse_number function."""
    assert parse_number(0) == pytest.approx(0)
    assert parse_number(1.235) == pytest.approx(1.235)
    assert parse_number("0") == pytest.approx(0)
    assert parse_number("1.235") == pytest.approx(1.235)
    assert parse_number("-1.4e-5") == pytest.approx(-1.4e-5)
    assert parse_number("sin(3.4)") == pytest.approx(np.sin(3.4))
    assert parse_number("sin(a)", {"a": 3}) == pytest.approx(np.sin(3))
    assert parse_number("a**b", {"a": 3.2, "b": 4.5}) == pytest.approx(3.2**4.5)
    assert parse_number("1 + 2 * I") == pytest.approx(1 + 2j)
    assert parse_number("a", {"a": 1 + 2j}) == pytest.approx(1 + 2j)
    with pytest.raises(TypeError):
        parse_number("foo")


def test_parse_expr_guarded():
    """Test parse_expr_guarded function."""
    peg = parse_expr_guarded
    assert peg("1") == 1
    assert peg("1 + 1") == 2
    assert peg("a + 1").subs("a", 1) == 2
    with pytest.raises(TypeError):
        peg("field + 1")
    assert peg("field + 1", symbols=["field"]).subs("field", 1) == 2
    assert peg("field + 1", symbols=[None, ["field"]]).subs("field", 1) == 2
    assert peg("field + 1", symbols=["field", "a"]).subs("field", 1) == 2
    assert peg("field + 1", symbols={"field": 1, "a": 2}).subs("field", 1) == 2


@pytest.mark.parametrize("expr", [None, 1, "1", "a - a", "3 + 2j"])
def test_const(expr):
    """Test simple expressions with constants."""
    e = ScalarExpression() if expr is None else ScalarExpression(expr)
    is_complex = "j" in str(expr)
    if expr is None or expr == "a - a":
        val = 0
    elif is_complex:
        val = 3 + 2j
    else:
        val = float(expr)
    assert e.constant
    assert e.value == val
    assert not e.depends_on("a")
    assert e.differentiate("a").value == 0
    assert e.shape == ()
    assert e.rank == 0
    assert bool(e) == (val != 0)
    assert e.is_zero == (val == 0)
    assert e.complex == is_complex

    g = e.derivatives
    assert g.constant
    assert isinstance(str(g), str)
    np.testing.assert_equal(g.value, [])

    for f in [
        ScalarExpression(e),
        ScalarExpression(e.expression),
        ScalarExpression(e.value),
    ]:
        assert e is not f
        assert e._sympy_expr.equals(f._sympy_expr)


def test_wrong_const(caplog):
    """Test simple expressions with wrong_constants."""
    # test whether wrong constants are check for
    field = ScalarField(UnitGrid([3]))
    e = ScalarExpression("scalar_field", consts={"scalar_field": field})
    with caplog.at_level(logging.WARNING):
        assert e() == field
    assert "field" in caplog.text
    if not nb.config.DISABLE_JIT:
        with pytest.raises(nb.TypingError):
            e.get_function("numba")()


def test_single_arg(rng):
    """Test simple expressions."""
    e = ScalarExpression("2 * a")
    assert not e.constant
    assert e.depends_on("a")
    assert e(4) == 8
    assert e.differentiate("a").value == 2
    assert e.differentiate("b").value == 0
    assert e.shape == ()
    assert e.rank == 0
    assert bool(e)
    assert not e.is_zero

    assert e == ScalarExpression(e.expression)
    with pytest.raises(TypeError):
        print(e.value)

    arr = rng.random(5)
    np.testing.assert_allclose(e(arr), 2 * arr)

    g = e.derivatives
    assert g.shape == (1,)
    assert g.constant
    assert g(3) == [2]

    with pytest.raises(TypeError):
        ScalarExpression(np.exp)


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_two_args(backend, rng):
    """Test simple expressions."""
    e = ScalarExpression("2 * a ** b")
    assert e.depends_on("b")
    assert not e.constant
    assert e(4, 2) == 32
    assert e.get_function(backend)(4, 2) == 32
    assert e.differentiate("a")(4, 2) == 16
    assert e.differentiate("b")(4, 2) == pytest.approx(32 * np.log(4))
    assert e.differentiate("c").value == 0
    assert e.shape == ()
    assert e.rank == 0
    assert e == ScalarExpression(e.expression)

    for x in [rng.random(2), rng.random((2, 5))]:
        res = 2 * x[0] ** x[1]
        e_func = e.get_function(backend)
        np.testing.assert_allclose(backend._apply_function(e_func, *x), res, rtol=1e-6)
        if x.ndim == 1:
            func = e.get_function(backend, single_arg=True)
            np.testing.assert_allclose(backend._apply_function(func, x), res)

    g = e.derivatives
    assert g.shape == (2,)
    assert g.rank == 1
    assert not g.constant
    g_func = g.get_function(backend)
    np.testing.assert_allclose(g_func(2, 3), [24, 16 * np.log(2)])


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_derivatives(backend):
    """Test vector expressions."""
    e = ScalarExpression("a * b**2")
    assert e.depends_on("a")
    assert e.depends_on("b")
    assert not e.constant
    assert e.rank == 0

    d1 = e.derivatives
    assert d1.shape == (2,)
    np.testing.assert_allclose(d1(2, 3), [9, 12])
    np.testing.assert_allclose(d1.get_function(backend)(2, 3), [9, 12])

    d2 = d1.derivatives
    assert d2.shape == (2, 2)
    np.testing.assert_allclose(d2(2, 3), [[0, 6], [6, 4]])
    np.testing.assert_allclose(d2.get_function(backend)(2, 3), [[0, 6], [6, 4]])

    d3 = d2.derivatives
    assert d3.shape == (2, 2, 2)

    d4 = d3.derivatives
    assert d4.shape == (2, 2, 2, 2)
    np.testing.assert_allclose(d4(2, 3), np.zeros((2, 2, 2, 2)))
    if backend.implementation != "mlx":
        # the MLX backend currently only supports compilation of tensors up to rank 2
        np.testing.assert_allclose(
            d4.get_function(backend)(2, 3), np.zeros((2, 2, 2, 2))
        )


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_indexed(backend):
    """Test simple expressions."""
    e = ScalarExpression("2 * a[0] ** a[1]", allow_indexed=True)
    assert not e.constant
    assert e.depends_on("a")

    a = np.array([4, 2])
    assert e(a) == 32
    func = e.get_function(backend)
    if backend.implementation == "mlx":
        assert backend._apply_function(func, a) == 32
    else:
        assert func(a) == 32

    assert e.differentiate("a[0]")(a) == 16
    assert e.differentiate("a[1]")(a) == pytest.approx(32 * np.log(4))

    with pytest.raises(RuntimeError):
        e.differentiate("a")
    with pytest.raises(RuntimeError):
        print(e.derivatives)


def test_synonyms(caplog):
    """Test using synonyms in expression."""
    e = ScalarExpression("2 * arbitrary", [["a", "arbitrary"]])
    assert e.depends_on("a")
    assert not e.depends_on("arbitrary")


def test_tensor_expression():
    """Test TensorExpression."""
    e = TensorExpression("[[0, 1], [2, 3]]")
    assert isinstance(str(e), str)
    assert e.shape == (2, 2)
    assert e.rank == 2
    assert e.constant
    assert e.differentiate("a") == TensorExpression("[[0, 0], [0, 0]]")
    np.testing.assert_allclose(e.value, np.arange(4).reshape(2, 2))

    e = TensorExpression("[a, 2*a]")
    assert isinstance(str(e), str)
    assert e.shape == (2,)
    assert e.rank == 1
    assert e.depends_on("a")
    assert not e.constant
    np.testing.assert_allclose(e.differentiate("a").value, np.array([1, 2]))
    with pytest.raises(TypeError):
        print(e.value)
    assert e[0] == ScalarExpression("a")
    assert e[1] == ScalarExpression("2*a")
    assert e[0:1] == TensorExpression("[a]")

    e2 = TensorExpression(e)
    assert isinstance(str(e2), str)
    assert e == e2
    assert e is not e2


@pytest.mark.parametrize("backend", ["numba", "jax-cpu", "jax-gpu"], indirect=True)
def test_tensor_expression_compiled(backend):
    """Test TensorExpression with compilation"""
    nx = backend.__array_namespace__()
    e = TensorExpression("[[0, 1], [2, 3]]", signature=["a"])
    func = backend._make_expression_array(e, single_arg=True)
    # np.testing.assert_allclose(func(()), [[0, 1], [2, 3]])
    np.testing.assert_allclose(func(nx.array([1])), [[0, 1], [2, 3]])
    func = backend._make_expression_array(e, single_arg=False)
    # np.testing.assert_allclose(func(), [[0, 1], [2, 3]])
    np.testing.assert_allclose(func(nx.array(1)), [[0, 1], [2, 3]])

    e = TensorExpression("[a, 2*a]")
    func = backend._make_expression_array(e, single_arg=True)
    np.testing.assert_allclose(func(nx.array([1.0])), [1.0, 2.0])
    np.testing.assert_allclose(func(nx.array([2.0])), [2.0, 4.0])
    np.testing.assert_allclose(func(nx.array([[1.0, 2.0]])), [[1.0, 2.0], [2.0, 4.0]])
    func = backend._make_expression_array(e, single_arg=False)
    np.testing.assert_allclose(func(nx.array(1.0)), [1.0, 2.0])
    np.testing.assert_allclose(func(nx.array(2.0)), [2.0, 4.0])
    np.testing.assert_allclose(func(nx.array([1.0, 2.0])), [[1.0, 2.0], [2.0, 4.0]])

    e = TensorExpression("[a, b]")
    func = backend._make_expression_array(e, single_arg=True)
    np.testing.assert_allclose(func(nx.array([1.0, 2.0])), [1.0, 2.0])
    np.testing.assert_allclose(
        func(nx.array([[1.0, 2.0], [2.0, 4.0]])), [[1.0, 2.0], [2.0, 4.0]]
    )
    func = backend._make_expression_array(e, single_arg=False)
    np.testing.assert_allclose(func(nx.array(1.0), nx.array(2.0)), [1.0, 2.0])
    np.testing.assert_allclose(
        func(nx.array([1.0, 2.0]), nx.array([2.0, 4.0])), [[1.0, 2.0], [2.0, 4.0]]
    )

    e = TensorExpression("[[a, a], [b, b]]")
    func = backend._make_expression_array(e, single_arg=True)
    np.testing.assert_allclose(func(nx.array([1.0, 2.0])), [[1.0, 1.0], [2.0, 2.0]])
    np.testing.assert_allclose(
        func(nx.array([[1.0, 2.0], [2.0, 4.0]])),
        [[[1.0, 2.0], [1.0, 2.0]], [[2.0, 4.0], [2.0, 4.0]]],
    )
    func = backend._make_expression_array(e, single_arg=False)
    np.testing.assert_allclose(
        func(nx.array(1.0), nx.array(2.0)), [[1.0, 1.0], [2.0, 2.0]]
    )
    np.testing.assert_allclose(
        func(nx.array([1.0, 2.0]), nx.array([2.0, 4.0])),
        [[[1.0, 2.0], [1.0, 2.0]], [[2.0, 4.0], [2.0, 4.0]]],
    )


def test_expression_from_expression():
    """Test creating expressions from expressions."""
    expr = ScalarExpression("sin(a)")
    assert expr == ScalarExpression(expr)
    assert expr != ScalarExpression(expr, ["a", "b"])
    with pytest.raises(RuntimeError):
        ScalarExpression(expr, "b")

    expr = ScalarExpression("sin(a)", ["a", "b"])
    assert expr == ScalarExpression(expr)
    assert expr != ScalarExpression(expr, "a")
    with pytest.raises(RuntimeError):
        ScalarExpression(expr, "b")


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_expression_user_funcs(backend):
    """Test the usage of user_funcs."""
    expr = ScalarExpression("func()", user_funcs={"func": lambda: 1})
    assert expr() == 1
    assert expr.get_function(backend)() == 1
    assert expr.value == 1

    if backend.implementation == "jax":
        from jax import numpy as jnp

        user_funcs = {"f": jnp.sin}

    elif backend.implementation == "mlx":
        import mlx.core as mx

        user_funcs = {"f": mx.sin}
    else:
        user_funcs = {"f": np.sin}

    expr = ScalarExpression("f(pi)", user_funcs=user_funcs)
    assert expr.constant
    assert float(expr()) == pytest.approx(0, abs=1e-7)
    assert float(expr.get_function(backend)()) == pytest.approx(0, abs=1e-7)
    assert float(expr.value) == pytest.approx(0, abs=1e-7)

    expr = TensorExpression("[0, f(pi)]", user_funcs=user_funcs)
    assert expr.constant
    np.testing.assert_allclose(expr(), np.array([0, 0]), atol=1e-7)
    np.testing.assert_allclose(
        expr.get_function(backend)(), np.array([0, 0]), atol=1e-7
    )
    np.testing.assert_allclose(expr.value, np.array([0, 0]), atol=1e-7)


def test_complex_expression():
    """Test expressions with complex numbers."""
    for s in ["sqrt(-1)", "I"]:
        expr = ScalarExpression(s)
        assert expr.complex
        assert expr.constant
        assert expr.value == pytest.approx(1j)

    expr = TensorExpression("[1, I]")
    assert expr.complex
    assert expr.constant
    assert expr.rank == 1
    assert expr.shape == (2,)
    np.testing.assert_allclose(expr.value, np.array([1, 1j]))

    expr = TensorExpression("[[1, -1], [I, 2]]")
    assert expr.complex
    assert expr.constant
    assert expr.rank == 2
    assert expr.shape == (2, 2)
    np.testing.assert_allclose(expr.value, np.array([[1, -1], [1j, 2]]))


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
@pytest.mark.parametrize(
    ("expression", "value"),
    [("Heaviside(x)", 0.5), ("Heaviside(x, 0.75)", 0.75), ("heaviside(x, 0.75)", 0.75)],
)
def test_expression_heaviside(backend, expression, value):
    """Test special cases of expressions."""
    expr = ScalarExpression(expression)
    assert not expr.constant
    assert expr(-1.0) == 0
    assert expr(0.0) == value
    assert expr(1.0) == 1
    np.testing.assert_allclose(
        expr(np.array([-1.0, 0.0, 1.0])), np.array([0, value, 1])
    )

    f = expr.get_function(backend)
    # we need to test different dtype, because torch handles then only in some cases
    assert f(-1.0) == 0
    assert f(0.0) == value
    assert f(1.0) == 1
    arr_res = backend._apply_function(f, np.array([-1.0, 0.0, 1.0]))
    np.testing.assert_allclose(arr_res, np.array([0, value, 1]))


@pytest.mark.parametrize("backend", ["numpy", "numba", "jax-cpu"], indirect=True)
@pytest.mark.parametrize(
    ("expression", "func"),
    [
        ("Max(x, 1)", lambda x: np.maximum(x, 1)),
        ("Min(x, 1)", lambda x: np.minimum(x, 1)),
        ("Max(x, 1, 2 - x)", lambda x: np.maximum(np.maximum(x, 1), 2 - x)),
        ("sign(x - 1)", lambda x: np.sign(x - 1)),
        ("x * sign(x - 1)", lambda x: x * np.sign(x - 1)),
    ],
)
def test_expression_max_min_sign(backend, expression, func):
    """Test `Max`, `Min`, and `sign` for scalar and array arguments."""
    expr = ScalarExpression(expression)
    f = expr.get_function(backend=backend)
    for x in [-1.5, np.linspace(-1, 3, 5)]:
        np.testing.assert_allclose(backend._apply_function(f, x), func(x))


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_expression_hypot(backend):
    """Test special cases of hypot expressions."""
    expr = ScalarExpression("hypot(a, b)")
    assert not expr.constant
    assert expr(3, 4) == 5

    f = expr.get_function(backend)
    assert f(3.0, 4.0) == 5.0


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_expression_consts(backend):
    """Test the usage of consts."""
    backend_obj = get_backend(backend)
    expr = ScalarExpression("a", consts={"a": 1})
    assert expr.constant
    assert not expr.depends_on("a")
    assert expr() == 1
    assert expr.get_function(backend)() == 1
    assert expr.value == 1

    expr = ScalarExpression("a + b", consts={"a": 1})
    assert not expr.constant
    assert not expr.depends_on("a")
    assert expr.depends_on("b")
    assert expr(2) == 3
    assert expr.get_function(backend)(2) == 3

    expr = ScalarExpression("a + b", consts={"a": np.array([1, 2])})
    assert not expr.constant
    np.testing.assert_allclose(expr(np.array([2, 3])), np.array([3, 5]))
    res = backend_obj._apply_function(expr.get_function(backend), np.array([2, 3]))
    np.testing.assert_allclose(res, np.array([3, 5]))
    expr = ScalarExpression("a * b", consts={"a": np.array([1, 2])})
    dexpr_da = expr.differentiate("b")
    np.testing.assert_allclose(dexpr_da(np.array([2, 3])), np.array([1, 2]))
    dexpr = expr.derivatives
    assert dexpr.shape == (1,)
    np.testing.assert_allclose(dexpr(np.array([2, 3])), np.array([[1, 2]]))


def test_tensor_expression_consts():
    """Test the usage of consts in TensorExpression."""
    e = TensorExpression("[a, a*b]", consts={"b": 5})
    assert e[0](2) == 2
    assert e[1](2) == 10
    d1 = e.differentiate("a")
    assert d1[0](2) == 1
    assert d1[1](2) == 5


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_evaluate_func_scalar(backend):
    """Test the evaluate function with scalar fields."""
    grid = UnitGrid([2, 4])
    field = ScalarField.from_expression(grid, "x")

    res1 = evaluate("laplace(a)", {"a": field}, backend=backend)
    res2 = field.laplace("auto_periodic_neumann")
    np.testing.assert_almost_equal(res1.data, res2.data)

    res = evaluate("a - x", {"a": field}, backend=backend)
    np.testing.assert_almost_equal(res.data, 0)

    field_c = ScalarField.from_expression(grid, "1 + 1j")
    res = evaluate("c", {"c": field_c}, backend=backend)
    assert res.dtype == "complex"
    np.testing.assert_almost_equal(res.data, field_c.data)

    res = evaluate("abs(a)**2", {"a": field_c}, backend=backend)
    assert res.dtype == "float"
    np.testing.assert_allclose(res.data, 2)

    # edge case
    res = evaluate("sin", {"a": field_c}, consts={"sin": 3.14}, backend=backend)
    assert res.dtype == "float"
    np.testing.assert_allclose(res.data, 3.14)


# TODO: Support numba
@pytest.mark.parametrize("backend", ALL_BACKENDS_NO_NUMBA, indirect=True)
def test_evaluate_func_vector(backend):
    """Test the evaluate function with vector fields."""
    grid = UnitGrid([3])
    field = ScalarField.from_expression(grid, "x")
    vec = VectorField.from_expression(grid, ["x"])

    res = evaluate("inner(v, v)", {"v": vec}, backend=backend)
    assert isinstance(res, ScalarField)
    np.testing.assert_almost_equal(res.data, grid.axes_coords[0] ** 2)

    res = evaluate("outer(v, v)", {"v": vec}, backend=backend)
    assert isinstance(res, Tensor2Field)
    np.testing.assert_almost_equal(res.data, [[grid.axes_coords[0] ** 2]])

    assert isinstance(
        evaluate("gradient(a)", {"a": field}, backend=backend), VectorField
    )


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
def test_evaluate_func_invalid(backend):
    """Test the evaluate function with invalid data."""
    field = ScalarField.from_expression(UnitGrid([3]), "x")

    with pytest.raises(ValueError):
        evaluate("x", {}, backend=backend)

    with pytest.raises(ValueError):
        evaluate("x", {"x": field}, backend=backend)

    field2 = ScalarField.from_expression(UnitGrid([4]), "x")
    with pytest.raises(ValueError):
        evaluate("a + b", {"a": field, "b": field2}, backend=backend)

    with pytest.raises(BCDataError):
        evaluate("laplace(a)", {"a": field}, bc=Ellipsis, backend=backend)

    with pytest.raises(RuntimeError):
        evaluate("a + b", {"a": field}, backend=backend)


def test_evaluate_func_bcs_warning(caplog):
    """Test whether a warning is thrown correctly."""
    field = ScalarField.from_expression(UnitGrid([3]), "x")

    with caplog.at_level(logging.WARNING):
        evaluate("laplace(u)", {"u": field}, bc_ops={"u:gradient": "value"})
    assert "gradient" in caplog.text

    with caplog.at_level(logging.WARNING):
        evaluate("laplace(u)", {"u": field}, bc_ops={"v:laplace": "value"})
    assert "Unused" in caplog.text


def test_evaluate_func_bcs_wildcard(caplog):
    """Test general boundary conditions given by the wildcard in `bc_ops`."""
    fields = {"u": ScalarField(UnitGrid([3]))}

    res = evaluate("laplace(u)", fields, bc_ops={"*": {"value": 1}})
    np.testing.assert_allclose(res.data, [2, 0, 2])

    bc_ops = {"*": "derivative", "laplace": {"value": 1}}
    res = evaluate("laplace(u)", fields, bc_ops=bc_ops)
    np.testing.assert_allclose(res.data, [2, 0, 2])

    with caplog.at_level(logging.WARNING):
        res = evaluate("laplace(u)", fields, bc="value", bc_ops={"*": {"value": 1}})
    assert "Found default BCs" in caplog.text
    np.testing.assert_allclose(res.data, 0)


# TODO: Support numba
@pytest.mark.parametrize("backend", ALL_BACKENDS_NO_NUMBA, indirect=True)
def test_evaluate_func_collection(backend):
    """Test the evaluate function with a field collection."""
    grid = UnitGrid([3])
    field = ScalarField.from_expression(grid, "x")
    vec = VectorField.from_expression(grid, ["x"])
    col = FieldCollection({"v": vec, "a": field})

    res = evaluate("inner(v, v)", col, backend=backend)
    assert isinstance(res, ScalarField)
    np.testing.assert_almost_equal(res.data, grid.axes_coords[0] ** 2)

    assert isinstance(evaluate("gradient(a)", col, backend=backend), VectorField)
    assert isinstance(evaluate("a * v", col, backend=backend), VectorField)

    col.labels = ["a", "a"]
    with pytest.raises(RuntimeError):
        evaluate("1", col)


def test_expression_repl(rng):
    """Test expressions replacement."""
    e = ScalarExpression("2 * a", repl={"a": "b"})
    assert not e.constant
    assert e.depends_on("b")
    assert e(4) == 8
    assert e.differentiate("a").value == 0
    assert e.differentiate("b").value == 2

    e = ScalarExpression("2 * σ", repl={"σ": "sigma"})
    assert not e.constant
    assert e.depends_on("sigma")
    assert e(4) == 8
    assert e.differentiate("σ").value == 0
    assert e.differentiate("sigma").value == 2


def test_expression_signature_consts():
    """Test the combination of specifying a signature and a constant."""
    e = ScalarExpression("a * c", signature=["a", "b"], consts={"c": 3})
    assert e(2, 2) == 6
    assert e.depends_on("a")
    assert not e.depends_on("c")
    assert e.differentiate("a")(6, 7) == 3

    e = ScalarExpression("a * c", signature=["a", "b"], consts={"c": np.arange(3)})
    np.testing.assert_allclose(e(1, 2), np.arange(3))
    np.testing.assert_allclose(e.differentiate("a")(6, 7), np.arange(3))


@pytest.mark.parametrize("name", ["u", "I", "S", "N", "E", "beta"])
def test_evaluate_func_field_names(name):
    """Test fields that share their name with an object defined by sympy."""
    field = ScalarField.from_expression(UnitGrid([3]), "x")
    result = evaluate(f"{name} + laplace({name})", {name: field}, bc="derivative")
    np.testing.assert_allclose(result.data, (field + field.laplace("derivative")).data)
