"""Defines the experimental MLX backend.

The backend is intended for Apple Silicon. Like JAX, MLX code should be
functional: operators take MLX arrays and return newly allocated MLX arrays.
"""

from __future__ import annotations

import numbers
from typing import TYPE_CHECKING, Any, Self

import mlx.core as mx
import numpy as np

from ...tools.cache import cached_method
from ..base import BackendBase

if TYPE_CHECKING:
    import types
    from collections.abc import Callable

    from numpy.typing import DTypeLike

    from ...grids import GridBase
    from ...grids.boundaries.axes import BoundariesBase
    from ...pdes import PDEBase
    from ...solvers import SolverBase
    from ...tools.config import ConfigLike
    from ...tools.expressions import ExpressionBase
    from ...tools.typing import (
        NumberOrArray,
        NumericArray,
        OperatorInfo,
        OperatorType,
        StepperType,
        TField,
        TFunc,
    )


class MLXBackend(BackendBase[mx.array]):
    """Experimental backend using Apple's MLX array framework.

    Notes:
        MLX arrays are treated as immutable. Operators are expected to follow

        ``operator_raw(arr, *[, args]) -> result``

        and return a new MLX array. Mutable ``out`` arguments are unsupported.

        This minimal implementation intentionally does not yet provide generic
        ghost-cell handling or general boundary conditions. It is most useful
        for custom MLX-native solvers and operators that construct boundaries
        functionally, for example with :func:`mlx.core.concatenate`.
    """

    implementation = "mlx"
    copy_data = True

    def __init__(
        self,
        config: ConfigLike | None = None,
        *,
        name: str | None = None,
    ):
        """Initialize the MLX backend."""
        if config is None:
            from .config import DEFAULT_CONFIG as config

        super().__init__(config, name=name)

    def __repr__(self) -> str:
        """Return a concise representation."""
        return f"{self.__class__.__name__}(name={self.name!r})"

    @classmethod
    def from_args(
        cls,
        config: ConfigLike | None,
        args: str = "",
        *,
        name: str | None = None,
    ) -> Self:
        """Initialize the backend.

        MLX normally chooses the appropriate Apple Silicon device automatically, so
        backend arguments are currently unsupported.
        """
        if args:
            msg = f"MLX backend does not support device arguments; got {args!r}"
            raise ValueError(msg)

        return cls(config, name=name)

    @property
    def info(self) -> dict[str, Any]:
        """Return relevant backend information."""
        info = super().info
        info["compile"] = self._config_parameter("compile")
        info["device"] = "mlx-default"
        return info

    def __array_namespace__(self) -> types.ModuleType:
        """Return the MLX namespace.

        MLX is not a complete Python Array API implementation, but exposing
        ``mlx.core`` is useful for simple backend-generic numerical code.
        """
        return mx

    @staticmethod
    def get_mlx_dtype(dtype: DTypeLike) -> mx.Dtype:
        """Map a NumPy dtype to a corresponding MLX dtype.

        This mapping is intentionally conservative. MLX is generally most
        efficient using float32 or complex64 on Apple Silicon.
        """
        dtype = np.dtype(dtype)

        dtype_map: dict[DTypeLike, mx.Dtype] = {
            np.dtype(bool): mx.bool_,
            np.dtype(np.int8): mx.int8,
            np.dtype(np.int16): mx.int16,
            np.dtype(np.int32): mx.int32,
            np.dtype(np.int64): mx.int64,
            np.dtype(np.uint8): mx.uint8,
            np.dtype(np.uint16): mx.uint16,
            np.dtype(np.uint32): mx.uint32,
            np.dtype(np.uint64): mx.uint64,
            np.dtype(np.float16): mx.float16,
            np.dtype(np.float32): mx.float32,
            np.dtype(np.float64): getattr(mx, "float64", mx.float32),
            np.dtype(np.complex64): mx.complex64,
            np.dtype(np.complex128): getattr(mx, "complex128", mx.complex64),
        }

        try:
            return dtype_map[dtype]
        except KeyError as err:
            msg = f"Unsupported MLX dtype {dtype}"
            raise TypeError(msg) from err

    def numpy_to_native(self, value: Any) -> Any:
        """Convert Python/NumPy data to an MLX array."""
        if isinstance(value, mx.array):
            return value

        if isinstance(value, numbers.Number):
            return mx.array(value)  # type: ignore

        if isinstance(value, np.ndarray):
            dtype = self.get_mlx_dtype(value.dtype)

            # Ghost cells can contain arbitrary floating-point data, so avoid
            # warnings caused by an optional dtype downcast.
            with np.errstate(all="ignore"):
                return mx.array(value, dtype=dtype)

        msg = f"Unsupported type `{type(value).__name__}`"
        raise TypeError(msg)

    def native_to_numpy(self, value: Any) -> Any:
        """Convert an MLX array to a NumPy array."""
        if isinstance(value, mx.array):
            # MLX uses lazy evaluation. Ensure pending operations finish before
            # NumPy accesses the result.
            mx.eval(value)
            return np.asarray(value)

        return value

    def compile_function(self, func: TFunc, **kwargs) -> TFunc:
        """Compile an MLX-compatible function.

        Args:
            func: Pure numerical function to compile.
            **kwargs: Arguments forwarded to :func:`mlx.core.compile`.

        Notes:
            Functions should avoid mutation and use MLX operations only.
        """
        if not self._config_parameter("compile"):
            return func

        return mx.compile(func, **kwargs)  # type: ignore[return-value]

    def _apply_operator(
        self, func: Callable, *values: NumericArray, out: NumericArray, **kwargs
    ) -> None:
        """Apply a functional MLX operator to NumPy data."""
        values_native = [self.numpy_to_native(value) for value in values]
        result = func(*values_native, **kwargs)
        out[...] = self.native_to_numpy(result)

    def make_operator_no_bc(
        self,
        grid: GridBase,
        operator: str | OperatorInfo,
        *,
        dtype: DTypeLike | None = None,
        **kwargs,
    ) -> OperatorType:
        """Return a functional MLX operator without boundary handling.

        The operator expects full data, including correctly initialized ghost
        cells. This is mainly useful for specialized callers.
        """
        operator_info = self.get_operator_info(grid, operator)
        operator_raw = operator_info.factory(grid, **kwargs)

        @self.compile_function
        def apply_op_mlx(
            arr: mx.array, out: mx.array | None = None, args: Any = None
        ) -> mx.array:
            if out is not None:
                msg = "MLX arrays are immutable; `out` is unsupported"
                raise RuntimeError(msg)

            if args is None:
                return operator_raw(arr)  # type: ignore

            return operator_raw(arr, args=args)  # type: ignore

        return apply_op_mlx

    @cached_method()
    def make_operator(
        self,
        grid: GridBase,
        operator: str | OperatorInfo,
        *,
        bcs: BoundariesBase,
        dtype: DTypeLike | None = None,
        **kwargs,
    ) -> OperatorType:
        """Return an MLX operator with boundary conditions.

        Generic ghost-cell handling is intentionally not implemented in this
        minimal backend. A future full implementation should use functional
        ghost-cell construction, e.g. concatenation, padding, or MLX
        slice-update operations.

        For now, custom MLX solvers should implement their own boundary logic.
        """
        msg = (
            "Generic boundary-condition handling is not implemented for the minimal "
            "MLX backend. Use an MLX-native custom solver or implement functional "
            "ghost-cell handling first."
        )
        raise NotImplementedError(msg)

    def make_pde_rhs(
        self, eq: PDEBase, state: TField
    ) -> Callable[[mx.array, Any], mx.array]:
        """Create a compiled MLX PDE right-hand side.

        This requires the PDE to implement ``make_evolution_rate`` using only
        operations available through this backend.
        """
        try:
            make_rhs = eq.make_evolution_rate
        except AttributeError as err:
            msg = (
                "The PDE does not implement `make_evolution_rate`, which is "
                "required by the MLX backend."
            )
            raise NotImplementedError(msg) from err

        rhs_native = make_rhs(state, backend=self)
        return self.compile_function(rhs_native)

    def make_stepper(self, solver: SolverBase, state: TField) -> StepperType:
        """Create an MLX stepper for a solver.

        A generic MLX solver collection is not implemented yet. Solvers wishing
        to support MLX should provide a backend-specific method, for example
        ``_make_stepper_mlx(state, dt)``.
        """
        msg = (
            "Generic MLX stepping is not implemented. Use a solver with a dedicated "
            "`_make_stepper_mlx` implementation."
        )
        raise NotImplementedError(msg)

    def make_expression_function(
        self,
        expression: ExpressionBase,
        *,
        single_arg: bool = False,
        user_funcs: dict[str, Callable] | None = None,
    ) -> Callable[..., NumberOrArray]:
        """Create a basic SymPy-generated MLX expression function.

        Only common elementary functions are mapped here. More complete
        expression support should use a dedicated MLX SymPy printer.
        """
        import sympy

        user_functions = expression.user_funcs.copy()
        if user_funcs is not None:
            user_functions.update(user_funcs)

        user_functions = {
            name: self.compile_function(func) for name, func in user_functions.items()
        }

        mlx_functions = {
            "sin": mx.sin,
            "cos": mx.cos,
            "tan": mx.tan,
            "sinh": mx.sinh,
            "cosh": mx.cosh,
            "tanh": mx.tanh,
            "exp": mx.exp,
            "log": mx.log,
            "sqrt": mx.sqrt,
            "Abs": mx.abs,
            "sign": mx.sign,
            "conjugate": mx.conjugate,
            "re": mx.real,
            "im": mx.imag,
        }

        variables = (expression.vars,) if single_arg else tuple(expression.vars)
        constants = tuple(expression.consts)

        func = sympy.lambdify(
            variables + constants,
            expression._sympy_expr,
            modules=[user_functions, mlx_functions],
        )

        if constants:
            constant_values = tuple(
                self.numpy_to_native(expression.consts[name]) for name in constants
            )

            compiled_func = self.compile_function(func)

            def result(*args):
                return compiled_func(*args, *constant_values)

        else:
            result = func

        return self.compile_function(result)
