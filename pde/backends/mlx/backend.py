"""Defines the experimental MLX backend.

The backend is intended for Apple Silicon. Like JAX, MLX code should be
functional: operators take MLX arrays and return newly allocated MLX arrays.

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

import numbers
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, NamedTuple, Self

import mlx.core as mx
import numpy as np

from ...fields import VectorField
from ...grids.boundaries.axes import BoundariesList, BoundariesSetter
from ...tools.cache import cached_method, cached_property
from ..base import BackendBase
from .utils import MLX_FUNCTIONS, supports_dtype

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Generator

    from numpy.typing import DTypeLike

    from ...fields import DataFieldBase
    from ...grids import GridBase
    from ...grids.boundaries.axes import BoundariesBase
    from ...grids.boundaries.local import BCBase
    from ...pdes import PDEBase
    from ...solvers import SolverBase
    from ...tools.config import ConfigLike
    from ...tools.expressions import ExpressionBase, TensorExpression
    from ...tools.typing import (
        NumberOrArray,
        NumericArray,
        OperatorInfo,
        OperatorType,
        StepperType,
        TField,
        TFunc,
    )
    from .typing import MLXDataSetter, MLXGhostCellSetter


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
        self._noise_states: ContextVar[list[list[mx.array]] | None] = ContextVar(
            "mlx_noise_states", default=None
        )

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

    @cached_property()
    def _dtype_map(self) -> dict[DTypeLike, mx.Dtype]:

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
            np.dtype(np.complex64): mx.complex64,
        }

        # treat dtypes that might require downcasting
        if supports_dtype("float64"):
            dtype_map[np.dtype(np.float64)] = mx.float64
        elif self._config_parameter("dtype_downcasting"):
            dtype_map[np.dtype(np.float64)] = mx.float32
        if supports_dtype("complex128"):
            dtype_map[np.dtype(np.complex128)] = mx.complex128  # type: ignore
        elif self._config_parameter("dtype_downcasting"):
            dtype_map[np.dtype(np.complex128)] = mx.complex64
        return dtype_map

    def get_mlx_dtype(self, dtype: DTypeLike) -> mx.Dtype:
        """Map a NumPy dtype to a corresponding MLX dtype.

        This mapping is intentionally conservative. MLX is generally most
        efficient using float32 or complex64 on Apple Silicon.
        """
        dtype = np.dtype(dtype)

        try:
            return self._dtype_map[dtype]  # type: ignore
        except KeyError as err:
            msg = f"Unsupported MLX dtype {dtype}"
            raise TypeError(msg) from err

    def numpy_to_native(self, value: Any) -> Any:
        """Convert Python/NumPy data to an MLX array."""
        if isinstance(value, mx.array):
            return value

        if isinstance(value, numbers.Number):
            value = np.asarray(value)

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

    @staticmethod
    def _slice_update(
        data: mx.array,
        value: mx.array,
        *,
        starts: tuple[int, ...],
        inserted_axes: tuple[int, ...] = (),
    ) -> mx.array:
        """Functionally replace a contiguous slice of an MLX array.

        Args:
            data:
                Original full array.
            value:
                Replacement data. It may have fewer dimensions than `data`
                if indices select scalar positions along some dimensions.
            starts:
                Start index of the replacement along every axis of `data`.
            inserted_axes:
                Axes that were indexed by an integer in the original
                expression. Singleton dimensions are inserted in `value`
                along these axes before calling :func:`mlx.core.slice_update`.

        Returns:
            The updated array. The input ``data`` is not modified.
        """
        for axis in sorted(inserted_axes):
            value = mx.expand_dims(value, axis=axis)

        return mx.slice_update(
            data, value, start_indices=mx.array(starts), axes=list(range(data.ndim))
        )

    def _make_local_ghost_cell_setter(self, bc: BCBase) -> MLXGhostCellSetter:
        """Create a functional setter for one local ghost-cell boundary.

        The returned function takes a full data array, including ghost cells,
        and returns a new full array with the ghost cells for one boundary
        condition replaced.

        Args:
            bc:
                Boundary condition defining one side of one spatial axis.

        Returns:
            A function with signature ``(data_full, args=None) -> data_full``.
        """
        from ._boundaries import make_virtual_point_evaluator

        normal = bc.normal
        axis = bc.axis
        rank = bc.rank
        num_axes = bc.grid.num_axes

        # Index of the virtual point in the full data array.
        vp_idx = bc.grid.shape[axis] + 1 if bc.upper else 0

        # Index of the adjacent valid point, excluding ghost cells.
        np_idx = bc._get_value_cell_index(with_ghost_cells=False)

        # Functional evaluator returning the value of the ghost-cell slice.
        vp_value = make_virtual_point_evaluator(bc, backend=self)

        data_full_shape = (bc.grid.dim,) * rank + bc.grid._shape_full

        if normal:
            value_shape = (bc.grid.dim,) * max(rank - 1, 0) + tuple(
                bc.grid.shape[i] for i in range(num_axes) if i != axis
            )
        else:
            value_shape = (bc.grid.dim,) * rank + tuple(
                bc.grid.shape[i] for i in range(num_axes) if i != axis
            )

        def ghost_cell_setter(
            data_full: mx.array, args: NamedTuple | None = None
        ) -> mx.array:
            """Set ghost cells for one local boundary condition."""
            assert data_full.shape == data_full_shape

            # Extract valid data from full data. The virtual-point evaluator
            # expects coordinates without ghost cells.
            valid_slices = (Ellipsis,) + (slice(1, -1),) * num_axes
            data_valid = data_full[valid_slices]

            # Construct the index passed to the virtual-point evaluator.
            index: list[slice | int] = [slice(None)] * num_axes
            index[axis] = np_idx

            value = vp_value(data_valid, tuple(index), args=args)
            assert value.shape == value_shape

            ndim = data_full.ndim
            spatial_start = ndim - num_axes
            spatial_axis = spatial_start + axis

            # Begin with the first valid point in each spatial direction.
            starts = [0] * ndim
            for ax in range(spatial_start, ndim):
                starts[ax] = 1

            # The selected ghost-cell spatial coordinate.
            starts[spatial_axis] = vp_idx

            if normal:
                # The normal component is the component axis immediately
                # before the spatial axes.
                component_axis = spatial_start - 1
                starts[component_axis] = axis

                return self._slice_update(
                    data_full,
                    value,
                    starts=tuple(starts),
                    inserted_axes=(component_axis, spatial_axis),
                )

            return self._slice_update(
                data_full, value, starts=tuple(starts), inserted_axes=(spatial_axis,)
            )

        return ghost_cell_setter

    def make_valid_data_setter(self, grid: GridBase, rank: int) -> MLXDataSetter:  # type: ignore
        """Create a functional setter inserting valid data into full data.

        The returned function allocates a new full array, inserts valid data
        into its interior, and leaves ghost cells initialized to zero. Ghost
        cells are subsequently set by :meth:`make_ghost_cell_setter`.

        Args:
            grid:
                Grid defining the data shape.
            rank:
                Tensor rank of the represented data field.

        Returns:
            A function converting valid data into full data with ghost cells.
        """
        num_axes = grid.num_axes
        shape_in_valid = (grid.dim,) * rank + grid.shape
        shape_in_full = (grid.dim,) * rank + grid._shape_full
        starts = mx.array((0,) * rank + (1,) * num_axes)

        @self.compile_function
        def set_valid(data_valid: mx.array, args: NamedTuple | None = None) -> mx.array:
            """Insert valid data into a newly allocated full array."""
            assert data_valid.shape == shape_in_valid

            # Use zeros rather than empty values. This ensures deterministic
            # corner ghost cells until boundary conditions overwrite them.
            data_full = mx.zeros(shape_in_full, dtype=data_valid.dtype)

            return mx.slice_update(
                data_full,
                data_valid,
                start_indices=starts,
                axes=list(range(data_full.ndim)),
            )

        return set_valid

    def make_ghost_cell_setter(self, bcs: BoundariesBase) -> MLXGhostCellSetter:  # type: ignore
        """Create a functional setter for all ghost cells.

        Args:
            bcs:
                Boundary conditions defined on all grid axes.

        Returns:
            A function taking full data and returning full data with all
            boundary ghost cells updated.
        """
        if isinstance(bcs, BoundariesList):
            grid = bcs.grid
            shape_in_full = (grid.dim,) * bcs.rank + grid._shape_full

            ghost_cell_setters = [
                self._make_local_ghost_cell_setter(bc_local)
                for bc_axis in bcs
                for bc_local in bc_axis
            ]

            def set_ghost_cells(
                data_full: mx.array,
                args: NamedTuple | None = None,
            ) -> mx.array:
                """Set all ghost cells according to the boundary conditions."""
                assert data_full.shape == shape_in_full

                result = data_full
                for setter in ghost_cell_setters:
                    result = setter(result, args=args)

                return result

            return set_ghost_cells

        if isinstance(bcs, BoundariesSetter):
            # Custom boundary setters must themselves be MLX-compatible and
            # functional: `(data_full, args=None) -> new_data_full`.
            return self.compile_function(bcs._setter)  # type: ignore

        msg = f"Cannot create MLX ghost-cell setter for {type(bcs).__name__}"
        raise NotImplementedError(msg)

    def make_full_data_setter(self, bcs: BoundariesBase) -> MLXDataSetter:  # type: ignore
        """Create a functional valid-data and boundary-condition setter.

        Args:
            bcs:
                Boundary conditions used to set all ghost cells.

        Returns:
            A function taking valid data and returning full data with valid
            cells and ghost cells initialized according to ``bcs``.
        """
        set_valid = self.make_valid_data_setter(
            bcs.grid,
            bcs.rank,
        )
        set_bcs = self.make_ghost_cell_setter(bcs)

        @self.compile_function
        def set_valid_and_bcs(
            data_valid: mx.array,
            args: NamedTuple | None = None,
        ) -> mx.array:
            """Create full data and apply all boundary conditions."""
            data_full = set_valid(data_valid)
            return set_bcs(data_full, args=args)

        return set_valid_and_bcs

    def make_operator_no_bc(
        self,
        grid: GridBase,
        operator: str | OperatorInfo,
        *,
        dtype: DTypeLike | None = None,
        **kwargs,
    ) -> OperatorType:
        """Return a compiled MLX operator without boundary-condition handling.

        The returned operator expects *full* data including ghost cells. It
        returns an array containing only the valid data points. The caller is
        responsible for ensuring that ghost cells have been initialized
        correctly.

        Args:
            grid:
                Grid for which the operator is constructed.
            operator:
                Name or metadata of the requested operator.
            dtype:
                Requested data type. The current MLX operator factories infer
                the actual dtype from their array input, so this argument is
                checked for compatibility but otherwise not used directly.
            **kwargs:
                Additional arguments forwarded to the operator factory.

        Returns:
            A function with signature::

                operator(arr, out=None, args=None) -> mlx.core.array

            ``out`` is unsupported because MLX arrays are immutable.

        Notes:
            The raw operator must have the functional signature

            ``operator_raw(arr_full[, args]) -> result``.
        """

        operator_info = self.get_operator_info(grid, operator)

        # Validate the dtype early. MLX operators infer the dtype from `arr`,
        # but doing this here provides a clear error for unsupported dtypes.
        if dtype is not None:
            self.get_mlx_dtype(dtype)

        operator_raw = operator_info.factory(grid, **kwargs)

        @self.compile_function
        def apply_op_mlx(
            arr: mx.array,
            out: mx.array | None = None,
            args: NamedTuple | None = None,
        ) -> mx.array:
            """Apply an operator to full data without setting ghost cells."""
            if out is not None:
                msg = "`mlx` arrays are immutable and cannot use `out`"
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
        """Return a compiled MLX operator with boundary conditions.

        The returned function receives valid data without ghost cells,
        constructs a full MLX array, applies the specified boundary conditions
        functionally, and finally applies the requested raw operator.

        Args:
            grid:
                Grid for which the operator is constructed.
            operator:
                Name or metadata of the requested operator.
            bcs:
                Boundary conditions applied before evaluating the operator.
            dtype:
                Requested data type. The actual type is inferred from the MLX
                input array; this argument is checked for compatibility.
            **kwargs:
                Additional arguments forwarded to the operator factory.

        Returns:
            A function with signature::

                operator(arr, out=None, args=None) -> mlx.core.array

            ``arr`` contains valid data only. ``args`` can provide dynamic
            boundary-condition parameters, for example a time ``t``.
            ``out`` is unsupported because MLX arrays are immutable.

        Notes:
            The raw operator must have the functional signature

            ``operator_raw(arr_full[, args]) -> result``.
        """

        operator_info = self.get_operator_info(grid, operator)

        if dtype is not None:
            self.get_mlx_dtype(dtype)

        operator_raw = operator_info.factory(grid, **kwargs)
        set_valid_and_bcs = self.make_full_data_setter(bcs=bcs)

        @self.compile_function
        def apply_op_mlx(
            arr: mx.array,
            out: mx.array | None = None,
            args: NamedTuple | None = None,
        ) -> mx.array:
            """Set boundary conditions functionally and apply the operator."""
            if out is not None:
                msg = "`mlx` arrays are immutable and cannot use `out`"
                raise RuntimeError(msg)

            arr_full = set_valid_and_bcs(arr, args=args)
            return operator_raw(arr_full)  # type: ignore

        return apply_op_mlx

    def make_inner_prod_operator(
        self,
        field: DataFieldBase,
        *,
        conjugate: bool = True,
    ) -> Callable[[mx.array, mx.array, mx.array | None], mx.array]:
        """Return an MLX operator calculating the inner product of fields.

        This supports products between vectors as well as between vectors and
        rank-two tensors.

        Args:
            field:
                Field for which the inner product is defined.
            conjugate:
                Whether to apply complex conjugation to the second operand.

        Returns:
            A function taking two MLX arrays. The optional ``out`` argument is
            unsupported because MLX arrays are immutable.
        """
        num_axes = field.grid.num_axes

        def dot(
            a: mx.array,
            b: mx.array,
            out: mx.array | None = None,
        ) -> mx.array:
            """Calculate the MLX inner product."""
            rank_a = a.ndim - num_axes
            rank_b = b.ndim - num_axes

            if rank_a < 1 or rank_b < 1:
                msg = "Fields in dot product must have rank >= 1"
                raise TypeError(msg)

            if a.shape[rank_a:] != b.shape[rank_b:]:
                msg = "Shapes of fields are not compatible for dot product"
                raise ValueError(msg)

            if out is not None:
                msg = "MLX implementation of inner product does not allow `out`"
                raise TypeError(msg)

            if conjugate:
                b = mx.conjugate(b)

            if rank_a == 1 and rank_b == 1:
                # Vector · vector -> scalar field
                return mx.einsum("i...,i...->...", a, b)

            if rank_a == 2 and rank_b == 1:
                # Tensor · vector -> vector field
                return mx.einsum("ij...,j...->i...", a, b)

            if rank_a == 1 and rank_b == 2:
                # Vector · tensor -> vector field
                return mx.einsum("i...,ij...->j...", a, b)

            if rank_a == 2 and rank_b == 2:
                # Tensor · tensor -> tensor field
                return mx.einsum("ij...,jk...->ik...", a, b)

            msg = f"Unsupported shapes ({a.shape}, {b.shape})"
            raise TypeError(msg)

        return dot

    def make_outer_prod_operator(
        self,
        field: DataFieldBase,
    ) -> Callable[[mx.array, mx.array, mx.array | None], mx.array]:
        """Return an MLX operator calculating the outer product of two fields.

        Args:
            field:
                Field for which the outer product is defined.

        Returns:
            A function taking two vector-field arrays. The optional ``out``
            argument is unsupported because MLX arrays are immutable.
        """
        if not isinstance(field, VectorField):
            msg = "Can only define outer product between vector fields"
            raise TypeError(msg)

        def outer(
            a: mx.array,
            b: mx.array,
            out: mx.array | None = None,
        ) -> mx.array:
            """Calculate the outer product using MLX."""
            if out is not None:
                msg = "MLX implementation of outer product does not allow `out`"
                raise TypeError(msg)

            return mx.einsum("i...,j...->ij...", a, b)

        return outer

    def make_expression_function(
        self,
        expression: ExpressionBase,
        *,
        single_arg: bool = False,
        user_funcs: dict[str, Callable] | None = None,
    ) -> Callable[..., NumberOrArray]:
        """Return a function evaluating a symbolic expression with MLX.

        This implementation supports common elementwise mathematical functions.
        Additional user functions need to accept and return MLX arrays.

        Args:
            expression:
                Symbolic expression to convert.
            single_arg:
                Whether variables are passed as one tuple/array argument.
            user_funcs:
                Additional functions usable by the symbolic expression.

        Returns:
            A compiled MLX-compatible expression function.
        """
        import sympy

        if isinstance(expression._sympy_expr, sympy.Array):
            return self._make_expression_array(
                expression,  # type: ignore
                single_arg=single_arg,
                user_funcs=user_funcs,
            )

        # Collect user functions, with explicitly supplied functions taking
        # precedence over functions stored on the expression.
        user_functions = expression.user_funcs.copy()
        if user_funcs is not None:
            user_functions.update(user_funcs)

        user_functions = {
            name: self.compile_function(func) for name, func in user_functions.items()
        }

        variables = (expression.vars,) if single_arg else tuple(expression.vars)
        constants = tuple(expression.consts)

        self._logger.info("Parse SymPy expression `%s` for MLX", expression._sympy_expr)

        # The supplied dictionaries ensure SymPy emits calls such as
        # `sin(x)` that resolve to the MLX functions above.
        func = sympy.lambdify(
            variables + constants,
            expression._sympy_expr,
            modules=[user_functions, MLX_FUNCTIONS],
        )

        if constants:
            const_values = tuple(
                self.numpy_to_native(expression.consts[name]) for name in constants
            )

            compiled_func = self.compile_function(func)

            def result(*args):
                return compiled_func(*args, *const_values)

        else:
            result = func

        return self.compile_function(result)

    def _make_expression_array(
        self,
        expression: TensorExpression,
        *,
        single_arg: bool = True,
        user_funcs: dict[str, Callable] | None = None,
    ) -> Callable[[mx.array | tuple[mx.array, ...]], mx.array]:
        """Create a compiled MLX function evaluating a tensor expression.

        Args:
            expression:
                Tensor-valued symbolic expression.
            single_arg:
                Whether all variables are supplied in one argument or as separate
                positional arguments.
            user_funcs:
                Additional functions usable by the symbolic expression.

        Returns:
            A function evaluating the tensor expression using MLX arrays.

        Notes:
            Each scalar component of the SymPy array is compiled separately.
            The final tensor is assembled functionally using :func:`mlx.core.stack`.
        """
        import sympy

        sympy_array = expression._sympy_expr

        if not isinstance(sympy_array, sympy.Array):
            msg = "Expression must be a SymPy array"
            raise TypeError(msg)

        shape = tuple(int(n) for n in sympy_array.shape)
        rank = len(shape)

        if rank > 2:
            msg = "MLX tensor expression arrays are only implemented for rank <= 2"
            raise NotImplementedError(msg)

        # Compile each scalar SymPy component directly. Do not use
        # `expression[index]`, since this can retain the complete tensor
        # expression instead of extracting a scalar symbolic expression.
        funcs = np.empty(shape, dtype=object)
        for index in np.ndindex(*shape):
            funcs[index] = self.make_expression_function(
                expression[index], single_arg=True, user_funcs=user_funcs
            )

        def expression_array(
            args: mx.array | tuple[mx.array, ...] = (),
        ) -> mx.array:
            """Evaluate all components and assemble the tensor expression."""
            if rank == 0:
                return mx.asarray(funcs[()](args))  # type: ignore

            # cast all entries of the expression into the same shape
            values = [mx.asarray(funcs[index](args)) for index in np.ndindex(*shape)]  # type: ignore
            if isinstance(args, tuple):
                input_shapes = [getattr(arg, "shape", ()) for arg in args]
            else:
                input_shapes = [args.shape[1:]]
            broadcast_shape = np.broadcast_shapes(
                *input_shapes, *(value.shape for value in values)
            )
            values = [mx.broadcast_to(value, broadcast_shape) for value in values]

            if rank == 1:
                return mx.stack(values, axis=0)

            # rank == 2
            rows = []
            for i in range(shape[0]):
                start = i * shape[1]
                row = values[start : start + shape[1]]
                rows.append(mx.stack(row, axis=0))

            return mx.stack(rows, axis=0)

        if single_arg:
            result = expression_array
        else:

            def result(*args: mx.array) -> mx.array:  # type: ignore
                return expression_array(args)

        return self.compile_function(result)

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

    @contextmanager
    def _capture_noise_states(self) -> Generator[list[list[mx.array]], None, None]:
        """Collect mutable random-key states for MLX compilation.

        Noise generators created by :meth:`make_gaussian_noise` keep their random
        keys in mutable lists. MLX compilation must be told about these lists;
        otherwise, a compiled function can reuse the same random realization on
        every call. This context records generators created inside it so their
        states can be passed to :meth:`_compile_function_with_noise`.

        Nested captures propagate their collected states to the enclosing capture.
        This lets an outer compiled function preserve the states of noise generators
        used by compiled functions it calls.

        Yields:
            A list of mutable random-key states collected in this context.

        Example:
            .. code-block:: python

                import numpy as np
                from pde import ScalarField, UnitGrid, get_backend

                backend = get_backend("mlx")
                field = ScalarField(UnitGrid([10]))
                with backend._capture_noise_states() as outer_states:
                    with backend._capture_noise_states() as inner_states:
                        noise = backend.make_gaussian_noise(
                            field, rng=np.random.default_rng(42)
                        )
                    inner = backend._compile_function_with_noise(noise, inner_states)

                    def sample():
                        return inner()


                sample = backend._compile_function_with_noise(sample, outer_states)
                first = backend.native_to_numpy(sample())
                second = backend.native_to_numpy(sample())
        """
        noise_states: list[list[mx.array]] = []
        parent_states = self._noise_states.get()
        token = self._noise_states.set(noise_states)
        try:
            yield noise_states
        finally:
            self._noise_states.reset(token)
            if parent_states is not None:
                parent_states.extend(noise_states)

    def _compile_function_with_noise(
        self, func: TFunc, noise_states: list[list[mx.array]]
    ) -> TFunc:
        """Compile a function while preserving its noise generators' mutable state.

        MLX traces compiled functions and does not automatically track mutations to
        random-key lists held in Python closures. Passing those lists as both inputs
        and outputs of compilation makes each call use and update the current keys,
        rather than repeatedly using the keys captured during tracing.

        Args:
            func: Function using noise generators created within
                :meth:`_capture_noise_states`.
            noise_states: The list yielded by that context, containing the mutable
                random-key states of all generators used by `func`.

        Returns:
            The compiled function, or `func` if compilation is disabled. Each call
            advances the captured generators' states. The states must also be
            captured by any outer MLX compilation of the returned function.

        Example:
            .. code-block:: python

                import numpy as np
                from pde import ScalarField, UnitGrid, get_backend

                backend = get_backend("mlx")
                field = ScalarField(UnitGrid([10]))
                with backend._capture_noise_states() as states:
                    noise = backend.make_gaussian_noise(
                        field, rng=np.random.default_rng(42)
                    )

                    def sample():
                        return noise()


                sample = backend._compile_function_with_noise(sample, states)
                first = backend.native_to_numpy(sample())
                second = backend.native_to_numpy(sample())
        """
        return self.compile_function(func, inputs=noise_states, outputs=noise_states)

    def make_gaussian_noise(
        self, field: TField, *, rng: np.random.Generator
    ) -> Callable[[], mx.array]:
        """Create a function generating Gaussian white noise using MLX.

        Args:
            field:
                Example field determining the shape and dtype of the generated
                noise.
            rng:
                NumPy random generator used to initialize the MLX random key.

        Returns:
            A callable returning a new MLX array containing Gaussian noise on each
            invocation.

        Notes:
            Each generator owns a mutable random-key state. To compile a function
            using it, create the generator within :meth:`_capture_noise_states`
            and pass the collected states to :meth:`_compile_function_with_noise`.
            Otherwise, compilation can reuse the same noise realization on every call.
        """
        import mlx.core as mx

        data_shape = field.data.shape
        dtype = self.get_mlx_dtype(field.dtype)

        # Draw the initial seed using the py-pde/NumPy RNG. This gives a
        # reproducible relation between the external RNG and the MLX generator.
        seed = int(rng.integers(0, np.iinfo(np.uint32).max, endpoint=True))
        key_state = [mx.random.key(seed)]
        noise_states = self._noise_states.get()
        if noise_states is not None:
            noise_states.append(key_state)

        @self.compile_function
        def gaussian_noise_impl(key: mx.array) -> mx.array:
            """Generate one Gaussian-noise realization from an MLX random key."""
            return mx.random.normal(shape=data_shape, dtype=dtype, key=key)

        def gaussian_noise() -> mx.array:
            """Return a new Gaussian-noise realization."""
            key_state[0], noise_key = mx.random.split(key_state[0])
            return gaussian_noise_impl(noise_key)

        return gaussian_noise

    def make_stepper(self, solver: SolverBase, state: TField) -> StepperType:
        """Create a field-based stepping function for a given solver.

        Args:
            solver (:class:`~pde.solvers.base.SolverBase`):
                The solver instance, which determines how the stepper is constructed
            state (:class:`~pde.fields.base.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted

        Returns:
            Function that can be called to advance the `state` from time `t_start` to
            time `t_end`. The function call signature is `(state: numpy.ndarray,
            t_start: float, t_end: float)`
        """
        from ._solvers import make_inner_stepper

        assert solver.backend == self

        # create the backend-level stepping function
        inner_stepper = make_inner_stepper(solver, state)

        def stepper(state: TField, t_start: float, t_end: float) -> float:
            """Advance `state` by executing the backend-level stepping function."""
            # push state data to native backend
            state_tensor: mx.array = solver.backend.numpy_to_native(state.data)
            # execute the backend-level stepping function
            state_tensor, t_last = inner_stepper(state_tensor, t_start, t_end)
            # retrieve data from native backend
            state.data[:] = solver.backend.native_to_numpy(state_tensor)
            return t_last

        return stepper  # type: ignore
