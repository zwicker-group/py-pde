"""Defines how boundaries are set using the MLX backend.

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ...grids.boundaries.local import (
    BCBase,
    ConstBC1stOrderBase,
    ConstBC2ndOrderBase,
    CurvatureBC,
    DirichletBC,
    ExpressionBC,
    MixedBC,
    NeumannBC,
    _PeriodicBC,
)

if TYPE_CHECKING:
    import mlx.core as mx

    from .backend import MLXBackend
    from .typing import MLXVirtualPointEvaluator

_logger = logging.getLogger(__name__)
""":class:`logging.Logger`: Logger instance."""


def extract_one_coordinate(
    arr: mx.array, num_axes: int, axis: int, index: int, normal: bool = False
) -> mx.array:
    """Extract one boundary-aligned coordinate slice from an array.

    The returned slice is taken along the boundary axis ``axis`` at position ``index``.
    For vector/tensor data with normal components (``normal=True``), the normal
    component corresponding to ``axis`` is selected first.

    Args:
        arr: Full data array, including possible leading component axes.
        num_axes: Number of spatial axes of the grid (1, 2, or 3).
        axis: Spatial axis normal to the boundary.
        index: Index along ``axis`` to extract.
        normal: Whether the array contains a leading normal-component axis.

    Returns:
        The extracted lower-dimensional slice at the given coordinate.
    """
    if normal:
        if num_axes == 1:
            assert axis == 0
            return arr[..., 0, index]
        if num_axes == 2 and axis == 0:
            return arr[..., 0, index, :]
        if num_axes == 2 and axis == 1:
            return arr[..., 1, :, index]
        if num_axes == 3 and axis == 0:
            return arr[..., 0, index, :, :]
        if num_axes == 3 and axis == 1:
            return arr[..., 1, :, index, :]
        if num_axes == 3 and axis == 2:
            return arr[..., 2, :, :, index]
    else:
        if num_axes == 1:
            assert axis == 0
            return arr[..., index]
        if num_axes == 2 and axis == 0:
            return arr[..., index, :]
        if num_axes == 2 and axis == 1:
            return arr[..., :, index]
        if num_axes == 3 and axis == 0:
            return arr[..., index, :, :]
        if num_axes == 3 and axis == 1:
            return arr[..., :, index, :]
        if num_axes == 3 and axis == 2:
            return arr[..., :, :, index]

    raise NotImplementedError


def make_virtual_point_evaluator(
    bc: BCBase, backend: MLXBackend
) -> MLXVirtualPointEvaluator:
    """Return a function evaluating the value of a virtual point.

    Args:
        bc: Boundary condition defining the particular boundary side.
        backend: The MLX backend determining where constants are converted.

    Returns:
        A function taking the data array and an index marking the virtual
        point. The function returns the value determined by the boundary
        condition.
    """
    # if isinstance(bc, UserBCBase):
    #     return _make_user_virtual_point_evaluator(bc)

    if isinstance(bc, ExpressionBC):
        return _make_expression_virtual_point_evaluator(bc, backend)
    if isinstance(bc, ConstBC1stOrderBase):
        return _make_const1storder_virtual_point_evaluator(bc, backend)
    if isinstance(bc, ConstBC2ndOrderBase):
        return _make_const2ndorder_virtual_point_evaluator(bc, backend)

    msg = f"Cannot handle local boundary {bc.__class__}"
    raise NotImplementedError(msg)


def _make_expression_virtual_point_evaluator(
    bc: ExpressionBC,
    backend: MLXBackend,
) -> MLXVirtualPointEvaluator:
    """Return a function evaluating a virtual point using an expression BC."""
    dx = bc.grid.discretization[bc.axis]
    num_axes = bc.grid.num_axes
    axis = bc.axis

    # Index of the adjacent valid cell, excluding ghost cells.
    index = bc._get_value_cell_index(with_ghost_cells=False)

    # Boundary coordinates with shape (num_axes, *boundary_shape).
    bc_coords_np = np.moveaxis(
        bc.grid._boundary_coordinates(axis=axis, upper=bc.upper), -1, 0
    )
    bc_coords = [backend.numpy_to_native(bc_coords_np[i]) for i in range(num_axes)]

    # Warn only for symbolic expressions that require time.
    warn_if_time_not_set = not bc._is_func and bc._func_expression.depends_on("t")

    if bc._is_func:
        # A Python-level user callback may not be compatible with mx.compile.
        func = bc._make_function()
    else:
        # Requires MLX support in the expression backend.
        func = bc._func_expression.get_function(backend=backend, single_arg=False)

    def virtual_point(
        arr: mx.array,
        idx: tuple[int, ...],
        args: NamedTuple | None = None,
    ) -> mx.array:
        """Evaluate the virtual boundary point."""
        del idx

        val_field = extract_one_coordinate(
            arr, num_axes=num_axes, axis=axis, index=index, normal=False
        )

        if args is None or not hasattr(args, "t"):
            if warn_if_time_not_set:
                msg = (
                    "Require value for `t` for time-dependent BC. The value "
                    "must be passed explicitly as a NamedTuple via `args` "
                    "when calling a differential operator."
                )
                raise RuntimeError(msg)
            t = 0.0
        else:
            t = args.t

        return func(val_field, dx, *bc_coords, t)  # type: ignore[no-any-return]

    return virtual_point  # type: ignore[return-value]


def _get_virtual_point_data_1storder(
    bc: ConstBC1stOrderBase,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return data suitable for calculating first-order virtual points."""
    if bc.value_is_linked:
        raise NotImplementedError

    if isinstance(bc, _PeriodicBC):
        index = 0 if bc.upper else bc.grid.shape[bc.axis] - 1
        const = np.array(0.0)
        factor = np.array(-1.0 if bc.flip_sign else 1.0)

    elif isinstance(bc, DirichletBC):
        index = bc.grid.shape[bc.axis] - 1 if bc.upper else 0
        const = np.array(2.0 * bc.value)
        factor = np.full_like(const, -1.0)

    elif isinstance(bc, NeumannBC):
        index = bc.grid.shape[bc.axis] - 1 if bc.upper else 0
        dx = bc.grid.discretization[bc.axis]
        const = np.array(dx * bc.value)
        factor = np.ones_like(dx * bc.value)

    elif isinstance(bc, MixedBC):
        index = bc.grid.shape[bc.axis] - 1 if bc.upper else 0
        dx = bc.grid.discretization[bc.axis]

        with np.errstate(invalid="ignore"):
            const = np.asarray(2.0 * dx * bc.const / (2.0 + dx * bc.value))
            factor = np.asarray((2.0 - dx * bc.value) / (2.0 + dx * bc.value))

        # Correct locations with infinite factors.
        const[~np.isfinite(factor)] = 0.0
        factor[~np.isfinite(factor)] = -1.0
        const = np.array(const)
        factor = np.array(factor)

    else:
        msg = f"Unsupported BC {bc}"
        raise TypeError(msg)

    return const, factor, index


def _make_const1storder_virtual_point_evaluator(
    bc: ConstBC1stOrderBase,
    backend: MLXBackend,
) -> MLXVirtualPointEvaluator:
    """Create an evaluator for constant first-order boundary conditions."""
    num_axes = bc.grid.num_axes
    normal = bc.normal
    axis = bc.axis

    const, factor, index = _get_virtual_point_data_1storder(bc)
    const = backend.numpy_to_native(bc._match_data_shape(const))
    factor = backend.numpy_to_native(bc._match_data_shape(factor))

    def virtual_point(
        arr: mx.array,
        idx: tuple[int, ...],
        args: NamedTuple | None = None,
    ) -> mx.array:
        """Evaluate the virtual point."""
        del idx, args

        val_field = extract_one_coordinate(
            arr, num_axes=num_axes, axis=axis, index=index, normal=normal
        )
        return const + factor * val_field

    return virtual_point  # type: ignore[return-value]


def _get_virtual_point_data_2ndorder(
    bc: ConstBC2ndOrderBase,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, int]:
    """Return data suitable for calculating second-order virtual points."""
    if bc.value_is_linked:
        raise NotImplementedError

    if isinstance(bc, CurvatureBC):
        size = bc.grid.shape[bc.axis]
        dx = bc.grid.discretization[bc.axis]

        if size < 2:
            msg = "Need at least 2 support points to use curvature boundary condition"
            raise RuntimeError(msg)

        value = np.asarray(bc.value * dx**2)
        f1 = np.full_like(value, 2.0)
        f2 = np.full_like(value, -1.0)

        if bc.upper:
            i1, i2 = size - 1, size - 2
        else:
            i1, i2 = 0, 1

        return value, f1, i1, f2, i2

    msg = f"Unsupported BC {bc}"
    raise TypeError(msg)


def _make_const2ndorder_virtual_point_evaluator(
    bc: ConstBC2ndOrderBase,
    backend: MLXBackend,
) -> MLXVirtualPointEvaluator:
    """Create an evaluator for constant second-order boundary conditions."""
    num_axes = bc.grid.num_axes
    normal = bc.normal
    axis = bc.axis
    size = bc.grid.shape[bc.axis]

    if size < 2:
        msg = f"Need two support points along axis {bc.axis} to apply conditions"
        raise ValueError(msg)

    value, f1, i1, f2, i2 = _get_virtual_point_data_2ndorder(bc)
    value = backend.numpy_to_native(bc._match_data_shape(value))
    f1 = backend.numpy_to_native(bc._match_data_shape(f1))
    f2 = backend.numpy_to_native(bc._match_data_shape(f2))

    def virtual_point(
        arr: mx.array,
        idx: tuple[int, ...],
        args: NamedTuple | None = None,
    ) -> mx.array:
        """Evaluate the virtual point."""
        del idx, args

        val1 = extract_one_coordinate(
            arr,
            num_axes,
            axis=axis,
            index=i1,
            normal=normal,
        )
        val2 = extract_one_coordinate(
            arr,
            num_axes,
            axis=axis,
            index=i2,
            normal=normal,
        )

        return value + f1 * val1 + f2 * val2

    return virtual_point  # type: ignore[return-value]
