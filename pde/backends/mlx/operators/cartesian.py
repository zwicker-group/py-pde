"""Implement differential operators on Cartesian grids using MLX.

.. autosummary::
   :nosignatures:

   make_laplace
   make_gradient
   make_divergence
   make_vector_gradient
   make_vector_laplace
   make_tensor_divergence

The operators in this module expect full arrays including one ghost-cell layer
on every side. They return values on the valid grid points only.

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import mlx.core as mx

from ....grids.cartesian import CartesianGrid
from ..backend import MLXBackend

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..typing import MLXOperatorImplType


def _center_slices(dim: int) -> tuple[slice, ...]:
    """Return slices selecting valid points in a full ghost-cell array."""
    return (slice(1, -1),) * dim


def _neighbor_slices(
    dim: int,
    axis: int,
    offset: Literal[-1, 1],
) -> tuple[slice, ...]:
    """Return slices selecting a neighbor of each valid grid point.

    Args:
        dim: Number of spatial dimensions.
        axis: Axis along which the neighbor is selected.
        offset: ``-1`` for the lower neighbor and ``1`` for the upper neighbor.
    """
    slices = [slice(1, -1)] * dim

    if offset == -1:
        slices[axis] = slice(None, -2)
    else:
        slices[axis] = slice(2, None)

    return tuple(slices)


def _make_laplace_mlx(grid: CartesianGrid) -> MLXOperatorImplType:
    """Make an MLX Laplace operator on a Cartesian grid."""
    dim = grid.dim
    scales = tuple(float(dx) ** -2 for dx in grid.discretization)
    center = _center_slices(dim)

    def laplace(arr: mx.array) -> mx.array:
        """Apply the Laplace operator to full data including ghost cells."""
        result = 0.0 * arr[center]

        for axis, scale in enumerate(scales):
            lower = arr[_neighbor_slices(dim, axis, -1)]
            upper = arr[_neighbor_slices(dim, axis, 1)]
            result = result + scale * (lower + upper - 2.0 * arr[center])

        return result

    return laplace


@MLXBackend.register_operator(CartesianGrid, "laplace", rank_in=0, rank_out=0)
def make_laplace(grid: CartesianGrid, **kwargs) -> MLXOperatorImplType:
    """Make a Laplace operator on a Cartesian grid.

    Args:
        grid: The grid for which the operator is created.
        **kwargs: Additional unused operator arguments.

    Returns:
        A function taking full scalar data, including ghost cells, and
        returning the Laplacian on the valid grid points.
    """
    del kwargs

    if grid.dim not in {1, 2, 3}:
        msg = f"MLX Laplace operator not implemented for {grid.dim:d} dimensions"
        raise NotImplementedError(msg)

    return _make_laplace_mlx(grid)


def _make_gradient_mlx(
    grid: CartesianGrid, method: Literal["central", "forward", "backward"] = "central"
) -> MLXOperatorImplType:
    """Make an MLX gradient operator on a Cartesian grid."""
    dim = grid.dim

    if method == "central":
        scales = tuple(0.5 / float(dx) for dx in grid.discretization)
    elif method in {"forward", "backward"}:
        scales = tuple(1.0 / float(dx) for dx in grid.discretization)
    else:
        msg = f"Unknown derivative type `{method}`"
        raise ValueError(msg)

    center = _center_slices(dim)

    def gradient(arr: mx.array) -> mx.array:
        """Apply the gradient operator to full data including ghost cells."""
        components = []

        for axis, scale in enumerate(scales):
            lower = arr[_neighbor_slices(dim, axis, -1)]
            upper = arr[_neighbor_slices(dim, axis, 1)]
            value = arr[center]

            if method == "central":
                grad = (upper - lower) * scale
            elif method == "forward":
                grad = (upper - value) * scale
            else:  # method == "backward"
                grad = (value - lower) * scale

            components.append(grad)

        return mx.stack(components, axis=0)

    return gradient


@MLXBackend.register_operator(CartesianGrid, "gradient", rank_in=0, rank_out=1)
def make_gradient(
    grid: CartesianGrid,
    *,
    method: Literal["central", "forward", "backward"] = "central",
) -> MLXOperatorImplType:
    """Make a gradient operator on a Cartesian grid.

    Args:
        grid: The grid for which the operator is created.
        method: Difference scheme: ``"central"``, ``"forward"``, or
            ``"backward"``.

    Returns:
        A function taking full scalar data, including ghost cells, and
        returning vector data on the valid grid points.
    """
    if grid.dim not in {1, 2, 3}:
        msg = f"MLX gradient operator not implemented for dimension {grid.dim}"
        raise NotImplementedError(msg)

    return _make_gradient_mlx(grid, method=method)


def _make_gradient_squared_mlx(
    grid: CartesianGrid, central: bool = True
) -> MLXOperatorImplType:
    """Make an MLX squared-gradient operator on a Cartesian grid."""
    dim = grid.dim
    center = _center_slices(dim)

    if central:
        scales = tuple(0.25 / float(dx) ** 2 for dx in grid.discretization)
    else:
        scales = tuple(0.5 / float(dx) ** 2 for dx in grid.discretization)

    def gradient_squared(arr: mx.array) -> mx.array:
        """Apply the squared-gradient operator to full data."""
        result = 0.0 * arr[center]
        value = arr[center]

        for axis, scale in enumerate(scales):
            lower = arr[_neighbor_slices(dim, axis, -1)]
            upper = arr[_neighbor_slices(dim, axis, 1)]

            if central:
                result = result + (upper - lower) ** 2 * scale
            else:
                result = result + ((upper - value) ** 2 + (value - lower) ** 2) * scale

        return result

    return gradient_squared


@MLXBackend.register_operator(CartesianGrid, "gradient_squared", rank_in=0, rank_out=0)
def make_gradient_squared(
    grid: CartesianGrid, *, central: bool = True
) -> MLXOperatorImplType:
    """Make a squared-gradient operator on a Cartesian grid.

    Args:
        grid: The grid for which the operator is created.
        central: Whether to use central differences. If false, the result is
            the mean of squared forward and backward derivatives.

    Returns:
        A function taking full scalar data, including ghost cells, and
        returning scalar data on the valid grid points.
    """
    if grid.dim not in {1, 2, 3}:
        msg = (
            f"MLX squared-gradient operator is not implemented for dimension {grid.dim}"
        )
        raise NotImplementedError(msg)

    return _make_gradient_squared_mlx(grid, central=central)


def _make_divergence_mlx(
    grid: CartesianGrid,
    *,
    method: Literal["central", "forward", "backward"] = "central",
) -> MLXOperatorImplType:
    """Make an MLX divergence operator on a Cartesian grid."""
    dim = grid.dim

    if method == "central":
        scales = tuple(0.5 / float(dx) for dx in grid.discretization)
    elif method in {"forward", "backward"}:
        scales = tuple(1.0 / float(dx) for dx in grid.discretization)
    else:
        msg = f"Unknown derivative type `{method}`"
        raise ValueError(msg)

    center = _center_slices(dim)

    def divergence(arr: mx.array) -> mx.array:
        """Apply the divergence operator to full vector data."""
        result = 0.0 * arr[(0, *center)]

        for axis, scale in enumerate(scales):
            component = arr[axis]
            lower = component[_neighbor_slices(dim, axis, -1)]
            upper = component[_neighbor_slices(dim, axis, 1)]
            value = component[center]

            if method == "central":
                derivative = (upper - lower) * scale
            elif method == "forward":
                derivative = (upper - value) * scale
            else:  # method == "backward"
                derivative = (value - lower) * scale

            result = result + derivative

        return result

    return divergence


@MLXBackend.register_operator(CartesianGrid, "divergence", rank_in=1, rank_out=0)
def make_divergence(
    grid: CartesianGrid,
    *,
    method: Literal["central", "forward", "backward"] = "central",
) -> MLXOperatorImplType:
    """Make a divergence operator on a Cartesian grid.

    Args:
        grid: The grid for which the operator is created.
        method: Difference scheme: ``"central"``, ``"forward"``, or
            ``"backward"``.

    Returns:
        A function taking full vector data, including ghost cells, and
        returning scalar data on the valid grid points.
    """
    if grid.dim not in {1, 2, 3}:
        msg = f"MLX divergence operator not implemented for dimension {grid.dim}"
        raise NotImplementedError(msg)

    return _make_divergence_mlx(grid, method=method)


def _vectorize_operator(
    make_operator: Callable, grid: CartesianGrid, **kwargs
) -> MLXOperatorImplType:
    """Apply a scalar operator independently to vector components.

    Args:
        make_operator: Factory creating a scalar operator.
        grid: The grid for which the operator is created.
        **kwargs: Arguments forwarded to ``make_operator``.

    Returns:
        A function applying the scalar operator to every vector component.
    """
    dim = grid.dim
    operator = make_operator(grid, **kwargs)

    def vectorized_operator(arr: mx.array) -> mx.array:
        """Apply the operator independently to all vector components."""
        return mx.stack([operator(arr[i]) for i in range(dim)], axis=0)

    return vectorized_operator


@MLXBackend.register_operator(CartesianGrid, "vector_gradient", rank_in=1, rank_out=2)
def make_vector_gradient(
    grid: CartesianGrid,
    *,
    method: Literal["central", "forward", "backward"] = "central",
) -> MLXOperatorImplType:
    """Make a vector-gradient operator on a Cartesian grid.

    Args:
        grid: The grid for which the operator is created.
        method: Difference scheme: ``"central"``, ``"forward"``, or
            ``"backward"``.

    Returns:
        A function taking full vector data and returning tensor-rank-two data
        on the valid grid points.
    """
    return _vectorize_operator(make_gradient, grid, method=method)


@MLXBackend.register_operator(CartesianGrid, "vector_laplace", rank_in=1, rank_out=1)
def make_vector_laplace(grid: CartesianGrid) -> MLXOperatorImplType:
    """Make a vector Laplace operator on a Cartesian grid.

    Args:
        grid: The grid for which the operator is created.

    Returns:
        A function taking full vector data and returning vector data on the
        valid grid points.
    """
    return _vectorize_operator(make_laplace, grid)


@MLXBackend.register_operator(CartesianGrid, "tensor_divergence", rank_in=2, rank_out=1)
def make_tensor_divergence(
    grid: CartesianGrid,
    *,
    method: Literal["central", "forward", "backward"] = "central",
) -> MLXOperatorImplType:
    """Make a tensor divergence operator on a Cartesian grid.

    Args:
        grid: The grid for which the operator is created.
        method: Difference scheme: ``"central"``, ``"forward"``, or
            ``"backward"``.

    Returns:
        A function taking full rank-two tensor data and returning vector data
        on the valid grid points.
    """
    return _vectorize_operator(make_divergence, grid, method=method)


__all__ = [
    "make_divergence",
    "make_gradient",
    "make_gradient_squared",
    "make_laplace",
    "make_tensor_divergence",
    "make_vector_gradient",
    "make_vector_laplace",
]
