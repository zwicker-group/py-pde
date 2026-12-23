"""Implements differential operators on polar grids using MLX.

.. autosummary::
   :nosignatures:

   make_laplace
   make_gradient
   make_gradient_squared
   make_divergence
   make_vector_gradient
   make_tensor_divergence

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import mlx.core as mx
import numpy as np

from ....grids.spherical import PolarSymGrid
from ..backend import MLXBackend

if TYPE_CHECKING:
    from ..typing import MLXOperatorImplType


def _radial_coordinates(grid: PolarSymGrid) -> mx.array:
    """Return radial grid coordinates as an MLX array."""
    return mx.array(np.asarray(grid.axes_coords[0], dtype=np.float32))


@MLXBackend.register_operator(PolarSymGrid, "laplace", rank_in=0, rank_out=0)
def make_laplace(grid: PolarSymGrid) -> MLXOperatorImplType:
    """Make a discretized Laplace operator for a polar grid.

    Args:
        grid: Polar grid for which the operator is created.

    Returns:
        A function taking full scalar data, including ghost cells, and
        returning the Laplacian on valid grid points.
    """
    assert isinstance(grid, PolarSymGrid)

    dr = float(grid.discretization[0])
    dr_2 = 1.0 / dr**2
    rs = _radial_coordinates(grid)
    factor_r = 1.0 / (2.0 * rs * dr)

    def laplace(arr: mx.array) -> mx.array:
        """Apply the polar Laplace operator to full data."""
        arr_l = arr[:-2]
        arr_m = arr[1:-1]
        arr_h = arr[2:]

        return (arr_h - 2.0 * arr_m + arr_l) * dr_2 + (arr_h - arr_l) * factor_r

    return laplace


@MLXBackend.register_operator(PolarSymGrid, "gradient", rank_in=0, rank_out=1)
def make_gradient(
    grid: PolarSymGrid, *, method: Literal["central", "forward", "backward"] = "central"
) -> MLXOperatorImplType:
    """Make a discretized gradient operator for a polar grid.

    Args:
        grid: Polar grid for which the operator is created.
        method: Difference scheme: ``"central"``, ``"forward"``, or
            ``"backward"``.

    Returns:
        A function taking full scalar data, including ghost cells, and
        returning vector data on valid grid points.
    """
    assert isinstance(grid, PolarSymGrid)

    dr = float(grid.discretization[0])

    if method == "central":
        scale_r = 0.5 / dr
    elif method in {"forward", "backward"}:
        scale_r = 1.0 / dr
    else:
        msg = f"Unknown derivative type `{method}`"
        raise ValueError(msg)

    def gradient(arr: mx.array) -> mx.array:
        """Apply the polar gradient operator to full data."""
        if method == "central":
            grad_r = (arr[2:] - arr[:-2]) * scale_r
        elif method == "forward":
            grad_r = (arr[2:] - arr[1:-1]) * scale_r
        else:  # method == "backward"
            grad_r = (arr[1:-1] - arr[:-2]) * scale_r

        # There is no angular dependence for a polar-symmetric scalar field.
        grad_phi = mx.zeros_like(grad_r)

        return mx.stack([grad_r, grad_phi], axis=0)

    return gradient


@MLXBackend.register_operator(PolarSymGrid, "gradient_squared", rank_in=0, rank_out=0)
def make_gradient_squared(
    grid: PolarSymGrid, *, central: bool = True
) -> MLXOperatorImplType:
    """Make a discretized squared-gradient operator for a polar grid.

    Args:
        grid: Polar grid for which the operator is created.
        central: Whether central differences are used. If false, the result
            averages squared forward and backward derivatives.

    Returns:
        A function taking full scalar data, including ghost cells, and
        returning the squared gradient on valid grid points.
    """
    assert isinstance(grid, PolarSymGrid)

    dr = float(grid.discretization[0])

    if central:
        scale = 0.25 / dr**2

        def gradient_squared(arr: mx.array) -> mx.array:
            """Apply the central squared-gradient operator."""
            return (arr[2:] - arr[:-2]) ** 2 * scale

    else:
        scale = 0.5 / dr**2

        def gradient_squared(arr: mx.array) -> mx.array:
            """Apply the forward/backward squared-gradient operator."""
            return ((arr[2:] - arr[1:-1]) ** 2 + (arr[1:-1] - arr[:-2]) ** 2) * scale

    return gradient_squared


@MLXBackend.register_operator(PolarSymGrid, "divergence", rank_in=1, rank_out=0)
def make_divergence(grid: PolarSymGrid) -> MLXOperatorImplType:
    """Make a discretized divergence operator for a polar grid.

    Args:
        grid: Polar grid for which the operator is created.

    Returns:
        A function taking full vector data, including ghost cells, and
        returning the divergence on valid grid points.
    """
    assert isinstance(grid, PolarSymGrid)

    dr = float(grid.discretization[0])
    scale_r = 1.0 / (2.0 * dr)
    rs = _radial_coordinates(grid)

    def divergence(arr: mx.array) -> mx.array:
        """Apply the polar divergence operator to full vector data."""
        arr_r = arr[0]

        return (arr_r[2:] - arr_r[:-2]) * scale_r + arr_r[1:-1] / rs

    return divergence


@MLXBackend.register_operator(PolarSymGrid, "vector_gradient", rank_in=1, rank_out=2)
def make_vector_gradient(grid: PolarSymGrid) -> MLXOperatorImplType:
    """Make a discretized vector-gradient operator for a polar grid.

    Args:
        grid: Polar grid for which the operator is created.

    Returns:
        A function taking full vector data, including ghost cells, and
        returning rank-two tensor data on valid grid points.
    """
    assert isinstance(grid, PolarSymGrid)

    dr = float(grid.discretization[0])
    scale_r = 1.0 / (2.0 * dr)
    rs = _radial_coordinates(grid)

    def vector_gradient(arr: mx.array) -> mx.array:
        """Apply the polar vector-gradient operator to full data."""
        arr_r = arr[0]
        arr_phi = arr[1]

        out_rr = (arr_r[2:] - arr_r[:-2]) * scale_r
        out_rphi = -arr_phi[1:-1] / rs
        out_phir = (arr_phi[2:] - arr_phi[:-2]) * scale_r
        out_phiphi = arr_r[1:-1] / rs

        return mx.stack(
            [
                mx.stack([out_rr, out_rphi], axis=0),
                mx.stack([out_phir, out_phiphi], axis=0),
            ],
            axis=0,
        )

    return vector_gradient


@MLXBackend.register_operator(PolarSymGrid, "tensor_divergence", rank_in=2, rank_out=1)
def make_tensor_divergence(grid: PolarSymGrid) -> MLXOperatorImplType:
    """Make a discretized tensor-divergence operator for a polar grid.

    Args:
        grid: Polar grid for which the operator is created.

    Returns:
        A function taking full rank-two tensor data, including ghost cells,
        and returning vector data on valid grid points.
    """
    assert isinstance(grid, PolarSymGrid)

    dr = float(grid.discretization[0])
    scale_r = 1.0 / (2.0 * dr)
    rs = _radial_coordinates(grid)

    def tensor_divergence(arr: mx.array) -> mx.array:
        """Apply the polar tensor-divergence operator to full data."""
        arr_rr = arr[0, 0]
        arr_rphi = arr[0, 1]
        arr_phir = arr[1, 0]
        arr_phiphi = arr[1, 1]

        out_r = (arr_rr[2:] - arr_rr[:-2]) * scale_r + (
            arr_rr[1:-1] - arr_phiphi[1:-1]
        ) / rs

        out_phi = (arr_phir[2:] - arr_phir[:-2]) * scale_r + (
            arr_rphi[1:-1] + arr_phir[1:-1]
        ) / rs

        return mx.stack([out_r, out_phi], axis=0)

    return tensor_divergence


__all__ = [
    "make_divergence",
    "make_gradient",
    "make_gradient_squared",
    "make_laplace",
    "make_tensor_divergence",
    "make_vector_gradient",
]
