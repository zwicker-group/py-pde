"""Implements differential operators on cylindrical grids using MLX.

.. autosummary::
   :nosignatures:

   make_laplace
   make_gradient
   make_gradient_squared
   make_divergence
   make_vector_gradient
   make_vector_laplace
   make_tensor_divergence

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mlx.core as mx
import numpy as np

from ....grids.cylindrical import CylindricalSymGrid
from ..backend import MLXBackend

if TYPE_CHECKING:
    from ..typing import MLXOperatorImplType


def _as_mlx_radius(grid: CylindricalSymGrid) -> mx.array:
    """Return radial grid coordinates as an MLX array.

    Coordinates are constructed once when the operator is created and captured
    by the returned functional operator.
    """
    return mx.array(np.asarray(grid.axes_coords[0], dtype=np.float32))


@MLXBackend.register_operator(CylindricalSymGrid, "laplace", rank_in=0, rank_out=0)
def make_laplace(grid: CylindricalSymGrid) -> MLXOperatorImplType:
    """Make a discretized Laplace operator for a cylindrical grid.

    Args:
        grid: Grid for which the operator is created.

    Returns:
        A function taking full scalar data, including ghost cells, and
        returning the Laplacian on valid grid points.
    """
    dr = float(grid.discretization[0])
    dz = float(grid.discretization[1])

    dr_2 = 1.0 / dr**2
    dz_2 = 1.0 / dz**2
    rs = _as_mlx_radius(grid)
    factor_r = 1.0 / (2.0 * rs * dr)

    def laplace(arr: mx.array) -> mx.array:
        """Apply the cylindrical Laplace operator to full data."""
        arr_mid = arr[1:-1, 1:-1]
        arr_r_l = arr[:-2, 1:-1]
        arr_r_h = arr[2:, 1:-1]
        arr_z_l = arr[1:-1, :-2]
        arr_z_h = arr[1:-1, 2:]

        return (
            (arr_r_h - 2.0 * arr_mid + arr_r_l) * dr_2
            + (arr_r_h - arr_r_l) * factor_r[:, None]
            + (arr_z_l - 2.0 * arr_mid + arr_z_h) * dz_2
        )

    return laplace


@MLXBackend.register_operator(CylindricalSymGrid, "gradient", rank_in=0, rank_out=1)
def make_gradient(grid: CylindricalSymGrid) -> MLXOperatorImplType:
    """Make a discretized gradient operator for a cylindrical grid.

    Args:
        grid: Grid for which the operator is created.

    Returns:
        A function taking full scalar data, including ghost cells, and
        returning vector data on valid grid points.
    """
    dr = float(grid.discretization[0])
    dz = float(grid.discretization[1])
    scale_r = 0.5 / dr
    scale_z = 0.5 / dz

    def gradient(arr: mx.array) -> mx.array:
        """Apply the cylindrical gradient operator to full data."""
        grad_r = (arr[2:, 1:-1] - arr[:-2, 1:-1]) * scale_r
        grad_z = (arr[1:-1, 2:] - arr[1:-1, :-2]) * scale_z

        # The fields are independent of the azimuthal angle by definition.
        grad_phi = mx.zeros_like(grad_r)

        return mx.stack((grad_r, grad_z, grad_phi), axis=0)

    return gradient


@MLXBackend.register_operator(
    CylindricalSymGrid, "gradient_squared", rank_in=0, rank_out=0
)
def make_gradient_squared(
    grid: CylindricalSymGrid, *, central: bool = True
) -> MLXOperatorImplType:
    """Make a discretized squared-gradient operator for a cylindrical grid.

    Args:
        grid: Grid for which the operator is created.
        central: Whether to use a central-difference approximation. If false,
            the result is the mean of squared forward and backward derivatives.

    Returns:
        A function taking full scalar data, including ghost cells, and
        returning the squared gradient on valid grid points.
    """
    dr = float(grid.discretization[0])
    dz = float(grid.discretization[1])

    if central:
        scale_r = 0.25 / dr**2
        scale_z = 0.25 / dz**2

        def gradient_squared(arr: mx.array) -> mx.array:
            """Apply the central squared-gradient operator."""
            term_r = (arr[2:, 1:-1] - arr[:-2, 1:-1]) ** 2 * scale_r
            term_z = (arr[1:-1, 2:] - arr[1:-1, :-2]) ** 2 * scale_z
            return term_r + term_z

    else:
        scale_r = 0.5 / dr**2
        scale_z = 0.5 / dz**2

        def gradient_squared(arr: mx.array) -> mx.array:
            """Apply the forward/backward squared-gradient operator."""
            arr_mid = arr[1:-1, 1:-1]

            term_r = (
                (arr[2:, 1:-1] - arr_mid) ** 2 + (arr_mid - arr[:-2, 1:-1]) ** 2
            ) * scale_r

            term_z = (
                (arr[1:-1, 2:] - arr_mid) ** 2 + (arr_mid - arr[1:-1, :-2]) ** 2
            ) * scale_z

            return term_r + term_z

    return gradient_squared


@MLXBackend.register_operator(CylindricalSymGrid, "divergence", rank_in=1, rank_out=0)
def make_divergence(grid: CylindricalSymGrid) -> MLXOperatorImplType:
    """Make a discretized divergence operator for a cylindrical grid.

    Args:
        grid: Grid for which the operator is created.

    Returns:
        A function taking full vector data, including ghost cells, and
        returning the divergence on valid grid points.
    """
    dr = float(grid.discretization[0])
    dz = float(grid.discretization[1])

    scale_r = 0.5 / dr
    scale_z = 0.5 / dz
    rs = _as_mlx_radius(grid)

    def divergence(arr: mx.array) -> mx.array:
        """Apply the cylindrical divergence operator to full vector data."""
        arr_r = arr[0]
        arr_z = arr[1]

        return (
            arr_r[1:-1, 1:-1] / rs[:, None]
            + (arr_r[2:, 1:-1] - arr_r[:-2, 1:-1]) * scale_r
            + (arr_z[1:-1, 2:] - arr_z[1:-1, :-2]) * scale_z
        )

    return divergence


@MLXBackend.register_operator(
    CylindricalSymGrid, "vector_gradient", rank_in=1, rank_out=2
)
def make_vector_gradient(grid: CylindricalSymGrid) -> MLXOperatorImplType:
    """Make a discretized vector-gradient operator for a cylindrical grid.

    Args:
        grid: Grid for which the operator is created.

    Returns:
        A function taking full vector data, including ghost cells, and
        returning rank-two tensor data on valid grid points.
    """
    dr = float(grid.discretization[0])
    dz = float(grid.discretization[1])

    scale_r = 0.5 / dr
    scale_z = 0.5 / dz
    rs = _as_mlx_radius(grid)

    def vector_gradient(arr: mx.array) -> mx.array:
        """Apply the cylindrical vector-gradient operator to full data."""
        arr_r = arr[0]
        arr_z = arr[1]
        arr_phi = arr[2]

        # Radial derivatives.
        out_rr = (arr_r[2:, 1:-1] - arr_r[:-2, 1:-1]) * scale_r
        out_zr = (arr_z[2:, 1:-1] - arr_z[:-2, 1:-1]) * scale_r
        out_phir = (arr_phi[2:, 1:-1] - arr_phi[:-2, 1:-1]) * scale_r

        # Cylindrical curvature terms in the azimuthal direction.
        out_rphi = -arr_phi[1:-1, 1:-1] / rs[:, None]
        out_phiphi = arr_r[1:-1, 1:-1] / rs[:, None]
        out_zphi = mx.zeros_like(out_rr)

        # Axial derivatives.
        out_rz = (arr_r[1:-1, 2:] - arr_r[1:-1, :-2]) * scale_z
        out_phiz = (arr_phi[1:-1, 2:] - arr_phi[1:-1, :-2]) * scale_z
        out_zz = (arr_z[1:-1, 2:] - arr_z[1:-1, :-2]) * scale_z

        return mx.stack(
            (
                mx.stack((out_rr, out_rz, out_rphi), axis=0),
                mx.stack((out_zr, out_zz, out_zphi), axis=0),
                mx.stack((out_phir, out_phiz, out_phiphi), axis=0),
            ),
            axis=0,
        )

    return vector_gradient


@MLXBackend.register_operator(
    CylindricalSymGrid,
    "vector_laplace",
    rank_in=1,
    rank_out=1,
)
def make_vector_laplace(grid: CylindricalSymGrid) -> MLXOperatorImplType:
    """Make a discretized vector Laplace operator for a cylindrical grid.

    Args:
        grid: Grid for which the operator is created.

    Returns:
        A function taking full vector data, including ghost cells, and
        returning vector data on valid grid points.
    """
    rs = _as_mlx_radius(grid)
    dr = float(grid.discretization[0])
    dz = float(grid.discretization[1])

    s1 = 1.0 / (2.0 * dr)
    s2 = 1.0 / dr**2
    scale_z = 1.0 / dz**2

    def vector_laplace(arr: mx.array) -> mx.array:
        """Apply the cylindrical vector Laplace operator to full data."""
        arr_r = arr[0]
        arr_z = arr[1]
        arr_phi = arr[2]

        # Radial component.
        f_r_l = arr_r[:-2, 1:-1]
        f_r_m = arr_r[1:-1, 1:-1]
        f_r_h = arr_r[2:, 1:-1]

        out_r = (
            (arr_r[1:-1, 2:] - 2.0 * f_r_m + arr_r[1:-1, :-2]) * scale_z
            - f_r_m / rs[:, None] ** 2
            + (f_r_h - f_r_l) * s1 / rs[:, None]
            + (f_r_h - 2.0 * f_r_m + f_r_l) * s2
        )

        # Azimuthal component.
        f_phi_l = arr_phi[:-2, 1:-1]
        f_phi_m = arr_phi[1:-1, 1:-1]
        f_phi_h = arr_phi[2:, 1:-1]

        out_phi = (
            (arr_phi[1:-1, 2:] - 2.0 * f_phi_m + arr_phi[1:-1, :-2]) * scale_z
            - f_phi_m / rs[:, None] ** 2
            + (f_phi_h - f_phi_l) * s1 / rs[:, None]
            + (f_phi_h - 2.0 * f_phi_m + f_phi_l) * s2
        )

        # Axial component.
        f_z_l = arr_z[:-2, 1:-1]
        f_z_m = arr_z[1:-1, 1:-1]
        f_z_h = arr_z[2:, 1:-1]

        out_z = (
            (arr_z[1:-1, 2:] - 2.0 * f_z_m + arr_z[1:-1, :-2]) * scale_z
            + (f_z_h - f_z_l) * s1 / rs[:, None]
            + (f_z_h - 2.0 * f_z_m + f_z_l) * s2
        )

        return mx.stack((out_r, out_z, out_phi), axis=0)

    return vector_laplace


@MLXBackend.register_operator(
    CylindricalSymGrid,
    "tensor_divergence",
    rank_in=2,
    rank_out=1,
)
def make_tensor_divergence(grid: CylindricalSymGrid) -> MLXOperatorImplType:
    """Make a discretized tensor-divergence operator for a cylindrical grid.

    Args:
        grid: Grid for which the operator is created.

    Returns:
        A function taking full rank-two tensor data, including ghost cells,
        and returning vector data on valid grid points.
    """
    rs = _as_mlx_radius(grid)
    dr = float(grid.discretization[0])
    dz = float(grid.discretization[1])

    scale_r = 0.5 / dr
    scale_z = 0.5 / dz

    def tensor_divergence(arr: mx.array) -> mx.array:
        """Apply the cylindrical tensor-divergence operator to full data."""
        arr_rr = arr[0, 0]
        arr_rz = arr[0, 1]
        arr_rphi = arr[0, 2]

        arr_zr = arr[1, 0]
        arr_zz = arr[1, 1]

        arr_phir = arr[2, 0]
        arr_phiz = arr[2, 1]
        arr_phiphi = arr[2, 2]

        out_r = (
            (arr_rz[1:-1, 2:] - arr_rz[1:-1, :-2]) * scale_z
            + (arr_rr[2:, 1:-1] - arr_rr[:-2, 1:-1]) * scale_r
            + (arr_rr[1:-1, 1:-1] - arr_phiphi[1:-1, 1:-1]) / rs[:, None]
        )

        out_phi = (
            (arr_phiz[1:-1, 2:] - arr_phiz[1:-1, :-2]) * scale_z
            + (arr_phir[2:, 1:-1] - arr_phir[:-2, 1:-1]) * scale_r
            + (arr_rphi[1:-1, 1:-1] + arr_phir[1:-1, 1:-1]) / rs[:, None]
        )

        out_z = (
            (arr_zz[1:-1, 2:] - arr_zz[1:-1, :-2]) * scale_z
            + (arr_zr[2:, 1:-1] - arr_zr[:-2, 1:-1]) * scale_r
            + arr_zr[1:-1, 1:-1] / rs[:, None]
        )

        return mx.stack((out_r, out_z, out_phi), axis=0)

    return tensor_divergence


__all__ = [
    "make_divergence",
    "make_gradient",
    "make_gradient_squared",
    "make_laplace",
    "make_tensor_divergence",
    "make_vector_gradient",
    "make_vector_laplace",
]
