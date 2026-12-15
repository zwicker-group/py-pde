"""Implements differential operators on spherical grids using MLX.

.. autosummary::
   :nosignatures:

   make_laplace
   make_gradient
   make_gradient_squared
   make_divergence
   make_vector_gradient
   make_tensor_divergence
   make_tensor_double_divergence

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import mlx.core as mx
import numpy as np

from .... import config
from ....grids.spherical import SphericalSymGrid
from ..backend import MLXBackend

if TYPE_CHECKING:
    from ..typing import MLXOperatorImplType


def _radial_coordinates(grid: SphericalSymGrid) -> mx.array:
    """Return the radial coordinates as an MLX array."""
    return mx.array(np.asarray(grid.axes_coords[0], dtype=np.float32))


def _as_mlx_array(value: np.ndarray | float) -> mx.array:
    """Convert a numerical constant to an MLX float32 array."""
    return mx.array(np.asarray(value, dtype=np.float32))


@MLXBackend.register_operator(SphericalSymGrid, "laplace", rank_in=0, rank_out=0)
def make_laplace(
    grid: SphericalSymGrid, *, conservative: bool | None = None
) -> MLXOperatorImplType:
    """Make a discretized Laplace operator for a spherical grid.

    Args:
        grid: Spherical grid for which the operator is created.
        conservative: Whether to use a conservative discretization. If ``None``,
            the value is read from ``operators.conservative_stencil``.

    Returns:
        A function taking full scalar data, including ghost cells, and
        returning the Laplacian on valid grid points.
    """
    assert isinstance(grid, SphericalSymGrid)

    if conservative is None:
        conservative = config["operators.conservative_stencil"]

    dr = float(grid.discretization[0])
    rs = np.asarray(grid.axes_coords[0], dtype=float)

    if conservative:
        r_min, r_max = grid.axes_bounds[0]
        rl = rs - dr / 2
        rh = rs + dr / 2

        assert np.isclose(rl[0], r_min)
        assert np.isclose(rh[-1], r_max)

        volumes = (rh**3 - rl**3) / 3
        factor_l = _as_mlx_array(rl**2 / (dr * volumes))
        factor_h = _as_mlx_array(rh**2 / (dr * volumes))

        def laplace(arr: mx.array) -> mx.array:
            """Apply the conservative spherical Laplace operator."""
            term_h = factor_h * (arr[2:] - arr[1:-1])
            term_l = factor_l * (arr[1:-1] - arr[:-2])
            return term_h - term_l

    else:
        rs_mlx = _as_mlx_array(rs)
        dr2 = 1.0 / dr**2

        def laplace(arr: mx.array) -> mx.array:
            """Apply the non-conservative spherical Laplace operator."""
            diff_2 = (arr[2:] - 2.0 * arr[1:-1] + arr[:-2]) * dr2
            diff_1 = (arr[2:] - arr[:-2]) / (rs_mlx * dr)
            return diff_2 + diff_1

    return laplace


@MLXBackend.register_operator(SphericalSymGrid, "gradient", rank_in=0, rank_out=1)
def make_gradient(
    grid: SphericalSymGrid,
    *,
    method: Literal["central", "forward", "backward"] = "central",
) -> MLXOperatorImplType:
    """Make a discretized gradient operator for a spherical grid.

    Args:
        grid: Spherical grid for which the operator is created.
        method: Difference scheme: ``"central"``, ``"forward"``, or
            ``"backward"``.

    Returns:
        A function taking full scalar data, including ghost cells, and
        returning vector data on valid grid points.
    """
    assert isinstance(grid, SphericalSymGrid)

    dr = float(grid.discretization[0])

    if method == "central":
        scale_r = 0.5 / dr
    elif method in {"forward", "backward"}:
        scale_r = 1.0 / dr
    else:
        msg = f"Unknown derivative type `{method}`"
        raise ValueError(msg)

    def gradient(arr: mx.array) -> mx.array:
        """Apply the spherical gradient operator."""
        if method == "central":
            out_r = (arr[2:] - arr[:-2]) * scale_r
        elif method == "forward":
            out_r = (arr[2:] - arr[1:-1]) * scale_r
        else:
            out_r = (arr[1:-1] - arr[:-2]) * scale_r

        zeros = mx.zeros_like(out_r)
        return mx.stack((out_r, zeros, zeros), axis=0)

    return gradient


@MLXBackend.register_operator(
    SphericalSymGrid, "gradient_squared", rank_in=0, rank_out=0
)
def make_gradient_squared(
    grid: SphericalSymGrid, *, central: bool = True
) -> MLXOperatorImplType:
    """Make a discretized squared-gradient operator for a spherical grid.

    Args:
        grid: Spherical grid for which the operator is created.
        central: Whether to use central differences. If false, the result is
            the mean of squared forward and backward derivatives.

    Returns:
        A function taking full scalar data, including ghost cells, and
        returning the squared gradient on valid grid points.
    """
    assert isinstance(grid, SphericalSymGrid)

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


@MLXBackend.register_operator(SphericalSymGrid, "divergence", rank_in=1, rank_out=0)
def make_divergence(
    grid: SphericalSymGrid,
    *,
    conservative: bool | None = None,
    method: Literal["central", "forward", "backward"] = "central",
) -> MLXOperatorImplType:
    """Make a discretized divergence operator for a spherical grid.

    The angular components are ignored because they cannot contribute to a
    rotationally symmetric scalar field.

    Args:
        grid: Spherical grid for which the operator is created.
        conservative: Whether to use a conservative discretization. If ``None``,
            the value is read from ``operators.conservative_stencil``.
        method: Difference scheme: ``"central"``, ``"forward"``, or
            ``"backward"``.

    Returns:
        A function taking full vector data, including ghost cells, and
        returning scalar data on valid grid points.
    """
    assert isinstance(grid, SphericalSymGrid)

    if conservative is None:
        conservative = config["operators.conservative_stencil"]

    if method not in {"central", "forward", "backward"}:
        msg = f"Unknown derivative type `{method}`"
        raise ValueError(msg)

    dr = float(grid.discretization[0])
    rs = np.asarray(grid.axes_coords[0], dtype=float)

    if conservative:
        rl = rs - dr / 2
        rh = rs + dr / 2
        volumes = (rh**3 - rl**3) / 3

        factor_l = _as_mlx_array(rl**2 / (2.0 * volumes))
        factor_h = _as_mlx_array(rh**2 / (2.0 * volumes))

        def divergence(arr: mx.array) -> mx.array:
            """Apply the conservative spherical divergence operator."""
            arr_r = arr[0]

            if method == "central":
                term_h = factor_h * (arr_r[1:-1] + arr_r[2:])
                term_l = factor_l * (arr_r[:-2] + arr_r[1:-1])
            elif method == "forward":
                term_h = 2.0 * factor_h * arr_r[2:]
                term_l = 2.0 * factor_l * arr_r[1:-1]
            else:
                term_h = 2.0 * factor_h * arr_r[1:-1]
                term_l = 2.0 * factor_l * arr_r[:-2]

            return term_h - term_l

    else:
        factors = _as_mlx_array(2.0 / rs)

        def divergence(arr: mx.array) -> mx.array:
            """Apply the non-conservative spherical divergence operator."""
            arr_r = arr[0]

            if method == "central":
                diff_r = (arr_r[2:] - arr_r[:-2]) / (2.0 * dr)
            elif method == "forward":
                diff_r = (arr_r[2:] - arr_r[1:-1]) / dr
            else:
                diff_r = (arr_r[1:-1] - arr_r[:-2]) / dr

            return diff_r + factors * arr_r[1:-1]

    return divergence


@MLXBackend.register_operator(
    SphericalSymGrid, "vector_gradient", rank_in=1, rank_out=2
)
def make_vector_gradient(
    grid: SphericalSymGrid,
    *,
    method: Literal["central", "forward", "backward"] = "central",
) -> MLXOperatorImplType:
    """Make a discretized vector-gradient operator for a spherical grid.

    Args:
        grid: Spherical grid for which the operator is created.
        method: Difference scheme: ``"central"``, ``"forward"``, or
            ``"backward"``.

    Returns:
        A function taking full vector data, including ghost cells, and
        returning rank-two tensor data on valid grid points.
    """
    assert isinstance(grid, SphericalSymGrid)

    rs = _radial_coordinates(grid)
    dr = float(grid.discretization[0])

    if method == "central":
        scale_r = 0.5 / dr
    elif method in {"forward", "backward"}:
        scale_r = 1.0 / dr
    else:
        msg = f"Unknown derivative type `{method}`"
        raise ValueError(msg)

    def vector_gradient(arr: mx.array) -> mx.array:
        """Apply the spherical vector-gradient operator."""
        arr_r = arr[0]

        if method == "central":
            out_rr = (arr_r[2:] - arr_r[:-2]) * scale_r
        elif method == "forward":
            out_rr = (arr_r[2:] - arr_r[1:-1]) * scale_r
        else:
            out_rr = (arr_r[1:-1] - arr_r[:-2]) * scale_r

        out_diag = arr_r[1:-1] / rs
        zeros = mx.zeros_like(out_rr)

        return mx.stack(
            (
                mx.stack((out_rr, zeros, zeros), axis=0),
                mx.stack((zeros, out_diag, zeros), axis=0),
                mx.stack((zeros, zeros, out_diag), axis=0),
            ),
            axis=0,
        )

    return vector_gradient


@MLXBackend.register_operator(
    SphericalSymGrid, "tensor_divergence", rank_in=2, rank_out=1
)
def make_tensor_divergence(
    grid: SphericalSymGrid, *, conservative: bool | None = False
) -> MLXOperatorImplType:
    """Make a discretized tensor-divergence operator for a spherical grid.

    Args:
        grid: Spherical grid for which the operator is created.
        conservative: Whether to use a conservative discretization. If ``None``,
            the value is read from ``operators.conservative_stencil``.

    Returns:
        A function taking full rank-two tensor data, including ghost cells,
        and returning vector data on valid grid points.
    """
    assert isinstance(grid, SphericalSymGrid)

    if conservative is None:
        conservative = config["operators.conservative_stencil"]

    rs_np = np.asarray(grid.axes_coords[0], dtype=float)
    rs = _as_mlx_array(rs_np)
    dr = float(grid.discretization[0])

    if conservative:
        rl = rs_np - dr / 2
        rh = rs_np + dr / 2
        volumes = (rh**3 - rl**3) / 3

        factor_l = _as_mlx_array(rl**2 / (2.0 * volumes))
        factor_h = _as_mlx_array(rh**2 / (2.0 * volumes))
        area_factor = _as_mlx_array((rh**2 - rl**2) / volumes)

        def tensor_divergence(arr: mx.array) -> mx.array:
            """Apply the conservative tensor-divergence operator."""
            arr_rr = arr[0, 0]
            arr_phiphi = arr[2, 2]

            term_r_h = factor_h * (arr_rr[1:-1] + arr_rr[2:])
            term_r_l = factor_l * (arr_rr[:-2] + arr_rr[1:-1])
            out_r = term_r_h - term_r_l - area_factor * arr_phiphi[1:-1]

            zeros = mx.zeros_like(out_r)
            return mx.stack((out_r, zeros, zeros), axis=0)

    else:
        scale_r = 1.0 / (2.0 * dr)

        def tensor_divergence(arr: mx.array) -> mx.array:
            """Apply the non-conservative tensor-divergence operator."""
            arr_rr = arr[0, 0]
            arr_rphi = arr[0, 2]
            arr_thetar = arr[1, 0]
            arr_phir = arr[2, 0]
            arr_phiphi = arr[2, 2]

            out_r = (arr_rr[2:] - arr_rr[:-2]) * scale_r + 2.0 * (
                arr_rr[1:-1] - arr_phiphi[1:-1]
            ) / rs
            out_theta = (arr_thetar[2:] - arr_thetar[:-2]) * scale_r + 2.0 * arr_thetar[
                1:-1
            ] / rs
            out_phi = (arr_phir[2:] - arr_phir[:-2]) * scale_r + (
                2.0 * arr_phir[1:-1] + arr_rphi[1:-1]
            ) / rs

            return mx.stack((out_r, out_theta, out_phi), axis=0)

    return tensor_divergence


@MLXBackend.register_operator(
    SphericalSymGrid, "tensor_double_divergence", rank_in=2, rank_out=0
)
def make_tensor_double_divergence(
    grid: SphericalSymGrid, *, conservative: bool | None = None
) -> MLXOperatorImplType:
    """Make a discretized tensor double-divergence operator.

    Args:
        grid: Spherical grid for which the operator is created.
        conservative: Whether to use a conservative discretization. If ``None``,
            the value is read from ``operators.conservative_stencil``.

    Returns:
        A function taking full rank-two tensor data, including ghost cells,
        and returning scalar data on valid grid points.
    """
    assert isinstance(grid, SphericalSymGrid)

    if conservative is None:
        conservative = config["operators.conservative_stencil"]

    rs = np.asarray(grid.axes_coords[0], dtype=float)
    dr = float(grid.discretization[0])

    if conservative:
        r_min, r_max = grid.axes_bounds[0]
        rl = rs - dr / 2
        rh = rs + dr / 2

        assert np.isclose(rl[0], r_min)
        assert np.isclose(rh[-1], r_max)

        volumes = (rh**3 - rl**3) / 3

        factor_l = _as_mlx_array(rl / volumes)
        factor_h = _as_mlx_array(rh / volumes)
        factor2_l = _as_mlx_array(rl**2 / (dr * volumes))
        factor2_h = _as_mlx_array(rh**2 / (dr * volumes))

        def tensor_double_divergence(arr: mx.array) -> mx.array:
            """Apply the conservative tensor double-divergence operator."""
            arr_rr = arr[0, 0]
            arr_phiphi = arr[2, 2]

            arr_rr_h = arr_rr[1:-1] + arr_rr[2:]
            arr_rr_l = arr_rr[:-2] + arr_rr[1:-1]
            arr_rr_dr_h = arr_rr[2:] - arr_rr[1:-1]
            arr_rr_dr_l = arr_rr[1:-1] - arr_rr[:-2]

            div2_rr_h = factor_h * arr_rr_h + factor2_h * arr_rr_dr_h
            div2_rr_l = factor_l * arr_rr_l + factor2_l * arr_rr_dr_l
            div2_rr = div2_rr_h - div2_rr_l

            arr_phiphi_h = arr_phiphi[1:-1] + arr_phiphi[2:]
            arr_phiphi_l = arr_phiphi[:-2] + arr_phiphi[1:-1]
            div2_phiphi = factor_h * arr_phiphi_h - factor_l * arr_phiphi_l

            return div2_rr - div2_phiphi

    else:
        rs_mlx = _as_mlx_array(rs)
        dr2 = 1.0 / dr**2
        scale_r = 1.0 / (2.0 * dr)

        def tensor_double_divergence(arr: mx.array) -> mx.array:
            """Apply the non-conservative tensor double-divergence."""
            arr_rr = arr[0, 0]
            arr_phiphi = arr[2, 2]

            arr_rr_dr = (arr_rr[2:] - arr_rr[:-2]) * scale_r
            arr_phiphi_dr = (arr_phiphi[2:] - arr_phiphi[:-2]) * scale_r

            lap_rr = (arr_rr[2:] - arr_rr[:-2]) / (rs_mlx * dr) + (
                arr_rr[2:] - 2.0 * arr_rr[1:-1] + arr_rr[:-2]
            ) * dr2

            enum = (
                (arr_rr[1:-1] - arr_phiphi[1:-1]) / rs_mlx + arr_rr_dr - arr_phiphi_dr
            )

            return lap_rr + 2.0 * enum / rs_mlx

    return tensor_double_divergence


__all__ = [
    "make_divergence",
    "make_gradient",
    "make_gradient_squared",
    "make_laplace",
    "make_tensor_divergence",
    "make_tensor_double_divergence",
    "make_vector_gradient",
]
