"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import CoordinatesBase

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from ...tools.typing import FloatingArray


class CylindricalCoordinates(CoordinatesBase):
    r"""3-dimensional cylindrical coordinates.

    Note:
        We here use the component order :math:`(r, z, \phi)`, instead of the more
        conventional order :math:`(r, \phi, z)`. The reason is that we want to be able
        to simply skip the last component to deal with cylindrical grids with
        azimuthal symmetry. To avoid problems it might thus be best to access
        components by name instead of index. Note also, that this order makes the
        coordinate system left-handed.
    """

    _singleton: CylindricalCoordinates | None = None
    right_handed = False
    dim = 3
    coordinate_limits = [(0, np.inf), (-np.inf, np.inf), (0, 2 * np.pi)]
    axes = ["r", "z", "φ"]
    _axes_alt = {"φ": ["phi"]}

    def __new__(cls):
        # cache the instances for each dimension
        if cls._singleton is None:
            cls._singleton = super().__new__(cls)
        return cls._singleton

    def __eq__(self, other):
        return self.__class__ is other.__class__

    def _pos_to_cart(self, points: FloatingArray) -> FloatingArray:
        r, z, φ = points[..., 0], points[..., 1], points[..., 2]
        x = r * np.cos(φ)
        y = r * np.sin(φ)
        return np.stack((x, y, z), axis=-1)

    def _pos_from_cart(self, points: FloatingArray) -> FloatingArray:
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        r = np.hypot(x, y)
        φ = np.arctan2(y, x)
        return np.stack((r, z, φ), axis=-1)

    def _mapping_jacobian(self, points: FloatingArray) -> FloatingArray:
        r, φ = points[..., 0], points[..., 2]
        sinφ, cosφ = np.sin(φ), np.cos(φ)
        zero = np.zeros_like(r)
        return np.array(
            [
                [cosφ, zero, -r * sinφ],
                [sinφ, zero, r * cosφ],
                [zero, zero + 1, zero],
            ]
        )

    def _volume_factor(self, points: FloatingArray) -> ArrayLike:
        return points[..., 0]

    def _cell_volume(self, c_low: FloatingArray, c_high: FloatingArray):
        r1, z1, φ1 = c_low[..., 0], c_low[..., 1], c_low[..., 2]
        r2, z2, φ2 = c_high[..., 0], c_high[..., 1], c_high[..., 2]
        return (φ2 - φ1) * (z2 - z1) * (r2**2 - r1**2) / 2

    def _scale_factors(self, points: FloatingArray) -> FloatingArray:
        r = points[..., 0]
        ones = np.ones_like(r)
        return np.array([ones, ones, r])

    def _basis_rotation(self, points: FloatingArray) -> FloatingArray:
        φ = points[..., 2]
        sinφ, cosφ = np.sin(φ), np.cos(φ)
        zero = np.zeros_like(φ)
        return np.array(
            [
                [cosφ, sinφ, zero],
                [zero, zero, zero + 1],
                [-sinφ, cosφ, zero],
            ]
        )
