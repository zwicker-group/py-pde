"""An n-dimensional, axes-aligned cuboid.

This module defines the :class:`Cuboid` class, which represents an n-dimensional
cuboid that is aligned with the axes of a Cartesian coordinate system.

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import DTypeLike

    from .typing import FloatOrArray, NumericArray


class Cuboid:
    """Class that represents a cuboid in :math:`n` dimensions."""

    _size: NumericArray

    def __init__(self, pos, size, mutable: bool = True):
        """Defines a cuboid from a position and a size vector.

        Args:
            pos (list):
                The position of the lower left corner. The length of this list
                determines the dimensionality of space
            size (list):
                The size of the cuboid along each dimension.
            mutable (bool):
                Flag determining whether the cuboid parameters can be changed
        """
        self._mutable = mutable
        # set position and adjust mutable status later
        self.pos = np.array(pos, copy=True)
        self.size = size  # implicitly sets correct shape
        self.pos.flags.writeable = self.mutable

    @property
    def size(self) -> NumericArray:
        return self._size

    @size.setter
    def size(self, value: FloatOrArray):
        value = np.asarray(value)
        dtype = np.result_type(self.pos, value)
        if dtype != self.pos.dtype:
            # e.g., integer positions combined with a fractional size
            writeable = self.pos.flags.writeable
            self.pos = self.pos.astype(dtype)
            self.pos.flags.writeable = writeable
        self._size = np.array(value, dtype)  # make copy
        if self.pos.shape != self._size.shape:
            msg = (
                f"Size vector (dim={len(self._size)}) must have the same "
                f"dimension as the position vector (dim={len(self.pos)})"
            )
            raise ValueError(msg)

        # flip Cuboid with negative size
        neg = self._size < 0
        self.pos[neg] += self._size[neg]
        self._size = np.abs(self._size)
        self._size.flags.writeable = self.mutable

    @property
    def corners(self) -> tuple[NumericArray, NumericArray]:
        """Return coordinates of two extreme corners defining the cuboid."""
        return np.copy(self.pos), self.pos + self.size

    @property
    def mutable(self) -> bool:
        return self._mutable

    @mutable.setter
    def mutable(self, value: bool):
        self._mutable = bool(value)
        self.pos.flags.writeable = self._mutable
        self._size.flags.writeable = self._mutable

    @classmethod
    def from_points(cls, p1: NumericArray, p2: NumericArray, **kwargs) -> Cuboid:
        """Create a cuboid from two opposing corner points.

        Args:
            p1 (list): Coordinates of first corner point
            p2 (list): Coordinates of second corner point
            **kwargs: Additional keyword arguments passed to the constructor

        Returns:
            Cuboid: cuboid with positive size
        """
        p1 = np.asarray(p1)
        p2 = np.asarray(p2)
        return cls(p1, p2 - p1, **kwargs)

    @classmethod
    def from_bounds(cls, bounds: NumericArray, **kwargs) -> Cuboid:
        """Create cuboid from bounds.

        Args:
            bounds (list): Two dimensional array of axes bounds
            **kwargs: Additional keyword arguments passed to the constructor

        Returns:
            Cuboid: cuboid with positive size
        """
        bounds = np.asarray(bounds).reshape(-1, 2)
        return cls(bounds[:, 0], bounds[:, 1] - bounds[:, 0], **kwargs)

    @classmethod
    def from_centerpoint(
        cls, centerpoint: NumericArray, size: NumericArray, **kwargs
    ) -> Cuboid:
        """Create cuboid from two points.

        Args:
            centerpoint (list): Coordinates of the center
            size (list): Size of the cuboid
            **kwargs: Additional keyword arguments passed to the constructor

        Returns:
            Cuboid: cuboid with positive size
        """
        centerpoint = np.asarray(centerpoint)
        size = np.asarray(size)
        return cls(centerpoint - size / 2, size, **kwargs)

    def copy(self) -> Cuboid:
        return self.__class__(self.pos, self.size)

    def __repr__(self):
        return f"{self.__class__.__name__}(pos={self.pos}, size={self.size})"

    def __add__(self, other: Cuboid) -> Cuboid:
        """The sum of two cuboids is the minimal cuboid enclosing both.

        Args:
            other: The cuboid to add
        """
        if isinstance(other, Cuboid):
            if self.dim != other.dim:
                msg = "Incompatible dimensions"
                raise RuntimeError(msg)
            a1, a2 = self.corners
            b1, b2 = other.corners
            return self.__class__.from_points(np.minimum(a1, b1), np.maximum(a2, b2))

        return NotImplemented

    def __eq__(self, other) -> bool:
        """Override the default equality test.

        Args:
            other: The object to compare to
        """
        if not isinstance(other, self.__class__):
            return NotImplemented
        return np.all(self.pos == other.pos) and np.all(self.size == other.size)  # type: ignore

    @property
    def dim(self) -> int:
        return len(self.pos)

    @property
    def bounds(self) -> tuple[tuple[float, float], ...]:
        return tuple((p, p + s) for p, s in zip(self.pos, self.size, strict=False))

    @property
    def vertices(self) -> list[list[float]]:
        """Return the coordinates of all the corners."""
        return list(itertools.product(*self.bounds))  # type: ignore

    @property
    def diagonal(self) -> float:
        """Returns the length of the diagonal."""
        return np.linalg.norm(self.size)  # type: ignore

    @property
    def surface_area(self) -> float:
        """Surface area of a cuboid in :math:`n` dimensions.

        The surface area is the volume of the (:math:`n-1`)-dimensional
        hypercubes that bound the current cuboid:

            * :math:`n=1`: the number of end points (2)
            * :math:`n=2`: the perimeter of the rectangle
            * :math:`n=3`: the surface area of the cuboid
        """
        sides = self.size
        null = sides == 0
        null_count = null.sum()
        if null_count == 0:
            return 2 * np.sum(np.prod(sides) / sides)  # type: ignore
        if null_count == 1:
            return 2 * np.prod(sides[~null])  # type: ignore
        return 0

    @property
    def centroid(self):
        return self.pos + self.size / 2

    @centroid.setter
    def centroid(self, center):
        self.pos[:] = np.asanyarray(center) - self.size / 2

    @property
    def volume(self) -> float:
        return np.prod(self.size)  # type: ignore

    def buffer(self, amount: FloatOrArray = 0, inplace=False) -> Cuboid:
        """Dilate the cuboid by a certain amount in all directions.

        Args:
            amount: The amount to dilate (can be a scalar or array)
            inplace (bool): Whether to modify in place or return a new cuboid
        """
        amount = np.asarray(amount)
        if inplace:
            self.pos -= amount
            self.size += 2 * amount  # type: ignore
            return self
        return self.__class__(self.pos - amount, self.size + 2 * amount)

    def contains_point(self, points: NumericArray) -> NumericArray:
        """Returns a True when `points` are within the Cuboid.

        Args:
            points (:class:`~numpy.ndarray`): List of point coordinates

        Returns:
            :class:`~numpy.ndarray`: list of booleans indicating which points are inside
        """
        points = np.asarray(points)
        if len(points) == 0:
            return points.astype(np.bool)

        if points.shape[-1] != self.dim:
            msg = (
                "Last dimension of `points` must agree with "
                f"cuboid dimension {self.dim}"
            )
            raise ValueError(msg)

        c1, c2 = self.corners
        return np.all(c1 <= points, axis=-1) & np.all(points <= c2, axis=-1)  # type: ignore


def asanyarray_flags(
    data: NumericArray, dtype: DTypeLike | None = None, writeable: bool = True
):
    """Turns data into an array and sets the respective flags.

    A copy is only made if necessary

    Args:
        data (:class:`~numpy.ndarray`): numpy array that whose flags are adjusted
        dtype: The resultant dtype
        writeable (bool): Flag determining whether the results is writable

    Returns:
        :class:`~numpy.ndarray`:
            array with same data as `data` but with flags adjusted.
    """
    try:
        data_writeable = data.flags.writeable
    except AttributeError:
        # `data` did not have the writeable flag => it's not a numpy array
        result = np.array(data, dtype)
    else:
        if data_writeable != writeable:
            # need to make a copy because the flags differ
            result = np.array(data, dtype)
        else:
            # might have to make a copy to adjust the dtype
            result = np.asanyarray(data, dtype)

    # set the flags and return the array
    result.flags.writeable = writeable
    return result
