"""Provides typing support for the MLX backend.

.. autosummary::
   :nosignatures:

   MLXOperatorImplType
   MLXDataSetter
   MLXGhostCellSetter
   MLXVirtualPointEvaluator
   MLXInnerStepperType

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Protocol

from ...tools.typing import _OperatorImplStreamBareType

if TYPE_CHECKING:
    from mlx.core import array

type MLXOperatorImplType = _OperatorImplStreamBareType["array"]


class MLXDataSetter(Protocol):
    """Type of a function creating full data from valid data."""

    def __call__(self, data_valid: array, args: NamedTuple | None = None) -> array:
        """Set the valid data cells, and potentially boundary conditions.

        Args:
            data_valid: Valid data array without ghost cells.
            args: Additional arguments affecting boundary conditions.

        Returns:
            Full data array including ghost cells.
        """


class MLXGhostCellSetter(Protocol):
    """Type of a function setting ghost cells functionally."""

    def __call__(self, data_full: array, args: NamedTuple | None = None) -> array:
        """Set the ghost cells.

        Args:
            data_full: Full data array including ghost cells.
            args: Additional arguments affecting boundary conditions.

        Returns:
            Full data array with adjusted ghost cells.
        """


class MLXVirtualPointEvaluator(Protocol):
    """Type of a function evaluating a virtual boundary point."""

    def __call__(
        self, arr: array, idx: tuple[int | slice, ...], args: NamedTuple | None = None
    ) -> array:
        """Evaluate the virtual point at the given position.

        Args:
            arr: Data array, usually containing valid grid data.
            idx: Index tuple locating the boundary-adjacent valid cell.
            args: Additional arguments affecting boundary conditions.

        Returns:
            Value at the virtual point.
        """


class MLXInnerStepperType(Protocol):
    """General backend-level stepping function working with MLX arrays."""

    def __call__(
        self, state_data: array, t_start: float, t_end: float
    ) -> tuple[array, float]:
        """Advance an MLX state array in time.

        Args:
            state_data: Current state represented as an MLX array.
            t_start: Initial time point.
            t_end: Desired final time point.

        Returns:
            A tuple containing the state and reached final time.
        """
