"""Defines how boundaries are set using the torch backend.

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from torch import Tensor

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
from .utils import TorchOperatorBase

if TYPE_CHECKING:
    from ...grids.boundaries.axes import BoundariesList, BoundariesSetter
    from ...tools.typing import NumericArray

_logger = logging.getLogger(__name__)
""":class:`logging.Logger`: Logger instance."""


class TorchConstBC1stOrderBoundary(TorchOperatorBase):
    """Class implementing simple first order boundary conditions in torch."""

    const: Tensor
    factor: Tensor

    def __init__(self, bc: ConstBC1stOrderBase, *, dtype: np.dtype):
        super().__init__(dtype=dtype)
        self.bc = bc
        if bc.value_is_linked:
            raise NotImplementedError

        self.i_write = -1 if self.bc.upper else 0
        self.get_virtual_point_data_1storder()

    def get_virtual_point_data_1storder(self):
        """Get the values relevant to calculate the boundary condition."""
        grid = self.bc.grid
        # determine indices into full data array for the data cell near the boundary
        i_lower = 1  # data near lower boundary
        i_upper = grid.shape[self.bc.axis]  # data near upper boundary

        const: int | NumericArray
        factor: int | NumericArray
        if isinstance(self.bc, _PeriodicBC):
            self.i_read = i_lower if self.bc.upper else i_upper
            const = 0
            factor = -1 if self.bc.flip_sign else 1

        elif isinstance(self.bc, DirichletBC):
            self.i_read = i_upper if self.bc.upper else i_lower
            const = 2 * self.bc.value
            factor = np.full_like(const, -1, dtype=self.dtype)

        elif isinstance(self.bc, NeumannBC):
            dx = grid.discretization[self.bc.axis]
            self.i_read = i_upper if self.bc.upper else i_lower
            const = dx * self.bc.value
            factor = np.ones_like(const, dtype=self.dtype)

        elif isinstance(self.bc, MixedBC):
            dx = grid.discretization[self.bc.axis]
            with np.errstate(invalid="ignore"):
                const = np.asarray(
                    2 * dx * self.bc.const / (2 + dx * self.bc.value), dtype=self.dtype
                )
                factor = np.asarray(
                    (2 - dx * self.bc.value) / (2 + dx * self.bc.value),
                    dtype=self.dtype,
                )

            # correct at places of infinite values
            const[~np.isfinite(factor)] = 0
            factor[~np.isfinite(factor)] = -1

            self.i_read = i_upper if self.bc.upper else i_lower
            const = np.array(const, dtype=self.dtype)
            factor = np.array(factor, dtype=self.dtype)

        else:
            msg = f"Unsupported BC {self.bc}"
            raise TypeError(msg)

        # broadcast values to correct shape
        for name, arr in (("const", const), ("factor", factor)):
            arr_np = np.asarray(arr)
            if self.bc.homogeneous:
                # add spatial axes in the boundary to enable broadcasting
                arr_np = arr_np[(...,) + (np.newaxis,) * (grid.num_axes - 1)]
            # make the data available in the kernel
            self.register_array(name, arr_np)

    def forward(self, data_full: Tensor, args: NamedTuple | None = None) -> Tensor:
        """Set the virtual points at the boundary."""
        num_axes = self.bc.grid.num_axes
        normal = self.bc.normal
        axis = self.bc.axis

        # set local boundary conditions at the right place
        if num_axes == 1:
            if normal:
                val_field = data_full[..., axis, self.i_read]
            else:
                val_field = data_full[..., self.i_read]
            data_full[..., self.i_write] = self.const + self.factor * val_field

        elif num_axes == 2:
            # only the virtual points next to valid cells are set, since the values of
            # inhomogeneous conditions do not cover the corners of the full data
            if axis == 0:
                if normal:
                    val_field = data_full[..., axis, self.i_read, 1:-1]
                else:
                    val_field = data_full[..., self.i_read, 1:-1]
                virtual_point = self.const + self.factor * val_field
                data_full[..., self.i_write, 1:-1] = virtual_point

            elif axis == 1:
                if normal:
                    val_field = data_full[..., axis, 1:-1, self.i_read]
                else:
                    val_field = data_full[..., 1:-1, self.i_read]
                virtual_point = self.const + self.factor * val_field
                data_full[..., 1:-1, self.i_write] = virtual_point

        elif num_axes == 3:
            if axis == 0:
                if normal:
                    val_field = data_full[..., axis, self.i_read, 1:-1, 1:-1]
                else:
                    val_field = data_full[..., self.i_read, 1:-1, 1:-1]
                virtual_point = self.const + self.factor * val_field
                data_full[..., self.i_write, 1:-1, 1:-1] = virtual_point

            elif axis == 1:
                if normal:
                    val_field = data_full[..., axis, 1:-1, self.i_read, 1:-1]
                else:
                    val_field = data_full[..., 1:-1, self.i_read, 1:-1]
                virtual_point = self.const + self.factor * val_field
                data_full[..., 1:-1, self.i_write, 1:-1] = virtual_point

            elif axis == 2:
                if normal:
                    val_field = data_full[..., axis, 1:-1, 1:-1, self.i_read]
                else:
                    val_field = data_full[..., 1:-1, 1:-1, self.i_read]
                virtual_point = self.const + self.factor * val_field
                data_full[..., 1:-1, 1:-1, self.i_write] = virtual_point

        else:
            raise NotImplementedError
        return data_full


class TorchConstBC2ndOrderBoundary(TorchOperatorBase):
    """Class implementing simple second order boundary conditions in torch."""

    value: Tensor
    f1: float | Tensor
    f2: float | Tensor

    def __init__(self, bc: ConstBC2ndOrderBase, *, dtype: np.dtype):
        super().__init__(dtype=dtype)
        self.bc = bc
        if bc.value_is_linked:
            raise NotImplementedError

        self.i_write = -1 if self.bc.upper else 0
        self.get_virtual_point_data_2ndorder()

    def get_virtual_point_data_2ndorder(self):
        """Get the values relevant to calculate the boundary condition."""
        grid = self.bc.grid

        if isinstance(self.bc, CurvatureBC):
            size = self.bc.grid.shape[self.bc.axis]
            dx = self.bc.grid.discretization[self.bc.axis]

            if size < 2:
                msg = "Need at least 2 support points for curvature boundary condition"
                raise RuntimeError(msg)

            value = np.asarray(self.bc.value * dx**2)
            if grid.num_axes == 1:
                self.f1 = 2.0
                self.f2 = -1.0
            elif grid.num_axes == 2:
                self.register_array("f1", np.atleast_1d(2.0))
                self.register_array("f2", np.atleast_1d(-1.0))
            else:
                raise NotImplementedError

            if self.bc.upper:
                self.i1, self.i2 = -2, -3
            else:
                self.i1, self.i2 = 1, 2
        else:
            msg = f"Unsupported BC {self.bc}"
            raise TypeError(msg)

        # broadcast values to correct shape
        if self.bc.homogeneous:
            # add spatial axes in the boundary to enable broadcasting
            value = value[(...,) + (np.newaxis,) * (grid.num_axes - 1)]
        # make the data available in the kernel
        self.register_array("value", value)

    def forward(self, data_full: Tensor, args: NamedTuple | None = None) -> Tensor:
        """Set the virtual points at the boundary."""
        num_axes = self.bc.grid.num_axes
        normal = self.bc.normal
        axis = self.bc.axis

        # set local boundary conditions at the right place
        if num_axes == 1:
            if normal:
                val1 = data_full[..., axis, self.i1]
                val2 = data_full[..., axis, self.i2]
            else:
                val1 = data_full[..., self.i1]
                val2 = data_full[..., self.i2]

            data_full[..., self.i_write] = self.value + self.f1 * val1 + self.f2 * val2

        elif num_axes == 2:
            if axis == 0:
                if normal:
                    val1 = data_full[..., axis, self.i1, 1:-1]
                    val2 = data_full[..., axis, self.i2, 1:-1]
                else:
                    val1 = data_full[..., self.i1, 1:-1]
                    val2 = data_full[..., self.i2, 1:-1]
                virtual_point = self.value + self.f1 * val1 + self.f2 * val2
                data_full[..., self.i_write, 1:-1] = virtual_point

            elif axis == 1:
                if normal:
                    val1 = data_full[..., axis, 1:-1, self.i1]
                    val2 = data_full[..., axis, 1:-1, self.i2]
                else:
                    val1 = data_full[..., 1:-1, self.i1]
                    val2 = data_full[..., 1:-1, self.i2]
                virtual_point = self.value + self.f1 * val1 + self.f2 * val2
                data_full[..., 1:-1, self.i_write] = virtual_point

        else:
            raise NotImplementedError
        return data_full


class TorchExpressionBCBoundary(TorchOperatorBase):
    """Class implementing expression-based boundary conditions in torch."""

    def __init__(self, bc: ExpressionBC, *, dtype: np.dtype):
        super().__init__(dtype=dtype)
        self.bc = bc

        self.i_write = -1 if bc.upper else 0
        self.i_read = bc._get_value_cell_index(with_ghost_cells=True)

        # boundary coordinates stored as numpy arrays
        bc_coords_np = np.moveaxis(
            bc.grid._boundary_coordinates(axis=bc.axis, upper=bc.upper), -1, 0
        )
        self._bc_coords_np = [
            np.asarray(bc_coords_np[i]) for i in range(bc.grid.num_axes)
        ]

        # convert boundary coordinates to registered tensors
        for i, coords in enumerate(bc_coords_np):
            self.register_array(f"c{i}", np.asarray(coords, dtype=dtype))

        # save additional information
        self.dx = dtype.type(bc.grid.discretization[bc.axis])
        self.warn_t_missing = (not bc._is_func) and bc._func_expression.depends_on("t")

        # get a concrete callable that torch.compile can trace through
        if bc._is_func:
            # user-supplied callable: use it directly
            self.func = bc._make_function()
        else:
            # sympy expression: get a concrete lambda via numpy lambdify.
            # Avoids the hash-based caching in ScalarExpression.__call__ which
            # torch.compile's fullgraph mode cannot inline.
            self.func = bc._func_expression.get_function(
                backend="torch", single_arg=False
            )

    def forward(self, data_full: Tensor, args: NamedTuple | None = None) -> Tensor:
        """Set the virtual points at the boundary."""
        bc = self.bc
        num_axes = bc.grid.num_axes
        axis = bc.axis
        i_read = self.i_read

        # extract time for handling time-dependent BCs
        if args is None or not hasattr(args, "t"):
            if self.warn_t_missing:
                _logger.warning(
                    "Require value for `t` for time-dependent BC. The value must be "
                    "passed explicitly as a NamedTuple via `args` when calling a "
                    "differential operator."
                )
            t: float | torch.Tensor = 0.0
        else:
            t = torch.as_tensor(args.t)

        if num_axes == 1:
            val_field = data_full[..., i_read]
            result = self.func(val_field, self.dx, self.c0, t)
            data_full[..., self.i_write] = result

        elif num_axes == 2:
            if axis == 0:
                val_field = data_full[..., i_read, 1:-1]
                result = self.func(val_field, self.dx, self.c0, self.c1, t)
                data_full[..., self.i_write, 1:-1] = result
            elif axis == 1:
                val_field = data_full[..., 1:-1, i_read]
                result = self.func(val_field, self.dx, self.c0, self.c1, t)
                data_full[..., 1:-1, self.i_write] = result

        elif num_axes == 3:
            if axis == 0:
                val_field = data_full[..., i_read, 1:-1, 1:-1]
                result = self.func(val_field, self.dx, self.c0, self.c1, self.c2, t)
                data_full[..., self.i_write, 1:-1, 1:-1] = result
            elif axis == 1:
                val_field = data_full[..., 1:-1, i_read, 1:-1]
                result = self.func(val_field, self.dx, self.c0, self.c1, self.c2, t)
                data_full[..., 1:-1, self.i_write, 1:-1] = result
            elif axis == 2:
                val_field = data_full[..., 1:-1, 1:-1, i_read]
                result = self.func(val_field, self.dx, self.c0, self.c1, self.c2, t)
                data_full[..., 1:-1, 1:-1, self.i_write] = result

        else:
            raise NotImplementedError
        return data_full


def make_local_ghost_cell_setter(bc: BCBase, *, dtype: np.dtype) -> torch.nn.Module:
    """Return function that sets virtual points for a local BC.

    Args:
        bc (:class:`~pde.grids.boundaries.local.BCBase`):
            Defines the boundary conditions for a particular side, for which the setter
            should be defined.
        dtype:
            The dtype of the data

    Returns:
        function: A function that takes the full data array
    """
    # if isinstance(bc, UserBCBase):
    #     return _make_user_virtual_point_evaluator(bc)
    if isinstance(bc, ExpressionBC):
        return TorchExpressionBCBoundary(bc, dtype=dtype)
    if isinstance(bc, ConstBC1stOrderBase):
        return TorchConstBC1stOrderBoundary(bc, dtype=dtype)
    if isinstance(bc, ConstBC2ndOrderBase):
        return TorchConstBC2ndOrderBoundary(bc, dtype=dtype)
    msg = f"Cannot handle local boundary {bc.__class__}"
    raise NotImplementedError(msg)


class TorchGhostCellSetter(torch.nn.Module):
    """Return function that sets virtual points for a local BC."""

    def __init__(self, bcs: BoundariesList, *, dtype: np.dtype):
        """
        Args:
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesList`):
                The boundary conditions applied to the field.
            dtype:
                The dtype of the data
        """
        super().__init__()
        self.ghost_cell_setters = torch.nn.ModuleList(
            [
                make_local_ghost_cell_setter(bc_local, dtype=dtype)
                for bc_axis in bcs
                for bc_local in bc_axis
            ]
        )

    def forward(self, data_full: Tensor, args: NamedTuple | None = None) -> Tensor:
        """Set the virtual points at all boundaries."""
        for set_ghost_cells in self.ghost_cell_setters:
            set_ghost_cells(data_full, args=args)
        return data_full


class TorchBoundariesSetter(torch.nn.Module):
    """Return function that uses a user function to set all BCs"""

    def __init__(self, bcs: BoundariesSetter, *, dtype: np.dtype):
        """
        Args:
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesSetter`):
                The boundary conditions applied to the field.
            dtype (:class:`numpy.dtype`):
                Data type used by the Torch boundary setter.
        """
        super().__init__()
        # Store the user setter directly without compilation
        # User functions may not be compatible with torch.compile tracing
        self.set_ghost_cells = bcs._setter

    def forward(self, data_full: Tensor, args: NamedTuple | None = None) -> Tensor:
        """Set the virtual points at all boundaries."""
        self.set_ghost_cells(data_full, args=args)  # type: ignore
        return data_full
