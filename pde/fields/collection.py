"""Defines a collection of fields to represent multiple fields defined on a common grid.

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from ..tools.docstrings import fill_in_docstring
from ..tools.misc import number_array
from ..tools.plotting import PlotReference, plot_on_axes, plot_on_figure
from .base import FieldBase
from .datafield_base import DataFieldBase
from .scalar import ScalarField

if TYPE_CHECKING:
    from numpy.typing import DTypeLike

    from ..grids.base import GridBase
    from ..tools.typing import Number, NumberOrArray, NumericArray


class FieldCollection(FieldBase):
    """Collection of fields defined on the same grid.

    Note:
        Collections are initialized with a list of individual fields, whose data is
        copied into the collection, so that changing the original fields will not change
        the collection. All fields in a collection must have the same data type. This
        might lead to up-casting, where for instance a combination of a real-valued and
        a complex-valued field will be both stored as complex fields.
    """

    def __init__(
        self,
        fields: Sequence[DataFieldBase] | Mapping[str, DataFieldBase],
        *,
        label: str | None = None,
        labels: list[str | None] | _FieldLabels | None = None,
        dtype: DTypeLike | None = None,
        copy_fields: bool | None = None,
    ):
        """
        Args:
            fields (sequence of :class:`~pde.fields.datafield_base.DataFieldBase`):
                Sequence or mapping of the individual fields. If a mapping is used, the
                keys set the names of the individual fields.
            label (str):
                Label of the field collection
            labels (list of str):
                Labels of the individual fields. If omitted, the labels from the
                `fields` argument are used.
            dtype (numpy dtype):
                The data type of the field. All the numpy dtypes are supported. If
                omitted, it will be  automatically determined from the given fields.
            copy_fields (bool):
                Deprecated option.
        """
        if isinstance(fields, FieldCollection):
            # support assigning a field collection for convenience
            fields = fields.fields
        elif isinstance(fields, Mapping):
            # support setting fields using a mapping
            if labels is not None:
                self._logger.warning("`labels` argument is ignored")
            labels = list(fields.keys())
            fields = list(fields.values())

        if len(fields) == 0:
            msg = "At least one field must be defined"
            raise ValueError(msg)

        # `copy_fields` is deprecated since 2026-09-26
        if copy_fields is not None:
            warnings.warn(
                "The `copy_fields` argument is deprecated and linking fields is no "
                "longer supported.",
                DeprecationWarning,
                stacklevel=2,
            )

        # check if grids are compatible
        grid = fields[0].grid
        if any(grid != f.grid for f in fields[1:]):
            grids = [f.grid for f in fields]
            msg = f"Grids are incompatible: {grids}"
            raise RuntimeError(msg)

        # collect data from individual fields and store it in a flattened array
        fields_data: list[NumericArray] = []
        self._slices: list[slice] = []
        for field in fields:
            if not isinstance(field, DataFieldBase):
                msg = (
                    "Individual fields must be of type `DataFieldBase`. Field "
                    "collections cannot be nested."
                )
                raise TypeError(msg)
            start = len(fields_data)
            this_data = field._data_flat
            fields_data.extend(this_data)
            self._slices.append(slice(start, len(fields_data)))

        # initialize the data from the individual fields
        data_arr = number_array(fields_data, dtype=dtype, copy=True)
        self.data_shape = (len(data_arr),)

        # initialize the class
        super().__init__(grid, data_arr, label=label)

        # link the data of the original fields back to self._data
        self._fields = []
        for i, external_field in enumerate(fields):
            # generate internal field object
            data_shape = external_field._data_full.shape
            internal_field = external_field.__class__(
                self.grid,
                data=self._data_full[self._slices[i]].reshape(data_shape),
                label=external_field.label,
                dtype=self.dtype,
                with_ghost_cells=True,
            )
            # check whether the field data is based on our data field
            if not np.may_share_memory(internal_field._data_full, self._data_full):
                msg = "Spurious copy of data detected!"
                raise RuntimeError(msg)
            self._fields.append(internal_field)

        if labels is not None:
            self.labels = labels  # type: ignore

    def __repr__(self):
        """Return instance as string."""
        fields = []
        for f in self.fields:
            name = f.__class__.__name__
            if f.label:
                fields.append(f'{name}(..., label="{f.label}")')
            else:
                fields.append(f"{name}(...)")
        return f"{self.__class__.__name__}({', '.join(fields)})"

    def __len__(self):
        """Return the number of stored fields."""
        return len(self.fields)

    def __iter__(self) -> Iterator[DataFieldBase]:
        """Return iterator over the actual fields."""
        return iter(self.fields)

    @overload
    def __getitem__(self, index: int | str) -> DataFieldBase: ...

    @overload
    def __getitem__(self, index: slice) -> FieldCollection: ...

    def __getitem__(self, index: int | str | slice) -> DataFieldBase | FieldCollection:
        """Returns one or many fields from the collection.

        If `index` is an integer or string, the field at this position or with this
        label is returned, respectively. If `index` is a :class:`slice`, a collection is
        returned. In this case the field data is copied.
        """
        if isinstance(index, (int, np.integer)):
            # simple numerical index -> return single field
            return self.fields[index]

        if isinstance(index, str):
            # index specifying the label of the field -> return a single field
            for field in self.fields:
                if field.label == index:
                    return field
            msg = f"No field with name `{index}`"
            raise KeyError(msg)

        if isinstance(index, slice):
            # range of indices -> collection is returned
            return FieldCollection(self.fields[index])

        msg = f"Unsupported index `{index}`"
        raise TypeError(msg)

    def __setitem__(self, index: int | str, value: NumberOrArray):
        """Set the value of a specific field.

        Args:
            index (int or str):
                Determines which field is updated. If `index` is an integer it specifies
                the position of the field that will be updated. If `index` is a string,
                the first field with this name will be updated.
            value (float or :class:`~numpy.ndarray`):
                The updated value(s) of the chosen field.
        """
        # We need to load the field and set data explicitly
        # WARNING: Do not use `self.fields[index] = value`, since this would
        # break the connection between the data fields
        if isinstance(index, (int, np.integer)):
            # simple numerical index
            self.fields[index].data = value

        elif isinstance(index, str):
            # index specifying the label of the field
            for field in self.fields:
                if field.label == index:
                    field.data = value
                    break  # indicates that a field has been found
            else:
                msg = f"No field with name `{index}`"
                raise KeyError(msg)

        else:
            msg = f"Unsupported index `{index}`"
            raise TypeError(msg)

    @property
    def fields(self) -> list[DataFieldBase]:
        """list: the fields of this collection"""
        # return shallow copy of list so the internal list is not modified accidentally
        return self._fields[:]

    @property
    def labels(self) -> _FieldLabels:
        """:class:`_FieldLabels`: the labels of all fields.

        Note:
            The attribute returns a special class :class:`_FieldLabels` to allow
            specific manipulations of the field labels. The returned object behaves
            much like a list, but assigning values will modify the labels of the fields
            in the collection.
        """
        return _FieldLabels(self)

    @labels.setter
    def labels(self, values: list[str | None]):
        """Sets the labels of all fields."""
        if len(values) != len(self):
            msg = "Require a label for each field"
            raise ValueError(msg)
        for field, value in zip(self.fields, values, strict=False):
            field.label = value

    def __eq__(self, other):
        """Test fields for equality, ignoring the label."""
        if not isinstance(other, self.__class__):
            return NotImplemented
        return self.fields == other.fields

    @classmethod
    def from_state(
        cls,
        attributes: dict[str, Any],
        data: NumericArray | Literal["empty", "zeros", "ones"] | None = None,
    ) -> FieldCollection:
        """Create a field collection from given state.

        Args:
            attributes (dict):
                The attributes that describe the current instance
            data (:class:`~numpy.ndarray`, optional):
                Data values at support points of the grid defining all fields
        """
        if "class" in attributes:
            class_name = attributes.pop("class")
            assert class_name == cls.__name__

        # restore the individual fields (without data)
        fields = [
            FieldBase.from_state(field_state)
            for field_state in attributes.pop("fields")
        ]

        # create the collection
        collection = cls(fields, **attributes)  # type: ignore

        if data is None:
            pass  # data will not be set
        elif isinstance(data, str):
            if data == "empty":
                pass  # data will not be set
            elif data == "zeros":
                collection.data = 0
            elif data == "ones":
                collection.data = 1
            else:
                msg = f"Data `{data}` is not accepted."
                raise ValueError(msg)
        else:
            collection.data = np.asanyarray(data)  # set the data of all fields

        return collection

    @classmethod
    def from_data(
        cls,
        field_classes,
        grid: GridBase,
        data: NumericArray,
        *,
        with_ghost_cells: bool = True,
        label: str | None = None,
        labels: list[str | None] | _FieldLabels | None = None,
        dtype: DTypeLike | None = None,
    ) -> FieldCollection:
        """Create a field collection from classes and data.

        Args:
            field_classes (list):
                List of the classes that define the individual fields
            data (:class:`~numpy.ndarray`, optional):
                Data values of all fields at support points of the grid
            grid (:class:`~pde.grids.base.GridBase`):
                Grid defining the space on which this field is defined.
            with_ghost_cells (bool):
                Indicates whether the ghost cells are included in data
            label (str):
                Label of the field collection
            labels (list of str):
                Labels of the individual fields. If omitted, the labels from the
                `fields` argument are used.
            dtype (numpy dtype):
                The data type of the field. All the numpy dtypes are supported. If
                omitted, it will be determined from `data` automatically.
        """
        data = np.asanyarray(data)
        # extract data from individual fields
        fields = []
        start = 0
        for field_class in field_classes:
            if not issubclass(field_class, DataFieldBase):
                msg = "Individual fields must be of type DataFieldBase."
                raise TypeError(msg)
            field = field_class(grid, dtype=data.dtype)
            end = start + grid.dim**field.rank
            if with_ghost_cells:
                field._data_flat = data[start:end]
            else:
                field.data.flat = data[start:end].flat
            fields.append(field)
            start = end

        return cls(fields, label=label, labels=labels, dtype=dtype)

    @classmethod
    def _from_hdf_dataset(cls, dataset) -> FieldCollection:
        """Construct the class by reading data from an hdf5 dataset."""
        # copy attributes from hdf
        attributes = dict(dataset.attrs)

        # determine class
        class_name = json.loads(attributes.pop("class"))
        assert class_name == cls.__name__

        # determine the fields
        field_attrs = json.loads(attributes.pop("fields"))
        fields = [
            DataFieldBase._from_hdf_dataset(dataset[f"field_{i}"])
            for i in range(len(field_attrs))
        ]

        # unserialize remaining attributes
        attributes = cls.unserialize_attributes(attributes)
        return cls(fields, **attributes)  # type: ignore

    def _write_hdf_dataset(self, hdf_path, key: str | None = None) -> None:
        """Write data to an HDF5 group, optionally in a named subgroup.

        Args:
            hdf_path: The group in which the collection is written.
            key (str, optional): Name of a subgroup to create.
        """
        if key is not None:
            hdf_path = hdf_path.create_group(key)

        # write attributes of the collection
        for key, value in self.attributes_serialized.items():
            hdf_path.attrs[key] = value

        # write individual fields
        for i, field in enumerate(self.fields):
            field._write_hdf_dataset(hdf_path, f"field_{i}")

    def assert_field_compatible(self, other: FieldBase, accept_scalar: bool = False):
        """Checks whether `other` is compatible with the current field.

        Args:
            other (FieldBase): Other field this is compared to
            accept_scalar (bool, optional): Determines whether it is acceptable
                that `other` is an instance of
                :class:`~pde.fields.scalar.ScalarField`.
        """
        super().assert_field_compatible(other, accept_scalar=accept_scalar)

        # check whether all sub fields are compatible
        if isinstance(other, FieldCollection):
            for f1, f2 in zip(self, other, strict=False):
                f1.assert_field_compatible(f2, accept_scalar=accept_scalar)

    @classmethod
    @fill_in_docstring
    def from_scalar_expressions(
        cls,
        grid: GridBase,
        expressions: Sequence[str],
        *,
        user_funcs: dict[str, Callable] | None = None,
        consts: dict[str, NumberOrArray | DataFieldBase] | None = None,
        label: str | None = None,
        labels: Sequence[str] | None = None,
        dtype: DTypeLike | None = None,
    ) -> FieldCollection:
        """Create a field collection on a grid from given expressions.

        Warning:
            {WARNING_EXEC}

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                Grid defining the space on which this field is defined
            expressions (list of str):
                A list of mathematical expression, one for each field in the collection.
                The expressions determine the values as a function of the position on
                the grid. The expressions may contain standard mathematical functions
                and they may depend on the axes labels of the grid.
                More information can be found in the
                :ref:`expression documentation <documentation-expressions>`.
            user_funcs (dict, optional):
                A dictionary with user defined functions that can be used in the
                expression
            consts (dict, optional):
                A dictionary with user defined constants that can be used in the
                expression. The values of these constants should either be numbers or
                :class:`~numpy.ndarray`.
            label (str, optional):
                Name of the whole collection
            labels (list of str, optional):
                Names of the individual fields
            dtype (numpy dtype):
                The data type of the field. All the numpy dtypes are supported. If
                omitted, it will be determined from `data` automatically.
        """
        if isinstance(expressions, str):
            expressions = [expressions]
        if labels is None:
            labels = [None] * len(expressions)  # type: ignore

        # evaluate all expressions at all points
        fields = [
            ScalarField.from_expression(
                grid,
                expression,
                user_funcs=user_funcs,
                consts=consts,
                label=sublabel,
                dtype=dtype,
            )
            for expression, sublabel in zip(expressions, labels, strict=False)
        ]

        # create vector field from the data
        return cls(fields=fields, label=label)

    @classmethod
    def scalar_random_uniform(
        cls,
        num_fields: int,
        grid: GridBase,
        vmin: float = 0,
        vmax: float = 1,
        *,
        label: str | None = None,
        labels: Sequence[str] | None = None,
        rng: np.random.Generator | None = None,
    ) -> FieldCollection:
        """Create scalar fields with random values between `vmin` and `vmax`

        Args:
            num_fields (int):
                The number of fields to create
            grid (:class:`~pde.grids.base.GridBase`):
                Grid defining the space on which the fields are defined
            vmin (float):
                Lower bound. Can be complex to create complex fields
            vmax (float):
                Upper bound. Can be complex to create complex fields
            label (str, optional):
                Name of the field collection
            labels (list of str, optional):
                Names of the individual fields
            rng (:class:`~numpy.random.Generator`):
                Random number generator (default: :func:`~numpy.random.default_rng()`)
        """
        if labels is None:
            labels = [None] * num_fields  # type: ignore
        return cls(
            [
                ScalarField.random_uniform(grid, vmin, vmax, label=labels[i], rng=rng)
                for i in range(num_fields)
            ],
            label=label,
        )

    @classmethod
    def scalar_random_normal(
        cls,
        num_fields: int,
        grid: GridBase,
        mean: float = 0,
        std: float = 1,
        *,
        label: str | None = None,
        labels: Sequence[str] | None = None,
        **kwargs,
    ) -> FieldCollection:
        r"""Creates Gaussian random fields with normal distributed random values.

        Details of methods and additional options are described in
        :func:`~pde.fields.datafield_base.DataFieldBase.random_normal`.

        Args:
            num_fields (int):
                The number of fields to create
            grid (:class:`~pde.grids.base.GridBase`):
                Grid defining the space on which this field is defined
            mean (float):
                Mean of the Gaussian distribution
            std (float):
                Standard deviation of the Gaussian distribution
            label (str, optional):
                Name of the returned field
            labels (list of str, optional):
                Names of the individual fields
            rng (:class:`~numpy.random.Generator`):
                Random number generator (default: :func:`~numpy.random.default_rng()`)
            **kwargs:
                Additional parameters can affect details of the correlation function.
        """
        if labels is None:
            labels = [None] * num_fields  # type: ignore
        return cls(
            [
                ScalarField.random_normal(grid, mean, std, label=labels[i], **kwargs)
                for i in range(num_fields)
            ],
            label=label,
        )

    @property
    def attributes(self) -> dict[str, Any]:
        """dict: describes the state of the instance (without the data)"""
        results = super().attributes

        # store the attributes of the individual fields in a separate attribute
        results["fields"] = [f.attributes for f in self.fields]

        # the grid information does not need to be stored since it is included in the
        # attributes of the individual fields
        del results["grid"]

        return results

    @property
    def attributes_serialized(self) -> dict[str, str]:
        """dict: serialized version of the attributes"""
        results = {}
        for key, value in self.attributes.items():
            if key == "fields":
                fields = [f.attributes_serialized for f in self.fields]
                results[key] = json.dumps(fields)
            elif key == "dtype":
                results[key] = json.dumps(value.str)
            else:
                results[key] = json.dumps(value)
        return results

    @classmethod
    def unserialize_attributes(cls, attributes: dict[str, str]) -> dict[str, Any]:
        """Unserializes the given attributes.

        Args:
            attributes (dict):
                The serialized attributes

        Returns:
            dict: The unserialized attributes
        """
        results = {}
        for key, value in attributes.items():
            if key == "fields":
                results[key] = [
                    FieldBase.unserialize_attributes(attrs)
                    for attrs in json.loads(value)
                ]
            else:
                results[key] = json.loads(value)
        return results

    def copy(
        self: FieldCollection,
        *,
        label: str | None = None,
        dtype: DTypeLike | None = None,
    ) -> FieldCollection:
        """Return a copy of the data, but not of the grid.

        Args:
            label (str, optional):
                Name of the returned field
            dtype (numpy dtype):
                The data type of the field. If omitted, it will be determined from
                `data` automatically.
        """
        if label is None:
            label = self.label
        fields = [f.copy() for f in self.fields]

        # create the collection from the copied fields
        return self.__class__(fields, label=label, dtype=dtype)

    def append(
        self,
        *fields: DataFieldBase | FieldCollection,
        label: str | None = None,
    ) -> FieldCollection:
        """Create new collection with appended field(s)

        Warning:
            Appending fields requires a full copy of the data. Moreover, links to other
            fields will not be copied, but these links stay with the original
            collection.

        Args:
            *fields (`~pde.fields.datafield_base.DataFieldBase`):
                Sequence of single fields or a `~pde.fields.collection.FieldCollection`
                that will be appended to the fields in the current collection. The data
                of all fields will be copied.
            label (str):
                Label of the new field collection. If omitted, the current label is used

        Returns:
            :class:`~pde.fields.collection.FieldCollection`: A new field collection,
            which combines the current one with fields given by `fields`.
        """
        # copy fields and labels
        _fields, _labels = self.fields[:], list(self.labels)
        for field in fields:
            if isinstance(field, FieldCollection):
                _fields.extend(field.fields)
                _labels.extend(field.labels)
            else:
                _fields.append(field)
                _labels.append(field.label)

        return FieldCollection(
            _fields, label=self.label if label is None else label, labels=_labels
        )

    def _apply_to_fields(
        self,
        func: Callable[[DataFieldBase], DataFieldBase],
        *,
        label: str | None = None,
    ) -> FieldCollection:
        """Apply function to every individual field.

        Args:
            func (callable):
                Function applied to every field of this collections
            label (str, optional):
                Name of the returned collection. If omitted, the current label is used.

        Returns:
            :class:`~pde.fields.collection.FieldCollection`: Modified fields
        """
        if label is None:
            label = self.label
        fields = [func(fields) for fields in self.fields]
        return self.__class__(fields, label=label)

    def _unary_operation(self: FieldCollection, op: Callable) -> FieldCollection:
        """Perform an unary operation on this field collection.

        Args:
            op (callable):
                A function calculating the result

        Returns:
            FieldBase: An field that contains the result of the operation.
        """
        fields = [fields._unary_operation(op) for fields in self.fields]
        return self.__class__(fields, label=self.label)

    def interpolate_to_grid(
        self,
        grid: GridBase,
        *,
        fill: Number | None = None,
        label: str | None = None,
    ) -> FieldCollection:
        """Interpolate the data of this field collection to another grid.

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                The grid of the new field onto which the current field is
                interpolated.
            fill (Number, optional):
                Determines how values out of bounds are handled. If `None`, a
                `ValueError` is raised when out-of-bounds points are requested.
                Otherwise, the given value is returned.
            label (str, optional):
                Name of the returned field collection

        Returns:
            :class:`~pde.fields.collection.FieldCollection`: Interpolated data
        """
        return self._apply_to_fields(
            lambda f: f.interpolate_to_grid(grid, fill=fill), label=label
        )

    def smooth(
        self,
        sigma: float = 1,
        *,
        out: FieldCollection | None = None,
        label: str | None = None,
    ) -> FieldCollection:
        """Applies Gaussian smoothing with the given standard deviation.

        This function respects periodic boundary conditions of the underlying
        grid, using reflection when no periodicity is specified.

        Args:
            sigma (float):
                Gives the standard deviation of the smoothing in real length units
                (default: 1)
            out (FieldCollection, optional):
                Optional field into which the smoothed data is stored
            label (str, optional):
                Name of the returned field

        Returns:
            :class:`~pde.fields.collection.FieldCollection`:
                Smoothed data, stored at `out` if given.
        """
        # allocate memory for storing output
        if out is None:
            out = self.copy(label=label)
        else:
            self.assert_field_compatible(out)
            if label:
                out.label = label

        # apply Gaussian smoothing for each axis
        for f_in, f_out in zip(self, out, strict=False):
            f_in.smooth(sigma=sigma, out=f_out)

        return out

    @property
    def integrals(self) -> list:
        """Integrals of all fields."""
        return [field.integral for field in self]

    @property
    def averages(self) -> list:
        """Averages of all fields."""
        return [field.average for field in self]

    @property
    def magnitudes(self) -> NumericArray:
        """:class:`~numpy.ndarray`: scalar magnitudes of all fields."""
        return np.array([field.magnitude for field in self])

    def project(
        self,
        axes: int | str | Sequence[int | str],
        *,
        label: str | None = None,
        **kwargs,
    ) -> FieldCollection:
        """Project fields along given axes.

        This is currently only implemented for scalar fields. If any field in the
        collection has higher rank, the entire process fails.

        Args:
            axes (list of int or str):
                The names of the axes that are removed by the projection operation. The
                valid names for a given grid are the ones in the
                :attr:`~pde.grids.base.GridBase.axes` attribute.
            label (str, optional):
                Name of the returned collection. If omitted, the current label is used.
            **kwargs:
                Additional arguments forwarded to the projection method. In particular,
                this allows selecting a projection method.

        Returns:
            :class:`~pde.fields.collection.FieldCollection`:
                The projected data of all fields on a subgrid of the original grid.
        """
        if not all(isinstance(f, ScalarField) for f in self):
            msg = "All fields must be scalar fields to project data"
            raise TypeError(msg)
        return self._apply_to_fields(lambda f: f.project(axes, **kwargs), label=label)  # type: ignore

    def slice(
        self, position: dict[int | str, float], *, label: str | None = None, **kwargs
    ) -> FieldCollection:
        """Slice all fields at a given position.

        This is currently only implemented for scalar fields. If any field in the
        collection has higher rank, the entire process fails.

        Args:
            position (dict):
                Determines the location of the slice using a dictionary supplying
                coordinate values for a subset of axes. Axes not mentioned in the
                dictionary are retained and form the slice. For instance, in a 2D
                Cartesian grid, `position = {'x': 1}` slices along the y-direction at
                x=1. Additionally, the special positions 'low', 'mid', and 'high' are
                supported to reference relative positions along the axis.
            label (str, optional):
                Name of the returned collection. If omitted, the current label is used.
            **kwargs:
                Additional arguments forwarded to the slicing method (e.g., method).

        Returns:
            :class:`~pde.fields.collection.FieldCollection`:
                The projected data of all fields on a subgrid of the original grid.
        """
        if not all(isinstance(f, ScalarField) for f in self):
            msg = "All fields must be scalar fields to slice data"
            raise TypeError(msg)
        return self._apply_to_fields(lambda f: f.slice(position, **kwargs), label=label)  # type: ignore

    def get_line_data(  # type: ignore
        self,
        index: int = 0,
        scalar: str = "auto",
        extract: str = "auto",
    ) -> dict[str, Any]:
        r"""Return data for a line plot of the field.

        Args:
            index (int):
                Index of the field whose data is returned
            scalar (str or int):
                The method for extracting scalars as described in
                :meth:`~pde.fields.datafield_base.DataFieldBase.to_scalar`.
            extract (str):
                The method used for extracting the line data. See the docstring
                of the grid method `get_line_data` to find supported values.

        Returns:
            dict: Information useful for performing a line plot of the field
        """
        return self[index].get_line_data(scalar=scalar, extract=extract)

    def get_image_data(self, index: int = 0, **kwargs) -> dict[str, Any]:
        r"""Return data for plotting an image of the field.

        Args:
            index (int): Index of the field whose data is returned
            **kwargs: Arguments forwarded to the `get_image_data` method

        Returns:
            dict: Information useful for plotting an image of the field
        """
        return self[index].get_image_data(**kwargs)

    def _get_merged_image_data(
        self,
        colors: list[str] | None = None,
        projection: Literal["max", "mean", "min", "product", "sum"] = "min",
        *,
        background_color: str = "w",
        inverse_projection: bool = False,
        transpose: bool = False,
        vmin: float | list[float | None] | None = None,
        vmax: float | list[float | None] | None = None,
    ) -> tuple[NumericArray, dict[str, Any]]:
        """Obtain data required for a merged plot.

        Args:
            colors (list):
                Colors used for each color channel. This can either be a matplotlib
                colormap used for mapping the channels or a single matplotlib color used
                to interpolate between the background.
            projection (str):
                Defines a projection determining how different colors are merged.
                Possible options are "max", "mean", "min", "product", and "sum".
            inverse_projection (bool):
                Inverses colors before applying the projection. Can be useful for dark
                color maps and black backgrounds.
            background_color (str):
                Defines the background color corresponding to vanishing values. Not used
                for colormaps specified in `colors`.
            transpose (bool):
                Determines whether the transpose of the data is plotted
            vmin (float or list of float or None):
                Lower bound of the value range for each color channel. If `None`,
                the minimum value is determined from the corresponding field.
            vmax (float or list of float or None):
                Upper bound of the value range for each color channel. If `None`,
                the maximum value is determined from the corresponding field.

        Returns:
            tuple: a :class:`~numpy.ndarray` of the merged data together with a dict of
            additional information, e.g., about the extent and the axes.
        """
        from matplotlib import cm, colormaps
        from matplotlib.colors import LinearSegmentedColormap, Normalize

        num_fields = len(self)
        if colors is None:
            colors = [f"C{i}" for i in range(num_fields)]
        if not hasattr(vmin, "__iter__"):
            vmin = [vmin] * num_fields
        if not hasattr(vmax, "__iter__"):
            vmax = [vmax] * num_fields

        # compile image data for all channels
        data = []
        for i, f in enumerate(self):
            field_data = f.get_image_data(transpose=transpose)
            norm = Normalize(vmin=vmin[i], vmax=vmax[i], clip=True)  # type: ignore
            try:
                cmap = colormaps.get_cmap(colors[i])
            except ValueError:
                cmap = LinearSegmentedColormap.from_list(
                    "", [background_color, colors[i]]
                )
            m = cm.ScalarMappable(norm=norm, cmap=cmap)
            data.append(m.to_rgba(field_data["data"].T))
        arr = np.array(data)

        # combine the images
        if inverse_projection:
            arr = 1 - arr
        if projection == "max":
            rgb_arr = np.max(arr, axis=0)
        elif projection == "mean":
            rgb_arr = np.mean(arr, axis=0)
        elif projection == "min":
            rgb_arr = np.min(arr, axis=0)
        elif projection == "product":
            rgb_arr = np.prod(arr, axis=0)
        elif projection == "sum":
            rgb_arr = np.sum(arr, axis=0)
        else:
            msg = f"Undefined projection `{projection}`"
            raise ValueError(msg)
        if inverse_projection:
            rgb_arr = 1 - rgb_arr

        return rgb_arr, field_data

    @plot_on_axes(update_method="_update_merged_image_plot")
    def _plot_merged_image(
        self,
        ax,
        colors: list[str] | None = None,
        projection: Literal["max", "mean", "min", "product", "sum"] = "max",
        inverse_projection: bool = False,
        background_color: str = "w",
        transpose: bool = False,
        vmin: float | list[float | None] | None = None,
        vmax: float | list[float | None] | None = None,
        **kwargs,
    ) -> PlotReference:
        r"""Visualize fields by mapping to different color channels in 2D density plot.

        Args:
            ax (:class:`matplotlib.axes.Axes`):
                Figure axes to be used for plotting.
            colors (list):
                Colors used for each color channel. This can either be a matplotlib
                colormap used for mapping the channels or a single matplotlib color used
                to interpolate between the background.
            projection (str):
                Defines a projection determining how different colors are merged.
                Possible options are "max", "mean", "min", "product", and "sum".
            inverse_projection (bool):
                Inverses colors before applying the projection. Can be useful for dark
                color maps and black backgrounds.
            background_color (str):
                Defines the background color corresponding to vanishing values. Not used
                for colormaps specified in `colors`.
            transpose (bool):
                Determines whether the transpose of the data is plotted
            vmin (float or list of float or None):
                Lower bound of the value range for each color channel. If `None`,
                the minimum value is determined from the corresponding field.
            vmax (float or list of float or None):
                Upper bound of the value range for each color channel. If `None`,
                the maximum value is determined from the corresponding field.
            \**kwargs:
                Additional keyword arguments that affect the image. Non-Cartesian grids
                might support `performance_goal` to influence how an image is created
                from raw data. Finally, remaining arguments are passed to
                :func:`matplotlib.pyplot.imshow` to affect the appearance.

        Returns:
            :class:`PlotReference`: Instance that contains information to update the
            plot with new data later.
        """
        rgba_arr, data = self._get_merged_image_data(
            colors,
            projection,
            inverse_projection=inverse_projection,
            background_color=background_color,
            transpose=transpose,
            vmin=vmin,
            vmax=vmax,
        )

        # plot the image
        kwargs.setdefault("origin", "lower")
        kwargs.setdefault("interpolation", "none")
        axes_image = ax.imshow(rgba_arr, extent=data["extent"], **kwargs)

        # set some default properties
        ax.set_xlabel(data["label_x"])
        ax.set_ylabel(data["label_y"])
        ax.set_title(self.label)

        # store parameters of the plot that are necessary for updating
        parameters = {
            "kind": "merged_image",
            "colors": colors,
            "projection": projection,
            "background_color": background_color,
            "inverse_projection": inverse_projection,
            "transpose": transpose,
            "vmin": vmin,
            "vmax": vmax,
        }
        return PlotReference(ax, axes_image, parameters)

    def _update_merged_image_plot(self, reference: PlotReference) -> None:
        """Update an merged image plot with the current field values.

        Args:
            reference (:class:`PlotReference`):
                The reference to the plot that is updated
        """
        import matplotlib as mpl

        # obtain image data
        assert isinstance(reference.element, mpl.image.AxesImage)
        data_args = reference.parameters.copy()
        kind = data_args.pop("kind")
        assert kind == "merged_image"
        rgb_arr, _ = self._get_merged_image_data(**data_args)
        # update the axes image
        reference.element.set_data(rgb_arr)

    @plot_on_axes(update_method="_update_merged_line_plot")
    def _plot_merged_lines(
        self,
        ax,
        scalar: str = "auto",
        extract: str = "auto",
        ylabel: str | tuple[str, str] | None = None,
        ylim: tuple[float, float] | None = None,
        legend: bool = False,
        on_right_axes: tuple[int, ...] = (),
        **kwargs,
    ) -> PlotReference:
        r"""Visualize 1D fields using a combined line plot.

        Args:
            ax (:class:`matplotlib.axes.Axes`):
                Figure axes to be used for plotting.
            scalar (str):
                Method used for extracting a scalar representation; see
                :meth:`~pde.fields.datafield_base.DataFieldBase.to_scalar`.
            extract (str):
                Method used for extracting one-dimensional line data from the grid.
            ylabel (str):
                Label of the y-axis. Two labels can be given if a secondary axes is
                used.
            ylim (tuple of float):
                Limits of the y-axis. If omitted, the data range is used. This only
                affects the primary axes on the left.
            legend (bool):
                Display the legend to distinguish the different plots
            on_right_axes (tuple):
                Indices of fields that use a secondary axes on the right of the plot.
            \**kwargs:
                Additional keyword arguments that affect the line plot.

        Returns:
            :class:`PlotReference`: Instance that contains information to update the
            plot with new data later.
        """
        import matplotlib.pyplot as plt

        # obtain data for the plot
        line_data = [
            field.get_line_data(scalar=scalar, extract=extract) for field in self
        ]

        # warn if there is an imaginary part
        if any(np.any(np.iscomplex(data["data_y"])) for data in line_data):
            self._logger.warning("Only the real part of the complex data is shown")

        if on_right_axes:
            current_ax = plt.gca()
            ax2 = ax.twinx()
            if ylabel is not None and not isinstance(ylabel, str):
                ax2.set_ylabel(ylabel[1])
                ylabel = ylabel[0]
            plt.sca(current_ax)

        # do the plot
        lines, labels = [], []
        for i, data in enumerate(line_data):
            ax_plot = ax2 if i in on_right_axes else ax
            (line2d,) = ax_plot.plot(
                data["data_x"], data["data_y"].real, f"C{i}", **kwargs
            )
            lines.append(line2d)
            labels.append(data["label_y"])

        # set some default properties
        ax.set_xlabel(data["label_x"])  # take the x-label from the last data point
        if ylabel:
            ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(ylim)
        if legend:
            ax.legend(lines, labels)

        parameters = {
            "kind": "merged_lines",
            "scalar": scalar,
            "extract": extract,
            "ylabel": ylabel,
            "ylim": ylim,
        }
        return PlotReference(ax, lines, parameters)

    def _update_merged_line_plot(self, reference: PlotReference) -> None:
        """Update a merged line plot with the current field values.

        Args:
            reference (:class:`PlotReference`):
                The reference to the plot that is updated
        """
        import matplotlib as mpl

        # obtain data for the plot
        assert reference.parameters.get("kind", "merged_lines") == "merged_lines"
        scalar = reference.parameters.get("scalar", "auto")
        extract = reference.parameters.get("extract", "auto")

        line_data = [
            field.get_line_data(scalar=scalar, extract=extract) for field in self
        ]

        lines = reference.element
        assert isinstance(lines, list)
        for line, data in zip(lines, line_data, strict=True):
            assert isinstance(line, mpl.lines.Line2D)
            # update old plot
            line.set_xdata(data["data_x"])
            line.set_ydata(data["data_y"].real)

            # Adjust the limits to the new data unless they were set explicitly. Note
            # that some lines might be shown on secondary axes.
            if ax := line.axes:
                ax.relim()
                ax.autoscale_view()

    @plot_on_figure(update_method="_update_plot")
    def plot(
        self,
        kind: str | Sequence[str] = "auto",
        figsize: Literal["auto"] | tuple[float, float] = "auto",
        arrangement: Literal["horizontal", "vertical", "square"]
        | tuple[int, int] = "horizontal",
        subplot_args=None,
        fig=None,
        **kwargs,
    ) -> list[PlotReference]:
        r"""Visualize all the fields in the collection.

        Args:
            kind (str or list of str):
                Determines the kind of the visualizations. Supported values are `image`,
                `line`, `vector`, `interactive`, or `merged`. Alternatively, `auto`
                determines the best visualization based on each field itself. Instead of
                a single value for all fields, a list with individual values can be
                given, unless `merged` is chosen.
            figsize (str or tuple of numbers):
                Determines the figure size. The figure size is unchanged if the string
                `default` is passed. Conversely, the size is adjusted automatically when
                `auto` is passed. Finally, a specific figure size can be specified using
                two values, using :func:`matplotlib.figure.Figure.set_size_inches`.
            arrangement (str or tuple of int):
                Determines how the sub panels will be arranged. The default value
                `horizontal` places all subplots next to each other, whereas `vertical`
                puts them below each other. Alternatively, an exact number of rows and
                columns can be specified by the tuple :code:`(nrows, ncols)`. Negative
                values will be replaced by suitable values that ensure enough panels.
            subplot_args (list):
                Additional arguments for the specific subplots. Should be a list with a
                dictionary of arguments for each subplot. Supplying an empty dict allows
                to keep the default setting of specific subplots.
            {PLOT_ARGS}
            **kwargs:
                All additional keyword arguments are forwarded to the actual plotting
                function of all subplots.

        Returns:
            List of :class:`PlotReference`: Instances that contain information
            to update all the plots with new data later.
        """
        # determine how many panels we need
        if kind in {"merged", "merged_image", "merged_lines"}:
            num_panels = 1
        else:
            num_panels = len(self)
        if subplot_args is None:
            subplot_args = [{}] * num_panels

        # determine the number of rows and columns in the plot
        if arrangement == "square":
            arrangement = (-1, -1)
        if arrangement == "horizontal":
            nrows, ncols = 1, num_panels
        elif arrangement == "vertical":
            nrows, ncols = num_panels, 1
        else:
            nrows, ncols = arrangement
            if ncols < 0 and nrows < 0:
                nrows = ncols = math.ceil(np.sqrt(num_panels))
            elif ncols < 0:
                ncols = math.ceil(num_panels / nrows)
            elif nrows < 0:
                nrows = math.ceil(num_panels / ncols)

        # set the size of the figure
        if figsize == "default":
            pass  # just leave the figure size at its default value
        elif figsize == "auto":
            # adjust the size of the figure according to panels
            fig.set_size_inches((4 * ncols, 3 * nrows), forward=True)
        else:
            # assume that an actual tuple is given
            fig.set_size_inches(figsize, forward=True)

        # create all the subpanels
        axs = fig.subplots(nrows=nrows, ncols=ncols, squeeze=False)

        if kind == "merged":
            # automatically determine kind of merged plot
            kind = "merged_lines" if self.grid.num_axes == 1 else "merged_image"

        if kind == "merged_lines":
            # plot all lines in a single image
            reference = [
                self._plot_merged_lines(
                    ax=axs[0, 0], action="none", **kwargs, **subplot_args[0]
                )
            ]

        elif kind == "merged_image":
            # plot a single RGB representation
            reference = [
                self._plot_merged_image(
                    ax=axs[0, 0], action="none", **kwargs, **subplot_args[0]
                )
            ]

        else:
            # plot all the elements onto the respective axes
            if isinstance(kind, str):
                kind = [kind] * num_panels
            reference = [
                field.plot(kind=knd, ax=ax, action="none", **kwargs, **sp_args)
                for field, knd, ax, sp_args in zip(
                    self.fields, kind, axs.flat, subplot_args, strict=False
                )
            ]

        # return the references for all subplots
        return reference

    def _update_plot(self, reference: list[PlotReference]) -> None:
        """Update a plot collection with the current field values.

        Args:
            reference (list of :class:`PlotReference`):
                All references of the plot to update
        """
        match reference[0].parameters["kind"]:
            case "merged_lines":
                self._update_merged_line_plot(reference[0])
            case "merged_image":
                self._update_merged_image_plot(reference[0])
            case _:
                # each plot type is individual
                for field, ref in zip(self.fields, reference, strict=False):
                    field._update_plot(ref)

    def _get_napari_data(self, **kwargs) -> dict[str, dict[str, Any]]:
        r"""Returns data for plotting all fields.

        Args:
            **kwargs: all arguments are forwarded to `_get_napari_layer_data`

        Returns:
            dict: all the information necessary to plot all fields
        """
        result = {}
        for i, field in enumerate(self, 1):
            name = f"Field {i}" if field.label is None else field.label
            result[name] = field._get_napari_layer_data(**kwargs)
        return result


class _FieldLabels:
    """Helper class that allows manipulating all labels of field collections."""

    def __init__(self, collection: FieldCollection):
        """
        Args:
            collection (:class:`pde.fields.collection.FieldCollection`):
                The field collection that these labels are associated with
        """
        self.collection = collection

    def __repr__(self):
        return repr(list(self))

    def __str__(self):
        return str(list(self))

    def __len__(self):
        return len(self.collection)

    def __eq__(self, other):
        return list(self) == list(other)

    def __iter__(self) -> Iterator[str | None]:
        for field in self.collection:
            yield field.label

    def __getitem__(self, index: int | slice) -> str | list[str | None] | None:
        """Return one or many labels of a field in the collection."""
        if isinstance(index, (int, np.integer)):
            return self.collection[index].label
        if isinstance(index, slice):
            return list(self)[index]
        msg = "Unsupported index type"
        raise TypeError(msg)

    def __setitem__(self, index: int | slice, value: str | list[str | None] | None):
        """Change one or many labels of a field in the collection."""
        if isinstance(index, (int, np.integer)):
            self.collection.fields[index].label = value  # type: ignore
        elif isinstance(index, slice):
            fields = self.collection.fields[index]
            if value is None or isinstance(value, str):
                value = [value] * len(fields)
            if len(fields) != len(value):
                msg = "Require a label for each field"
                raise ValueError(msg)
            for field, label in zip(fields, value, strict=False):
                field.label = label
        else:
            msg = "Unsupported index type"
            raise TypeError(msg)

    def index(self, label: str) -> int:
        """Return the index in the field labels where a certain label is stored.

        Args:
            label (str):
                The label that is sought

        Returns:
            int: The index in the list (or `ValueError` if it cannot be found)
        """
        for i, field in enumerate(self.collection):
            if field.label == label:
                return i
        msg = f"Label `{label}` is not present in the collection"
        raise ValueError(msg)
