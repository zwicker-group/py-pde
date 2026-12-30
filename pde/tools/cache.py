"""Functions, classes, and decorators for managing caches.

.. autosummary::
   :nosignatures:

   cached_property
   cached_method
   hash_mutable
   hash_readable
   make_serializer
   make_unserializer
   DictFiniteCapacity
   SerializedDict

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

import collections
import functools
import logging
import numbers
from hashlib import sha1
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np
from scipy import sparse

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from .typing import TFunc


def objects_equal(a, b) -> bool:
    """Compares two objects to see whether they are equal.

    In particular, this uses :func:`numpy.array_equal` to check for numpy arrays

    Args:
        a: The first object
        b: The second object

    Returns:
        bool: Whether the two objects are considered equal
    """
    if a is b:
        return True  # also covers objects that are not equal to themselves, like NaN

    # compare numpy arrays
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(b, np.ndarray):
        return np.array_equal(b, a)

    # compare dictionaries
    if isinstance(a, dict):
        if not isinstance(b, dict) or len(a) != len(b):
            return False
        return all(k in b and objects_equal(v, b[k]) for k, v in a.items())

    if isinstance(a, (tuple, list)):
        if a.__class__ != b.__class__ or len(a) != len(b):
            return False
        return all(objects_equal(x, y) for x, y in zip(a, b, strict=False))

    if isinstance(a, sparse.csr_matrix) and isinstance(b, sparse.csr_matrix):
        return a.shape == b.shape and (a != b).nnz == 0  # type: ignore

    # use direct comparison
    return a == b  # type: ignore


def _hash_iter(it: Iterable) -> int:
    """Get hash of an iterable but turning it into a tuple first.

    Args:
        it: An iterable object

    Returns:
        int: The hash value
    """
    return hash(tuple(it))


def hash_mutable(obj) -> int:
    """Return hash also for (nested) mutable objects.

    Notes:
        This function might be a bit slow, since it iterates over all containers and
        hashes objects recursively. Moreover, the returned value might change with each
        run of the python interpreter, since the hash values of some basic objects, like
        `None`, change with each instance of the interpreter. Unhashable objects without
        a supported data buffer are hashed using their type and instance attributes.

    Args:
        obj: A general python object

    Returns:
        int: A hash value associated with the data of `obj`
    """
    if hasattr(obj, "_cache_hash"):
        return int(obj._cache_hash())

    # deal with some special classes
    if isinstance(obj, (list, tuple)):
        return _hash_iter(hash_mutable(v) for v in obj)

    if isinstance(obj, (set, frozenset)):
        return hash(frozenset(hash_mutable(v) for v in obj))

    if isinstance(obj, collections.OrderedDict):
        return _hash_iter(
            (k, hash_mutable(v))
            for k, v in obj.items()
            if not (isinstance(k, str) and k.startswith("_cache"))
        )

    unordered_mappings = (
        dict,
        collections.abc.MutableMapping,
        collections.defaultdict,
        collections.Counter,
    )
    if isinstance(obj, unordered_mappings):
        return hash(
            frozenset(
                (k, hash_mutable(v))
                for k, v in sorted(obj.items())
                if not (isinstance(k, str) and k.startswith("_cache"))
            )
        )

    if isinstance(obj, np.ndarray):
        return hash(obj.tobytes())

    if isinstance(obj, slice):
        return hash((obj.start, obj.stop, obj.step))

    try:
        # try using the internal hash function
        return hash(obj)
    except TypeError:
        try:
            # try hashing the data buffer
            return hash(sha1(obj, usedforsecurity=False))
        except (ValueError, TypeError):
            # otherwise, hash the type and internal dict
            return hash((type(obj), hash_mutable(obj.__dict__)))


def hash_readable(obj) -> str:
    """Return human readable hash also for (nested) mutable objects.

    This function returns a JSON-like representation of the object. The function might
    be a bit slow, since it iterates over all containers and hashes objects recursively.
    Note that this hash function tries to return the same value for equivalent objects,
    but it does not ensure that the objects can be reconstructed from this data.

    Args:
        obj: A general python object

    Returns:
        str: A hash value associated with the data of `obj`
    """
    if isinstance(obj, numbers.Number):
        return str(obj)

    if isinstance(obj, (str, bytes)):
        return '"' + str(obj).replace("\\", "\\\\").replace('"', '"') + '"'

    if isinstance(obj, (list, tuple)):
        return "[" + ", ".join(hash_readable(v) for v in obj) + "]"

    if isinstance(obj, (set, frozenset)):
        return "{" + ", ".join(hash_readable(v) for v in sorted(obj)) + "}"

    mappings = (
        dict,
        collections.abc.MutableMapping,
        collections.OrderedDict,
        collections.defaultdict,
        collections.Counter,
    )
    if isinstance(obj, mappings):
        hash_str = ", ".join(
            hash_readable(k) + ": " + hash_readable(v) for k, v in sorted(obj.items())
        )
        return "{" + hash_str + "}"

    if isinstance(obj, np.ndarray):
        return repr(obj)

    # otherwise, assume it's a generic object
    try:
        if hasattr(obj, "__getstate__"):
            data = obj.__getstate__()
        else:
            data = obj.__dict__

    except AttributeError:
        # strange object without a dictionary attached to it
        return repr(obj)

    else:
        # turn arguments into something readable
        args = ", ".join(
            str(k) + "=" + hash_readable(v)
            for k, v in sorted(data.items())
            if not k.startswith("_")
        )

        return f"{obj.__class__.__name__}({args})"


SerializerMethod = Literal[
    "hash", "hash_mutable", "hash_readable", "json", "pickle", "yaml"
]


def make_serializer(method: SerializerMethod) -> Callable:
    """Returns a function that serialize data with the given method. Note that some of
    the methods destroy information and cannot be reverted.

    Args:
        method (str):
            An identifier determining the serializer that will be returned

    Returns:
        callable: A function that serializes objects
    """
    if callable(method):
        return method

    if method is None:
        return lambda s: s

    if method == "hash":
        return hash

    if method == "hash_mutable":
        return hash_mutable

    if method == "hash_readable":
        return hash_readable

    if method == "json":
        import json

        return lambda s: json.dumps(s, sort_keys=True).encode("utf-8")

    if method == "pickle":
        import pickle

        return lambda s: pickle.dumps(s, protocol=pickle.HIGHEST_PROTOCOL)

    if method == "yaml":
        import yaml

        return lambda s: yaml.dump(s).encode("utf-8")

    msg = f"Unknown serialization method `{method}`"
    raise ValueError(msg)


def make_unserializer(method: SerializerMethod) -> Callable:
    """Returns a function that unserialize data with the  given method.

    This is the inverse function of :func:`make_serializer`.

    Args:
        method (str):
            An identifier determining the unserializer that will be returned

    Returns:
        callable: A function that serializes objects
    """
    if callable(method):
        return method

    if method is None:
        return lambda s: s

    if method == "json":
        import json

        return lambda s: json.loads(s.decode("utf-8"))

    if method == "pickle":
        import pickle

        return lambda s: pickle.loads(s)

    if method == "yaml":
        import yaml

        return yaml.full_load

    if method == "yaml_unsafe":
        import yaml

        return yaml.unsafe_load

    msg = f"Unknown serialization method `{method}`"
    raise ValueError(msg)


class DictFiniteCapacity(collections.OrderedDict):
    """Cache with a limited number of items."""

    default_capacity: int = 100

    def __init__(self, *args, **kwargs):
        self.capacity = kwargs.pop("capacity", self.default_capacity)
        super().__init__(*args, **kwargs)

    def check_length(self):
        """Ensures that the dictionary does not grow beyond its capacity."""
        while len(self) > self.capacity:
            self.popitem(last=False)

    def __eq__(self, other):
        return super().__eq__(other) and self.capacity == other.capacity

    def __ne__(self, other):
        return super().__ne__(other) or self.capacity != other.capacity

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.check_length()

    def update(self, *args, **kwargs):
        """Update entries while preserving the capacity limit.

        Args:
            *args: An optional mapping or iterable of key-value pairs.
            **kwargs: Additional entries to insert.
        """
        super().update(*args, **kwargs)
        self.check_length()


class SerializedDict(collections.abc.MutableMapping):
    """A key value database which is stored on the disk.

    This class provides hooks for converting arbitrary keys and values to strings, which
    are then stored in the database.
    """

    def __init__(
        self,
        key_serialization: SerializerMethod = "pickle",
        value_serialization: SerializerMethod = "pickle",
        storage_dict: dict | None = None,
    ):
        """Provides a dictionary whose keys and values are serialized.

        Args:
            key_serialization (str):
                Determines the serialization method for keys
            value_serialization (str):
                Determines the serialization method for values
            storage_dict (dict):
                Can be used to chose a different dictionary for the underlying
                storage mechanism (e.g., PersistentDict())
        """
        # initialize the dictionary that actually stores the data
        if storage_dict is None:
            self._data = {}
        else:
            self._data = storage_dict

        # define the methods that serialize and unserialize the data
        self.serialize_key = make_serializer(key_serialization)
        self.unserialize_key = make_unserializer(key_serialization)
        self.serialize_value = make_serializer(value_serialization)
        self.unserialize_value = make_unserializer(value_serialization)

    def __len__(self):
        return len(self._data)

    def __getitem__(self, key):
        # convert key to its string representation
        key_s = self.serialize_key(key)
        # fetch the value
        value = self._data[key_s]
        # convert the value to its object representation
        return self.unserialize_value(value)

    def __setitem__(self, key, value):
        # convert key and value to their string representations
        key_s = self.serialize_key(key)
        value_s = self.serialize_value(value)
        # add the item to the dictionary
        self._data[key_s] = value_s

    def __delitem__(self, key):
        # convert key to its string representation
        key_s = self.serialize_key(key)
        # delete the item from the dictionary
        del self._data[key_s]

    def __contains__(self, key):
        # convert key to its string representation
        key_s = self.serialize_key(key)
        # check whether this items exists in the dictionary
        return key_s in self._data

    def __iter__(self):
        # iterate  dictionary
        for key_s in self._data.__iter__():
            # convert the value to its object representation
            yield self.unserialize_key(key_s)


class _HashedArguments:
    """Cache key that compares the actual arguments when hash values agree."""

    __slots__ = ("_args", "_hash")

    def __init__(self, args: tuple, hash_value: int):
        """
        Args:
            args (tuple): The arguments identifying the cached result
            hash_value (int): The hash value associated with the arguments
        """
        self._args = args
        self._hash = hash_value

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other) -> bool:
        if not isinstance(other, _HashedArguments):
            return NotImplemented
        return objects_equal(self._args, other._args)


class _class_cache:
    """Class handling the caching of results of methods and properties."""

    def __init__(
        self,
        factory: Callable | None = None,
        extra_args: Iterable[str] | None = None,
        ignore_args: Iterable[str] | str | None = None,
        hash_function: SerializerMethod = "hash_mutable",
        doc: str | None = None,
        name: str | None = None,
    ):
        r"""Decorator that caches calls in a dictionary attached to the instances. This
        can be used with most classes.

        Example:
            An example for using the class is::

                class Foo:
                    @cached_property()
                    def property(self):
                        return "Cached property"

                    @cached_method()
                    def method(self):
                        return "Cached method"


                foo = Foo()
                foo.property
                foo.method()

        The cache can be cleared by setting :code:`foo.\_cache\_methods = {}` if the
        cache factory is a simple dict, i.e, if :code:`factory == None`. Alternatively,
        each cached method has a :func:`clear_cache_of_obj` method, which clears the
        cache of this particular method. In the example above we could thus call
        :code:`foo.bar.clear\_cache\_of\_obj(foo)` to clear the cache.

        Note that the object instance has to be passed as a parameter, since the method
        :func:`bar` is defined on the class, not the instance, i.e., we could also call
        :code:`Foo.bar.clear\_cache\_of\_obj(foo)`. To clear the cache from within a
        method, one can thus call :code:`self.method_name.clear\_cache\_of\_obj(self)`,
        where `method\_name` is the name of the method whose cache is cleared

        Example:
            An advanced example is::

                class Foo:
                    def get_cache(self, name):
                        # `name` is the name of the method to cache
                        return DictFiniteCapacity()

                    @cached_method(factory="get_cache")
                    def foo(self):
                        return "Cached"

        Args:
            factory (callable):
                Function/class creating an empty cache. `dict` by default. This can be
                used with user-supplied storage backends by. The cache factory should
                return a dict-like object that handles the cache for the given method.
            extra_args (list):
                List of attributes of the class that are included in the cache key. They
                are then treated as if they are supplied as arguments to the method.
                This is important to include when the result of a method depends not
                only on method arguments but also on instance attributes.
            ignore_args (list):
                List of keyword arguments that are not included in the cache key. These
                should be arguments that do not influence the result of a method, e.g.,
                because they only affect how intermediate results are displayed.
            hash_function (str):
                An identifier determining what hash function is used on the arguments.
                If the function returns a hash value (an integer), the arguments are
                also compared, since different arguments can have the same hash value.
            doc (str):
                Optional string giving the docstring of the decorated method
            name (str):
                Optional string giving the name of the decorated method
        """
        self.extra_args = extra_args
        self.hash_function = hash_function
        self.name = name

        # setup the ignored arguments
        if ignore_args is not None:
            if isinstance(ignore_args, str):
                ignore_args = [ignore_args]
            self.ignore_args: Iterable[str] | None = set(ignore_args)
        else:
            self.ignore_args = None

        # check whether the decorator has been applied correctly
        if callable(factory):
            class_name = self.__class__.__name__
            msg = (
                f"Missing function call. Call this decorator as {class_name}() instead "
                f"of {class_name}"
            )
            raise TypeError(msg)

        self.factory = factory

    def _get_clear_cache_method(self) -> Callable[[Any], None]:
        """Return a method that can be attached to classes to clear the cache of the
        wrapped method."""

        def clear_cache(obj) -> None:
            """Clears the cache associated with this method.

            Args:
                obj: The object instance
            """
            try:
                # try getting an initialized cache
                cache = obj._cache_methods[self.name]

            except (AttributeError, KeyError):
                # the cache was not initialized
                if self.factory is None:
                    # the cache would be a dictionary, but it is not yet
                    # initialized => we don't need to clear anything
                    return
                # initialize the cache, since it might open a persistent
                # database, which needs to be cleared
                cache = getattr(obj, self.factory)(self.name)

            # clear the cache
            cache.clear()

        return clear_cache

    def _get_wrapped_function(self, func: TFunc) -> TFunc:
        """Return the wrapped method, which implements the cache.

        Args:
            func: The function to wrap
        """

        if self.name is None:
            self.name = func.__name__

        # create the function to serialize the keys
        hash_key = make_serializer(self.hash_function)

        @functools.wraps(func)
        def wrapper(obj, *args, **kwargs):
            # try accessing the cache
            try:
                cache = obj._cache_methods[self.name]
            except (AttributeError, KeyError) as err:
                # the cache was not initialized
                wrapper._logger.debug("Initialize the cache for `%s`", self.name)  # type: ignore[attr-defined]
                if isinstance(err, AttributeError):
                    # the cache dictionary is not even present
                    obj._cache_methods = {}
                # create cache using the right factory method
                if self.factory is None:
                    cache = {}
                else:
                    cache = getattr(obj, self.factory)(self.name)
                # store the cache in the dictionary
                obj._cache_methods[self.name] = cache

            # determine the key that encodes the current arguments
            if self.ignore_args:
                kwargs_key = {
                    k: v for k, v in kwargs.items() if k not in self.ignore_args
                }
                func_args = [args, kwargs_key]
            else:
                func_args = [args, kwargs]

            if self.extra_args:
                for extra_arg in self.extra_args:
                    func_args.append(getattr(obj, extra_arg))

            cache_args = tuple(func_args)
            cache_key = hash_key(cache_args)
            if isinstance(cache_key, int):
                # different arguments can have the same hash value, e.g., -1 and -2
                cache_key = _HashedArguments(cache_args, cache_key)

            try:
                # try loading the results from the cache
                result = cache[cache_key]
            except KeyError:
                # if this failed, compute and store the results
                wrapper._logger.debug(  # type: ignore[attr-defined]
                    "Cache missed. Compute result for method `%s` with args `%s`",
                    self.name,
                    func_args,
                )
                try:
                    result = func(obj, *args, **kwargs)
                except Exception as exc:
                    raise exc from None  # raise exc without KeyError information
                cache[cache_key] = result
            return result

        # initialize the logger
        wrapper._logger = logging.getLogger(__name__)  # type: ignore

        return wrapper  # type: ignore


class cached_property(_class_cache):
    r"""Decorator to use a method as a cached property.

    The function is only called the first time and each successive call returns the
    cached result of the first call.

    Example:
        Here is an example for how to use the decorator::

            class Foo:
                @cached_property
                def bar(self):
                    return "Cached"


            foo = Foo()
            result = foo.bar

    The data is stored in a dictionary named `_cache_methods` attached to the instance
    of each object. The cache can thus be cleared by setting
    :code:`self.\_cache\_methods = {}`. The cache of specific property can be cleared
    using :code:`self._cache_methods[property_name] = {}`, where `property\_name` is the
    name of the property.

    Adapted from <https://wiki.python.org/moin/PythonDecoratorLibrary>.
    """

    def __call__(self, method) -> Self:
        """Apply the cache decorator to the property.

        Args:
            method: The method to decorate
        """
        # save name, e.g., to be able to delete cache later
        self._cache_name = self.name
        self.clear_cache_of_obj = self._get_clear_cache_method()
        self.func = self._get_wrapped_function(method)

        self.__doc__ = self.func.__doc__
        self.__name__ = self.func.__name__
        self.__module__ = self.func.__module__
        return self

    def __get__(self, obj, owner):
        """Call the method to obtain the result for this property.

        Args:
            obj: The instance
            owner: The owner class
        """
        return self.func(obj)


class cached_method(_class_cache):
    r"""Decorator to enable caching of a method.

    The function is only called the first time and each successive call returns the
    cached result of the first call.

    Example:
        The decorator can be used like so::

            class Foo:
                @cached_method
                def bar(self):
                    return "Cached"


            foo = Foo()
            result = foo.bar()

    The data is stored in a dictionary named :attr:`\_cache\_methods` attached to the
    instance of each object. The cache can thus be cleared by setting
    :code:`self.\_cache\_methods = {}`. The cache of specific property can be cleared
    using :code:`self.\_cache\_methods[property\_name] = {}`, where `property\_name` is
    the name of the property.
    """

    def __call__(self, method: TFunc) -> TFunc:
        """Apply the cache decorator to the method.

        Args:
            method: The method to decorate
        """

        wrapper = self._get_wrapped_function(method)

        # save name, e.g., to be able to delete cache later
        wrapper._cache_name = self.name  # type: ignore
        wrapper.clear_cache_of_obj = self._get_clear_cache_method()  # type: ignore

        return wrapper
