"""Defines the :mod:`mlx` backend.

.. autosummary::
   :nosignatures:

   ~backend.MLXBackend

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from .. import backend_registry
from .backend import MLXBackend

# add the mlx backend class to the registry
backend_registry.register_class("mlx", MLXBackend)

# register all the standard operators
# from . import operators

# del operators
