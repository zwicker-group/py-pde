"""Provides support for mypy type checking of the module.

.. autosummary::
   :nosignatures:

   ScipyOperatorImplType

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import dok_array

from ...tools.typing import _OperatorImplUpdateType

type ScipyOperatorImplType = _OperatorImplUpdateType
type ScipySparseArray = dok_array[np.double]
type ScipyLaplaceMatrix = tuple[
    dok_array[np.double, tuple[int, int]], dok_array[np.double, tuple[int]]
]
