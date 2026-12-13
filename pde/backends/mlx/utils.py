"""Utility functions for the MLX backend

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

import mlx.core as mx


def supports_dtype(dtype_name: str, stream=None) -> bool:
    """checks whether the MLX backend supports a certain dtype"""
    if not hasattr(mx, dtype_name):
        return False
    try:
        a = mx.array([1.0, 2.0], dtype=getattr(mx, dtype_name))
        # Force execution; MLX is lazy and won't throw until eval()
        res = mx.add(a, a, stream=stream)
        mx.eval(res)
    except (ValueError, RuntimeError):
        return False
    else:
        return True
