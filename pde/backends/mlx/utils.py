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


def mlx_heaviside(x: mx.array, value_at_zero: float = 0.5) -> mx.array:
    """Evaluate the Heaviside step function elementwise.

    Returns 0 for x < 0, 1 for x > 0, and ``value_at_zero`` for x == 0.
    """
    return mx.where(x > 0, 1.0, mx.where(x < 0, 0.0, value_at_zero))


def mlx_hypot(x: mx.array, y: mx.array) -> mx.array:
    """Return sqrt(x**2 + y**2) elementwise."""
    return mx.sqrt(x**2 + y**2)


# SymPy function names mapped to MLX implementations.
MLX_FUNCTIONS = {
    "sin": mx.sin,
    "cos": mx.cos,
    "tan": mx.tan,
    "arcsin": mx.arcsin,
    "arccos": mx.arccos,
    "arctan": mx.arctan,
    "sinh": mx.sinh,
    "cosh": mx.cosh,
    "tanh": mx.tanh,
    "exp": mx.exp,
    "log": mx.log,
    "sqrt": mx.sqrt,
    "Abs": mx.abs,
    "sign": mx.sign,
    "conjugate": mx.conjugate,
    "re": mx.real,
    "im": mx.imag,
    "heaviside": mlx_heaviside,
    "Heaviside": mlx_heaviside,
    "hypot": mlx_hypot,
}
