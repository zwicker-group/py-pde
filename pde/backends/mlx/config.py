"""Defines the configuration for the mlx backend.

This configuration file will be imported without importing the enclosed module (which
will instead be loaded on demand). Consequently, the module should use absolute
references to other modules and not import anything from the backend.

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from pde.tools.config import Parameter

# define default parameter values
DEFAULT_CONFIG: dict[str, Parameter] = {
    "dtype_downcasting": Parameter(
        value=True,
        cls=bool,
        description="Determines whether dtype downcasting is used automatically. This "
        "is required when mlx only supports float32, so the numpy arrays using float64 "
        "need to be converted. If enabled, this happens automatically.",
    ),
    "compile": Parameter(
        value=True,
        cls=bool,
        description="Enables compilation in the `mlx` backend.",
    ),
}
