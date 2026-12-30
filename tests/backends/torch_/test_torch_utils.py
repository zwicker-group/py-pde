"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import platform

import numpy as np
import pytest

pytest.importorskip("torch")
if platform.system() == "Windows":
    pytest.skip("Skip torch tests on Windows", allow_module_level=True)

import torch

from pde.backends.torch.utils import TorchGaussianNoise


@pytest.mark.parametrize("use_generator", [False, True])
def test_torch_gaussian_noise_generator(use_generator):
    """Test noise generation with and without an explicit generator."""
    generator = torch.Generator(device="cpu") if use_generator else None
    noise = TorchGaussianNoise((2, 3), dtype=np.float64, generator=generator)()
    assert noise.shape == (2, 3)
    assert noise.dtype == torch.float64
    assert noise.device.type == "cpu"


@pytest.mark.parametrize(
    "backend", ["torch-cpu", "torch-mps", "torch-cuda"], indirect=True
)
def test_torch_dtype(backend):
    """Test the `get_torch_dtype` function."""
    assert torch.float32 == backend.get_torch_dtype(np.float32)
    assert torch.float32 == backend.get_torch_dtype("float32")

    if backend.name == "torch-mps":
        assert torch.float32 == backend.get_torch_dtype(np.float64)
    else:
        assert torch.float64 == backend.get_torch_dtype(np.float64)
