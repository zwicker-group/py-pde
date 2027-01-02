"""This file is used to configure the test environment when running py.test.

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import atexit
import logging
import os
import platform
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pde import config as pde_config
from pde.backends import backend_registry, get_backend
from pde.backends.numba.utils import random_seed
from pde.tools.misc import module_available


def _redirect_temporary_directory():
    """create one isolated temporary root for this pytest process."""

    PYTEST_TMPDIR = Path(tempfile.mkdtemp(prefix="py-pde-pytest-")).resolve()

    # Redirect general temporary files.
    for variable in ("TMPDIR", "TMP", "TEMP"):
        os.environ[variable] = str(PYTEST_TMPDIR)

    # Python's tempfile module caches its selected temporary directory. Since
    # `tempfile.mkdtemp()` above may already have initialized that cache, reset it.
    tempfile.tempdir = str(PYTEST_TMPDIR)

    # Redirect the persistent TorchInductor cache explicitly.
    TORCHINDUCTOR_CACHE_DIR = PYTEST_TMPDIR / "torchinductor"
    TORCHINDUCTOR_CACHE_DIR.mkdir()
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(TORCHINDUCTOR_CACHE_DIR)

    def _remove_pytest_tmpdir() -> None:
        """Remove the temporary directory created for this pytest process."""
        shutil.rmtree(PYTEST_TMPDIR, ignore_errors=True)

    atexit.register(_remove_pytest_tmpdir)


# The temp. directory must be redirected at import time, not in a fixture, since PyTorch
# or the tempfile module may otherwise already have initialized their cache paths.
_redirect_temporary_directory()

# ensure we use the Agg backend, so figures are not displayed
plt.switch_backend("agg")

_logger = logging.getLogger(__name__)


@pytest.fixture(scope="session", autouse=True)
def create_clean_torch_session():
    """Use an empty TorchInductor cache for this pytest session.

    This function does nothing if torch is not available.
    """
    # The weird structure below is because fixtures can only have one yield statement
    with tempfile.TemporaryDirectory(prefix="torchinductor-test-") as cache_dir:
        if module_available("torch"):
            # use a clean cache directory if torch is available
            old_value = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir

            import torch

            torch._dynamo.reset()  # clear the Python cache (just to be sure)

        yield  # do nothing if torch is not available

        if module_available("torch"):
            # reset the torch cache directory to its previous state
            if old_value is None:
                os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
            else:
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = old_value


@pytest.fixture(autouse=True)
def _setup_and_teardown():
    """Helper function adjusting environment before and after tests."""
    # raise all underflow errors
    np.seterr(all="raise", under="ignore")

    # run the actual test
    yield

    # clean up open matplotlib figures after the test
    plt.close("all")

    if module_available("torch"):
        import torch

        # Clean up torch cache of the compiler since otherwise some tests might fail
        # with an exception due to too many recompilations.
        torch.compiler.reset()


@pytest.fixture(autouse=False, name="rng")
def init_random_number_generators():
    """Get a random number generator and set the seed of the random number generator.

    The function returns an instance of :func:`~numpy.random.default_rng()` and
    initializes the default generators of both :mod:`numpy` and :mod:`numba`.
    """
    random_seed()
    return np.random.default_rng(0)


@pytest.fixture
def backend(request):
    """Fixture that sets up the backend.

    This fixture can generate special backends with custom configurations and it makes
    sure that backends are available. If they are not, the respective test is skipped
    automatically.
    """
    if request.param.startswith("numba"):
        # the numba backend
        if not module_available("numba"):
            pytest.skip("`numba` is not available")
        backend = get_backend(request.param)

    elif request.param.startswith("jax"):
        # a jax backend, which might possibly include a device
        if not module_available("jax"):
            pytest.skip("`jax` is not available")
        try:
            backend = get_backend(request.param)
        except KeyError as err:
            pytest.skip(str(err))

    elif request.param.startswith("torch"):
        # a torch backend, which might possibly include a device
        if not module_available("torch"):
            pytest.skip("`torch` is not available")
        if platform.system() == "Windows":
            pytest.skip("Skip `torch` tests on Windows")

        try:
            backend = get_backend(request.param)
        except KeyError as err:
            pytest.skip(str(err))

    elif request.param.startswith("mlx"):
        # a mlx backend, which might possibly include a device
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            pytest.skip("Test `mlx` only on Apple silicon")
        if not module_available("mlx"):
            pytest.skip("`mlx` is not available")
        try:
            backend = get_backend(request.param)
        except KeyError as err:
            pytest.skip(str(err))

    else:
        # try loading a generic backend by name
        backend = get_backend(request.param)

    return backend


def pytest_configure(config):
    """Initialize the test session.

    This function adds markers to the configuration and it registers specific backends.
    """
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    config.addinivalue_line("markers", "interactive: test is interactive")
    config.addinivalue_line("markers", "multiprocessing: test requires multiprocessing")
    config.addinivalue_line("markers", "slow: test runs slowly")

    # try registering specific Torch backends for various devices
    if module_available("torch"):
        from pde.backends.torch import TorchBackend

        for device in ["cpu", "cuda", "mps"]:
            try:
                backend = TorchBackend(
                    pde_config["backend"]["torch"].copy(),
                    name=f"torch-{device}",
                    device=device,
                )
            except RuntimeError:
                if reporter is not None:
                    reporter.write_line(f"Torch device `{device}` is unavailable")
            else:
                backend_registry.register_backend(backend)

    # try registering specific Jax backends for various devices
    if module_available("jax"):
        from pde.backends.jax import JaxBackend

        for device in ["cpu", "gpu"]:
            try:
                backend = JaxBackend(
                    pde_config["backend"]["jax"].copy(),
                    name=f"jax-{device}",
                    device=device,
                )
            except RuntimeError:
                if reporter is not None:
                    reporter.write_line(f"Jax device `{device}` is unavailable")
                # _logger.info("Jax device `%s` is unavailable", device)
            else:
                backend_registry.register_backend(backend)


def pytest_addoption(parser):
    """Pytest hook to add command line options parsed by pytest."""
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="also run tests marked by `slow`",
    )
    parser.addoption(
        "--runinteractive",
        action="store_true",
        default=False,
        help="also run tests marked by `interactive`",
    )
    parser.addoption(
        "--use_mpi",
        action="store_true",
        default=False,
        help="only run tests marked by `multiprocessing`",
    )


def pytest_collection_modifyitems(config, items):
    """Pytest hook to filter a collection of tests."""
    # parse options provided to py.test
    running_cov = config.getvalue("--cov")
    runslow = config.getoption("--runslow", default=False)
    runinteractive = config.getoption("--runinteractive", default=False)
    use_mpi = config.getoption("--use_mpi", default=False)
    has_numba_mpi = module_available("numba_mpi") and module_available("mpi4py")

    # prepare markers
    skip_cov = pytest.mark.skip(reason="skipped during coverage run")
    skip_slow = pytest.mark.skip(reason="need --runslow option to run")
    skip_interactive = pytest.mark.skip(reason="need --runinteractive option to run")
    skip_serial = pytest.mark.skip(reason="serial test, but --use_mpi option was set")
    skip_mpi = pytest.mark.skip(reason="mpi test, but `numba_mpi` not available")

    # check each test item
    for item in items:
        if "no_cover" in item.keywords and running_cov:
            # skip some tests when determining test coverage
            item.add_marker(skip_cov)
        if "slow" in item.keywords and not runslow:
            # skip slow tests unless they are specifically requested
            item.add_marker(skip_slow)
        if "interactive" in item.keywords and not runinteractive:
            # skip interactive tests unless they are specifically requested
            item.add_marker(skip_interactive)

        if "multiprocessing" in item.keywords and not has_numba_mpi:
            item.add_marker(skip_mpi)
        if use_mpi and "multiprocessing" not in item.keywords:
            # skip all non-MPI tests in an MPI test run
            item.add_marker(skip_serial)
