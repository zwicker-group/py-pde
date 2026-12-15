# py-pde

<img src="docs/source/_images/logo.png" width="200em" align="right" alt="py-pde Logo"/>


[![PyPI version](https://badge.fury.io/py/py-pde.svg)](https://badge.fury.io/py/py-pde)
[![Conda Version](https://img.shields.io/conda/vn/conda-forge/py-pde.svg)](https://anaconda.org/conda-forge/py-pde)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Build Status](https://github.com/zwicker-group/py-pde/actions/workflows/tests_all.yml/badge.svg)](https://github.com/zwicker-group/py-pde/actions/workflows/tests_all.yml)
[![codecov](https://codecov.io/gh/zwicker-group/py-pde/branch/master/graph/badge.svg)](https://codecov.io/gh/zwicker-group/py-pde)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/zwicker-group/py-pde/master?filepath=examples%2Fjupyter)
[![Documentation Status](https://readthedocs.org/projects/py-pde/badge/?version=latest)](https://py-pde.readthedocs.io/en/latest/?badge=latest)
[![DOI](https://joss.theoj.org/papers/10.21105/joss.02158/status.svg)](https://doi.org/10.21105/joss.02158)

`py-pde` is a Python package for solving partial differential equations (PDEs). 
The package provides classes for grids on which scalar and tensor fields can be
defined. The associated differential operators are computed using finite differences,
which allows defining, inspecting, and solving typical PDEs that appear for instance in
the study of dynamical systems in physics. The focus of the package lies on easy usage
to explore the behavior of PDEs. However, core computations can be compiled
transparently using `numba`, `jax`, `torch`, or `mlx` for speed.

[Try it online!](https://mybinder.org/v2/gh/zwicker-group/py-pde/master?filepath=examples%2Fjupyter)

## Installation

### PyPI / pip

`py-pde` is available on `pypi`, so you should be able to install it through `pip`:

```bash
pip install py-pde
```

In order to have all features of the package available, you might want to 
install the following optional packages manually (all or a subset of these):

```bash
pip install av h5py mpi4py numba-mpi pandas
```

or using the `py-pde` package variants `mpi`, `io` and/or `interactive` (any combination):

```bash
pip install py-pde[mpi]
pip install py-pde[io]
pip install py-pde[interactive]
pip install py-pde[mpi,io,interactive]
```

Moreover, `ffmpeg` needs to be installed for creating movies.

Finally, for GPU-accelerated simulations you need one of the following packages

```bash
pip install jax
pip install torch
pip install mlx  # only available on Apple silicon
```

Remember to [enable the correct backend, as described in the User manual](https://py-pde.readthedocs.io/en/latest/manual/performance.html#gpu-backends).

### conda

As an alternative, you can install `py-pde` through [conda](https://docs.conda.io/en/latest/)
using the [conda-forge](https://conda-forge.org/) channel:

```bash
conda install -c conda-forge py-pde
```

Installation with `conda` includes the optional dependencies of `py-pde`.

### Arch Linux package

`py-pde` is also available as an [Arch package](https://aur.archlinux.org/packages/python-py-pde).

## Usage

A simple example showing the evolution of the diffusion equation in 2D:

```python
import pde

grid = pde.UnitGrid([64, 64])  # generate grid
state = pde.ScalarField.random_uniform(grid)  # generate initial condition

eq = pde.DiffusionPDE(diffusivity=0.1)  # define the pde
result = eq.solve(state, t_range=10)  # solve the pde
result.plot()  # plot the resulting field
```

PDEs can also be specified by simply writing expressions of the evolution rate.
For instance, the
[Cahn-Hilliard equation](https://en.wikipedia.org/wiki/Cahn–Hilliard_equation)
can be implemented as

```python
eq = pde.PDE({"c": "laplace(c**3 - c - laplace(c))"})
```

which can be used in place of the `DiffusionPDE` in the example above.

## More information

* Tutorial notebooks in the [tutorials folder](https://github.com/zwicker-group/py-pde/tree/master/examples/jupyter)
* [Examples gallery](https://py-pde.readthedocs.io/en/latest/gallery.html)
  with an overview of the capabilities of the package
* The [Discussions on GitHub](https://github.com/zwicker-group/py-pde/discussions)
* [Full documentation on readthedocs](https://py-pde.readthedocs.io/)
  or as [a single PDF file](https://py-pde.readthedocs.io/_/downloads/en/latest/pdf/).
* The [paper published in the Journal of Open Source Software](https://doi.org/10.21105/joss.02158)
* [Practical tutorial on pattern formation in biological cells](https://github.com/zwicker-group/tutorial-pattern-formation-in-cells)
