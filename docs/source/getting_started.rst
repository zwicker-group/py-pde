Getting started
===============

When (not) to use the package
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

`py-pde` provides a straightforward way to simulate partial differential equations (PDEs) using a finite-difference scheme.
Advantages of this approach include:

* Supports non-linear PDEs with complex boundary conditions.
* Direct specification of the evolution equations using a syntax that is similar to the underlying mathematical equations.
* Supports collections of multiple fields of vectorial or tensorial character.

However, there are of course also disadvantages to the approach taken by `py-pde`:

* Only suited to simple geometries (like rectangles, disks, or cylinders) with a fixed discretization.
* Optimized for PDEs that describe the time-evolution of a physical system. Neither time-independent systems nor integro-differential equations are fully supported.
* Finite-differences can lead to numerical instabilities.
* The provided generic solvers might not be the most suitable choice for particular equations.


Installation
^^^^^^^^^^^^

The `py-pde` package is developed for Python |PythonMinVersion| and has been tested up
to version |PythonMaxVersion| on Linux, Windows, and macOS.
Before you can start using the package, you need to install it using one of the
following methods.


Install using pip
-----------------

The package is available on `pypi <https://pypi.org/project/py-pde/>`_, so you should be
able to install it by running

.. code-block:: bash

    pip install py-pde


In order to have all features of the package available, you might also want to 
install the following optional packages:

.. code-block:: bash

    pip install av h5py ipython ipywidgets pandas rocket-fft

For example, :mod:`av` is used by :class:`~pde.storage.MovieStorage` to read and
write video files. The :command:`ffmpeg` executable is separately needed for creating
plotted movies with :func:`~pde.visualization.movie` or
:class:`~pde.visualization.movies.Movie`. See :ref:`optional-packages` for details,
where we also describe additional packages, such as computational backends
:mod:`jax`, :mod:`torch`, and :mod:`mlx`.


Install using conda
-------------------

The `py-pde` package is also available on `conda <https://conda.io>`_ using the
`conda-forge` channel.
You can thus install it using

.. code-block:: bash

    conda install -c conda-forge py-pde

This installation already includes many dependencies to have most features of `py-pde`.


Install from source
-------------------
Installing from source can be necessary if the pypi installation does not work
or if the latest source code should be installed from github.


Required prerequisites
""""""""""""""""""""""

The code builds on other Python packages, which need to be installed for
`py-pde` to function properly.
The required packages are listed in the table below:


.. csv-table:: 
   :file: _static/requirements_main.csv
   :header-rows: 1


The simplest way to install these packages is to use the
:file:`requirements.txt` in the base folder:

.. code-block:: bash

    pip install -r requirements.txt


Alternatively, these packages can be installed via your operating system's
package manager, e.g. using :command:`macports`, :command:`homebrew`, or
:command:`conda`.
The package versions given above are minimal requirements, although
this is not tested systematically. Generally, it should help to install the
latest version of the package.

.. _optional-packages:

Optional packages
"""""""""""""""""

The following packages should be installed to use some miscellaneous features:

.. csv-table:: 
   :file: _static/requirements_optional.csv
   :header-rows: 1

For plotted movies, the :command:`ffmpeg` executable should be available. Reading and
writing :class:`~pde.storage.MovieStorage` files uses the optional `av` package.
Additional packages might be required for running the tests in the folder
:file:`tests` and to build the documentation in the folder :file:`docs`.
These packages are listed in the files :file:`requirements.txt` in the
respective folders.


Downloading `py-pde`
""""""""""""""""""""

The package can be simply checked out from
`github.com/zwicker-group/py-pde <https://github.com/zwicker-group/py-pde>`_.
To import the package from any python session, it might be convenient to include
the root folder of the package into the :envvar:`PYTHONPATH` environment variable.

This documentation can be built by calling the :command:`make html` in the
:file:`docs` folder.
The final documentation will be available in :file:`docs/build/html`.
Note that LaTeX documentation can be built using :command:`make latexpdf`.


A simple example
^^^^^^^^^^^^^^^^

After installation, the easiest way to get started is to run a diffusion simulation
on a one-dimensional grid.
The example below shows the full workflow: create a grid, initialize a field,
define a PDE, solve it, and inspect the final result.

.. code-block:: python

    import pde

    # 1. Define a one-dimensional domain with 64 support points
    grid = pde.UnitGrid([64])

    # 2. Create an initial scalar field with random values
    state = pde.ScalarField.random_uniform(grid, vmin=0, vmax=1)

    # 3. Define a simple PDE (diffusion equation)
    eq = pde.DiffusionPDE(diffusivity=0.1)

    # 4. Evolve the field in time
    result = eq.solve(state, t_range=1, dt=1e-3)

    # 5. Inspect the final state
    result.plot()

This script runs with the default solver and uses only the core API.
In practice, this is often enough to prototype a first model quickly.
Running the script should open a line plot of the final one-dimensional field.
Since the initial condition is random and diffusion smooths spatial variations,
the final profile is typically less jagged than the initial state.


You can read more about the package in the next section or move on to the
:doc:`manual/basic_usage` section to learn about boundary conditions, custom equations,
trackers, and result storage.

Package overview
^^^^^^^^^^^^^^^^

The main aim of the :mod:`pde` package is to simulate partial differential
equations in simple geometries.
Here, the time evolution of a PDE is determined using the method of lines by
explicitly discretizing space using fixed grids.
The differential operators are implemented using the `finite difference method
<https://en.wikipedia.org/wiki/Finite_difference_method>`_.
For simplicity, we consider only regular, orthogonal grids, where each axis has
a uniform discretization and all axes are (locally) orthogonal.
Currently, we support simulations on  
:class:`~pde.grids.cartesian.CartesianGrid`,
:class:`~pde.grids.spherical.PolarSymGrid`,
:class:`~pde.grids.spherical.SphericalSymGrid`, and 
:class:`~pde.grids.cylindrical.CylindricalSymGrid`,
with and without periodic boundaries where applicable.

Fields are defined by specifying values at the grid points using the classes
:class:`~pde.fields.scalar.ScalarField`,
:class:`~pde.fields.vectorial.VectorField`, and
:class:`~pde.fields.tensorial.Tensor2Field`.
These classes provide methods for applying differential operators to the fields, 
e.g., the result of applying the Laplacian to a scalar field is returned by
calling the method :meth:`~pde.fields.scalar.ScalarField.laplace`, which
returns another instance of :class:`~pde.fields.scalar.ScalarField`, whereas
:meth:`~pde.fields.scalar.ScalarField.gradient` returns a
:class:`~pde.fields.vectorial.VectorField`.
Combining these functions with ordinary arithmetic on fields allows us to
represent the right hand side of many partial differential equations that appear
in physics.
Importantly, the differential operators work with flexible boundary conditions. 

The PDEs to solve are represented as a separate class inheriting from 
:class:`~pde.pdes.base.PDEBase`.
One example defined in this package is the diffusion equation implemented as
:class:`~pde.pdes.diffusion.DiffusionPDE`, but more specific situations need to
be implemented by the user.
Most notably, PDEs can be specified by their expression using the convenient
:class:`~pde.pdes.pde.PDE` class.

The PDEs are solved using solver classes, where a simple explicit solver is
implemented by :class:`~pde.solvers.euler.EulerSolver`, but more advanced
implementations are available.
Each solver object represents the integration strategy and configuration; during
simulation it constructs an executable stepping function that advances the state
in time.
To obtain more details during the simulation, trackers can be supplied to the
controller, which analyze intermediate states periodically. Typical
trackers include
:class:`~pde.trackers.trackers.ProgressTracker` (display simulation progress),
:class:`~pde.trackers.trackers.PlotTracker` (display images of the simulation),
and :class:`~pde.trackers.trackers.SteadyStateTracker` (aborting simulation when
a stationary state is reached).
Others can be found in the :mod:`~pde.trackers.trackers` module.
Moreover, we provide :class:`~pde.storage.memory.MemoryStorage` and
:class:`~pde.storage.file.FileStorage`, which can be used as trackers
to store intermediate states in memory and in files, respectively.
