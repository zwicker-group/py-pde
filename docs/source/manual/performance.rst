Performance
^^^^^^^^^^^

Measuring performance
"""""""""""""""""""""
..  figure:: /_images/performance_cahn_hilliard.*
    :figwidth: 50%
    :align: right
    :alt: Runtime as a function of simulation time for various backends.

    Performance of solving the Cahn-Hilliard equation with various backends.

The performance of the `py-pde` package depends on many details and general 
statements are thus difficult to make.
However, since the core operators can be compiled using :mod:`numba`, :mod:`jax`, 
:mod:`torch` or :mod:`mlx`, many operations of the package perform at speeds comparable
to compiled languages.
For a simple test case, consider the plot on the right, which shows how much real time
passed until a certain simulation time was reached.
Here, the slope of the curve quantifies the raw speed of the solver, whereas the
intercept with the y-axis indicates the start-up time, which is mainly dominated by the
compilation of the code.
The trade-off between compilation time and run time varies between backends and will
also depend on details of the simulation.

A more microscopic performance measurement concerns the actual operators, which can also
be compiled using various backends.
Generally, a simple Laplace operator applied to fields defined on a Cartesian
grid has performance that is similar to the operators supplied by the
`OpenCV <https://opencv.org>`_ package.
The following figures illustrate this by showing the duration of evaluating the
Laplacian on grids of increasing number of support points for
two different boundary conditions (lower duration is better):


.. image:: /_images/performance_periodic.*
   :width: 49%

.. image:: /_images/performance_noflux.*
   :width: 49%


Note that the call overhead is generally lower in the `py-pde` package, so that the
performance on small grids is particularly good using the `numba` backend (blue line).
Moreover, further speed-up is possible (blue dotted line) if boundary conditions do not
need to be set, i.e., if ghost cells were set by some other function before.
However, realistic use cases probably need more complicated operations and it is
thus always necessary to profile the respective code.
This can be done using the function
:func:`~pde.tools.misc.estimate_computation_speed` or the traditional
:mod:`timeit`, :mod:`profile`, or even more sophisticated profilers like
`pyinstrument <https://github.com/joerick/pyinstrument>`_.


General numerical strategies
""""""""""""""""""""""""""""

The most important performance choices are often numerical rather than
implementation-specific. In particular, the runtime of a PDE simulation depends
strongly on the number of spatial degrees of freedom, the time-stepping method,
and the requested accuracy.

Spatial discretization
~~~~~~~~~~~~~~~~~~~~~~

Using a coarser grid reduces the number of values that need to be stored and
updated. For a grid with ``N`` support points in each of ``d`` dimensions, the
total number of grid points scales as ``N**d``. Consequently, modest reductions
in spatial resolution can substantially reduce memory use and runtime in
two- and three-dimensional simulations.

However, the grid must still resolve all relevant physical length scales, such
as interfaces, droplets, or patterns. A useful workflow is therefore to first
perform convergence tests: repeat a representative simulation on successively
finer grids and check that the quantities of interest do not change
significantly.

For example, a coarse exploratory simulation might use:

.. code-block:: python

    from pde import CartesianGrid, ScalarField, DiffusionPDE

    grid = CartesianGrid([(0, 32), (0, 32)], shape=32, periodic=True)
    state = ScalarField.random_uniform(grid, vmin=0, vmax=1)

    eq = DiffusionPDE(diffusivity=0.1)
    result = eq.solve(state, t_range=10)

A production calculation could then be repeated with, for instance,
``CartesianGrid([(0, 32), (0, 32)], shape=64)`` and
``CartesianGrid([(0, 32), (0, 32)], shape=128)`` to assess spatial convergence.

Time stepping
~~~~~~~~~~~~~

The time step has a direct effect on runtime: fewer time steps generally mean
a faster simulation. However, explicit methods are often limited by numerical
stability. For example, for diffusion equations, a von Neumann stability
analysis shows that the maximum stable explicit time step typically scales as

.. math::

    \Delta t_\mathrm{max} \propto \Delta x^2.

Thus, refining a grid can increase the computational cost twice: there are more
grid points and the allowed time step becomes smaller.

When supported by the chosen solver, adaptive stepping is often a convenient
way to balance accuracy and runtime. The solver automatically chooses larger
steps when the state changes slowly and smaller steps when required for
stability or accuracy:

.. code-block:: python

    result = eq.solve(state, t_range=10, adaptive=True)

An initial time step can be supplied when a suitable scale is known:

.. code-block:: python

    result = eq.solve(state, t_range=10, dt=1e-3, adaptive=True)

For a fixed-step simulation, choose the largest time step that gives stable and
sufficiently accurate results:

.. code-block:: python

    result = eq.solve(state, t_range=10, dt=1e-3)

The appropriate value depends on the PDE, the grid spacing, the discretization,
and the solver. It should therefore be checked by comparing simulations with
smaller time steps.

Choose an appropriate solver
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Different solvers have different stability properties and computational costs.
Explicit solvers are simple and can be very efficient for problems with
moderate stability restrictions. The implicit methods of the ``scipy`` solver can
be preferable when explicit time stepping would require prohibitively small steps.
See :ref:`documentation-solvers` for a comparison of the solvers and the time steps
that they allow.

For long simulations, it can be useful to compare several solver choices on a
small representative problem before running an expensive calculation. The
optimal choice depends on the PDE, parameter regime, grid, and desired
accuracy.

Avoid unnecessary work
~~~~~~~~~~~~~~~~~~~~~~

Performance can also improve substantially by avoiding calculations that are
not needed. Typical examples include:

* storing data only at selected times instead of every time step;
* reducing the frequency of expensive trackers;
* avoiding plotting during a simulation;
* using a smaller domain when the physics permits it;
* reusing compiled PDEs, operators, and grids when repeatedly solving similar
  problems.

In particular, plotting and writing data can dominate the total runtime for
small or moderately sized simulations. For performance measurements, it is
therefore useful to first run simulations without trackers or output and then
add only the required diagnostics.


Computational backends
""""""""""""""""""""""

The choice of computational backend can strongly affect the runtime of a
simulation. Broadly, :mod:`py-pde` supports three execution models:

* **CPU backends**, where a simulation is run in one Python process on one or
  several shared-memory CPU cores;
* **GPU backends**, where array operations are executed on a GPU;
* **MPI backends**, where a spatial domain is split between several Python
  processes, potentially running on different machines.

The backends available in the current environment can be inspected using:

.. code-block:: python

    from pde.backends.registry import available_backends, registered_backends

    print(available_backends())
    print(registered_backends())

The function :func:`~pde.backends.registry.available_backends` lists backends
whose dependencies are installed and which can be used immediately.
In contrast, :func:`~pde.backends.registry.registered_backends` also includes
backends known to :mod:`py-pde` whose optional dependencies are not installed.

To select a certain backend, specify it in the solver call:

.. code-block:: python

    result = eq.solve(state, t_range=10, dt=1e-3, backend="jax")

The default backend can also be controlled through :ref:`configuration`.

Compiled backends usually have a one-time startup cost. For example, the first
use of a :mod:`numba`, :mod:`jax`, :mod:`torch`, or :mod:`mlx` operation may compile a
kernel. This compilation can dominate short calculations, while the compiled
code can be much faster for large grids or long simulations. Consequently, it
is useful to distinguish total runtime from the steady-state runtime after
initial compilation.

CPU backends
~~~~~~~~~~~~

The :mod:`numpy` backend is a useful default for small simulations, debugging,
and applications where compilation overhead is more important than raw
throughput. It relies on vectorized NumPy operations and may use optimized
BLAS/LAPACK libraries for relevant numerical operations.

The :mod:`numba` backend compiles numerical kernels to machine code using LLVM.
It is often the fastest general-purpose CPU backend for repeated local
operations on medium and large grids. It is particularly beneficial when the
same operators or PDE are used repeatedly.

For meaningful timing measurements of compiled operations, first trigger
compilation and then measure repeated calls:

.. code-block:: python

    # The first call may compile numerical kernels.
    result = state.laplace("auto_periodic_neumann")

    # Subsequent calls are more representative of the sustained performance.
    for _ in range(100):
        result = state.laplace("auto_periodic_neumann")

Some CPU operations can use shared-memory multithreading. For Numba, the
maximum number of threads can be controlled, for example, using:

.. code-block:: bash

    NUMBA_NUM_THREADS=8 python simulation.py

The optimal thread count depends on the grid size, the operation, and the
hardware. More threads do not always improve performance, particularly for
small problems or operations limited by memory bandwidth. Automatic
multithreading can also be controlled through :ref:`configuration`.

CPU performance can further depend on the installed numerical software stack,
including:

* the compiler and LLVM version used by Numba;
* the versions of NumPy, SciPy, and Numba;
* the BLAS/LAPACK implementation used by NumPy and SciPy;
* CPU vectorization support;
* threading libraries such as Intel Threading Building Blocks (TBB);
* optimized vector-math libraries such as Intel SVML.

For example, MacPorts installations might use:

.. code-block:: bash

    port install py312-numpy +gcc14+openblas
    port install py312-scipy +gcc14+openblas
    port install py312-numba +tbb

These commands are platform-specific examples and may become outdated. When
performance is important, benchmark the actual target environment instead of
assuming that one numerical-library configuration is universally optimal.

GPU backends
~~~~~~~~~~~~

The :mod:`jax`, :mod:`torch`, and :mod:`mlx` backends can execute operations on GPUs when
their GPU-enabled variants are installed and a compatible device is available.
GPU execution is most beneficial for sufficiently large arrays and long
calculations, where the computational work outweighs compilation and
CPU--GPU-transfer overhead.

The available PyTorch devices can be inspected with:

.. code-block:: python

    import torch

    print(torch.cuda.is_available())

    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0))

    result = eq.solve(state, t_range=10, dt=1e-3, backend="torch:cuda")


For JAX, use:

.. code-block:: python

    import jax

    print(jax.devices())

    result = eq.solve(state, t_range=10, dt=1e-3, backend="jax:gpu:0")

Here, the ``0`` additional specifies that the first GPU device should be used.

The :mod:`mlx` backend is only available on Apple silicon and should use the built-in
GPU automatically. Simple use ``backend="mlx"`` to choose this backend.

A GPU is not necessarily faster for small simulations. Performance can be
limited by compilation, host-device transfers, unsupported operations, or
frequent Python-level callbacks. GPU backends are most effective when many
array operations are applied to large fields while the data remain on the
device for the full simulation.

The installation procedure for GPU-enabled JAX and PyTorch depends on the
operating system, Python version, GPU driver, and CUDA or ROCm version.
Consult the installation documentation of
`JAX <https://docs.jax.dev/en/latest/installation.html>`_ or
`PyTorch <https://pytorch.org/get-started/locally/>`_ for compatible package
versions.

Distributed-memory MPI backend
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For simulations that exceed the memory or computational capacity of a single
machine, :mod:`py-pde` supports distributed-memory parallelization using the
`Message Passing Interface (MPI) <https://en.wikipedia.org/wiki/Message_Passing_Interface>`_.
MPI uses several Python processes. Each process evolves a subdomain of the
full spatial grid and exchanges boundary data with neighboring processes.

MPI is most useful for large grids, especially in two and three dimensions.
For small grids, communication and process-startup overhead can outweigh the
benefit of distributing the computation.

To use MPI, install an MPI implementation and the optional :mod:`numba-mpi`
package. The special solver
:class:`~pde.solvers.explicit_mpi.ExplicitMPISolver` is then selected using
``solver="explicit_mpi"``.

A minimal MPI simulation is:

.. code-block:: python

   from pde import DiffusionPDE, ScalarField, UnitGrid

   grid = UnitGrid([64, 64])
   state = ScalarField.random_uniform(grid, 0.2, 0.3)

   eq = DiffusionPDE(diffusivity=0.1)
   result = eq.solve(
       state,
       t_range=10,
       dt=0.1,
       backend="numba_mpi",
       solver="explicit_mpi",
   )

   # Only the main MPI process receives the result.
   if result is not None:
       result.plot()

Save this code as :file:`multiprocessing.py` and start it using:

.. code-block:: bash

    mpiexec -n 2 python3 multiprocessing.py

The number following ``-n`` determines the number of MPI processes. In this
example, the grid is split into two subgrids, each handled by one process.
Boundary values are exchanged automatically between neighboring subdomains.

On some macOS MPI installations, it can be necessary to specify the local host
explicitly:

.. code-block:: bash

    mpiexec -n 2 -host localhost:2 python3 multiprocessing.py

The grid decomposition can be controlled with the ``decomposition`` argument,
which specifies how often each grid axis is divided. For example, a
two-dimensional grid can be divided into four subdomains along its first axis
using:

.. code-block:: python

    result = eq.solve(
        state,
        t_range=10,
        backend="numba_mpi",
        solver="explicit_mpi",
        decomposition=[4, 1],
    )

All processes initially execute the Python script independently. Once the MPI
solver is invoked, :mod:`py-pde` distributes the field data and evolves the
subdomains in parallel. Trackers are generally evaluated only on the main
process, and only this process returns the final field. This avoids duplicate
output and simultaneous writes from several processes.

.. warning::
   MPI domain decomposition is most reliable for local PDE operations. Global
   operations may require communication between all MPI processes. For example,
   global integrals need explicit reduction across subdomains; this is handled
   for standard field operations such as
   :attr:`~pde.fields.scalar.ScalarField.integral`, but custom PDE code should
   be checked carefully.

Profiling and backend selection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

There is no universally fastest backend. The optimal choice depends on grid
size, PDE complexity, simulation duration, available hardware, and the relative
cost of computation, communication, and compilation.

Profile representative simulations as described in `Measuring performance`_ or using
:func:`~pde.tools.misc.estimate_computation_speed`, :mod:`timeit`,
:mod:`profile`, or tools such as
`pyinstrument <https://github.com/joerick/pyinstrument>`_.

When comparing backends, measure both the total wall-clock runtime and the
runtime after setup or compilation. The former matters for short interactive
calculations, while the latter is generally more relevant for long production
simulations.