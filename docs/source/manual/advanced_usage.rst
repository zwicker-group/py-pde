Advanced usage
^^^^^^^^^^^^^^

Boundary conditions
"""""""""""""""""""
A crucial aspect of partial differential equations are boundary conditions, which need
to be specified at the domain boundaries. For the simple domains contained in `py-pde`,
all boundaries are orthogonal to one of the axes in the domain, so boundary conditions
need to be applied to both sides of each axis. Here, the lower side of an axis can have
a different condition than the upper side. For instance, one can enforce the value of a
field to be `4` at the lower side and its derivative (in the outward direction) to be
`2` on the upper side using the following code:

.. code-block:: python

    bc = {"x-": {"value": 4}, "x+": {"derivative": 2}}

    grid = pde.UnitGrid([16])
    field = pde.ScalarField(grid)
    field.laplace(bc)

Here, the Laplace operator applied to the field in the last line will respect
the boundary conditions. Note that both sides of the axis can be specified together if
their conditions are the same. For instance, to enforce a value of `3` on both side, one
could simply use :code:`bc = {"x": {"value": 3}}`.
Vectorial boundary conditions, e.g., to calculate the vector gradient or tensor
divergence, can have vectorial values for the boundary condition.
Generally, only the normal components at a boundary need to be specified if an operator
reduces the rank of a field, e.g., for divergences. Otherwise, e.g., for gradients and
Laplacians, the full field needs to be specified at the boundary.

Boundary values that depend on space can be set by specifying a mathematical expression,
which may depend on the coordinates of all axes:

.. code-block:: python

    # two different conditions for lower and upper end of x-axis
    bc_left = {"derivative": 0.1}
    bc_right = {"value": "sin(y / 2)"}
    # the same condition on the lower and upper end of the y-axis
    bc_y = {"value": "sqrt(1 + cos(x))"}

    grid = UnitGrid([32, 32])
    field = pde.ScalarField(grid)
    field.laplace(bc={"x-": bc_left, "x+": bc_right, "y": bc_y})

.. warning::
    To interpret arbitrary expressions, the package uses :func:`exec`. It
    should therefore not be used in a context where malicious input could occur.

Heterogeneous values can also be specified by directly supplying an array, whose shape
needs to be compatible with the boundary, i.e., it needs to have the same shape as the
grid but with the dimension of the axis along which the boundary is specified removed.

There also exist special boundary conditions that impose a more complex value of the
field (:code:`bc="value_expression"`) or its derivative
(:code:`bc="derivative_expression"`). Beyond the spatial coordinates that are already
supported for the constant conditions above, the expressions of these boundary
conditions can depend on the time variable :code:`t`. Moreover, these boundary
conditions also accept python functions with signature `(adjacent_value, dx, *coords, t)`,
thus greatly enlarging the flexibility with which boundary conditions can be expressed.
Note that PDEs need to supply the current time `t` when setting the boundary conditions,
e.g., when applying the differential operators. The pre-defined PDEs and the general
class :class:`~pde.pdes.pde.PDE` already support time-dependent boundary conditions.

To specify the same boundary conditions for many sides, the wildcard specifier can be
used: For example, :code:`bc = {"*": {"value": 1}, "y+": {"derivative": 0}}` specifies
Dirichlet conditions for all axes, except the upper y-axis, where a Neumann condition is
imposed instead. If all axes have the same condition, the outer dictionary can be
skipped, so that :code:`bc = {"*": {"value": 1}}` imposes the same conditions as
:code:`bc = {"value": 1}`. Moreover, many boundaries have convenient names, so that for
instance `x-` can be replaced by `left`, and `y+` can be replaced by `top`.

One important aspect about boundary conditions is that they need to respect the
periodicity of the underlying grid. For instance, in a 2D grid with one periodic axis,
the following boundary condition can be used:

.. code-block:: python

    grid = pde.UnitGrid([16, 16], periodic=[True, False])
    field = pde.ScalarField(grid)
    field.laplace({"x": "periodic", "y": {"derivative": 0}})

For convenience, this typical situation can be described with the special boundary
condition `auto_periodic_neumann`, e.g., calling the Laplace operator using 
:code:`field.laplace("auto_periodic_neumann")` is identical to the example above.
Similarly, the special condition `auto_periodic_dirichlet` enforces periodic boundary
conditions or Dirichlet boundary condition (vanishing value), depending on the
periodicity of the underlying grid. 

In summary, we have the following options for boundary conditions on a field :math:`c`

.. list-table:: Supported boundary conditions
   :widths: 20 30 50
   :header-rows: 1

   * - Name
     - Condition
     - Example
   * - Dirichlet
     - :math:`c = 0`
     - :code:`"dirichlet"` or :code:`"value"`
   * -
     - :math:`c = \textrm{const}`
     - :code:`{"value": 1.5}`
   * -
     - :math:`c = f(x, t)`
     - :code:`{"value_expression": "sin(x)"}`
   * -
     - :math:`c = f(x, t)`
     - :code:`{"value_expression": func}` with function :code:`func(value, dx, *coords, t)`
   * - Neumann
     - :math:`\partial_n c = 0`
     - :code:`"neumann"` or :code:`"derivative"`
   * -
     - :math:`\partial_n c = \textrm{const}`
     - :code:`{"derivative": -2}`
   * -
     - :math:`\partial_n c = f(x, t)`
     - :code:`{"derivative_expression": "exp(t)"}`
   * - Robin
     - :math:`\partial_n c + \textrm{value}\cdot c = \textrm{const}`
     - :code:`{"type": "mixed", "value": 2, "const": 7}`
   * -
     - :math:`\partial_n c + \textrm{value}\cdot c = \textrm{const}`
     - :code:`{"type": "mixed_expression", "value": "exp(t)", "const": "3 * x"}`
   * - Curvature
     - :math:`\partial_n^2 c = \textrm{const}`
     - :code:`{"curvature": 3}`
   * -
     - 
     -
   * - Periodic
     - :math:`c(0) = c(L)`
     - :code:`"periodic"`
   * - Anti-periodic
     - :math:`c(0) = -c(L)`
     - :code:`"anti-periodic"`
   * -
     - 
     -
   * - Periodic or Dirichlet
     - :math:`c(0) = c(L)` or :math:`c = 0`
     - :code:`"auto_periodic_dirichlet"`
   * - Periodic or Neumann
     - :math:`c(0) = c(L)` or :math:`\partial_n c = 0`
     - :code:`"auto_periodic_neumann"`

Here, :math:`\partial_n` denotes a derivative in outward normal direction, :math:`f`
denotes an arbitrary function given by an expression (see next section), :math:`x`
denotes coordinates along the boundary, :math:`t` denotes time.

Finally, we support the advanced technique of setting the virtual points at the boundary
manually. This can be achieved by passing a python function that takes as 
its first argument a :class:`~numpy.ndarray`, which contains the full field data
including the virtual points, and a second, optional argument, which is a dictionary
containing additional parameters, like the current time point `t` in case of a
simulation; see :class:`~pde.grids.boundaries.axes.BoundariesSetter` for more details.


.. _documentation-expressions:

Expressions
"""""""""""
Expressions are strings that describe mathematical expressions. They can be used in
several places, most prominently in defining PDEs using :class:`~pde.pdes.pde.PDE`,
in creating fields using :meth:`~pde.fields.scalar.ScalarField.from_expression`, and in
defining boundary conditions; see section above.
Expressions are parsed using :mod:`sympy`, so  the expected syntax is defined by this
Python package. While we describe some common use cases below, it might be best to test
the abilities using the :func:`~pde.tools.expressions.evaluate` function.  


.. warning::
    To interpret arbitrary expressions, the package uses :func:`exec`. It
    should therefore not be used in a context where malicious input could occur.

Simple expressions can contain many standard mathematical functions, e.g.,
:code:`sin(a) + b**2` is a valid expression. :class:`~pde.pdes.pde.PDE` and 
:func:`~pde.tools.expressions.evaluate` furthermore accept differential operators
defined in this package. Note that operators need to be specified with their full name,
i.e., `laplace` for a scalar Laplacian and `vector_laplace` for a Laplacian operating on
a vector field. Moreover, the dot product between two vector fields can be denoted by
using :code:`dot(field1, field2)` in the expression, and :code:`outer(field1, field2)`
calculates an outer product. In this case, boundary conditions for the operators can be
specified using the `bc` argument, in which case the same boundary conditions are
applied to all operators. The additional argument `bc_ops` provides a more fine-grained
control, where conditions for each individual operator can be specified.

Field expressions can also directly depend on spatial coordinates. For instance, if a
field is defined on a two-dimensional Cartesian grid, the variables :code:`x` and
:code:`y` denote the local coordinates. To initialize a step profile in the
:math:`x`-direction, one can use either :code:`(x > 5)` or :code:`heaviside(x - 5, 0.5)`,
where the second argument denotes the returned value in case the first argument is `0`.
For convenience, Cartesian coordinates are also available when using curvilinear grids.
The respective coordinate values at a point can be accessed using :code:`cartesian[i]`,
where :code:`i` is an index, e.g., `i=0` for the first axis (normally the x-axis).
Finally, expressions for equations in :class:`~pde.pdes.pde.PDE` can explicitly depend
on time, which is denoted by the variable :code:`t`.

Expressions also support user-defined functions via the `user_funcs` argument, which is
a dictionary that maps the name of a function to an actual implementation. Finally,
constants can be defined using the `consts` argument. Constants can either be individual
numbers or spatially extended data, which provide values for each grid point. Note that
in the latter case only the actual grid data should be supplied, i.e., the `data`
attribute of a potential field class. 


Custom PDE classes
""""""""""""""""""
To implement a new PDE in a way that all of the machinery of `py-pde` can be
used, one needs to subclass :class:`~pde.pdes.base.PDEBase` and overwrite at 
least the :meth:`~pde.pdes.base.PDEBase.evolution_rate` method.
A simple implementation for the Kuramoto–Sivashinsky equation could read 

.. code-block:: python

    class KuramotoSivashinskyPDE(PDEBase):

        def evolution_rate(self, state, t=0):
            """Evaluate the right hand side of the evolution equation."""
            state_laplacian = state.laplace(bc="auto_periodic_neumann")
            state_gradient = state.gradient(bc="auto_periodic_neumann")
            return (- state_laplacian.laplace(bc="auto_periodic_neumann")
                    - state_laplacian
                    - 0.5 * state_gradient.to_scalar("squared_sum"))

A slightly more advanced example would allow for attributes that for
instance define the boundary conditions and the diffusivity:

.. code-block:: python

    class KuramotoSivashinskyPDE(PDEBase):

        def __init__(self, diffusivity=1, bc="auto_periodic_neumann", bc_laplace="auto_periodic_neumann"):
            """Initialize the class with a diffusivity and boundary conditions."""
            self.diffusivity = diffusivity
            self.bc = bc
            self.bc_laplace = bc_laplace

        def evolution_rate(self, state, t=0):
            """Evaluate the right hand side of the evolution equation."""
            state_laplacian = state.laplace(bc=self.bc)
            state_gradient = state.gradient(bc=self.bc)
            return (- state_laplacian.laplace(bc=self.bc_laplace)
                    - state_laplacian
                    - 0.5 * self.diffusivity * (state_gradient @ state_gradient))

We replaced the call to :code:`to_scalar('squared_sum')` with a 
dot product with itself (using the `@` notation), which is equivalent.
Note that the numpy implementation of the right hand side of the PDE is rather
slow since it runs mostly in pure python and constructs a lot of intermediate
field classes.
While such an implementation is helpful for testing initial ideas, actual
computations should be performed with compiled PDEs as described below.

Another feature of custom PDE classes is a special function that is called after every
time step. This function is defined by :meth:`~pde.pdes.base.PDEBase.make_post_step_hook` and
allows direct manipulation of the state data and also abortion of the simulation by
raising :class:`StopIteration` (this latter function does not work with all backends).

.. code-block:: python

    from pde.tools.misc import get_array_namespace

    class AbortEarlyPDE(PDEBase):

        def make_post_step_hook(self, state, backend):
            """Create a hook function that is called after every time step."""

            def post_step_hook(state_data, t, post_step_data):
                """Limit state to [-1, 1] & abort when standard deviation exceeds 1."""
                nx = get_array_namespace(state_data)  # support different array backends
                state_data = nx.clip(state_data, -1, 1)  # limit state
                if state_data.std() > 1:
                    raise StopIteration  # abort simulation
                post_step_data += 1  # increment number of times hook was called
                return state_data, post_step_data

            return post_step_hook, 0  # hook function and initial value for data

        def evolution_rate(self, state, t=0):
            """Evaluate the right hand side of the evolution equation."""
            return state

We here use a simple constant evolution equation. The hook defined by the first method
does two things: First, it limits the state to the interval `[-1, 1]` using
:func:`numpy.clip` or the equivalent functions of other array backends determined using
:func:`~pde.tools.misc.get_array_namespace`.
Second, it evaluates the standard deviation across the entire data,
aborting the simulation when the value exceeds one. Note that the hook always receives
the data as a simple array (:class:`numpy.ndarray`, :class:`jax.array`,
:class:`torch.Tensor`, etc.) and not as a full field class. The hook can
also keep track of additional data via :code:`post_step_data`.


Low-level operators
"""""""""""""""""""
This section explains how to use the low-level version of the field operators.
This is necessary for the compiled implementations described above and
it might be necessary to use parts of the `py-pde` package in other packages.


Differential operators
**********************
Applying a differential operator to an instance of
:class:`~pde.fields.scalar.ScalarField` is as simple as calling
:code:`field.laplace(bc)`, where `bc` denotes the boundary conditions.
Calling this method returns another :class:`~pde.fields.scalar.ScalarField`,
which in this case contains the discretized Laplacian of the original field.
The equivalent call using the low-level interface is

.. code-block:: python

    apply_laplace = field.grid.make_operator("laplace", bc)

    laplace_data = apply_laplace(field.data)

Here, the first line creates a function :code:`apply_laplace` for the given grid
:code:`field.grid` and the boundary conditions `bc`.
This function can be applied to :class:`numpy.ndarray` instances, e.g.
:code:`field.data`.
Note that the result of this call is again a :class:`numpy.ndarray`.

Similarly, a gradient operator can be defined

.. code-block:: python

    grid = UnitGrid([6, 8])
    apply_gradient = grid.make_operator("gradient", bc="auto_periodic_neumann")

    data = np.random.random((6, 8))
    gradient_data = apply_gradient(data)
    assert gradient_data.shape == (2, 6, 8)

Note that this example does not even use the field classes. Instead, it directly
defines a `grid` and the respective gradient operator.
This operator is then applied to a random field and the resulting
:class:`numpy.ndarray` represents the 2-dimensional vector field.

The :code:`make_operator` method of the grids generally supports the following
differential operators: :code:`'laplace'`, :code:`'gradient'`,
:code:`'gradient_squared'`, :code:`'divergence'`, :code:`'vector_gradient'`,
:code:`'vector_laplace'`, and :code:`'tensor_divergence'`.
Moreover, generic operators that perform a derivative along a single axis are supported:
Specifying :code:`'d_dx'` for instance performs a single derivative along the `x`-direction,
:code:`'d_dy_forward'` uses a forward derivative along the `y`-direction, and
:code:`'d_d2r'` performs a second derivative in `r`-direction.
A complete list of operators supported by a certain grid class can be obtained from the
class property :attr:`GridClass.operators`.
New operators can be added using the class method :meth:`GridClass.register_operator`.


Field integration
*****************
The integral of an instance of :class:`~pde.fields.scalar.ScalarField` is
usually determined by accessing the property :code:`field.integral`.
Since the integral of a discretized field is basically a sum weighted by the
cell volumes, calculating the integral using only :mod:`numpy` is easy:


.. code-block:: python

    cell_volumes = field.grid.cell_volumes
    integral = (field.data * cell_volumes).sum()

Note that :code:`cell_volumes` is a simple number for Cartesian grids, but is
an array for more complicated grids, where the cell volume is not uniform.
In a :class:`~pde.pdes.pde.PDE` expression, ``average(c)`` computes the spatial
mean of field ``c`` with these same weights. For example, ``c - average(c)``
subtracts the domain average from the field at each point.


Field interpolation
*******************
The fields defined in the `py-pde` package also support linear interpolation
by calling :code:`field.interpolate(point)`.
Similarly to the differential operators discussed above, this call can also be
translated to code that does not use the full package:

.. code-block:: python

    grid = UnitGrid([6, 8])
    interpolate = grid.make_integrator(bc="auto_periodic_neumann")

    data = np.random.random((6, 8))
    value = interpolate(data, np.array([3.5, 7.9]))

We first create a function :code:`interpolate`, which is then used to
interpolate the field data at a certain point.
Note that the coordinates of the point need to be supplied as a
:class:`numpy.ndarray` and that only the interpolation at single points is
supported.
However, iteration over multiple points can be fast when the loop is compiled
by a backend.


Inner products
**************
For vector and tensor fields, `py-pde` defines inner products that can be
accessed conveniently using the `@`-syntax: :code:`field1 @ field2` determines
the scalar product between the two fields.
The package also provides an implementation for an dot-operator:


.. code-block:: python

    grid = UnitGrid([6, 8])
    field1 = VectorField.random_normal(grid)
    field2 = VectorField.random_normal(grid)

    dot_operator = field1.make_dot_operator()

    result = dot_operator(field1.data, field2.data)
    assert result.shape == (6, 8)

Here, :code:`result` is the data of the scalar field resulting from the dot
product. 


Compiled implementations of PDEs
""""""""""""""""""""""""""""""""
The compiled operators introduced in the previous section can be used to
implement a compiled method for the evolution rate of PDEs.
As an example, we now extend the class :class:`KuramotoSivashinskyPDE`
introduced above:


.. code-block:: python

    class KuramotoSivashinskyPDE(PDEBase):

        def __init__(self, diffusivity=1, bc="auto_periodic_neumann", bc_laplace="auto_periodic_neumann"):
            """Initialize class with diffusivity and boundary conditions."""
            self.diffusivity = diffusivity
            self.bc = bc
            self.bc_laplace = bc_laplace


        def evolution_rate(self, state, t=0):
            """Evaluate right hand side of PDE."""
            state_laplacian = state.laplace(bc=self.bc)
            state_gradient = state.gradient(bc=self.bc)
            return (- state_laplacian.laplace(bc=self.bc_laplace)
                    - state_laplacian
                    - 0.5 * self.diffusivity * (state_gradient @ state_gradient))


        def make_evolution_rate(self, state, backend):
            """Make compilable implementation of the evolution rate."""
            # make attributes locally available
            diffusivity = self.diffusivity

            # create operators with correct attributes
            args = {"backend": backend, "dtype": state.dtype}
            laplace_u = state.grid.make_operator("laplace", bc=self.bc, **args)
            gradient_u = state.grid.make_operator("gradient", bc=self.bc, **args)
            laplace2_u = state.grid.make_operator("laplace", bc=self.bc_laplace, **args)
            dot = VectorField(state.grid).make_dot_operator(backend=backend)

            def pde_rhs(state_data, t=0):
                """Evaluate right hand side of PDE."""
                state_laplacian = laplace_u(state_data)
                state_grad = gradient_u(state_data)
                return (- laplace2_u(state_laplacian)
                        - state_laplacian
                        - diffusivity / 2 * dot(state_grad, state_grad))

            return pde_rhs


To activate the compiled implementation of the evolution rate, we simply have
to overwrite the :meth:`~pde.pdes.base.PDEBase.make_evolution_rate` method.
This method expects an example of the state class (e.g., an instance of
:class:`~pde.fields.scalar.ScalarField`) and a backend.
The method returns a function that calculates the evolution rate.
The `state` argument is necessary to define the grid and the dimensionality of
the data that the returned function is supposed to be handling.
The implementation of the compiled function is split in several parts, where we 
first copy the attributes that are required by the implementation.
This is necessary, since backends, such as those based on :mod:`numba` or :mod:`torch`,
freeze the values when compiling the function, so that in the example above the
diffusivity cannot be altered without recompiling.
In the next step, we create all operators that we need subsequently.
Here, we use the boundary conditions defined by the attributes, which
requires two different laplace operators, since their boundary conditions might
differ.
In the last step, we define the actual implementation of the evolution rate as
a local function, which is returned and can be compiled by the backend.


.. _documentation-solvers:

Choosing a solver
"""""""""""""""""
The method that advances the state in time is chosen with the argument ``solver`` of
:meth:`~pde.pdes.base.PDEBase.solve`. The default is the explicit Euler method, which
adapts the time step automatically if ``dt`` is not given:

.. code-block:: python

    # Euler method with adaptive time steps
    eq.solve(state, t_range=10)
    # Runge-Kutta method with adaptive time steps
    eq.solve(state, t_range=10, solver="runge-kutta")
    # Crank-Nicolson method with fixed time steps
    eq.solve(state, t_range=10, dt=0.01, solver="crank-nicolson")

The time step does not only determine the accuracy. It is also limited by the fastest
process of the discretized equation, even if this process is not visible in the
solution. If :math:`\Lambda` is the largest rate of the equation, the time step
:math:`\Delta t` must fulfill :math:`\Lambda \, \Delta t < C`, where the constant
:math:`C` depends on the solver. The following table lists :math:`C` for processes that
decay and for undamped oscillations, and the order of the methods for equations without
noise:

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Solver
     - Order
     - Decay
     - Oscillation
     - Adaptive
     - Noise
   * - ``euler``
     - 1
     - 2
     - unstable
     - yes
     - yes
   * - ``milstein``
     - 1
     - 2
     - unstable
     - yes
     - yes
   * - ``adams-bashforth``
     - 2
     - 1
     - unstable
     - no
     - no
   * - ``runge-kutta``
     - 4
     - 2.8
     - 2.8
     - yes
     - no
   * - ``implicit``
     - 1
     - 1
     - 1
     - no
     - yes
   * - ``crank-nicolson``
     - 2
     - 2
     - 2
     - no
     - no
   * - ``scipy``
     - varies
     - varies
     - varies
     - always
     - no

Here, *Adaptive* and *Noise* state whether a solver supports adaptive time steps and
stochastic equations. Adaptive steps are not possible for stochastic equations.
The properties of ``scipy`` depend on the argument ``method``.

For example, the largest rate of the diffusion equation with diffusivity :math:`D` is
:math:`\Lambda = 4 d D / \Delta x^2` on a Cartesian grid with :math:`d` dimensions and
spacing :math:`\Delta x`. The time step of the Euler method must thus be smaller than
:math:`\Delta x^2 / (2 d D)`. Equations with fourth-order derivatives, like
:class:`~pde.pdes.cahn_hilliard.CahnHilliardPDE`, are more restrictive, since their
largest rate scales as :math:`\Delta x^{-4}`. Halving the spacing then requires 16 times
more steps. Adaptive steps respect these limits automatically, but they cannot exceed
them.

The following points can help to choose a solver:

* The default is fast and robust for many equations, although it is only of first order.
  The solver ``runge-kutta`` is more accurate.
* Equations that describe oscillations or waves without damping, like the Schrödinger
  equation, are unstable with ``euler`` for any time step. Use ``runge-kutta`` or
  ``crank-nicolson`` instead.
* Stochastic equations can be solved with ``euler``, ``milstein``, and ``implicit``. The
  solver ``milstein`` is more accurate for multiplicative noise.
* The solvers ``implicit`` and ``crank-nicolson`` determine the new state by iteration,
  which only converges if the time step is smaller than the limit given above. They do
  thus not allow larger steps than ``euler``. If the iteration does not converge, a
  :class:`~pde.solvers.base.ConvergenceError` is raised and the time step needs to be
  reduced.
* Stiff equations, where the solution changes much more slowly than the fastest process,
  can be solved with the implicit methods of the ``scipy`` solver, as shown below.

The implicit methods of :func:`scipy.integrate.solve_ivp`, like ``BDF``, are not limited
by the fastest process, but they need the Jacobian of the evolution rate. It is
important to specify which of its entries can be non-zero using the argument
``jac_sparsity``, since the calculation is otherwise very slow. For a scalar field on a
grid with one dimension and an equation with second-order derivatives, the rate at each
point only depends on the point itself and its two neighbors:

.. code-block:: python

    from scipy import sparse

    grid = pde.UnitGrid([1000])
    state = pde.ScalarField.random_uniform(grid)
    eq = pde.DiffusionPDE()

    shape = (1000, 1000)
    neighbors = sparse.diags([1.0, 1.0, 1.0], offsets=[-1, 0, 1], shape=shape)
    eq.solve(state, t_range=1e5, solver="scipy", method="BDF", jac_sparsity=neighbors)

This simulation evaluates the evolution rate only a few hundred times, whereas the Euler
method needs about 50000 steps. Periodic grids have additional entries in the corners of
the matrix, and equations with fourth-order derivatives, more dimensions, or several
fields have more neighbors. In two and three dimensions, solving the linear systems is more
expensive, so that explicit methods are often faster.

Independent of the solver, it is advisable to repeat a simulation with a smaller time
step, or a smaller ``tolerance`` for adaptive steps, to check whether the result
changes.


Stochastic partial differential equation
""""""""""""""""""""""""""""""""""""""""
We also support stochastic differential equations, which can be a lot trickier to deal
with than their deterministic counterparts.
The simplest way to define such an equation is the `noise` argument of the
:class:`~pde.pdes.pde.PDE` class, which sets the variance of the Gaussian white noise
that is added to each field:

.. code-block:: python

    eq = pde.PDE({"c": "laplace(c)"}, noise=0.1)

Multiplicative noise, where the variance depends on the fields themselves, the position,
or the time, is specified by an expression:

.. code-block:: python

    eq = pde.PDE({"c": "laplace(c)"}, noise={"c": "0.1 * c**2"}, noise_interpretation="ito")

Here, the keys of the dictionary denote the fields, so different noise variances can be
given for coupled equations; the wildcard key ``"*"`` sets the variance of all fields
that are not mentioned explicitly.
These expressions must be local, i.e., they cannot contain differential operators.
Since the derivative of the variance is obtained by differentiating the expression
symbolically, such equations can also be integrated using the
:class:`~pde.solvers.milstein.MilsteinSolver` and with interpretations other than Itô 
(set by the ``noise_interpretation`` argument).

If the noise cannot be expressed like this, we offer two different interfaces to define
the noise of a custom PDE class.
In the simplest case, one inherits from :class:`~pde.pdes.base.SDEBase`, which already
implements additive Gaussian white noise.
The following listing is thus sufficient to enable noise

.. code-block:: python

    class NoisyPDE(SDEBase):

        def evolution_rate(self, state, t=0):
            ...


    eq = NoisyPDE(noise=1)

In this case, the `noise` argument controls the variance of the additive noise.

In many situations, more complex multiplicative noise is needed.
Multiplicative noise implies that the noise variance depends on the value of the field
itself.
To allow such field-dependent noise, one can overwrite the method
:meth:`~pde.pdes.base.SDEBase.make_noise_variance`, which implements the additive noise
described above.
In the simplest case, we thus have

.. code-block:: python

    class NoisyPDE(SDEBase):

        noise_implementation = "variance"

        def evolution_rate(self, state, t=0):
            ...

        def make_noise_variance(self, state, backend, ret_diff=False):
            def noise_variance(state_data, t):
                return state_data**2
            return noise_variance

    eq = NoisyPDE()

Here, the factory method returns a function that can be evaluated to determine the noise
variance depending on the field (and time).
Because the variance is custom, the equation is assumed to be stochastic even when
``noise=0``. Custom classes should override
:attr:`~pde.pdes.base.SDEBase.is_sde` if they can determine when their noise vanishes
and deterministic solvers may be used. The default additive noise implementation and
the built-in expression-based PDE can detect zero noise automatically.

Stochastic differential equations with `multiplicative noise <https://en.wikipedia.org/wiki/Multiplicative_noise>`_
are much more difficult to analyze and simulate.
For instance, it is not sufficient to just give the evolution equation, but it needs to
be accompanied with an *interpretation*.
By default, we use the standard Itô interpretation, but it is possible to simulate other
interpretations by supplying the argument ``noise_interpretation`` to subclasses of
:class:`~pde.pdes.base.SDEBase`.
If another interpretation, such as ``stratonovich`` or ``anti-ito``, is specified, the
standard solvers automatically add the corresponding drift terms to convert the equation
to the standard Itô form.
To make this possible, the :meth:`~pde.pdes.base.SDEBase.make_noise_variance` now also
needs to return the derivative of the noise variance with respect to the field values:

.. code-block:: python

    from pde.tools.misc import get_array_namespace

    class NoisyPDE(SDEBase):

        noise_implementation = "variance"

        def evolution_rate(self, state, t=0):
            ...

        def make_noise_variance(self, state, backend, ret_diff=False):
            if ret_diff:
                def noise_variance(state_data, t):
                    return state_data**2, 2 * state_data
            else:
                def noise_variance(state_data, t):
                    return state_data**2
            return noise_variance

    eq = NoisyPDE(noise_interpretation="stratonovich")

Note that supplying the derivative is also required to use the
:class:`~pde.solvers.milstein.MilsteinSolver`, which has better convergence properties.

Finally, we offer a completely different way of implementing noise, which is a bit more
low-level.
Setting :attr:`~pde.pdes.base.SDEBase.noise_implementation` to ``"realization"``, the solvers look for
:meth:`~pde.pdes.base.SDEBase.make_noise_realization`, which should return a function
that can be called to determine a realization of the noise, which will be directly used
during time stepping.
In this setup, simple additive noise can be implemented as

.. code-block:: python

    class NoisyPDE(SDEBase):

        noise_implementation = "realization"

        def make_noise_realization(self, state, backend):
            # ensure that the implementation works on different backends
            noise = backend.make_gaussian_noise(state)
            scale_np = np.sqrt(1 / state.grid.cell_volumes)
            scale_native = backend.numpy_to_native(scale_np)

            def noise_realization(state_data, t):
                return scale_native * noise()

            return noise_realization

This complex approach is more versatile.
For example, it allows implementing non-Gaussian or conserved noise, if this is needed.
However, this approach does not benefit from the automatic evaluation of derivatives,
which is required to use the :class:`~pde.solvers.milstein.MilsteinSolver` and to
change the interpretation of the equation.

Setting ``noise_implementation = "none"`` disables noise and solves the equation
deterministically, even if a nonzero variance or custom noise implementation is present.
Custom implementations of ``is_sde`` must also respect this setting.

The default ``noise_implementation = "legacy"`` resolves the deprecated
``use_noise_variance`` and ``use_noise_realization`` flags. Existing SDE subclasses
should replace those flags with ``noise_implementation = "variance"`` or
``"realization"``. Enabling both legacy flags is no longer supported; select one
interface instead. If both flags are disabled, the equation is deterministic.
An explicit ``"variance"``, ``"realization"``, or ``"none"`` selection takes
precedence over the deprecated flags.
Stochastic equations must inherit from :class:`~pde.pdes.base.SDEBase` rather than
:class:`~pde.pdes.base.PDEBase`.
Solvers reject unrecognized noise implementations with ``NotImplementedError``;
support for a specific interface can also depend on the solver and backend.
