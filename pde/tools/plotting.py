"""Tools for plotting and controlling plot output using context managers.

.. autosummary::
   :nosignatures:

   add_scaled_colorbar
   nested_plotting_check
   is_current_figure
   disable_interactive
   plot_on_axes
   plot_on_figure
   indicate_axes_periodicity
   PlotReference
   MatplotlibPlotContext
   JupyterPlotContext
   get_plot_context
   in_ipython
   napari_viewer
   napari_add_layers

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

import contextlib
import functools
import io
import logging
import sys
import warnings
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Literal

from .. import config
from ..tools.docstrings import replace_in_docstring

if TYPE_CHECKING:
    from collections.abc import Generator

    import matplotlib as mpl
    import matplotlib.cm
    import napari
    from matplotlib.artist import Artist

    from ..grids.base import GridBase


_logger = logging.getLogger(__name__)
""":class:`logging.Logger`: Logger for plotting module."""


def add_scaled_colorbar(
    axes_image: matplotlib.cm.ScalarMappable,
    ax=None,
    aspect: float = 20,
    pad_fraction: float = 0.5,
    label: str = "",
    **kwargs,
):
    """Add a vertical color bar to an image plot.

    The height of the colorbar is now adjusted to the plot, so that the width
    determined by `aspect` is now given relative to the height. Moreover, the
    gap between the colorbar and the plot is now given in units of the fraction
    of the width by `pad_fraction`.

    Inspired by https://stackoverflow.com/a/33505522/932593

    Args:
        axes_image (:class:`matplotlib.cm.ScalarMappable`):
            Mappable object, e.g., returned from :meth:`matplotlib.pyplot.imshow`
        ax (:class:`matplotlib.axes.Axes`):
            The current figure axes from which space is taken for the colorbar. If
            omitted, the axes in which the `axes_image` is shown is taken.
        aspect (float):
            The target aspect ratio of the colorbar
        pad_fraction (float):
            Width of the gap between colorbar and image
        label (str):
            Set a label for the colorbar
        **kwargs:
            Additional parameters are passed to colorbar call

    Returns:
        :class:`~matplotlib.colorbar.Colorbar`: The resulting Colorbar object
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits import axes_grid1

    class _AxesXY(axes_grid1.axes_size._Base):
        """Scale relative to the maximum width and height of the axes.

        The relative size is multiplied by the aspect ratio.
        """

        def __init__(self, axes, aspect=1.0):
            self._axes = axes
            self._aspect = aspect

        def get_size(self, renderer):
            l1, l2 = self._axes.get_xlim()
            rel_size_x = abs(l2 - l1) * self._aspect

            l1, l2 = self._axes.get_ylim()
            rel_size_y = abs(l2 - l1) * self._aspect

            abs_size = 0.0
            rel_size = max(rel_size_x, rel_size_y)
            return rel_size, abs_size

    if ax is None:
        ax = axes_image.axes  # type: ignore

    # make space for the colorbar and generate its axes
    divider = axes_grid1.make_axes_locatable(ax)
    width = _AxesXY(ax, aspect=1.0 / aspect)
    pad = axes_grid1.axes_size.Fraction(pad_fraction, width)
    cax = divider.append_axes("right", size=width, pad=pad)

    # create the colorbar
    cbar = ax.figure.colorbar(axes_image, cax=cax, **kwargs)

    # disable the offset that matplotlib sometimes shows
    with contextlib.suppress(AttributeError):
        cax.get_xaxis().get_major_formatter().set_useOffset(False)
    with contextlib.suppress(AttributeError):
        cax.get_yaxis().get_major_formatter().set_useOffset(False)

    if label:
        cbar.set_label(label)

    plt.sca(ax)  # ensure that the colorbar is not set as the current axes

    return cbar


class nested_plotting_check:
    """Context manager that checks whether it is the root plotting call.

    Example:
        The context manager can be used in plotting calls to check for nested
        plotting calls::

            with nested_plotting_check() as is_outermost_plot_call:
                make_plot(...)  # could potentially call other plotting methods
                if is_outermost_plot_call:
                    plt.show()
    """

    _is_plotting = False  # class variable keeping track of nesting

    def __init__(self) -> None:
        self.is_nested: bool | None = None  # whether this context is nested

    def __enter__(self):
        self.is_nested = self.__class__._is_plotting
        self.__class__._is_plotting = True
        return not self.is_nested

    def __exit__(self, *exc):
        if not self.is_nested:
            self.__class__._is_plotting = False


def is_current_figure(fig) -> bool:
    """Return whether `fig` is Matplotlib's active pyplot figure."""
    from matplotlib._pylab_helpers import Gcf

    manager = Gcf.get_active()
    return manager is not None and manager.canvas.figure is fig


@contextlib.contextmanager
def disable_interactive():
    """Context manager disabling the interactive mode of matplotlib.

    This context manager restores the previous state after it is done. Details
    of the interactive mode are described in :func:`matplotlib.interactive`.
    """
    import matplotlib.pyplot as plt

    if plt.isinteractive():
        # interactive mode is enabled => disable it temporarily
        plt.interactive(False)
        yield
        plt.interactive(True)

    else:
        # interactive mode is already disabled => do nothing
        yield


class PlotReference:
    """Contain all information needed to update a plot element."""

    __slots__ = ["ax", "element", "parameters"]

    def __init__(
        self,
        ax: mpl.axes.Axes,
        element: Artist | list[Artist] | dict[str, Artist],
        parameters: dict[str, Any] | None = None,
    ):
        """
        Args:
            ax (:class:`matplotlib.axes.Axes`):
                The figure axes that show the element.
            element (:class:`matplotlib.artist.Artist`):
                The Matplotlib element or a list of elements.
            parameters (dict, optional):
                Additional parameters needed to recreate the plot element.
        """
        self.ax = ax
        self.element = element
        self.parameters = {} if parameters is None else parameters


PlotActionType = Literal["auto", "close", "none", "sca", "show"]


def plot_on_axes(wrapped=None, update_method=None):
    """Decorator for a plot method or function that uses a single axes.

    This decorator adds typical options for creating plots that fill a single axes.
    These options are available via keyword arguments. To avoid redundancy in describing
    these options in the docstring, the placeholder `{PLOT_ARGS}` can be added to the
    docstring of the wrapped function or method and will be replaced by the appropriate
    text. Note that the decorator can be used on both functions and methods.

    Example:
        The following example illustrates how this decorator can be used to implement
        plotting for a given class. In particular, supplying the `update_method` will
        allow efficient dynamical plotting::

            class State:
                def __init__(self) -> None:
                    self.data = np.arange(8)

                def _update_plot(self, reference):
                    reference.element.set_ydata(self.data)

                @plot_on_axes(update_method="_update_plot")
                def plot(self, ax):
                    (line,) = ax.plot(np.arange(8), self.data)
                    return PlotReference(ax, line)


            @plot_on_axes
            def make_plot(ax):
                ax.plot(...)

        When `update_method` is absent, the method can still be used for plotting, but
        dynamic updating, e.g., by :class:`pde.trackers.trackers.PlotTracker`, is not
        possible.

    Args:
        wrapped (callable):
            Function to be wrapped
        update_method (callable or str):
            Method to call to update the plot. The argument of the new method will be
            the result of the initial call of the wrapped method.
    """
    if wrapped is None:
        # handle the case where decorator was called without brackets
        return functools.partial(plot_on_axes, update_method=update_method)

    def wrapper(
        *args,
        title: str | None = None,
        filename: str | None = None,
        action: PlotActionType = "auto",
        ax_style: dict[str, Any] | None = None,
        fig_style: dict[str, Any] | None = None,
        ax=None,
        **kwargs,
    ):
        """This docstring will replace {PLOT_ARGS} in the wrapped function.

        title (str):
            Title of the plot. If omitted, the title might be chosen automatically.
        filename (str, optional):
            If given, the plot is written to the specified file.
        action (str):
            Decides what to do with the final figure. If the argument is set to `show`,
            :func:`matplotlib.pyplot.show` will be called to show the plot. If the value
            is `auto` or `none`, the figure will be created, but not necessarily shown.
            The value `close` closes the figure, after saving it to a file when
            `filename` is given.
        ax_style (dict):
            Dictionary with properties that will be changed on the axis after the plot
            has been drawn by calling :meth:`matplotlib.pyplot.setp`. A special item i
            this dictionary is `use_offset`, which is flag that can be used to control
            whether offset are shown along the axes of the plot.
        fig_style (dict):
            Dictionary with properties that will be changed on the figure after the plot
            has been drawn by calling :meth:`matplotlib.pyplot.setp`. For instance,
            using fig_style={'dpi': 200} increases the resolution of the figure.
        ax (:class:`matplotlib.axes.Axes`):
            Figure axes to be used for plotting. The special value "create" creates a
            new figure, while "reuse" attempts to reuse an existing figure, which is
            the default.
        """
        # NOTE: The docstring replaces the token {PLOT_ARGS} in the wrapped function
        import matplotlib as mpl
        import matplotlib.pyplot as plt

        if action == "auto":
            # decide automatically what to do with the figure
            if isinstance(ax, mpl.axes.Axes) or ax == "reuse":
                action = "none"  # do nothing if explicit axes are given
            elif in_ipython():
                action = "sca"  # set to current axis in interactive environment
            else:
                action = "show"  # show plot when nothing is specified
        if ax_style is None:
            ax_style = {}

        # retrieve an axis object, depending on what is supplied by the `ax` argument
        if ax is None:
            # create new figure
            fig, ax = plt.subplots()

        elif ax == "reuse":
            # try to reuse an existing figure (or create a new one)
            ax = plt.gca()
            fig = ax.get_figure()

        else:
            # assume an axes was given
            fig = ax.get_figure()

        # call the actual plotting function
        reference = wrapped(*args, ax=ax, **kwargs)

        # finishing touches...
        if title is not None:
            ax.set_title(title)

        use_offset = ax_style.pop("use_offset", False)
        if use_offset is not None:
            ax.get_xaxis().get_major_formatter().set_useOffset(use_offset)
            ax.get_yaxis().get_major_formatter().set_useOffset(use_offset)
        if ax_style:
            plt.setp(ax, **ax_style)
        if fig_style:
            plt.setp(fig, **fig_style)
        if filename:
            fig.savefig(filename)

        # decide what to do with the final plot

        if action == "sca":
            # set the axes as the current axes, so subsequent plot calls modify it
            plt.sca(ax)

        elif action == "show":
            # show the entire figure
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                plt.show()

        elif action == "close":
            # close the figure, e.g., because it has already been used
            plt.close(fig)

        elif action != "none":
            # do nothing if "none", otherwise raise error
            msg = f"Unknown action `{action}`"
            raise ValueError(msg)

        return reference

    # adjusting the signature of the wrapped function to include wrapper args
    import inspect

    sig_wrapped = inspect.signature(wrapped)
    parameters = tuple(
        arg
        for name, arg in sig_wrapped.parameters.items()
        if name != "kwargs" and name != "ax"
    )

    sig_wrapper = inspect.signature(wrapper)
    parameters += tuple(sig_wrapper.parameters.values())
    wrapper.__signature__ = sig_wrapped.replace(parameters=parameters)  # type: ignore[attr-defined]

    # adjusting additional properties of the function to match the wrapped one
    wrapper.__name__ = wrapped.__name__
    wrapper.__module__ = wrapped.__module__
    wrapper.__dict__.update(wrapped.__dict__)

    if wrapped.__doc__:
        assert wrapper.__doc__ is not None
        plot_args_text = "\n".join(wrapper.__doc__.split("\n")[2:])
        replace_in_docstring(
            wrapper, "{PLOT_ARGS}", plot_args_text, docstring=wrapped.__doc__
        )

    wrapper.mpl_class = "axes"  # type: ignore[attr-defined]
    wrapper.update_method = update_method  # type: ignore[attr-defined]

    return wrapper


def plot_on_figure(wrapped=None, update_method=None):
    """Decorator for a plot method or function that fills an entire figure.

    This decorator adds typical options for creating plots that fill an entire figure.
    This decorator adds typical options for creating plots that fill a single axes.
    These options are available via keyword arguments. To avoid redundancy in describing
    these options in the docstring, the placeholder `{PLOT_ARGS}` can be added to the
    docstring of the wrapped function or method and will be replaced by the appropriate
    text. Note that the decorator can be used on both functions and methods.

    Example:
        The following example illustrates how this decorator can be used to implement
        plotting for a given class. In particular, supplying the `update_method` will
        allow efficient dynamical plotting::

            class State:
                def __init__(self) -> None:
                    self.data = np.random.random((2, 8))

                def _update_plot(self, reference):
                    ref1, ref2 = reference
                    ref1.element.set_ydata(self.data[0])
                    ref2.element.set_ydata(self.data[1])

                @plot_on_figure(update_method="_update_plot")
                def plot(self, fig):
                    ax1, ax2 = fig.subplots(1, 2)
                    (l1,) = ax1.plot(np.arange(8), self.data[0])
                    (l2,) = ax2.plot(np.arange(8), self.data[1])
                    return [PlotReference(ax1, l1), PlotReference(ax2, l2)]


            @plot_on_figure
            def make_plot(fig): ...


        When `update_method` is not supplied, the method can still be used for plotting,
        but dynamic updating, e.g., by :class:`pde.trackers.trackers.PlotTracker`, is
        impossible.

    Args:
        wrapped (callable):
            Function to be wrapped
        update_method (callable or str):
            Method to call to update the plot. The argument of the new method will be
            the result of the initial call of the wrapped method.
    """
    if wrapped is None:
        # handle the case where decorator was called without brackets
        return functools.partial(plot_on_figure, update_method=update_method)

    def wrapper(
        *args,
        title: str | None = None,
        constrained_layout: bool = True,
        filename: str | None = None,
        action: PlotActionType = "auto",
        fig_style: dict[str, Any] | None = None,
        fig=None,
        **kwargs,
    ):
        """This docstring will replace {PLOT_ARGS} in the wrapped function.

        title (str):
            Title of the plot. If omitted, the title might be chosen automatically.
            This is shown above all panels.
        constrained_layout (bool):
            Whether to use `constrained_layout` in :func:`matplotlib.pyplot.figure` call
            to create a figure. This affects the layout of all plot elements. Generally,
            spacing might be better with this flag enabled, but it can also lead to
            problems when plotting multiple plots successively, e.g., when creating a
            movie.
        filename (str, optional):
            If given, the figure is written to the specified file.
        action (str):
            Decides what to do with the final figure. If the argument is set to `show`,
            :func:`matplotlib.pyplot.show` will be called to show the plot. If the value
            is `none`, the figure will be created, but not necessarily shown. The value
            `close` closes the figure, after saving it to a file when `filename` is
            given. The default value `auto` implies that the plot is shown if it is not
            a nested plot call.
        fig_style (dict):
            Dictionary with properties that will be changed on the figure after the plot
            has been drawn by calling :meth:`matplotlib.pyplot.setp`. For instance,
            using fig_style={'dpi': 200} increases the resolution of the figure.
        fig (:class:`matplotlib.figures.Figure`):
            Figure that is used for plotting. If omitted, a new figure is created.
        """
        # NOTE: The docstring replaces the token {PLOT_ARGS} in the wrapped function
        import matplotlib.pyplot as plt

        if action == "auto":
            # decide automatically what to do with the figure
            if fig is not None or in_ipython():
                action = "none"  # do nothing if explicit axes are given
            else:
                action = "show"  # show plot when nothing is specified

        if fig is None:
            # create new figure
            fig = plt.figure(constrained_layout=constrained_layout)

        # call the actual plotting function
        reference = wrapped(*args, fig=fig, **kwargs)

        # finishing touches...
        if title is not None:
            fig.suptitle(title)
        if fig_style:
            plt.setp(fig, **fig_style)
        if filename:
            fig.savefig(filename)

        # decide what to do with the final plot
        if action == "show":
            # show the entire figure
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                plt.show()

        elif action == "close":
            # close the figure, e.g., because it has already been used
            plt.close(fig)

        elif action not in {"auto", "none"}:
            # do nothing if "none", otherwise raise error
            msg = f"Unknown action `{action}`"
            raise ValueError(msg)

        return reference

    # adjusting the signature of the wrapped function to include wrapper args
    import inspect

    sig_wrapped = inspect.signature(wrapped)
    parameters = tuple(
        arg
        for name, arg in sig_wrapped.parameters.items()
        if name != "kwargs" and name != "fig"
    )

    sig_wrapper = inspect.signature(wrapper)
    parameters += tuple(sig_wrapper.parameters.values())
    wrapper.__signature__ = sig_wrapped.replace(parameters=parameters)  # type: ignore[attr-defined]

    # adjusting additional properties of the function to match the wrapped one
    wrapper.__name__ = wrapped.__name__
    wrapper.__module__ = wrapped.__module__
    wrapper.__dict__.update(wrapped.__dict__)

    if wrapped.__doc__:
        assert wrapper.__doc__ is not None
        plot_args_text = "\n".join(wrapper.__doc__.split("\n")[2:])
        replace_in_docstring(
            wrapper, "{PLOT_ARGS}", plot_args_text, docstring=wrapped.__doc__
        )

    wrapper.mpl_class = "figure"  # type: ignore[attr-defined]
    wrapper.update_method = update_method  # type: ignore[attr-defined]

    return wrapper


def indicate_axes_periodicity(ax: mpl.axes.Axes, data: dict[str, Any]) -> None:
    """Set spine styles to indicate periodic boundary conditions.

    This function visually indicates which axes have periodic boundary conditions
    by changing the spine linestyle to a dotted pattern. For periodic x-axes, the
    left and right spines are styled; for periodic y-axes, the top and bottom
    spines are styled.

    Args:
        ax (:class:`matplotlib.axes.Axes`):
            The axes object to modify.
        data (dict):
            Dictionary containing plotting information. This function looks for keys
            ``"periodic_x"`` and ``"periodic_y"``, which indicate whether the
            corresponding axes have periodic boundary conditions.

    Note:
        The function uses a dotted line style to indicate periodic boundaries.
        Non-periodic axes are not touched.
    """
    if config["plotting.indicate_grid_periodicity"]:
        if data.get("periodic_x", False):
            ax.spines["left"].set_linestyle((0, (4, 4)))
            ax.spines["right"].set_linestyle((0, (4, 4)))
        if data.get("periodic_y", False):
            ax.spines["top"].set_linestyle((0, (4, 4)))
            ax.spines["bottom"].set_linestyle((0, (4, 4)))


PlotMode = Literal["update", "rebuild"]


class PlotContextBase(ABC):
    """Base class for contexts that repeatedly render a Matplotlib figure.

    Example:
        The context can wrap calls to the Matplotlib plotting interface::

            context = MatplotlibPlotContext()
            with context:
                plt.plot(...)
                plt.xlabel(...)
    """

    def __init__(
        self,
        mode: PlotMode = "update",
        *,
        title: str | None = None,
        show: bool = True,
        interactive: bool | None = None,
    ):
        """
        Args:
            mode (str):
                ``"update"`` reuses one figure and modifies existing artists.
                ``"rebuild"`` closes the previous figure and creates a fresh one
                on each context entry.
            title (str):
                The title shown in the plot.
            show (bool):
                Whether rendered figures and widgets should be displayed.
            interactive (bool, optional):
                Enable or disable interactive mode while the context is active. If
                ``None``, leave the mode unchanged on entry. The previous mode is
                restored on exit.
        """
        if mode not in {"update", "rebuild"}:
            msg = "mode must be either 'update' or 'rebuild'"
            raise ValueError(msg)

        self.mode = mode
        self.show = show
        self.interactive = interactive

        self._entered = False
        self._interactive_before_context: bool | None = None
        self.title = title
        self.fig: mpl.figure.Figure | None = None
        self._title_obj: mpl.text.Text | None = None

    @property
    def initial_plot(self) -> bool:
        """Whether the next context entry creates a new plot."""
        return self.fig is None or self.mode == "rebuild"

    def __enter__(self):
        import matplotlib.pyplot as plt

        if self._entered:
            msg = "Plot context cannot be entered recursively"
            raise RuntimeError(msg)
        assert not self._entered

        self._interactive_before_context = plt.isinteractive()
        try:
            if self.interactive is not None:
                plt.interactive(self.interactive)

            if self.fig is not None:
                if self.mode == "rebuild":
                    # close previous figure, so we can rebuild
                    with contextlib.suppress(Exception):
                        plt.close(self.fig)
                    self.fig = None
                    self._title_obj = None
                elif self.mode == "update":
                    # set saved figure as current figure
                    plt.figure(self.fig.number)

            self._entered = True
        finally:
            if not self._entered:
                self._reset_context()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        import matplotlib.pyplot as plt

        try:
            # A user could technically create another figure inside the
            # context. Capture the pyplot current figure in that case.
            if self.fig is None:
                self.fig = plt.gcf()
                self._title_obj = None
            elif not is_current_figure(self.fig):
                _logger.warning(
                    "User created new figure instead of reusing previous one"
                )
                self.fig = plt.gcf()
                self._title_obj = None

            # update title
            if self.title is not None:
                if self._title_obj is None:
                    if len(self.fig.axes) == 1:
                        # The figure contains only a single axis, indicating that it is
                        # composed of a single panel
                        self._title_obj = plt.title(self.title)

                    else:
                        # The figure contains multiple axes. This is an indication that
                        # the figure consists of multiple panels, although insets and
                        # colorbars also count as additional axes
                        self._title_obj = plt.suptitle(self.title)
                else:
                    self._title_obj.set_text(self.title)

            # output the figure using a specific plot context
            if exc_type is None:
                self._render()
        finally:
            self._reset_context()
        return False

    def _reset_context(self) -> None:
        """Restore the state from before entering the context."""
        import matplotlib.pyplot as plt

        self._entered = False
        interactive = self._interactive_before_context
        self._interactive_before_context = None
        if interactive is not None:
            plt.interactive(interactive)

    @abstractmethod
    def _render(self) -> None:
        """Render the current figure."""

    def close(self) -> None:
        """Close the Matplotlib figure and release associated resources."""
        import matplotlib.pyplot as plt

        if self.fig is not None:
            with contextlib.suppress(Exception):
                plt.close(self.fig)

        self.fig = None


class MatplotlibPlotContext(PlotContextBase):
    """Live plotting context for a normal interactive Matplotlib backend.

    This requires an interactive backend, for example ``QtAgg``, ``TkAgg``,
    or ``macos``. It does not provide live updates with the ``Agg`` backend.
    """

    def _render(self) -> None:
        import matplotlib.pyplot as plt

        if not self.show or self.fig is None:
            return

        # Request redraw without forcing a complete blocking redraw.
        self.fig.canvas.draw_idle()

        # Process pending GUI events, if the active backend supports it.
        with contextlib.suppress(Exception):
            self.fig.canvas.flush_events()

        # Show the window if it was not shown already.
        with contextlib.suppress(Exception):
            plt.show(block=False)


class JupyterPlotContext(PlotContextBase):
    """Live plotting context for Jupyter's Matplotlib inline backend.

    A persistent ipywidgets.Image widget is displayed once. On every update,
    the PNG bytes of this widget are replaced. This avoids flickering caused
    by repeatedly calling ``clear_output`` and ``display``.
    """

    def __init__(
        self,
        mode: PlotMode = "update",
        *,
        title: str | None = None,
        show: bool = True,
        dpi: float | None = None,
    ):
        """
        Args:
            mode (str):
                ``"update"`` reuses one figure or ``"rebuild"`` creates a new figure
                on each context entry.
            title (str):
                The title shown in the plot.
            show (bool):
                Whether the rendered figure should be displayed.
            dpi (float, optional):
                Resolution used to render the PNG image.
        """
        super().__init__(mode=mode, title=title, show=show, interactive=False)
        self.dpi = dpi
        self._image_widget = None
        self._widget_displayed = False

    def __enter__(self):
        from IPython.display import display
        from ipywidgets import Image

        is_initial = self.initial_plot
        context = super().__enter__()
        entered = False
        try:
            if is_initial and self._image_widget is None:
                self._image_widget = Image(value=b"", format="png")

            if self.show and not self._widget_displayed:
                display(self._image_widget)
                self._widget_displayed = True
            entered = True
        finally:
            if not entered:
                self._reset_context()
        return context

    def _render(self) -> None:
        if not self.show or self.fig is None:
            return

        # Explicitly render to PNG instead of calling plt.show(). This works
        # with the inline backend and does not create repeated notebook output.
        buffer = io.BytesIO()

        self.fig.savefig(buffer, format="png", dpi=self.dpi or self.fig.dpi)

        if self._image_widget is None:
            msg = "Image widget was not initialized"
            raise RuntimeError(msg)
        self._image_widget.value = buffer.getvalue()

    def close(self) -> None:
        """Close the figure and persistent Jupyter widget."""
        super().close()

        if self._image_widget is not None:
            with contextlib.suppress(Exception):
                self._image_widget.close()

        self._image_widget = None
        self._widget_displayed = False


def get_plot_context(
    mode: PlotMode = "update",
    *,
    title: str | None = None,
    show: bool = True,
) -> PlotContextBase:
    """Return a suitable plotting context.

    Args:
        mode (str):
            Whether the context updates an existing figure or rebuilds it on each
            entry. Supported values are ``"update"`` and ``"rebuild"``.
        title (str):
            The title shown in the plot.
        show (bool):
            Determines whether the plot is shown while the simulation is running. If
            `False`, the files are created in the background.

    Returns:
        :class:`PlotContextBase`: The plotting context.
    """
    import matplotlib as mpl

    # figure out whether plots are shown in jupyter notebook
    if "inline" in mpl.get_backend():
        # special context to support the `inline` backend
        try:
            from IPython.display import display  # noqa: F401
            from ipywidgets import Image  # noqa: F401
        except ImportError:
            context_class: type[PlotContextBase] = MatplotlibPlotContext
        else:
            context_class = JupyterPlotContext

    else:
        # standard context for all other backends
        context_class = MatplotlibPlotContext

    return context_class(mode, title=title, show=show)


def in_ipython() -> bool:
    """Check whether code is running in an IPython shell or Jupyter notebook."""
    ipy_module = sys.modules.get("IPython")
    if ipy_module:
        return bool(ipy_module.get_ipython())
    return False


@contextlib.contextmanager
def napari_viewer(
    grid: GridBase, run: bool | None = None, close: bool = False, **kwargs
) -> Generator[napari.viewer.Viewer]:
    """Create a napari viewer for interactive plotting.

    Args:
        grid (:class:`pde.grids.base.GridBase`):
            The grid defining the space
        run (bool):
            Whether to run the event loop of napari.
        close (bool):
            Whether to close the viewer immediately (e.g. for testing)
        **kwargs:
            Extra arguments are passed to :class:`napari.Viewer`
    """
    import napari

    # initialize the viewer
    kwargs.setdefault("axis_labels", grid.axes)
    kwargs.setdefault("ndisplay", 3 if grid.num_axes >= 3 else 2)
    viewer = napari.Viewer(**kwargs)

    # allow the calling code to add content to the viewer
    yield viewer

    # start the napari's event loop if requested or if we're not in ipython
    if run is None:
        run = not in_ipython()
    if run:
        napari.run()

    # close the viewer if requested
    if close:
        warnings.warn(
            "Closing napari does not work reliably and is thus disabled", stacklevel=2
        )
        # viewer.close()


def napari_add_layers(
    viewer: napari.viewer.Viewer, layers_data: dict[str, dict[str, Any]]
):
    """Add layers to a `napari <http://napari.org/>`__ viewer.

    Args:
        viewer (:class:`napari.viewer.Viewer`):
            The napari application
        layers_data (dict):
            Data for all layers that will be added.
    """
    for name, layer_data in layers_data.items():
        layer_data.setdefault("name", name)
        layer_type = layer_data.pop("type")
        try:
            add_layer = getattr(viewer, f"add_{layer_type}")
        except AttributeError as err:
            msg = f"Unknown layer type: {layer_type}"
            raise RuntimeError(msg) from err
        else:
            add_layer(**layer_data)
