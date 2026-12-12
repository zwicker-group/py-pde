"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import contextlib

import matplotlib.pyplot as plt
import matplotlib.testing.compare
import pytest

from pde.tools.plotting import (
    JupyterPlotContext,
    MatplotlibPlotContext,
    add_scaled_colorbar,
    plot_on_axes,
    plot_on_figure,
)


@pytest.mark.parametrize("initial", [False, True])
@pytest.mark.parametrize("interactive", [False, True, None])
@pytest.mark.parametrize("raise_error", [False, True])
def test_plot_context_interactive(initial, interactive, raise_error):
    """Interactive mode is restored after leaving the context."""
    original = plt.isinteractive()
    context = MatplotlibPlotContext(show=False, interactive=interactive)
    try:
        plt.interactive(initial)
        with (
            pytest.raises(ValueError) if raise_error else contextlib.nullcontext(),
            context,
        ):
            assert plt.isinteractive() == (
                initial if interactive is None else interactive
            )
            plt.figure()
            plt.interactive(not initial)
            if raise_error:
                msg = "test"
                raise ValueError(msg)
        assert plt.isinteractive() == initial
    finally:
        context.close()
        plt.interactive(original)


def test_plot_context_failed_entry_and_render(monkeypatch):
    """Entry and render errors restore the mode and permit reuse."""
    original = plt.isinteractive()
    context = MatplotlibPlotContext(show=False, interactive=True)
    try:
        plt.ioff()
        context.fig = plt.figure()
        with monkeypatch.context() as patch:
            patch.setattr(plt, "figure", lambda *args: pytest.fail("entry failed"))
            with pytest.raises(pytest.fail.Exception, match="entry failed"), context:
                pass
        assert not plt.isinteractive()

        with monkeypatch.context() as patch:
            patch.setattr(context, "_render", lambda: pytest.fail("render failed"))
            with pytest.raises(pytest.fail.Exception, match="render failed"), context:
                assert plt.isinteractive()
        assert not plt.isinteractive()

        with context:
            assert plt.isinteractive()
            with pytest.raises(RuntimeError, match="recursively"), context:
                pass
            assert plt.isinteractive()
        assert not plt.isinteractive()
    finally:
        context.close()
        plt.interactive(original)


@pytest.mark.parametrize("initial", [False, True])
def test_jupyter_context_interactive(initial):
    """Jupyter contexts disable interactive mode and restore it afterwards."""
    pytest.importorskip("ipywidgets")
    original = plt.isinteractive()
    context = JupyterPlotContext(show=False)
    try:
        plt.interactive(initial)
        with context:
            assert not plt.isinteractive()
            plt.figure()
            plt.ion()
        assert plt.isinteractive() == initial
    finally:
        context.close()
        plt.interactive(original)


def test_jupyter_context_failed_entry(monkeypatch):
    """A widget display failure restores the mode and permits reuse."""
    pytest.importorskip("ipywidgets")
    display = pytest.importorskip("IPython.display")
    original = plt.isinteractive()
    context = JupyterPlotContext()
    try:
        plt.ion()
        with monkeypatch.context() as patch:
            patch.setattr(display, "display", lambda _: pytest.fail("display failed"))
            with pytest.raises(pytest.fail.Exception, match="display failed"), context:
                pass
        assert plt.isinteractive()

        context.show = False
        with context:
            assert not plt.isinteractive()
            plt.figure()
        assert plt.isinteractive()
    finally:
        context.close()
        plt.interactive(original)


def test_plot_on_axes(tmp_path):
    """Test the plot_on_axes decorator."""

    @plot_on_axes
    def plot(ax):
        ax.plot([0, 1], [0, 1])

    path = tmp_path / "test.png"
    plot(title="Test", filename=path)
    assert path.stat().st_size > 0


def test_plot_on_figure(tmp_path):
    """Test the plot_on_figure decorator."""

    @plot_on_figure
    def plot(fig):
        ax1, ax2 = fig.subplots(1, 2)
        ax1.plot([0, 1], [0, 1])
        ax2.plot([0, 1], [0, 1])

    path = tmp_path / "test.png"
    plot(title="Test", filename=path)
    assert path.stat().st_size > 0


@pytest.mark.interactive
def test_plot_colorbar(tmp_path, rng):
    """Test the plot_on_axes decorator."""
    data = rng.normal(size=(3, 3))

    # do not specify axis
    img = plt.imshow(data)
    add_scaled_colorbar(img, label="Label")
    plt.savefig(tmp_path / "img1.png")
    plt.clf()

    # specify axis explicitly
    ax = plt.gca()
    img = ax.imshow(data)
    add_scaled_colorbar(img, ax=ax, label="Label")
    plt.savefig(tmp_path / "img2.png")

    # compare the two results
    cmp = matplotlib.testing.compare.compare_images(
        str(tmp_path / "img1.png"), str(tmp_path / "img2.png"), tol=0.1
    )
    assert cmp is None
