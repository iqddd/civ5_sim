"""Headless plotting for report writers."""

from __future__ import annotations

from contextlib import contextmanager


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot

    return pyplot


@contextmanager
def save_subplots(path, rows=1, cols=1, *, grid_alpha=0.25, dpi=150, **kwargs):
    """Save a successfully rendered figure and always close its resources."""
    plt = pyplot()
    figure, axes = plt.subplots(rows, cols, **kwargs)
    try:
        for axis in figure.axes:
            axis.grid(True, alpha=grid_alpha)
        yield figure, axes
        figure.savefig(path, dpi=dpi)
    finally:
        plt.close(figure)
