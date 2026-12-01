"""
Tests grid_plot() under offscreen graphics. Syntax:

    test_dynamic_grid_plot()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test draws a tetrahedral spherical Voronoi tessellation, checks the
patch count and numeric colour mapping, and verifies optional centre dots.

Translated from test_dynamic_grid_plot.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from spintropy import grid_plot, kfigure, voronoisphere
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_grid_plot():
    """grid_plot() must draw one patch per Voronoi cell and honour centre-dot options."""

    # Force invisible figures during the test
    # DIV: 367bbf7147281d9205fba2
    old_visibility = plt.isinteractive()
    plt.ioff()

    # Restore figure state after success or failure
    try:
        # Build a regular tetrahedral grid on the unit sphere
        # fmt: off
        xyz = np.array([[1, 1, -1, -1],
                        [1, -1, 1, -1],
                        [1, -1, -1, 1]], dtype=float)
        # fmt: on
        xyz = xyz / np.sqrt(np.sum(xyz**2, axis=0))

        # DIV: d182e0502816668fe2c2b5
        x = xyz[0, :]
        y = xyz[1, :]
        z = xyz[2, :]

        # Compute the spherical Voronoi tessellation once
        _, _, vorn, _ = voronoisphere(xyz, compute_sangles=False)

        # Draw supplied tessera with numeric colours and no centre dots
        # DIV: bb9a32f9d60e7d750e67ac
        fig = kfigure(visible=False)
        options: dict = {}
        options['dots'] = False
        colours = np.arange(1, 5, dtype=float)
        grid_plot(x, y, z, vorn, colours, options)
        patch_obj = _findobj_patch(fig)
        line_obj = _findobj_line(fig)
        colour_data = local_patch_colours(patch_obj)
        test_close(
            'grid_plot supplied patch count',
            len(patch_obj),
            len(vorn),
            0,
            0,
            'a tetrahedral Voronoi grid must render one patch per tessellation cell',
        )
        test_close(
            'grid_plot numeric colours',
            np.sort(colour_data),
            colours,
            1e-15,
            1e-15,
            'numeric colour data must be passed through to patch objects cell by cell',
        )
        test_true(
            'grid_plot dots disabled',
            len(line_obj) == 0,
            'setting options.dots=false must suppress centre marker plotting',
        )
        plt.close(fig)

        # Draw with internally generated tessera and default centre dots
        fig = kfigure(visible=False)
        grid_plot(x, y, z)
        patch_obj = _findobj_patch(fig)
        line_obj = _findobj_line(fig)
        axes_obj = _findobj_axes(fig)
        test_close(
            'grid_plot generated patch count',
            len(patch_obj),
            len(vorn),
            0,
            0,
            'when tessera are omitted, grid_plot() must generate the same cell count',
        )
        test_true(
            'grid_plot default dots',
            len(line_obj) == 1,
            'the default options must draw one line object containing centre dots',
        )
        test_true(
            'grid_plot square axes',
            _axes_plot_box_aspect_ratio_mode(axes_obj[0]) == 'manual',
            'grid_plot() must leave the axes in square plotting mode',
        )
        plt.close(fig)

    finally:
        matplotlib.interactive(old_visibility)


def local_patch_colours(patch_obj: list) -> np.ndarray:
    """Pull scalar colour data out of each patch."""

    # Preallocate colour data
    colour_data = np.zeros(len(patch_obj))

    # Pull scalar colour data out of each patch
    for n in range(len(patch_obj)):
        cdata = _patch_cdata(patch_obj[n])
        colour_data[n] = np.ravel(cdata, order='F')[0]

    return colour_data


def _findobj_axes(fig: Figure) -> list:
    """The figure's axes, most recently created first."""

    # The checks index the children of a figure most recently created first
    return list(reversed(fig.axes))


# DIV: 24d7823ec0ee820f9a0b98
def _findobj_patch(fig: Figure) -> list:
    """The figure's patches, most recently created first."""

    # A patch drawn on a three-dimensional axes is a Poly3DCollection
    patch_objs: list = []
    for axes_obj in _findobj_axes(fig):
        patch_objs.extend(obj for obj in reversed(list(axes_obj.collections)) if isinstance(obj, Poly3DCollection))

    return patch_objs


# DIV: c2918b26b3d6e54a36f568
def _findobj_line(fig: Figure) -> list:
    """The figure's lines, most recently created first."""

    # Walk the axes and their lines in reverse creation order
    line_objs: list = []
    for axes_obj in _findobj_axes(fig):
        line_objs.extend(reversed(list(axes_obj.lines)))

    return line_objs


# DIV: 4448b42275fe92e336a356
def _patch_cdata(patch_obj: Poly3DCollection) -> np.ndarray:
    """The colour data of a patch, reconstructed from a matplotlib collection."""

    # matplotlib keeps colourmapped face values on the scalar-mappable array
    cdata = patch_obj.get_array()

    # An artist that was never given scalar data has empty colour data, so
    # that indexing it raises rather than returning a value
    if cdata is None:
        return np.zeros(0)

    return np.asarray(cdata, dtype=float)


# DIV: 80b07815c2100b3ba15da4
def _axes_plot_box_aspect_ratio_mode(axes_obj: Axes) -> str:
    """The plot-box aspect-ratio mode, 'auto' or 'manual', reconstructed from a matplotlib axes."""

    # An axes that was never given a box aspect reports None, which is automatic mode
    box_aspect = axes_obj.get_box_aspect()
    if box_aspect is None:
        return 'auto'

    # Equal ratios are a square axes, which is manual mode; the only other
    # ratio a three-dimensional axes carries here is the 4:4:3 default
    ratios = np.atleast_1d(np.asarray(box_aspect, dtype=float))
    if np.allclose(ratios, ratios[0]):
        return 'manual'

    return 'auto'
