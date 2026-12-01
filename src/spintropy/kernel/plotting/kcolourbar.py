"""
House style settings for matplotlib figures; a product
of much experience with academic publication aesthetics.

Syntax:

    kcolourbar(x, ax=None)

Parameters:

    x  - a character string for the colour bar label

    ax - optional matplotlib axes object; defaults to
         the current axes (plt.gca())

Outputs:

    cb - creates or updates the colour bar in the current
         axis system; returns the Colorbar object

Translated from kcolourbar.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kcolourbar.m

"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.colors import Normalize
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.transforms import Bbox

# An eastoutside colour bar's thickness, and its distance right of the box or its x labels: 33 and 18 pixels at 150 dpi
_BAR_THICKNESS_POINTS = 33 * 72 / 150
_BAR_SPACING_POINTS = 18 * 72 / 150


def kcolourbar(x: str = '', ax: Axes | None = None) -> Colorbar:
    """Creates or updates a publication-quality colour bar."""

    # Check consistency
    _grumble(x)

    # Use current axes if none provided
    if ax is None:
        ax = plt.gca()

    # The mappable pyplot made current, or else the last one drawn on these axes
    mappable = plt.gci()
    if mappable is None:
        drawn = [child for child in ax.get_children() if hasattr(child, 'get_array') and child.get_array() is not None]
        mappable = drawn[-1] if drawn else None

    # The colour map and the colour limits to show: the mappable's, or else the default map over the default limits
    if mappable is None:
        colour_map, colour_norm = plt.get_cmap(), Normalize(0, 1)
    else:
        colour_map, colour_norm = mappable.get_cmap(), mappable.norm

    # The bar an earlier call drew right of these axes, if it is still in the figure
    # DIV: 4749a9e7bdbe8e2da75e7a
    cb = getattr(ax, '_spintropy_east_colour_bar', None)
    if (cb is not None) and (cb.ax in ax.get_figure().axes):
        # That bar takes the new colour scale, keeping its place and the room it took
        cb.mappable.set_norm(colour_norm)
        cb.mappable.set_cmap(colour_map)

    else:
        # A colour scale of the bar's own, through which the bar's removal gives the room back to these axes
        # DIV: 2d1aafabd7d0bd0716beaa
        colour_scale = ScalarMappable(norm=colour_norm, cmap=colour_map)
        colour_scale.axes = ax

        # Create the colour bar right of the axes
        cb = _colour_bar_right(ax, colour_scale)
        ax._spintropy_east_colour_bar = cb

    # The mappable names the bar that shows its colours
    if mappable is not None:
        mappable.colorbar = cb

    # The tick labels' size
    cb.ax.tick_params(labelsize=12)

    # Set the label
    cb.set_label(x, fontsize=13)

    return cb


def _colour_bar_right(ax: Axes, mappable: ScalarMappable) -> Colorbar:
    """The eastoutside colour bar of an axes: room taken from the axes' slot, and a bar placed at every drawing."""

    # The bar's thickness and its distance right of the box or of the x axis' labels, in inches
    # DIV: 8215af11bef21289d040db
    fig = ax.get_figure()
    thickness = _BAR_THICKNESS_POINTS / 72
    spacing = _BAR_SPACING_POINTS / 72

    # Constrained layout puts the bar right of the labels itself, at fractions of the plot box's width
    if isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine):
        box = ax.get_position(original=True)
        box_width = box.width * fig.get_figwidth()
        box_height = box.height * fig.get_figheight()
        return plt.colorbar(
            mappable,
            ax=ax,
            location='right',
            pad=spacing / box_width,
            fraction=thickness / box_width,
            aspect=box_height / thickness,
        )

    # The width of the slot the bar's room is cut from, in inches
    grid_cell = ax.get_subplotspec()
    slot = grid_cell.get_position(fig) if grid_cell is not None else ax.get_position(original=True)
    slot_width = slot.width * fig.get_figwidth()

    # The labels past the box, the space after them and the bar take their share of the slot at its present size
    ax.apply_aspect()
    pad = (_labels_right_of_box(ax, None) + spacing) / slot_width
    fraction = thickness / slot_width

    # A slot too narrow to hold them keeps matplotlib's default bar
    # DIV: c0f8f55648c34989235a70
    if pad + fraction >= 1:
        return plt.colorbar(mappable, ax=ax)

    # The room is taken, and the bar is placed right of the drawn box at every drawing
    bar = plt.colorbar(mappable, ax=ax, location='right', pad=pad, fraction=fraction)
    bar.ax.set_box_aspect(None)
    bar.ax.set_axes_locator(_BarRightOfLabels(ax, bar.ax, spacing, thickness))
    return bar


class _BarRightOfLabels:
    """Axes locator of an eastoutside colour bar: as tall as the drawn plot box, right of it and of its x labels."""

    def __init__(self, parent_ax: Axes, bar_ax: Axes, spacing: float, thickness: float) -> None:
        # The axes the bar belongs to, the bar's own axes, and the two lengths in inches
        self._parent_ax = parent_ax
        self._bar_ax = bar_ax
        self._spacing = spacing
        self._thickness = thickness

    def __call__(self, bar_ax: Axes, renderer) -> Bbox:
        # The plot box as drawn, and how far the x axis' labels reach past its right edge
        box = self._parent_ax.get_position()
        labels_reach = _labels_right_of_box(self._parent_ax, renderer)

        # As tall as the box, the spacing right of the box or the labels, and the thickness, in figure fractions
        fig_width = bar_ax.get_figure().get_figwidth()
        bar_left = box.x1 + (labels_reach + self._spacing) / fig_width
        return Bbox.from_extents(bar_left, box.y0, bar_left + self._thickness / fig_width, box.y1)

    def get_subplotspec(self):
        # Tight layout finds the bar's grid cell through its locator
        return self._bar_ax.get_subplotspec()


def _labels_right_of_box(ax: Axes, renderer) -> float:
    """How far, in inches, the x axis' tick labels and label reach past the plot box's right edge."""

    # The x axis draws nothing when it is hidden
    labels = ax.xaxis.get_tightbbox(renderer)
    if labels is None:
        return 0.0

    # Display pixels to inches
    return max(labels.x1 - ax.bbox.x1, 0.0) / ax.get_figure().dpi


def _grumble(x: str) -> None:
    """Input validation for kcolourbar."""

    if not isinstance(x, str):
        raise ValueError('x must be a character string.')
