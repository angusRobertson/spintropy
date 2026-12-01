"""
Creates a new figure using Spinach house style settings.

A figure created here is the size of MATLAB's default figure, 560 by
420 pixels at the 99 pixels per inch MATLAB reports, 5.66 by 4.24
inches, unless the caller gives a size, and it is laid out as a
MATLAB figure is. A single axes
fills MATLAB's default axes box, and a grid of subplots keeps MATLAB's
default margins and the gaps of MATLAB's subplot grid, each widened
only where a title, an axis label or the tick labels would otherwise
not fit, so that stacked subplots do not draw over one another; a
legend inside its axes is not counted, as MATLAB does not count it.
Each axes the figure adds itself, as plt.subplot, plt.axes,
fig.subplots and a colourbar do, takes MATLAB's automatic axis limits,
on the ticks matplotlib draws for it. A linear axis ends on the out-
ermost ticks around its data, with no margin added, unless the axis
has no room for the ticks that would take, or would then draw so
coarse a step that fewer than two of its ticks fall within the data
(or fewer than for the data alone, where those are fewer), in which
case the side that would reach furthest past the data, and then the
other, ends at the data. A logarithmic axis ends on the tick beyond
each end of its data only where that adds no more than a quarter of
the data's span, and at the data elsewhere. Bars end the axis they
stand along 0.8 of their spacing beyond the outer bars, an equal
aspect that matplotlib keeps by moving the limits starts from the
data's own limits, and a three-dimensional axes takes the same rule
on each of its three axes while its aspect is automatic. A three-
dimensional axes draws the image of its box where MATLAB draws it in
its Position, the box's centre at the centre, and is drawn over that
image alone, so that a title sits on the box. A box whose aspect no
caller sets is a cube, its image stretched across and down to fill
the axes as MATLAB stretches its automatic box; any other box keeps
its proportions at the largest size that fits the axes, as MATLAB's
automatic camera view angle sizes it, unless the caller sets a zoom.
The z axis is drawn on the vertical edge of the box furthest left on
the screen, also where two edges coincide there, and the x and y axes
on the box's bottom face, each on the edge of it lower on the screen,
seen from above or from below, as MATLAB draws them. The three back
planes of the box are filled with the axes' own colour, as MATLAB
fills them, and a box that is on, as kgrid turns it on, draws their
edges over the grid in the colours of the rulers. An axis
that no locator of matplotlib's rounds out, such as a logarithmic
axis with ticks the caller fixed, keeps matplotlib's limits, and so
do axes made by Axes.inset_axes or in a subfigure. A figure that was
already open is selected and left as it was, a caller who names a
layout keeps it, a caller who sets the subplot parameters or places
an axes by hand keeps that placement for as long as it stands, and an
axis whose limits, margin or tightness the caller sets keeps them.

Each axes the figure adds also takes MATLAB's default styles, through
axes_defaults: lines 0.5 pt wide, hollow plot markers, MATLAB's common
exponent on a linear axis, fewer ticks only where their labels would
overlap, and MATLAB's text sizes and bold title, sized again each time
the figure is drawn; a width, a face, a formatter, a locator, a size or
a weight the caller sets is kept.

Syntax:

    fig = kfigure(*args, **kwargs)

Parameters:

    *args    - same arguments as those accepted by matplotlib's
               figure function (typically a figure number or a
               figsize keyword)

    **kwargs - additional keyword arguments passed to plt.figure

Outputs:

    fig - the matplotlib Figure object that was created or selected

Translated from kfigure.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kfigure.m

"""

from __future__ import annotations

import functools
import math
import warnings
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.container import BarContainer
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.gridspec import GridSpec, SubplotParams
from matplotlib.layout_engine import TightLayoutEngine
from matplotlib.ticker import AutoLocator, FixedLocator, Locator, LogLocator, MaxNLocator, MultipleLocator, NullLocator
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d import proj3d

from spintropy.kernel.plotting.scale_figure import _MATLAB_FIGURE_INCHES
from spintropy.matlab.axes_defaults import axes_defaults

# Subplot parameters, in the order Figure.subplots_adjust takes them
_PAR_NAMES = ('left', 'bottom', 'right', 'top', 'wspace', 'hspace')

# MATLAB's default axes box, [0.13 0.11 0.775 0.815] of the figure, and the gaps of its subplot grid
# DIV: dd25507e61023d9129f407
_MATLAB_PARS = {'left': 0.13, 'bottom': 0.11, 'right': 0.905, 'top': 0.925, 'wspace': 0.312, 'hspace': 0.385}

# Largest difference, in figure fractions, between two placements that are the same placement
_PLACE_TOL = 1e-9

# Share of an axis' data range within which two values along it are the same value
_SAME_VALUE = 1e-9

# Largest share of the data's span, in decades, that a logarithmic axis adds at one end to reach a tick
# DIV: 94f7c912002a6dc854c793
_LOG_ROUNDING_SHARE = 0.25

# Fewest ticks rounded limits leave within the data, the least matplotlib's locators place for the data alone
# DIV: 653e31b921b87a1cc4f00d
_TICKS_WITHIN_DATA = 2

# The attribute that marks an axes this module's figure made, which takes MATLAB's default styles
_STYLED = '_spintropy_kfigure_styled'

# Distance from the outer bar edges to the end of the axis bars stand along, as a share of the bars' spacing
# DIV: a1564fe43693040b85e515
_BAR_MARGIN_SHARE = 0.8


def kfigure(*args, **kwargs) -> Figure:
    """Creates and returns a new figure, or selects an open one."""

    # Note the figures that are open before the call
    open_before = set(plt.get_fignums())

    # Create a figure whose axes take MATLAB's automatic limits, or select the one named
    # DIV: 92a31b9094cf1d3ef1c02e
    if 'FigureClass' in kwargs:
        fig = plt.figure(*args, **kwargs)
    else:
        fig = plt.figure(*args, FigureClass=_TickAlignedFigure, **kwargs)

    # A new figure is the size of MATLAB's default figure, unless the caller gives a size
    # DIV: 24d28bbe9ef459d6ac504d
    size_given = (kwargs.get('figsize') is not None) or ((len(args) > 1) and (args[1] is not None))
    if (fig.number not in open_before) and (not size_given):
        fig.set_size_inches(_MATLAB_FIGURE_INCHES)

    # A layout named by the caller, or set by rcParams, is kept
    layout_named = any(key in kwargs for key in ('layout', 'constrained_layout', 'tight_layout'))
    layout_set = fig.get_layout_engine() is not None

    # A new figure places its subplots as MATLAB's subplot does, from MATLAB's default geometry
    # DIV: 69d4098428d3cee1843513
    if (fig.number not in open_before) and (not layout_named) and (not layout_set):
        if 'subplotpars' not in kwargs:
            fig.subplotpars.update(**_MATLAB_PARS)
        default_pars = {name: getattr(fig.subplotpars, name) for name in _PAR_NAMES}
        fig.set_layout_engine(_SubplotLayout(default_pars))

    # Return the handle
    return fig


class _TickAlignedFigure(Figure):
    """A figure whose axes take MATLAB's automatic axis limits and MATLAB's default styles."""

    def add_axes(self, *args: Any, **kwargs: Any) -> Any:
        # The axes as matplotlib adds it, given MATLAB's automatic limits and, where it is made here, default styles
        ax = super().add_axes(*args, **kwargs)
        _align_limits_to_ticks(ax)
        _matlab_styles(ax, made_here=not (args and isinstance(args[0], Axes)))
        return ax

    def add_subplot(self, *args: Any, **kwargs: Any) -> Any:
        # The subplot as matplotlib adds it, given MATLAB's automatic limits and, where it is made here, default styles
        ax = super().add_subplot(*args, **kwargs)
        _align_limits_to_ticks(ax)
        _matlab_styles(ax, made_here=not (args and isinstance(args[0], Axes)))
        return ax

    def draw(self, renderer: Any) -> None:
        # The styles brought up to date with the figure's present size before it is laid out and drawn
        # DIV: 8fee47188c540e4a8f5eaa
        for ax in self.axes:
            _matlab_styles(ax)
        super().draw(renderer)


def _matlab_styles(ax: Axes, made_here: bool | None = None) -> None:
    """Gives an axes this figure made MATLAB's default lines, markers, exponents, ticks and texts."""

    # An axes made by this figure is noted as one; an axes moved in from another figure keeps its own styles
    # DIV: 8fee47188c540e4a8f5eaa
    if made_here is not None:
        setattr(ax, _STYLED, made_here)
    if not getattr(ax, _STYLED, False):
        return

    # Axes of the kinds this figure gives MATLAB's limits, and colour bars, take MATLAB's default styles
    if ax.name in ('rectilinear', '3d', 'polar'):
        axes_defaults(ax)


def _align_limits_to_ticks(ax: Axes) -> None:
    """Gives a two- or three-dimensional axes MATLAB's automatic limits, once."""

    # An axes added again already has them
    if isinstance(ax.autoscale_view, (_TickAlignedAutoscale, _TickAlignedAutoscale3D)):
        return

    # The axes' autoscaling becomes MATLAB's, and an equal aspect refits it; polar axes keep matplotlib's own
    # DIV: 38e14e5e989716f6c0f81f
    if ax.name == 'rectilinear':
        setattr(ax, 'autoscale_view', _TickAlignedAutoscale(ax))
        setattr(ax, 'set_aspect', _EqualAspectRefit(ax))

        # Limits the caller sets on one axis leave the other to be fitted to the data they show, as MATLAB fits it
        # DIV: bcc9fa18cdb7a64b566815
        for name, other in (('x', 'y'), ('y', 'x')):
            setattr(ax, f'set_{name}lim', _RefitsOtherAxis(ax, name, other))
    elif ax.name == '3d':
        setattr(ax, 'autoscale_view', _TickAlignedAutoscale3D(ax))

        # A three-dimensional axes draws its box at the size MATLAB's camera gives it, and its z axis on MATLAB's edge
        # DIV: e32ea18b51e39c5f375f88
        setattr(ax, 'apply_aspect', _MatlabView3D(ax))


class _EqualAspectRefit:
    """An axes' set_aspect after which an equal aspect kept by moving the limits starts them from the data."""

    def __init__(self, ax: Axes) -> None:
        # The axes, and matplotlib's own set_aspect of it
        self._ax = ax
        self._matplotlib_set_aspect = ax.set_aspect

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        # The aspect as matplotlib sets it
        self._matplotlib_set_aspect(*args, **kwargs)

        # axis('equal') autoscales before it sets the aspect, so the limits are fitted again once it is set
        # DIV: 71facbcbfd2d7ed414b6b7
        if (self._ax.get_aspect() == 1.0) and (self._ax.get_adjustable() == 'datalim'):
            self._ax.autoscale_view()


class _RefitsOtherAxis:
    """An axes' set_xlim or set_ylim that has the other axis fitted again; it holds the method's name, so it pickles."""

    def __init__(self, ax: Axes, name: str, other: str) -> None:
        # The axes, the axis whose limits the method sets, and the other axis
        self._ax = ax
        self._name = name
        self._other = other
        functools.update_wrapper(self, getattr(type(ax), f'set_{name}lim'))

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        # The class' own method, bound to the axes
        limits = getattr(type(self._ax), f'set_{self._name}lim').__get__(self._ax)(*args, **kwargs)

        # Once the limits are the caller's, each axes that shares them fits its other axis again where that is automatic
        if not getattr(self._ax, f'get_autoscale{self._name}_on')():
            for sibling in getattr(self._ax, f'get_shared_{self._name}_axes')().get_siblings(self._ax):
                if getattr(sibling, f'get_autoscale{self._other}_on')():
                    getattr(sibling, '_request_autoscale_view')(self._other)
        return limits


class _TickAlignedAutoscale:
    """An axes' autoscale_view that gives each automatic axis MATLAB's limits."""

    def __init__(self, ax: Axes) -> None:
        # The axes, matplotlib's own autoscaling of it, and the limits this autoscaling last set on each axis
        self._ax = ax
        self._matplotlib_autoscale = ax.autoscale_view
        self._applied: dict[str, tuple[float, float] | None] = {}

    def __call__(self, tight: bool | None = None, scalex: bool = True, scaley: bool = True) -> None:
        # The tightness the axes holds once this call has set it; matplotlib keeps it in a private attribute
        tight_after = getattr(self._ax, '_tight') if tight is None else bool(tight)

        # MATLAB's limits of each requested axis they apply to
        bounds = {
            'x': _tick_aligned_bounds(self._ax, 'x', tight_after) if scalex else None,
            'y': _tick_aligned_bounds(self._ax, 'y', tight_after) if scaley else None,
        }

        # matplotlib's own autoscaling of every other requested axis
        self._matplotlib_autoscale(
            tight=tight, scalex=scalex and (bounds['x'] is None), scaley=scaley and (bounds['y'] is None)
        )

        # MATLAB's limits, which keep the axis direction and leave autoscaling on
        for name, wanted in (('x', scalex), ('y', scaley)):
            if wanted:
                self._set(name, bounds[name])

    def refit(self) -> None:
        """Sets each axis' limits again at the axes' present size, where nothing has moved them since they were set."""

        # Each axis whose limits are still the ones this autoscaling set
        for name, applied in list(self._applied.items()):
            if (applied is None) or (not _same_bounds(getattr(self._ax, f'get_{name}bound')(), applied)):
                continue
            self._set(name, _tick_aligned_bounds(self._ax, name, getattr(self._ax, '_tight')))

    def _set(self, name: str, bounds: tuple[float, float] | None) -> None:
        # The limits, where the rule gave them, and a note of them
        if bounds is not None:
            getattr(self._ax, f'set_{name}bound')(*bounds)
        self._applied[name] = bounds


class _TickAlignedAutoscale3D:
    """A three-dimensional axes' autoscale_view that gives each automatic axis MATLAB's limits."""

    def __init__(self, ax: Any) -> None:
        # The axes, matplotlib's own autoscaling of it, and the limits this autoscaling last set on each axis
        self._ax = ax
        self._matplotlib_autoscale = ax.autoscale_view
        self._applied: dict[str, tuple[float, float] | None] = {}

        # The axes' own margins, which are not all rcParams' in three dimensions
        self._default_margins = {name: getattr(ax, f'get_{name}margin')() for name in ('x', 'y', 'z')}

    def __call__(
        self, tight: bool | None = None, scalex: bool = True, scaley: bool = True, scalez: bool = True
    ) -> None:
        # The tightness the axes holds once this call has set it; matplotlib keeps it in a private attribute
        tight_after = getattr(self._ax, '_tight') if tight is None else bool(tight)

        # MATLAB's limits of each requested axis they apply to
        wanted = {'x': scalex, 'y': scaley, 'z': scalez}
        bounds = {name: (self._bounds(name, tight_after) if wanted[name] else None) for name in wanted}

        # matplotlib's own autoscaling of every other requested axis
        self._matplotlib_autoscale(
            tight=tight,
            scalex=scalex and (bounds['x'] is None),
            scaley=scaley and (bounds['y'] is None),
            scalez=scalez and (bounds['z'] is None),
        )

        # MATLAB's limits, at the box's edges with no view margin
        for name in wanted:
            if wanted[name]:
                self._set(name, bounds[name])

    def refit(self) -> None:
        """Sets each axis' limits again at the axes' present size, where nothing has moved them since they were set."""

        # Each axis whose limits are still the ones this autoscaling set
        for name, applied in list(self._applied.items()):
            if (applied is None) or (not _same_bounds(getattr(self._ax, f'get_{name}bound')(), applied)):
                continue
            self._set(name, self._bounds(name, getattr(self._ax, '_tight')))

    def _bounds(self, name: str, tight: bool | None) -> tuple[float, float] | None:
        # MATLAB's limits of one axis, beside the axes' own margin for it
        return _tick_aligned_bounds_3d(self._ax, name, tight, self._default_margins[name])

    def _set(self, name: str, bounds: tuple[float, float] | None) -> None:
        # The limits, where the rule gave them, and a note of them
        if bounds is not None:
            getattr(self._ax, f'set_{name}bound')(*bounds, view_margin=0.0)
        self._applied[name] = bounds


class _MatlabView3D:
    """A three-dimensional axes' apply_aspect that draws its box, panes and rulers as MATLAB draws them."""

    def __init__(self, ax: Any) -> None:
        # The axes, and matplotlib's own apply_aspect and set_box_aspect of it
        self._ax = ax
        self._matplotlib_apply_aspect = ax.apply_aspect
        self._matplotlib_set_box_aspect = ax.set_box_aspect

        # Whether a caller has set the box's aspect or its zoom, which set_box_aspect and set_aspect do; a box
        # aspect given when the axes was made, other than matplotlib's default of 4:4:3, is the caller's too
        made = np.asarray(ax.get_box_aspect(), dtype=float)
        default = np.array([4.0, 4.0, 3.0])
        self._box_set = not np.allclose(made / np.linalg.norm(made), default / np.linalg.norm(default), rtol=1e-9)
        self._zoom_set = False

        # Whether the view is this rule's, and the ruler positions the rule last set
        self._fitted = False
        self._ruler_positions: dict[str, str | None] = {'x': None, 'y': None, 'z': None}

        # The axes' set_box_aspect notes what its caller sets
        setattr(ax, 'set_box_aspect', self._set_box_aspect)

        # The three back planes in the axes' own colour, as MATLAB fills them, with no edges of their own
        # DIV: 0a8e58709dff8ac739b462
        pane_colour = to_rgba(ax.get_facecolor())
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color(pane_colour)
            axis.pane.set_edgecolor('none')

        # The back planes' edges, which a box that is on draws over the grid, after the last of the three grids
        # DIV: 0a8e58709dff8ac739b462
        self._box_edges = LineCollection([], transform=ax.transData)
        self._matplotlib_draw_grid = ax.zaxis.draw_grid
        setattr(ax.zaxis, 'draw_grid', self._draw_grid_and_box)

    def _set_box_aspect(self, aspect: Any, *, zoom: float = 1) -> None:
        # The box aspect as matplotlib sets it, and whether its aspect and its zoom are now the caller's
        self._matplotlib_set_box_aspect(aspect, zoom=zoom)
        self._box_set = aspect is not None
        self._zoom_set = zoom != 1

    def __call__(self, position: Any = None) -> None:
        # The limits of the three axes, autoscaled where that is pending, and the plane view the box is drawn in
        ax = self._ax
        view_limits = ax.viewLim

        # The whole of the axes' box, which is MATLAB's Position
        if position is None:
            position = ax.get_position(original=True)

        # A zoom of the caller's keeps matplotlib's own view, square in the box
        # DIV: 7a751869f339ba06c1d924
        if self._zoom_set or (not self._fit(view_limits, position)):
            if self._fitted:
                ax.set_top_view()
                self._fitted = False
            self._matplotlib_apply_aspect(position)

        # The projection the box is drawn with, which the axes' rulers are laid out by
        projection = ax.get_proj()
        ax.M = projection
        ax.invM = np.linalg.inv(projection)

        # The x and y rulers on MATLAB's bottom edges, and z on the vertical edge furthest left on the screen
        # DIV: 9df691b940815ece6c1d1c
        self._place_rulers(projection)

    def _fit(self, view_limits: Bbox, position: Bbox) -> bool:
        """Places the box's image as MATLAB does and draws the axes over it; False where the image has no extent."""

        # A box whose aspect no caller has set is MATLAB's automatic box, a cube
        # DIV: ce234e96c38de14e8f0d8e
        ax = self._ax
        stretch = (ax.get_aspect() == 'auto') and (not self._box_set)
        box_aspect = np.asarray(ax.get_box_aspect(), dtype=float)
        if stretch and (not np.allclose(box_aspect, box_aspect[0], rtol=1e-12, atol=0.0)):
            self._matplotlib_set_box_aspect((1.0, 1.0, 1.0))

        # The box's eight corners and its centre, through the axes' scales, as the projection takes them
        projection = ax.get_proj()
        limits = _scaled_limits(ax)
        corners = np.array([[x, y, z] for x in limits[0] for y in limits[1] for z in limits[2]])
        centre = np.array([np.mean(limit) for limit in limits])
        corner_x, corner_y, _ = proj3d.proj_transform(corners[:, 0], corners[:, 1], corners[:, 2], projection)
        centre_x, centre_y, _ = proj3d.proj_transform(centre[:1], centre[1:2], centre[2:], projection)
        centre_x, centre_y = float(centre_x[0]), float(centre_y[0])

        # How far the image reaches from the centre's, as drawn and as an orthographic camera would draw it
        half_x = float(np.max(np.abs(corner_x - centre_x)))
        half_y = float(np.max(np.abs(corner_y - centre_y)))
        offsets = corners - centre
        flat_x = float(np.max(np.abs(offsets @ projection[0, :3])))
        flat_y = float(np.max(np.abs(offsets @ projection[1, :3])))
        extents = np.array([half_x, half_y, flat_x, flat_y])
        if not (np.all(np.isfinite(extents)) and np.all(extents > 0.0)):
            return False

        # The axes' box in display units
        figure_box = Bbox.unit().transformed(ax.get_figure(root=False).transSubfigure)
        width, height = position.width * figure_box.width, position.height * figure_box.height
        if (width <= 0.0) or (height <= 0.0):
            return False

        # MATLAB's stretch to fill: the image's height fills the axes, its width as an orthographic image's would
        if stretch:
            half_height = half_y
            half_width = half_y * flat_x / flat_y

        # Any other box keeps its proportions at the largest size that fits the axes, centred on the box's centre
        # DIV: 4b2ccafdfe76b07928ab5f
        else:
            scale = min(width / (2.0 * half_x), height / (2.0 * half_y))
            half_width, half_height = width / (2.0 * scale), height / (2.0 * scale)

        # Where the box's image falls, in the figure fractions the axes' box is given in, centred on the axes' box
        across = position.width / (2.0 * half_width)
        down = position.height / (2.0 * half_height)
        low_x, high_x = float(np.min(corner_x)), float(np.max(corner_x))
        low_y, high_y = float(np.min(corner_y)), float(np.max(corner_y))
        image = Bbox.from_extents(
            position.x0 + 0.5 * position.width + (low_x - centre_x) * across,
            position.y0 + 0.5 * position.height + (low_y - centre_y) * down,
            position.x0 + 0.5 * position.width + (high_x - centre_x) * across,
            position.y0 + 0.5 * position.height + (high_y - centre_y) * down,
        )

        # The axes drawn over the image alone, so that a title sits on the box as MATLAB's does; set_position takes
        # an axes out of the layout, which this undoes
        # DIV: 3276b4b76ee18f5eb49300
        in_layout = ax.get_in_layout()
        ax.set_position(image, which='active')
        ax.set_in_layout(in_layout)

        # The plane view that puts the box's image there
        view_limits.intervalx = (low_x, high_x)
        view_limits.intervaly = (low_y, high_y)
        self._fitted = True
        return True

    def _place_rulers(self, projection: np.ndarray) -> None:
        # Each ruler whose ticks and label are where matplotlib or this rule put them; a position of the caller's stays
        for name in 'xyz':
            axis = getattr(self._ax, f'{name}axis')
            own = ('default', self._ruler_positions[name])
            if (axis.get_ticks_position() not in own) or (axis.get_label_position() not in own):
                continue

            # x and y on the edge lower on the screen, and z on the vertical edge furthest left
            # DIV: 4438c943bbc5a60a77458e
            position = (
                self._z_ruler_position(projection) if name == 'z' else self._floor_ruler_position(axis, projection)
            )
            axis.set_ticks_position(position)
            axis.set_label_position(position)
            self._ruler_positions[name] = position

    def _floor_ruler_position(self, axis: Any, projection: np.ndarray) -> str:
        """The x or y ruler position at which matplotlib draws the ruler on its edge lower on the screen."""

        # The edge each position puts the ruler on, found as matplotlib finds it while it draws
        mins, maxs, _, highs = axis._get_coord_info()
        far_corner = np.where(highs, maxs, mins)
        near_corner = np.where(~highs, maxs, mins)
        heights = {}
        for position in ('lower', 'upper'):
            start, end = axis._get_axis_line_edge_points(far_corner, near_corner, position)
            _, ends_y, _ = proj3d.proj_transform(
                np.array([start[0], end[0]]), np.array([start[1], end[1]]), np.array([start[2], end[2]]), projection
            )
            heights[position] = float(np.mean(ends_y))

        # The lower position unless the upper one's edge is lower on the screen, as it is where z runs downwards
        return 'upper' if heights['upper'] < heights['lower'] else 'lower'

    def _z_ruler_position(self, projection: np.ndarray) -> str:
        """The z ruler position at which matplotlib draws z on the vertical edge furthest left on the screen."""

        # How far across the screen the box's corners reach, which sets what counts as the same place
        zaxis = self._ax.zaxis
        limits = _scaled_limits(self._ax)
        corner_x, _, _ = proj3d.proj_transform(
            np.repeat(limits[0], 2), np.tile(limits[1], 2), np.full(4, limits[2][0]), projection
        )
        tolerance = _SAME_VALUE * float(np.max(corner_x) - np.min(corner_x))

        # The vertical edge each position puts z on, found as matplotlib finds it while it draws, since where two
        # edges coincide on the screen its choice between them follows the rounding of their depths
        # DIV: 9df691b940815ece6c1d1c
        mins, maxs, _, highs = zaxis._get_coord_info()
        far_corner = np.where(highs, maxs, mins)
        near_corner = np.where(~highs, maxs, mins)
        candidates = []
        for position in ('lower', 'upper'):
            start, end = zaxis._get_axis_line_edge_points(far_corner, near_corner, position)
            ends_x, ends_y, _ = proj3d.proj_transform(
                np.array([start[0], end[0]]), np.array([start[1], end[1]]), np.array([start[2], end[2]]), projection
            )
            candidates.append((float(np.mean(ends_x)), float(np.min(ends_y)), position))

        # The position whose edge is furthest left, and of two that coincide there the one lower on the screen
        leftmost = min(candidate[0] for candidate in candidates)
        coinciding = [candidate for candidate in candidates if candidate[0] <= leftmost + tolerance]
        return min(coinciding, key=lambda candidate: candidate[1])[2]

    def _draw_grid_and_box(self, renderer: Any) -> None:
        # The z grid as matplotlib draws it, the last of the three grids
        self._matplotlib_draw_grid(renderer)

        # A box that is on, which makes its spines visible, draws the back planes' edges over the grids
        # DIV: 0a8e58709dff8ac739b462
        if not any(spine.get_visible() for spine in self._ax.spines.values()):
            return
        segments, colours, widths = self._back_edges()
        self._box_edges.set_segments(segments)
        self._box_edges.set_colors(colours)
        self._box_edges.set_linewidths(widths)
        self._box_edges.draw(renderer)

    def _back_edges(self) -> tuple[list[np.ndarray], list[Any], list[float]]:
        """The nine edges of the three back planes on the screen, each in the colour and width of its axis' ruler."""

        # The end of each axis that matplotlib's pane for it stands at
        ax = self._ax
        axes = (ax.xaxis, ax.yaxis, ax.zaxis)
        limits = _scaled_limits(ax)
        back = []
        for index, axis in enumerate(axes):
            _, location = axis.active_pane()
            back.append(int(np.argmin(np.abs(limits[index] - location))))

        # Each back plane's four edges, keyed by the axis an edge runs along and where it stands on the other two,
        # so that an edge two planes share is counted once
        edges: dict[tuple[int, tuple[tuple[int, int], ...]], None] = {}
        for plane in range(3):
            for along in range(3):
                if along == plane:
                    continue
                third = 3 - plane - along
                for end in (0, 1):
                    edges[(along, tuple(sorted([(plane, back[plane]), (third, end)])))] = None

        # Each edge projected to the screen, with its ruler's colour and width
        segments, colours, widths = [], [], []
        for along, places in edges:
            ends = np.empty((2, 3))
            ends[:, along] = limits[along]
            for index, end in places:
                ends[:, index] = limits[index][end]
            screen_x, screen_y, _ = proj3d.proj_transform(ends[:, 0], ends[:, 1], ends[:, 2], ax.M)
            segments.append(np.column_stack([screen_x, screen_y]))
            colours.append(axes[along].line.get_color())
            widths.append(float(axes[along].line.get_linewidth()))
        return segments, colours, widths


def _scaled_limits(ax: Any) -> list[np.ndarray]:
    """The limits of a three-dimensional axes' x, y and z, through their scales, as its projection takes them."""

    # Each axis' limits through its scale's transform
    return [
        np.asarray(getattr(ax, f'{name}axis').get_transform().transform(getattr(ax, f'get_{name}lim')()), dtype=float)
        for name in 'xyz'
    ]


def _tick_aligned_bounds(ax: Axes, name: str, tight: bool | None) -> tuple[float, float] | None:
    """MATLAB's automatic limits of one axis, or None where the caller has chosen otherwise or there is no data."""

    # The axis, whether it autoscales, its margin, and the axes that share it
    if name == 'x':
        axis, autoscale_on, margin = ax.xaxis, ax.get_autoscalex_on(), ax.get_xmargin()
        siblings = ax.get_shared_x_axes().get_siblings(ax)
    else:
        axis, autoscale_on, margin = ax.yaxis, ax.get_autoscaley_on(), ax.get_ymargin()
        siblings = ax.get_shared_y_axes().get_siblings(ax)

    # An axis with limits of the caller's keeps them
    if not autoscale_on:
        return None

    # Where the caller set the other axis' limits, only the parts of the lines those limits show count, as in MATLAB
    # DIV: 1494fbbcc8429c3a1391f7
    in_view = [_extent_in_view(sibling, name) for sibling in siblings]
    counts_view = any(seen is not None for seen in in_view)

    # A margin of the caller's keeps matplotlib's handling of it, unless the data in view is what counts
    # DIV: dea87315e53ae1d362bfc2
    own_margin = margin != mpl.rcParams[f'axes.{name}margin']
    if own_margin and not counts_view:
        return None

    # The extent of the finite data along the axis, or of its parts in view, over every axes that shares it
    intervals = [
        (sibling.dataLim.intervalx if name == 'x' else sibling.dataLim.intervaly) if seen is None else seen
        for sibling, seen in zip(siblings, in_view)
    ]
    values = [float(value) for interval in intervals for value in interval if np.isfinite(value)]
    if not values:
        return None
    locator = _rounding_locator(axis)
    low, high = (locator or axis.get_major_locator()).nonsingular(min(values), max(values))
    low, high = axis.limit_range_for_scale(low, high)

    # An equal aspect that matplotlib keeps by moving the limits starts from the data, as MATLAB's axis equal does
    # DIV: 71facbcbfd2d7ed414b6b7
    if (ax.get_aspect() == 1.0) and (ax.get_adjustable() == 'datalim'):
        return float(low), float(high)

    # The data in view under a tightness or a margin of the caller's: its extent, or its extent with that margin
    if counts_view and tight:
        return float(low), float(high)
    if counts_view and own_margin and (tight is None):
        return _with_margin(axis, float(low), float(high), margin)

    # A tightness or a margin of the caller's otherwise keeps matplotlib's handling of it
    if (tight is not None) or own_margin:
        return None

    # The axis bars stand along ends 0.8 of their spacing beyond the outer bars; bars that touch keep matplotlib's
    # DIV: a1564fe43693040b85e515
    bars = _bars_along(siblings, name)
    if bars is not None:
        if bars['touching']:
            return None
        margin_width = _BAR_MARGIN_SHARE * bars['spacing']
        return min(low, bars['low'] - margin_width), max(high, bars['high'] + margin_width)

    # An axis that no locator rounds keeps matplotlib's handling
    if locator is None:
        return None

    # MATLAB's limits on the axis' own ticks
    aligned_low, aligned_high = _matlab_limits(axis, locator, low, high)

    # The edges that images, meshes and contours pin, which the rounding does not cross
    stickies: list[float] = []
    if ax.use_sticky_edges:
        for sibling in siblings:
            for artist in sibling.get_children():
                stickies.extend(artist.sticky_edges.x if name == 'x' else artist.sticky_edges.y)
    if axis.get_scale() == 'log':
        stickies = [value for value in stickies if value > 0]

    # A pinned edge at or beyond the data's end stops the rounding there, and that end then shows all the data
    tolerance = 1e-5 * abs(high - low)
    below = [value for value in stickies if value < low + tolerance]
    above = [value for value in stickies if value > high - tolerance]
    if below:
        aligned_low = max(min(aligned_low, low), max(below))
    if above:
        aligned_high = min(max(aligned_high, high), min(above))

    # The limits, low first
    return float(aligned_low), float(aligned_high)


def _extent_in_view(ax: Axes, name: str) -> tuple[float, float] | None:
    """The extent along one axis of the parts of an axes' lines that the other axis' limits show, or None.

    None where the other axis is automatic, where the axes holds data that is not a line, and where the limits
    show no part of any line: the whole of the data then counts.
    """

    # The other axis, whose limits must be the caller's
    other = 'y' if name == 'x' else 'x'
    if getattr(ax, f'get_autoscale{other}_on')():
        return None

    # Images, meshes, bars and other filled data keep the rule for the whole of the data
    if ax.collections or ax.patches or ax.images:
        return None

    # The parts of each line between the other axis' limits, low first
    window = sorted(float(value) for value in getattr(ax, f'get_{other}lim')())
    found = [np.empty(0)]
    for line in ax.lines:
        # The coordinates of the line that are data, as matplotlib's own data limits read them
        x_is_data, y_is_data = line.get_transform().contains_branch_seperately(ax.transData)
        along_is_data, across_is_data = (x_is_data, y_is_data) if name == 'x' else (y_is_data, x_is_data)
        if not along_is_data:
            continue

        # The line's points along this axis and across it
        x_values = np.ma.filled(np.ma.asarray(line.get_xdata(orig=False), dtype=float), np.nan)
        y_values = np.ma.filled(np.ma.asarray(line.get_ydata(orig=False), dtype=float), np.nan)
        along, across = (x_values, y_values) if name == 'x' else (y_values, x_values)

        # A line that spans the axes across this axis counts whole; any other by its parts in view
        if not across_is_data:
            found.append(along[np.isfinite(along)])
        else:
            joined = line.get_linestyle() not in ('None', ' ', '')
            found.append(_parts_in_view(along, across, (window[0], window[1]), joined))

    # The extent of what is in view
    values = np.concatenate(found)
    if values.size == 0:
        return None
    return float(values.min()), float(values.max())


def _parts_in_view(along: np.ndarray, across: np.ndarray, window: tuple[float, float], joined: bool) -> np.ndarray:
    """The positions along an axis of a line's points inside a window across it, and of its crossings of the window."""

    # The points inside the window
    finite = np.isfinite(along) & np.isfinite(across)
    found = [along[finite & (across >= window[0]) & (across <= window[1])]]

    # Where a drawn segment crosses an end of the window, by the straight line between its two points
    if joined and (along.size > 1):
        whole = finite[:-1] & finite[1:]
        for edge in window:
            crosses = whole & ((across[:-1] - edge) * (across[1:] - edge) < 0)
            share = (edge - across[:-1][crosses]) / (across[1:][crosses] - across[:-1][crosses])
            found.append(along[:-1][crosses] + share * (along[1:][crosses] - along[:-1][crosses]))
    return np.concatenate(found)


def _with_margin(axis: Axis, low: float, high: float, margin: float) -> tuple[float, float]:
    """Limits a margin's share of the data's span beyond each end, through the axis' scale, as matplotlib pads them."""

    # The ends through the scale, padded there, and back
    transform = axis.get_transform()
    scaled_low, scaled_high = transform.transform([low, high])
    pad = (scaled_high - scaled_low) * margin
    padded = transform.inverted().transform([scaled_low - pad, scaled_high + pad])
    return float(padded[0]), float(padded[1])


def _tick_aligned_bounds_3d(
    ax: Any, name: str, tight: bool | None, default_margin: float
) -> tuple[float, float] | None:
    """MATLAB's automatic limits of one axis of a three-dimensional axes, or None where matplotlib's stand."""

    # The axis, whether it autoscales, and its margin
    axis = getattr(ax, f'{name}axis')
    autoscale_on = getattr(ax, f'get_autoscale{name}_on')()
    margin = getattr(ax, f'get_{name}margin')()

    # Limits, a margin, a tightness or an aspect of the caller's keep matplotlib's handling
    # DIV: 38e14e5e989716f6c0f81f
    if (not autoscale_on) or (tight is not None) or (margin != default_margin):
        return None
    if ax.get_aspect() != 'auto':
        return None

    # The axis' locator, which must round
    locator = _rounding_locator(axis)
    if locator is None:
        return None

    # The extent of the finite data along the axis
    interval = {'x': ax.xy_dataLim.intervalx, 'y': ax.xy_dataLim.intervaly, 'z': ax.zz_dataLim.intervalx}[name]
    values = [float(value) for value in interval if np.isfinite(value)]
    if not values:
        return None
    low, high = locator.nonsingular(min(values), max(values))
    low, high = axis.limit_range_for_scale(low, high)

    # MATLAB's limits on the axis' own ticks
    return _matlab_limits(axis, locator, low, high)


def _matlab_limits(axis: Axis, locator: Locator, low: float, high: float) -> tuple[float, float]:
    """MATLAB's automatic limits of an axis whose data run from low to high, on the ticks the axis draws."""

    # A logarithmic axis follows its decades, any other its steps
    if axis.get_scale() == 'log':
        return _log_limits(locator, low, high)
    return _linear_limits(locator, low, high)


def _linear_limits(locator: Locator, low: float, high: float) -> tuple[float, float]:
    """The outermost ticks around the data, where the axis has room to draw them, and the data's ends elsewhere."""

    # The ticks the axis draws for its data alone, and the outermost of them at or beyond each end
    # DIV: 46697fffbaa864cad08f8b
    tolerance = _SAME_VALUE * (high - low)
    ticks = np.asarray(locator.tick_values(low, high), dtype=float)
    below = ticks[ticks <= low + tolerance]
    above = ticks[ticks >= high - tolerance]
    if (below.size == 0) or (above.size == 0):
        return float(low), float(high)
    covering = (float(below.max()), float(above.min()))

    # The ticks within the data that the limits must leave: those of the data alone, up to the locators' least
    # DIV: 653e31b921b87a1cc4f00d
    needed = min(_TICKS_WITHIN_DATA, _ticks_within(ticks, (low, high), tolerance))

    # The side that would reach further past the data is the first to end at the data
    if (low - covering[0]) > (covering[1] - high):
        one_side = (float(low), covering[1])
    else:
        one_side = (covering[0], float(high))

    # The first of these whose rounded ends the axis draws ticks at, with room for the data's ticks; else the data's
    for limits in (covering, one_side):
        if _ends_on_drawn_ticks(locator, limits, (low, high), needed, tolerance):
            return limits
    return float(low), float(high)


def _log_limits(locator: Locator, low: float, high: float) -> tuple[float, float]:
    """Each end on the tick beyond it where that adds at most a quarter of the data's span in decades, else the data."""

    # The data's ends and span in decades, and the ticks the axis draws for its data alone
    log_low, log_high = math.log10(low), math.log10(high)
    reach = _LOG_ROUNDING_SHARE * (log_high - log_low)
    tolerance = _SAME_VALUE * max(log_high - log_low, 1.0)
    ticks = np.asarray(locator.tick_values(low, high), dtype=float)
    log_ticks = np.log10(ticks[ticks > 0])

    # Each end rounded out to the tick beyond it, where that tick is near enough
    below = log_ticks[log_ticks <= log_low + tolerance]
    above = log_ticks[log_ticks >= log_high - tolerance]
    rounded_low = 10.0 ** below.max() if (below.size and (log_low - below.max() <= reach + tolerance)) else low
    rounded_high = 10.0 ** above.min() if (above.size and (above.min() - log_high <= reach + tolerance)) else high

    # A rounded end at which the axis draws no tick ends at the data instead
    drawn = np.asarray(locator.tick_values(rounded_low, rounded_high), dtype=float)
    log_drawn = np.log10(drawn[drawn > 0])
    if not np.any(np.abs(log_drawn - math.log10(rounded_low)) <= tolerance):
        rounded_low = low
    if not np.any(np.abs(log_drawn - math.log10(rounded_high)) <= tolerance):
        rounded_high = high
    return float(rounded_low), float(rounded_high)


def _ends_on_drawn_ticks(
    locator: Locator, limits: tuple[float, float], data: tuple[float, float], needed: int, tolerance: float
) -> bool:
    """Whether the axis draws, at these limits, the ticks needed within the data and a tick at each rounded end."""

    # The ticks the axis draws once it has these limits
    drawn = np.asarray(locator.tick_values(*limits), dtype=float)

    # A step so coarse that fewer ticks fall within the data than are needed there leaves no room for these limits
    # DIV: 653e31b921b87a1cc4f00d
    if _ticks_within(drawn, data, tolerance) < needed:
        return False

    # An end at the data needs no tick; any other end must be one
    for end, data_end in zip(limits, data):
        if abs(end - data_end) <= tolerance:
            continue
        if not np.any(np.abs(drawn - end) <= tolerance):
            return False
    return True


def _ticks_within(ticks: np.ndarray, data: tuple[float, float], tolerance: float) -> int:
    """How many of the ticks lie within the data's range, its ends included."""

    # Each tick at or between the data's ends
    return int(np.sum((ticks >= data[0] - tolerance) & (ticks <= data[1] + tolerance)))


def _bars_along(siblings: list[Axes], name: str) -> dict[str, Any] | None:
    """The outer edges, spacing and contact of the bars that stand along an axis, or None where none do."""

    # The extent of each bar along the axis
    orientation = 'vertical' if name == 'x' else 'horizontal'
    starts: list[float] = []
    sizes: list[float] = []
    for sibling in siblings:
        for container in sibling.containers:
            if isinstance(container, BarContainer) and (container.orientation == orientation):
                for patch in container.patches:
                    start = patch.get_x() if name == 'x' else patch.get_y()
                    size = patch.get_width() if name == 'x' else patch.get_height()
                    starts.append(float(min(start, start + size)))
                    sizes.append(float(abs(size)))
    if not starts:
        return None

    # The spacing of the bars' centres, which MATLAB takes as one for a single position
    centres = np.unique(np.round(np.asarray(starts) + 0.5 * np.asarray(sizes), 12))
    spacing = float(np.min(np.diff(centres))) if centres.size > 1 else 1.0

    # Bars as wide as their spacing touch, as a histogram's do
    touching = (centres.size > 1) and (max(sizes) >= spacing * (1.0 - _SAME_VALUE))
    low = min(starts)
    high = max(start + size for start, size in zip(starts, sizes))
    return {'low': low, 'high': high, 'spacing': spacing, 'touching': touching}


def _same_bounds(first: tuple[float, float], second: tuple[float, float]) -> bool:
    """Whether two pairs of limits are the same limits."""

    # Both ends within a hair of the span
    span = max(abs(second[1] - second[0]), np.finfo(float).tiny)
    return all(math.isclose(a, b, rel_tol=0.0, abs_tol=_SAME_VALUE * span) for a, b in zip(first, second))


def _rounding_locator(axis: Axis) -> Locator | None:
    """The locator whose ticks end an axis' automatic limits, or None where none does."""

    # Where the caller fixed the ticks of a linear axis, the automatic ticks it would have had end it
    # DIV: 8c3e340395440bb08aa594
    locator = axis.get_major_locator()
    scale = axis.get_scale()
    if isinstance(locator, (FixedLocator, NullLocator)) and (scale == 'linear'):
        locator = AutoLocator()
        locator.set_axis(axis)

    # The ticks MATLAB's rule was measured on: a linear axis' steps and a logarithmic axis' decades
    if (scale == 'linear') and isinstance(locator, (MaxNLocator, MultipleLocator)):
        return locator
    if (scale == 'log') and isinstance(locator, LogLocator):
        return locator
    return None


class _SubplotLayout(TightLayoutEngine):
    """Default margins and gaps, each widened to what the tight layout needs where that is more."""

    def __init__(self, default_pars: dict[str, float]) -> None:
        # Labels may reach the figure's edge; neighbouring subplots keep the tight layout's own padding
        # DIV: c55ecb071041e986f7b6da
        super().__init__(pad=0.0, h_pad=1.08, w_pad=1.08)

        # The figure's own subplot parameters at its creation
        self._default_pars = dict(default_pars)

        # The subplot parameters this engine last left on the figure
        self._last_pars = dict(default_pars)

    def execute(self, fig: Figure) -> None:
        # The parameters that are the engine's own: those it last left, the creation's, and those clf() restores
        own_pars = [self._last_pars, self._default_pars, _rc_pars()]

        # A figure whose subplots the caller has placed by hand keeps that placement
        # DIV: a3f06e2b9c51d87e40b2f6
        if _placed_by_hand(fig, own_pars):
            return

        # Lay the grid out, and note the subplot parameters that leaves
        self._lay_out(fig)
        self._last_pars = {name: getattr(fig.subplotpars, name) for name in _PAR_NAMES}

        # Automatic limits fitted again at the axes' new sizes, which can change the ticks the axes draw
        # DIV: a6430f616a94eab8c7023a
        for ax in fig.axes:
            if isinstance(ax.autoscale_view, (_TickAlignedAutoscale, _TickAlignedAutoscale3D)):
                ax.autoscale_view.refit()

    def _lay_out(self, fig: Figure) -> None:
        # A figure with no axes on a grid has nothing to lay out
        grid_specs = [ax.get_subplotspec() for ax in fig.axes]
        grids = [spec.get_topmost_subplotspec().get_gridspec() for spec in grid_specs if spec is not None]
        if not grids:
            return

        # A legend inside its axes is left out of what the labels need, as MATLAB's layout leaves it out
        # DIV: 51b008a36958fceec82b19
        inside_legends = _legends_inside_axes(fig)
        for legend in inside_legends:
            legend.set_in_layout(False)

        # One grid of subplots takes MATLAB's subplot geometry; any other figure has its gaps widened
        # DIV: f6113d8174ad82dbdc58c6
        try:
            grid_pars = _matlab_grid_pars(fig, self._default_pars, self._row_pad(fig))
            if grid_pars is not None:
                fig.subplots_adjust(**grid_pars)
            else:
                self._widen_gaps(fig, grids)
        finally:
            for legend in inside_legends:
                legend.set_in_layout(True)

    def _row_pad(self, fig: Figure) -> float:
        # The tight layout's padding between rows of subplots, which keeps a title off the labels above it
        # DIV: c55ecb071041e986f7b6da
        font_inches = FontProperties(size=mpl.rcParams['font.size']).get_size_in_points() / 72.0
        return 1.08 * font_inches / fig.get_size_inches()[1]

    def _widen_gaps(self, fig: Figure, grids: list[Any]) -> None:
        # The extent of the grid, counted as the tight layout counts it
        n_rows = max(grid.nrows for grid in grids)
        n_cols = max(grid.ncols for grid in grids)
        fig_width, fig_height = fig.get_size_inches()

        # The margins and gaps the labels need, from the tight layout; where it cannot apply, the defaults stand
        # DIV: 366b6883aa5a21409c1997
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message=r'(?i)tight[ _]layout not applied', category=UserWarning)
            super().execute(fig)
        needed_pars = {name: getattr(fig.subplotpars, name) for name in _PAR_NAMES}

        # Each margin and gap in inches is the larger of the default and the need
        default_inches = _grid_inches(self._default_pars, fig_width, fig_height, n_rows, n_cols)
        needed_inches = _grid_inches(needed_pars, fig_width, fig_height, n_rows, n_cols)
        inches = {name: max(default_inches[name], needed_inches[name]) for name in default_inches}

        # Margins back to fractions of the figure
        left = inches['left'] / fig_width
        right = 1.0 - inches['right'] / fig_width
        bottom = inches['bottom'] / fig_height
        top = 1.0 - inches['top'] / fig_height

        # Cell sizes once the margins and gaps are taken out
        cell_width = ((right - left) * fig_width - (n_cols - 1) * inches['gap_width']) / n_cols
        cell_height = ((top - bottom) * fig_height - (n_rows - 1) * inches['gap_height']) / n_rows

        # Where the defaults leave no room, the tight layout stands
        if (cell_width <= 0.0) or (cell_height <= 0.0):
            return

        # Gaps back to fractions of a cell; a single column or row has no gap there, and its value stays as it was
        wspace = (inches['gap_width'] / cell_width) if (n_cols > 1) else needed_pars['wspace']
        hspace = (inches['gap_height'] / cell_height) if (n_rows > 1) else needed_pars['hspace']
        fig.subplots_adjust(left=left, bottom=bottom, right=right, top=top, wspace=wspace, hspace=hspace)


def _matlab_grid_pars(fig: Figure, default_pars: dict[str, float], row_pad: float) -> dict[str, float] | None:
    """MATLAB's subplot geometry for a figure whose axes all sit on one grid, or None for any other figure."""

    # Every axes laid out on one grid that nests in no other
    specs = []
    for ax in fig.axes:
        spec = ax.get_subplotspec()
        if ax.get_in_layout() and (spec is not None):
            if spec.get_topmost_subplotspec() is not spec:
                return None
            specs.append((ax, spec))
    grids = {id(spec.get_gridspec()) for _, spec in specs}
    if len(grids) != 1:
        return None
    n_rows, n_cols = specs[0][1].get_gridspec().get_geometry()

    # The default boxes, and the pitch at which they repeat, which MATLAB keeps
    # DIV: 49496c33d80589431ca2cc
    pars = default_pars
    width = (pars['right'] - pars['left']) / (n_cols + pars['wspace'] * (n_cols - 1))
    height = (pars['top'] - pars['bottom']) / (n_rows + pars['hspace'] * (n_rows - 1))
    pitch_across, pitch_down = width * (1.0 + pars['wspace']), height * (1.0 + pars['hspace'])
    gap_across, gap_down = pitch_across - width, pitch_down - height

    # Each column's and row's cell: a sixth of the gap to the box on its left, 0.643 of it to the box above
    box_left = [pars['left'] + column * pitch_across for column in range(n_cols)]
    box_top = [pars['top'] - row * pitch_down for row in range(n_rows)]
    cell_left = [0.0] + [left - gap_across * 5.0 / 6.0 for left in box_left[1:]]
    cell_right = [left + width + gap_across / 6.0 for left in box_left[:-1]] + [1.0]
    cell_top = [1.0] + [top + gap_down * 0.357 for top in box_top[1:]]
    cell_bottom = [top - height - gap_down * 0.643 for top in box_top[:-1]] + [0.0]

    # What each axes' labels reach past its box, in fractions of the figure, with half the padding toward another row
    renderer = getattr(fig, '_get_renderer')()
    to_figure = fig.transFigure.inverted()
    lowest_left, highest_right, lowest_top, highest_bottom = [], [], [], []
    for ax, spec in specs:
        box = ax.get_position(original=True)
        reach = ax.get_tightbbox(renderer, for_layout_only=True)
        if reach is None:
            continue
        reach = reach.transformed(to_figure)
        first_row, last_row = spec.rowspan.start, spec.rowspan.stop - 1
        first_col, last_col = spec.colspan.start, spec.colspan.stop - 1
        need_left = box.x0 - reach.x0
        need_right = reach.x1 - box.x1
        need_top = reach.y1 - box.y1 + (0.5 * row_pad if first_row > 0 else 0.0)
        need_bottom = box.y0 - reach.y0 + (0.5 * row_pad if last_row < n_rows - 1 else 0.0)

        # The box keeps its default inset in its cell on each side, or what the labels need there where that is more
        lowest_left.append(
            cell_left[first_col] + max(box_left[first_col] - cell_left[first_col], need_left) - first_col * pitch_across
        )
        highest_right.append(
            cell_right[last_col]
            - max(cell_right[last_col] - box_left[last_col] - width, need_right)
            - last_col * pitch_across
        )
        lowest_top.append(
            cell_top[first_row] - max(cell_top[first_row] - box_top[first_row], need_top) + first_row * pitch_down
        )
        highest_bottom.append(
            cell_bottom[last_row]
            + max(box_top[last_row] - height - cell_bottom[last_row], need_bottom)
            + last_row * pitch_down
        )
    if not lowest_left:
        return None

    # The largest common box that every axes' labels fit beside, at the default pitch; the defaults where none fits
    left, right_of_first = max(lowest_left), min(highest_right)
    top_of_first, bottom_of_first = min(lowest_top), max(highest_bottom)
    new_width, new_height = right_of_first - left, top_of_first - bottom_of_first
    if (new_width <= 0.0) or (new_height <= 0.0):
        return dict(default_pars)

    # The subplot parameters of that grid; a single column or row keeps the gap it had
    return {
        'left': left,
        'right': right_of_first + (n_cols - 1) * pitch_across,
        'top': top_of_first,
        'bottom': bottom_of_first - (n_rows - 1) * pitch_down,
        'wspace': (pitch_across - new_width) / new_width if n_cols > 1 else fig.subplotpars.wspace,
        'hspace': (pitch_down - new_height) / new_height if n_rows > 1 else fig.subplotpars.hspace,
    }


def _legends_inside_axes(fig: Figure) -> list[Any]:
    """The legends of the figure's axes that are anchored to their own axes, and counted by the layout now."""

    # A legend with no anchor of the caller's is anchored to its axes' box, and sits inside it
    legends = []
    for ax in fig.axes:
        legend = ax.get_legend()
        if (legend is not None) and legend.get_in_layout() and (legend.get_bbox_to_anchor() is ax.bbox):
            legends.append(legend)
    return legends


def _rc_pars() -> dict[str, float]:
    """The subplot parameters rcParams give, which fig.clf() restores."""

    # A fresh set of parameters reads them from rcParams
    rc_pars = SubplotParams()
    return {name: getattr(rc_pars, name) for name in _PAR_NAMES}


def _placed_by_hand(fig: Figure, own_pars: list[dict[str, float]]) -> bool:
    """Whether the caller has set the subplot parameters, or placed an axes where no grid cell is."""

    # Subplot parameters that are none of the engine's own were set by the caller
    if not any(_same_pars(fig, pars) for pars in own_pars):
        return True

    for ax in fig.axes:
        # An axes on no grid was placed by its position
        spec = ax.get_subplotspec()
        if spec is None:
            return True

        # A grid that carries subplot parameters of its own was given them by the caller
        grid = spec.get_topmost_subplotspec().get_gridspec()
        if isinstance(grid, GridSpec) and any(getattr(grid, name) is not None for name in _PAR_NAMES):
            return True

        # An axes away from its grid cell was moved there by the caller
        placed_bounds = ax.get_position(original=True).bounds
        cell_bounds = spec.get_position(fig).bounds
        for placed, cell in zip(placed_bounds, cell_bounds):
            if not math.isclose(placed, cell, rel_tol=0.0, abs_tol=_PLACE_TOL):
                return True

    # Every axes sits in its grid cell, at parameters the engine knows
    return False


def _same_pars(fig: Figure, pars: dict[str, float]) -> bool:
    """Whether the figure's subplot parameters are the ones given."""

    # Each parameter within the placement tolerance
    return all(
        math.isclose(getattr(fig.subplotpars, name), pars[name], rel_tol=0.0, abs_tol=_PLACE_TOL) for name in _PAR_NAMES
    )


def _grid_inches(
    pars: dict[str, float], fig_width: float, fig_height: float, n_rows: int, n_cols: int
) -> dict[str, float]:
    """Margins and gaps of a subplot grid, in inches."""

    # Cell sizes, as GridSpec computes them from the parameters
    cell_width = (pars['right'] - pars['left']) * fig_width / (n_cols + pars['wspace'] * (n_cols - 1))
    cell_height = (pars['top'] - pars['bottom']) * fig_height / (n_rows + pars['hspace'] * (n_rows - 1))

    # Margins from the figure's edges, and the gaps between cells
    return {
        'left': pars['left'] * fig_width,
        'right': (1.0 - pars['right']) * fig_width,
        'bottom': pars['bottom'] * fig_height,
        'top': (1.0 - pars['top']) * fig_height,
        'gap_width': pars['wspace'] * cell_width,
        'gap_height': pars['hspace'] * cell_height,
    }
