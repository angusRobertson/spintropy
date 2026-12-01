"""
Creates a tickless boxed frame around the current axes
using ordinary line objects that live in the same data space
as the plot. This is needed for spectrograms because the de-
fault axes box is drawn by the spines, in axes coordinates
rather than in the data space of the plot. Syntax:

    kbox(ax=None)

Parameters:

    ax - optional matplotlib axes object; defaults to
         the current axes (plt.gca())

Outputs:

    creates or updates a tickless axis box
    in the current axes

Translated from kbox.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kbox.m

"""

from __future__ import annotations

import functools

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backend_bases import FigureCanvasBase
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3D, line_2d_to_3d

# Tag carried by every graphics object this function creates
_KBOX_TAG = 'SpinachKBox'

# Axes attribute holding the state of the box
_KBOX_APPDATA = '_spinach_kbox'


def kbox(ax: Axes | None = None) -> None:
    """Creates or updates a tickless axis box in the current axes."""

    # Get the current axis object
    if ax is None:
        ax = plt.gca()

    # Remove any previous Spinach box overlay
    state: dict = {}
    if hasattr(ax, _KBOX_APPDATA):
        # BUG: 4134776eed71c40b3e5696
        state = getattr(ax, _KBOX_APPDATA)
        delattr(ax, _KBOX_APPDATA)
        if 'listeners' in state:
            for listener in state['listeners']:
                listener()
        if 'box_line' in state and _ishandle(state['box_line']):
            state['box_line'].remove()
        if 'box_axes' in state and _ishandle(state['box_axes']):
            state['box_axes'].remove()

    # Delete orphaned overlay axes from the rejected implementation
    for orphan in _parent_axes(ax):
        if orphan.get_gid() == _KBOX_TAG:
            orphan.remove()

    # Create the box line in the plot axes
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_axisbelow(False)
    box_line = Line2D(
        [np.nan],
        [np.nan],
        color=_axis_colour(ax),
        linewidth=_axis_line_width(ax),
        clip_on=False,
        label='_nolegend_',
    )
    box_line.set_gid(_KBOX_TAG)

    # Exclude the box line from autoscaling
    # DIV: 78e668eb370ca7717bb766
    state['box_line'] = ax.add_artist(box_line)

    # Update only on data-space changes, not on camera motion
    # GAP: 08e3eb176d414350b7c108
    props = ['xlim_changed', 'ylim_changed', 'zlim_changed', 'LineWidth', 'XColor', 'Children']
    updater = functools.partial(_local_update, ax)
    state['listeners'] = []
    for prop in props:
        if _is_observable(ax, prop):
            cid = ax.callbacks.connect(prop, updater)
            state['listeners'].append(functools.partial(ax.callbacks.disconnect, cid))

    # Update whenever the parent figure is redrawn
    canvas = _parent_canvas(ax)
    draw_cid = canvas.mpl_connect('draw_event', updater)
    state['listeners'].append(functools.partial(canvas.mpl_disconnect, draw_cid))
    state['busy'] = False
    setattr(ax, _KBOX_APPDATA, state)

    # Draw the box
    _local_update(ax)


def _local_update(ax: Axes, *_ignored: object) -> None:
    """Rebuilds the box line strip from the current axis limits."""

    # Ignore inactive or recursive updates
    if not _ishandle(ax) or not hasattr(ax, _KBOX_APPDATA):
        return
    state = getattr(ax, _KBOX_APPDATA)
    if state['busy']:
        return
    state['busy'] = True
    setattr(ax, _KBOX_APPDATA, state)

    # Build the box line strip
    xl = ax.get_xlim()
    yl = ax.get_ylim()
    zl = _axis_zlim(ax)
    axis_colour = _axis_colour(ax)
    line_width = _axis_line_width(ax)

    # Skip the rebuild when nothing the box depends on has changed
    # DIV: adef83fd207beacebf1987
    signature = np.array(
        [
            float(len(ax.get_children())),
            xl[0],
            xl[1],
            yl[0],
            yl[1],
            np.nan if zl is None else zl[0],
            np.nan if zl is None else zl[1],
            line_width,
            *axis_colour,
        ]
    )
    if 'signature' in state and np.array_equal(signature, state['signature'], equal_nan=True):
        state['busy'] = False
        setattr(ax, _KBOX_APPDATA, state)
        return
    state['signature'] = signature

    # Trace the twelve edges of the box in three dimensions, or the four of the plot box in two
    is3d = (zl is not None) and (
        abs(_axis_elevation(ax) - 90.0) > np.sqrt(np.finfo(float).eps)
        or any(_has_zdata(kid) for kid in ax.get_children())
    )
    x: list[float] = []
    y: list[float] = []
    z: list[float] = []
    if is3d:
        for q in yl:
            for r in zl:
                x, y, z = _local_seg(x, y, z, [xl[0], q, r], [xl[1], q, r])
        for q in xl:
            for r in zl:
                x, y, z = _local_seg(x, y, z, [q, yl[0], r], [q, yl[1], r])
        for q in xl:
            for r in yl:
                x, y, z = _local_seg(x, y, z, [q, r, zl[0]], [q, r, zl[1]])
    else:
        x, y, z = _local_seg(x, y, z, [xl[0], yl[0], 0.0], [xl[1], yl[0], 0.0])
        x, y, z = _local_seg(x, y, z, [xl[1], yl[0], 0.0], [xl[1], yl[1], 0.0])
        x, y, z = _local_seg(x, y, z, [xl[1], yl[1], 0.0], [xl[0], yl[1], 0.0])
        x, y, z = _local_seg(x, y, z, [xl[0], yl[1], 0.0], [xl[0], yl[0], 0.0])

    # Write the strip and the current axis styling into the box line
    _set_box_data(state['box_line'], x, y, z, is3d)
    state['box_line'].set_color(axis_colour)
    state['box_line'].set_linewidth(line_width)

    # Keep the box above grid and data objects
    # DIV: b7a0314e37ee836489b903
    zorders = [kid.get_zorder() for kid in ax.get_children() if kid is not state['box_line']]
    state['box_line'].set_zorder(max(zorders) + 1.0 if zorders else 1.0)
    state['busy'] = False
    setattr(ax, _KBOX_APPDATA, state)


def _local_seg(
    x: list[float], y: list[float], z: list[float], a: list[float], b: list[float]
) -> tuple[list[float], list[float], list[float]]:
    """Appends one NaN-separated segment to the box line strip."""

    # Add one segment
    return (
        x + [a[0], b[0], np.nan],
        y + [a[1], b[1], np.nan],
        z + [a[2], b[2], np.nan],
    )


def _set_box_data(box_line: Line2D, x: list[float], y: list[float], z: list[float], is3d: bool) -> None:
    """Writes the segment strip into the box line, with or without z data."""

    # A line only acquires a third dimension when the box needs one
    # GAP: cf1ba3006f8c80da8d2dd1
    if is3d and not isinstance(box_line, Line3D):
        line_2d_to_3d(box_line, zs=0.0, zdir='z')

    # Three-dimensional lines carry the z coordinates of every vertex
    if isinstance(box_line, Line3D):
        box_line.set_data_3d(np.asarray(x), np.asarray(y), np.asarray(z))
    else:
        box_line.set_data(np.asarray(x), np.asarray(y))


def _ishandle(obj: object) -> bool:
    """True for a graphics object that is still attached to a figure."""

    # A removed artist has its parent figure reference cleared
    return isinstance(obj, Artist) and obj.get_figure(root=False) is not None


def _parent_axes(ax: Axes) -> list[Axes]:
    """All axes belonging to the figure or subfigure that owns this axes."""

    # An axes detached from its parent has no siblings
    parent = ax.get_figure(root=False)
    return [] if parent is None else list(parent.axes)


def _parent_canvas(ax: Axes) -> FigureCanvasBase:
    """Canvas of the figure or subfigure that owns this axes."""

    # Subfigures forward the canvas of the figure at the root
    parent = ax.get_figure(root=False)
    if parent is None:
        raise ValueError('ax must belong to a figure.')
    return parent.canvas


def _is_observable(ax: Axes, prop: str) -> bool:
    """True if the axes broadcasts a change notification for this property."""

    # An unrestricted callback registry accepts every signal name
    signals = getattr(ax.callbacks, '_signals', None)
    return signals is None or prop in signals


def _axis_colour(ax: Axes) -> tuple[float, float, float, float]:
    """RGBA colour of the x axis line."""

    # Three-dimensional axes draw their own rulers, two-dimensional ones use spines
    axis_line = getattr(ax.xaxis, 'line', None)
    if axis_line is not None:
        return to_rgba(axis_line.get_color())
    return to_rgba(ax.spines['bottom'].get_edgecolor())


def _axis_line_width(ax: Axes) -> float:
    """Width of the x axis line."""

    # Three-dimensional axes draw their own rulers, two-dimensional ones use spines
    axis_line = getattr(ax.xaxis, 'line', None)
    if axis_line is not None:
        return float(axis_line.get_linewidth())
    return float(ax.spines['bottom'].get_linewidth())


def _axis_zlim(ax: Axes) -> tuple[float, float] | None:
    """Z axis limits, or None for an axes that has no third dimension."""

    # Only three-dimensional axes carry a z axis at all
    get_zlim = getattr(ax, 'get_zlim', None)
    if get_zlim is None:
        return None
    lower, upper = get_zlim()
    return (float(lower), float(upper))


def _axis_elevation(ax: Axes) -> float:
    """Camera elevation in degrees."""

    # A two-dimensional axes is viewed from straight above
    return float(getattr(ax, 'elev', 90.0))


def _has_zdata(artist: Artist) -> bool:
    """True if the artist carries a non-empty set of z coordinates."""

    # Three-dimensional lines expose their vertices as a triple of arrays
    get_data_3d = getattr(artist, 'get_data_3d', None)
    if get_data_3d is not None:
        return bool(np.asarray(get_data_3d()[2]).size > 0)

    # Three-dimensional collections keep their vertices as offsets
    offsets_3d = getattr(artist, '_offsets3d', None)
    if offsets_3d is not None:
        return bool(np.asarray(offsets_3d[2]).size > 0)
    return False
