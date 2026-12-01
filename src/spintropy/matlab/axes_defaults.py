"""
Gives an axes the default styles of a MATLAB axes. Syntax:

    axes_defaults(ax)

Parameters:

    ax  - a matplotlib Axes object, two- or three-dimensional

Outputs:

    the axes is changed in place, and nothing is returned

What the axes is given, each only where the caller has chosen nothing:

    lines     - every line its plot, plot3D, step, loglog, semilogx,
                semilogy, axhline, axvline, axline, hlines, vlines,
                stairs, errorbar, contour and plot_wireframe draw is
                0.5 pt wide, the caps of an error bar 6 pt long and as
                wide as its lines, as MATLAB R2025b draws its plot,
                xline, yline, stairs, errorbar, contour and mesh lines;
                a width or a cap size the caller passes, or a width it
                sets later, is kept

    markers   - a plot marker other than '.' and ',' is hollow, its
                edge in the line's colour and as wide as the line, as
                MATLAB's markers are unless their face is set; a face
                or an edge width the caller passes, or sets later, is
                kept

    exponents - a linear axis writes a common power of ten, x10^n, at
                matplotlib's place for it and at the size of the axis'
                tick labels, chosen from the axis limits as MATLAB
                chooses it, and no additive offset; the tick values keep
                matplotlib's decimals, and a formatter the caller sets,
                or settings the caller makes on this one, are kept

    ticks     - on a two-dimensional axes, a linear axis takes fewer of
                matplotlib's ticks only where its neighbouring tick
                labels would otherwise come closer than MATLAB's, the
                tex labels' at most sizes and the LaTeX labels' at the
                k-helpers' 12 pt, and keeps matplotlib's ticks wherever
                they clear; a locator the caller sets is kept; the tick
                marks point into the box, the major ones a hundredth of
                the axes' longer side long, and are repeated on the top
                and right edges wherever those edges are drawn, unless
                the caller chose otherwise; a colour bar's tick marks
                point inward too

    text      - tick labels at MATLAB's axes font size, which is 10 pt,
                or less on a subplot whose grid cell is small, axis
                labels at 1.1 times the tick labels of their axis, and
                a bold title at 1.1 times the tick labels of the x axis,
                however the title and the labels are set; a size or a
                weight the caller sets is kept

Calling it again on the same axes brings the font sizes it set up to
date with the axes' grid cell and the figure's size, and gives the axes
the exponents and the ticks again where matplotlib has reset them, as a
change of scale and cla() do.

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://www.mathworks.com/help/matlab/ref/matlab.graphics.chart.primitive.line-properties.html
https://www.mathworks.com/help/matlab/ref/matlab.graphics.axis.decorator.numericruler-properties.html

"""

from __future__ import annotations

import copy
import functools
import math
from typing import Any, Callable

import matplotlib as mpl
import numpy as np
from matplotlib import cbook
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import StepPatch
from matplotlib.textpath import TextToPath
from matplotlib.ticker import AutoLocator, ScalarFormatter

from spintropy.kernel.plotting.scale_figure import _MATLAB_FIGURE_INCHES

# The width of every line MATLAB R2025b draws, in points
# DIV: 2dc614a8e992ba8912ebe1
_LINE_WIDTH = 0.5

# The length of the caps MATLAB R2025b draws on an error bar, in points
# DIV: 45dba5480fca48e58b4725
_CAP_LENGTH = 6.0

# The axes font size of MATLAB R2025b, and the multipliers of its axis labels and its title
# DIV: 2dfff949fa91ca3bce96af
_FONT_SIZE = 10.0
_LABEL_FONT_SIZE_MULTIPLIER = 1.1
_TITLE_FONT_SIZE_MULTIPLIER = 1.1

# The font size of a subplot by the smaller share its grid cell takes of the default figure, largest first
# DIV: cbc45f9b6391b8fbd3b475
# fmt: off
_SHRUNK_FONT_SIZES = ((0.65, 10.0), (0.53, 9.5), (0.415, 9.0), (0.31, 8.5), (0.0, 8.0))
# fmt: on

# The default figure, in inches, against which a grid cell's share is taken: kfigure's, MATLAB's default figure
_DEFAULT_FIGURE_INCHES = _MATLAB_FIGURE_INCHES

# The powers of ten past which MATLAB writes a common exponent, as the exponent itself
# DIV: 1c35a5852238024b740833
_SMALLEST_PLAIN_EXPONENT = -2
_LARGEST_PLAIN_EXPONENT = 3

# The gap, in points, that neighbouring tick labels must keep between their boxes: MATLAB's tex tick labels', and its
# LaTeX tick labels' at the size the k-helpers give them, at which MATLAB writes its tick labels in LaTeX
# DIV: d7760e1d36d914266347f7
_LABEL_CLEARANCE = 0.73
_LATEX_LABEL_CLEARANCE = 2.73
_LATEX_TICK_LABEL_SIZE = 12.0

# The direction MATLAB R2025b points the tick marks of a two-dimensional axes and of a colour bar
# DIV: 1e831d4f695b161e9fb8ab
_TICK_DIRECTION = 'in'

# The length of a two-dimensional axes' major tick marks, as a share of the axes' longer side
# DIV: 1e831d4f695b161e9fb8ab
_TICK_LENGTH_SHARE = 0.01

# The edge of each axis opposite its tick labels, on which MATLAB repeats the tick marks of a boxed axes
# DIV: 5f8384c80aa06d24cfd083
_MIRROR_EDGES = {'x': 'top', 'y': 'right'}

# Share of a span within which two values are the same value
_SAME_VALUE = 1e-9

# Markers drawn as points, which stay filled
_POINT_MARKERS = ('.', ',')

# The label of the axes that matplotlib makes for a colour bar
_COLOURBAR_LABEL = '<colorbar>'

# The attribute that holds the font sizes this function set on an axes
_TEXT_STATE = '_spintropy_axes_defaults_text'

# Lays text out in points, as matplotlib does without hinting, whatever the figure's dpi
_TEXT_MEASURE = TextToPath()


def axes_defaults(ax: Axes) -> None:
    """Gives an axes MATLAB's default line, marker, exponent, tick and text styles."""

    # Check consistency
    _grumble(ax)

    # A colour bar's axes takes MATLAB's exponents on its own formatter, fewer ticks where their labels would overlap
    # and MATLAB's tick marks, and keeps its text
    # DIV: a3c5c5f07514d0950f21fb
    colourbar = getattr(ax, '_colorbar', None)
    if colourbar is not None:
        _colourbar_exponents(colourbar)
        _colourbar_clearing_locator(colourbar)
        _colourbar_tick_marks(ax, colourbar)
        return
    if ax.get_label() == _COLOURBAR_LABEL:
        return

    # The drawing calls take MATLAB's widths and markers, and cla() gives the axes these defaults again
    _wrap_drawing_calls(ax)

    # Each linear axis writes MATLAB's exponent, and a two-dimensional one thins ticks whose labels overlap
    for axis in _axes_axes(ax):
        _use_matlab_exponents(axis)
        if ax.name == 'rectilinear':
            _use_clearing_locator(axis)

    # A two-dimensional axes takes MATLAB's tick marks: inward, and on every edge its box draws
    if ax.name == 'rectilinear':
        _tick_marks(ax)

    # The texts take MATLAB's sizes and weight
    _text_defaults(ax)


def _axes_axes(ax: Axes) -> list[Any]:
    """The x and y axes of an axes, and its z axis in three dimensions."""

    # Every axis the axes has by name
    return [getattr(ax, f'{name}axis') for name in ('x', 'y', 'z') if hasattr(ax, f'{name}axis')]


def _wrap_drawing_calls(ax: Axes) -> None:
    """Replaces the axes' drawing calls with ones that pass MATLAB's defaults where the caller passes none."""

    # Lines, and lines with markers
    for name in ('plot', 'plot3D'):
        _wrap(ax, name, _with_line_defaults)

    # Reference lines
    for name in ('axhline', 'axvline', 'axline'):
        _wrap(ax, name, functools.partial(_with_width, Line2D, 'linewidth'))

    # Line collections and step patches
    for name in ('hlines', 'vlines', 'plot_wireframe'):
        _wrap(ax, name, functools.partial(_with_width, LineCollection, 'linewidth'))
    _wrap(ax, 'stairs', functools.partial(_with_width, StepPatch, 'linewidth'))

    # Error bars and contour lines
    _wrap(ax, 'errorbar', _with_errorbar_defaults)
    _wrap(ax, 'contour', _with_contour_width)

    # A cleared axes takes these defaults again
    for name in ('cla', 'clear'):
        _wrap(ax, name, functools.partial(_then_defaults, ax))


def _wrap(ax: Axes, name: str, with_defaults: Callable[..., Any]) -> None:
    """Puts a wrapper of one of the axes' methods on the axes, once."""

    # An axes whose class has no such method, or whose method is wrapped already, is left as it is
    if (getattr(type(ax), name, None) is None) or isinstance(vars(ax).get(name), _WithDefaults):
        return
    setattr(ax, name, _WithDefaults(ax, name, with_defaults))


class _WithDefaults:
    """One of an axes' methods, called through MATLAB's defaults; it holds the method's name, so it pickles."""

    def __init__(self, ax: Axes, name: str, with_defaults: Callable[..., Any]) -> None:
        # The axes, the name of its class' method, and what passes the defaults to it
        self._ax = ax
        self._name = name
        self._with_defaults = with_defaults
        functools.update_wrapper(self, getattr(type(ax), name))

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        # The class' own method, bound to the axes, called through the defaults
        method = getattr(type(self._ax), self._name).__get__(self._ax)
        return self._with_defaults(method, args, kwargs)


def _with_line_defaults(method: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
    """Calls a plot method with MATLAB's line width, and makes the markers of its lines MATLAB's."""

    # The style the caller passed, under matplotlib's own names
    style = cbook.normalize_kwargs(kwargs, Line2D)

    # The line width, where the caller passes none
    if 'linewidth' not in style:
        kwargs = {**kwargs, 'linewidth': _LINE_WIDTH}

    # The lines as matplotlib draws them, with MATLAB's markers
    lines = method(*args, **kwargs)
    for line in lines if isinstance(lines, list) else []:
        if isinstance(line, Line2D):
            _matlab_marker(line, style)
    return lines


def _with_width(artist_class: type, key: str, method: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
    """Calls a drawing method with MATLAB's line width where the caller passes none."""

    # The width, under matplotlib's own name for it, unless the caller passed one under any of its names
    style = cbook.normalize_kwargs(kwargs, artist_class)
    if key not in style:
        kwargs = {**kwargs, key: _LINE_WIDTH}
    return method(*args, **kwargs)


def _with_errorbar_defaults(method: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
    """Calls errorbar with MATLAB's line width for its line, its error bars and its caps, and MATLAB's markers."""

    # The style the caller passed, under matplotlib's own names
    style = cbook.normalize_kwargs(kwargs, Line2D)
    kwargs = dict(kwargs)

    # The data line and the error bars, which take the data line's width unless elinewidth is given
    if 'linewidth' not in style:
        kwargs['linewidth'] = _LINE_WIDTH
    line_width = style.get('linewidth', _LINE_WIDTH)

    # The caps as wide as the error bars, unless the caller passed a width for them
    if (kwargs.get('capthick') is None) and ('markeredgewidth' not in style):
        bar_width = kwargs.get('elinewidth')
        kwargs['capthick'] = line_width if bar_width is None else bar_width

    # The caps MATLAB's length, unless the caller passed one; matplotlib's capsize is half a cap's length
    # DIV: 45dba5480fca48e58b4725
    if kwargs.get('capsize') is None:
        kwargs['capsize'] = _CAP_LENGTH / 2.0

    # The error bars as matplotlib draws them, the data line's markers MATLAB's
    container = method(*args, **kwargs)
    data_line = container.lines[0] if hasattr(container, 'lines') else None
    if isinstance(data_line, Line2D):
        _matlab_marker(data_line, style)
    return container


def _with_contour_width(method: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
    """Calls contour with MATLAB's line width where the caller passes none."""

    # The width, unless the caller passed one under any of its names
    if not any(key in kwargs for key in ('linewidths', 'linewidth', 'lw')):
        kwargs = {**kwargs, 'linewidths': _LINE_WIDTH}
    return method(*args, **kwargs)


def _then_defaults(ax: Axes, method: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
    """Clears the axes, then gives it these defaults again, as a MATLAB axes has its defaults after cla."""

    # The axes as matplotlib clears it, which resets its scales, its texts and its title
    result = method(*args, **kwargs)

    # The font sizes start again from MATLAB's defaults
    if _TEXT_STATE in vars(ax):
        delattr(ax, _TEXT_STATE)
    axes_defaults(ax)
    return result


def _matlab_marker(line: Line2D, style: dict[str, Any]) -> None:
    """Makes a line's marker hollow and its edge as wide as the line, where the caller set neither."""

    # A line with no marker, or a point marker, keeps matplotlib's
    marker = line.get_marker()
    if (marker in (None, 'None', 'none', '', ' ')) or (marker in _POINT_MARKERS):
        return

    # A filled marker shows its face only where the caller gave one
    # DIV: 1b73e972d7c210ee4ca2a4
    if ('markerfacecolor' not in style) and ('fillstyle' not in style) and MarkerStyle(marker).is_filled():
        line.set_markerfacecolor('none')

    # The edge as wide as the line, as MATLAB draws a marker's edge with the line's width
    if 'markeredgewidth' not in style:
        line.set_markeredgewidth(line.get_linewidth())


def _matlab_exponent(low: float, high: float) -> int:
    """The power of ten MATLAB factors out of the tick labels of a linear axis with these limits, or 0."""

    # Limits of no extent or of no finite value carry no exponent
    # DIV: 1c35a5852238024b740833
    low, high = sorted((float(low), float(high)))
    largest = max(abs(low), abs(high))
    if (not math.isfinite(largest)) or (largest == 0.0):
        return 0

    # The power of ten of the larger end, and its mantissa
    exponent = math.floor(math.log10(largest))
    mantissa = largest / 10.0**exponent
    if mantissa >= 10.0 * (1.0 - _SAME_VALUE):
        exponent, mantissa = exponent + 1, mantissa / 10.0
    elif mantissa < 1.0 - _SAME_VALUE:
        exponent, mantissa = exponent - 1, mantissa * 10.0

    # The smaller end as a share of the larger
    share = min(abs(low), abs(high)) / largest

    # MATLAB takes one power less where the limits' mantissas are small, as measured: across zero up to a
    # mantissa of 2.1, while the smaller end is at most half the larger, or under half from a mantissa of 2
    if low < 0.0 < high:
        widest_share = 0.5 + _SAME_VALUE if mantissa < 2.0 - _SAME_VALUE else 0.5 - _SAME_VALUE
        lower = (mantissa < 2.1) and (share <= widest_share)

    # From an end at zero only on a large scale, below a mantissa of 2
    elif share == 0.0:
        lower = (exponent > 0) and (mantissa < 2.0 - _SAME_VALUE)

    # Both ends of one sign: where the ends' mean is below the larger end's power of ten
    else:
        lower = mantissa * (1.0 + share) < 2.0 - _SAME_VALUE
    if lower:
        exponent -= 1

    # Powers near zero are written out in full
    if _SMALLEST_PLAIN_EXPONENT <= exponent <= _LARGEST_PLAIN_EXPONENT:
        return 0
    return exponent


class _MatlabExponentFormatter(ScalarFormatter):
    """matplotlib's scalar formatter, with MATLAB's common exponent and no additive offset."""

    def __init__(self) -> None:
        # matplotlib's formatter with no offset and plain tick labels, and no settings of a caller's yet
        self._callers_settings = False
        super().__init__(useOffset=False, useMathText=False)
        self._callers_settings = False

        # Limits that stand in for the axis' own while a locator weighs ticks it has not drawn
        self.limits_override: tuple[float, float] | None = None

    def set_useOffset(self, val: Any) -> None:
        # A caller's setting, which ends MATLAB's choice of exponent
        self._callers_settings = True
        super().set_useOffset(val)

    def set_scientific(self, b: bool) -> None:
        # A caller's setting, which ends MATLAB's choice of exponent
        self._callers_settings = True
        super().set_scientific(b)

    def set_powerlimits(self, lims: Any) -> None:
        # A caller's setting, which ends MATLAB's choice of exponent
        self._callers_settings = True
        super().set_powerlimits(lims)

    def set_useMathText(self, val: Any) -> None:
        # A caller's setting, which ends MATLAB's choice of exponent
        self._callers_settings = True
        super().set_useMathText(val)

    def set_locs(self, locs: Any) -> None:
        # MATLAB's exponent for the axis' limits, unless a caller has set the formatter up
        if not self._callers_settings:
            limits = self.limits_override
            if limits is None:
                limits = tuple(self.axis.get_view_interval()) if self.axis is not None else (0.0, 0.0)
            exponent = _matlab_exponent(*limits)
            ScalarFormatter.set_scientific(self, exponent != 0)
            if exponent != 0:
                ScalarFormatter.set_powerlimits(self, (exponent, exponent))

        # The tick labels as matplotlib formats them under that exponent
        super().set_locs(locs)

    def get_offset(self) -> str:
        # A formatter a caller has set up, or an additive offset, is written as matplotlib writes it
        if self._callers_settings or (not len(_formatter_state(self, 'locs'))) or self.offset:
            return super().get_offset()

        # The common exponent, as MATLAB writes it, in mathtext
        # DIV: 3a98f46873df54b03089fc
        exponent = _formatter_state(self, 'orderOfMagnitude')
        if exponent == 0:
            return ''
        return self.fix_minus(r'$\times\mathdefault{10^{%d}}$' % exponent)


def _formatter_state(formatter: Any, name: str) -> Any:
    """A scalar formatter's tick locations or order of magnitude, under the name its matplotlib gives them."""

    # matplotlib 3.11 holds them under a private name and deprecates the public one, which earlier versions hold
    # DIV: 3a98f46873df54b03089fc
    private_name = f'_{name}'
    if hasattr(formatter, private_name):
        return getattr(formatter, private_name)
    return getattr(formatter, name)


def _is_matplotlibs_default(formatter: Any) -> bool:
    """Whether a formatter is a scalar formatter as a linear scale makes it, with nothing set on it since."""

    # A scalar formatter of matplotlib's own class, its settings those of a new one
    if type(formatter) is not ScalarFormatter:
        return False
    fresh = ScalarFormatter()
    settings = (
        '_useOffset',
        '_offset_threshold',
        '_useMathText',
        '_scientific',
        '_powerlimits',
        '_useLocale',
    )
    return all(getattr(formatter, name) == getattr(fresh, name) for name in settings)


def _use_matlab_exponents(axis: Any) -> None:
    """Gives a linear axis MATLAB's exponents, where its formatter is still matplotlib's default."""

    # Only the formatter a linear scale made, and that nobody has set up since, is replaced
    if (axis.get_scale() != 'linear') or (not axis.isDefault_majfmt):
        return
    if not _is_matplotlibs_default(axis.get_major_formatter()):
        return

    # MATLAB's exponents, the formatter still counting as the scale's default
    axis.set_major_formatter(_MatlabExponentFormatter())
    axis.isDefault_majfmt = True


def _colourbar_exponents(colourbar: Any) -> None:
    """Gives a colour bar's long axis MATLAB's exponents, where its formatter is still matplotlib's default."""

    # A colour bar whose formatter is the one its linear scale made takes MATLAB's exponents
    if colourbar.long_axis.get_scale() != 'linear':
        return
    if _is_matplotlibs_default(colourbar.formatter):
        colourbar.formatter = _MatlabExponentFormatter()


class _ClearingLocator(AutoLocator):
    """matplotlib's automatic locator, which takes fewer ticks only where their labels would overlap."""

    def tick_values(self, vmin: float, vmax: float) -> Any:
        # The ticks matplotlib takes, kept wherever their labels clear
        ticks = super().tick_values(vmin, vmax)
        if not _labels_overlap(self.axis, ticks, vmin, vmax):
            return ticks

        # Fewer bins, one at a time, on matplotlib's steps, until the labels clear or one bin is left
        # DIV: d7760e1d36d914266347f7
        bins = int(np.clip(self.axis.get_tick_space(), max(1, getattr(self, '_min_n_ticks') - 1), 9))
        try:
            for fewer in range(bins - 1, 0, -1):
                self.set_params(nbins=fewer)
                ticks = super().tick_values(vmin, vmax)
                if not _labels_overlap(self.axis, ticks, vmin, vmax):
                    break
        finally:
            self.set_params(nbins='auto')
        return ticks


def _use_clearing_locator(axis: Any) -> None:
    """Gives a linear axis the clearing locator, where its locator is still matplotlib's default."""

    # Only the locator a linear scale made is replaced, and the replacement still counts as the default
    if (axis.get_scale() != 'linear') or (not axis.isDefault_majloc):
        return
    if type(axis.get_major_locator()) is not AutoLocator:
        return
    axis.set_major_locator(_ClearingLocator())
    axis.isDefault_majloc = True


def _colourbar_clearing_locator(colourbar: Any) -> None:
    """Gives a linear colour bar's long axis the clearing locator, where its locator is still matplotlib's default."""

    # Only the automatic locator a linear colour bar takes from its scale is replaced
    # DIV: 465a2f794f084f2cf21f01
    if colourbar.long_axis.get_scale() != 'linear':
        return
    if type(colourbar.locator) is AutoLocator:
        colourbar.locator = _ClearingLocator()


def _labels_overlap(axis: Any, ticks: Any, vmin: float, vmax: float) -> bool:
    """Whether the labels of these ticks, over limits vmin to vmax, would overlap their neighbours."""

    # An axis with no axes, rotated labels or limits of no extent is not measured
    ax = getattr(axis, 'axes', None)
    low, high = sorted((float(vmin), float(vmax)))
    if (ax is None) or (high <= low) or (ax.get_figure(root=True) is None):
        return False
    tick_params = axis.get_tick_params(which='major')
    if not math.isclose(float(tick_params.get('labelrotation', 0.0)) % 180.0, 0.0, abs_tol=1e-9):
        return False

    # The ticks within the limits, and their labels as the axis' formatter would write them there
    tolerance = _SAME_VALUE * (high - low)
    locs = np.asarray([tick for tick in ticks if low - tolerance <= tick <= high + tolerance], dtype=float)
    if locs.size < 2:
        return False
    labels = _labels_at(axis, locs, (low, high))

    # The axis' length in points, and where each tick falls along it
    figure = ax.get_figure(root=True)
    along_x = axis.axis_name == 'x'
    length = (ax.bbox.width if along_x else ax.bbox.height) * 72.0 / float(figure.dpi)
    places = (locs - low) / (high - low) * length

    # Each label's extent along the axis in points, at the tick labels' font size, whatever the figure's dpi
    size = tick_params.get('labelsize', mpl.rcParams['xtick.labelsize' if along_x else 'ytick.labelsize'])
    font = FontProperties(size=size)
    extents = [_text_extent(label, font, along_x) for label in labels]

    # Neighbouring labels that are written, closer than the clearance at their size
    clearance = _label_clearance(font.get_size_in_points())
    shown = [(place, extent) for place, extent, label in zip(places, extents, labels) if label]
    for (place, extent), (next_place, next_extent) in zip(shown, shown[1:]):
        if (next_place - next_extent / 2.0) - (place + extent / 2.0) < clearance:
            return True
    return False


def _label_clearance(size_points: float) -> float:
    """The gap, in points, that neighbouring tick labels of this size must keep between their boxes."""

    # MATLAB's LaTeX standard at the k-helpers' size, and its tex standard at any other
    # DIV: d7760e1d36d914266347f7
    if math.isclose(float(size_points), _LATEX_TICK_LABEL_SIZE, rel_tol=1e-6):
        return _LATEX_LABEL_CLEARANCE
    return _LABEL_CLEARANCE


def _labels_at(axis: Any, locs: np.ndarray, limits: tuple[float, float]) -> list[str]:
    """The labels the axis' formatter writes for these ticks over these limits, leaving the formatter as it was."""

    # A copy of the formatter writes them, told the limits where it can be
    formatter = copy.copy(axis.get_major_formatter())
    if isinstance(formatter, _MatlabExponentFormatter):
        formatter.limits_override = limits
    return [str(label) for label in formatter.format_ticks(list(locs))]


@functools.lru_cache(maxsize=4096)
def _measured(text: str, size_points: float, family: tuple[str, ...], math_text: bool) -> tuple[float, float]:
    """The width and the height of a text, in points, its width that of its glyphs' advances."""

    # The text as matplotlib lays it out, unhinted, from the first glyph's origin to the last glyph's advance
    # DIV: d7760e1d36d914266347f7
    font = FontProperties(size=size_points, family=list(family))
    width, height, _ = _TEXT_MEASURE.get_text_width_height_descent(text, font, math_text)
    return float(width), float(height)


def _text_extent(text: str, font: FontProperties, along_x: bool) -> float:
    """How far a tick label reaches along its axis, in points."""

    # Its width on an x axis and its height on a y axis
    width, height = _measured(text, font.get_size_in_points(), tuple(font.get_family()), cbook.is_math_text(text))
    return width if along_x else height


def _tick_marks(ax: Axes) -> None:
    """Points a 2-D axes' tick marks inward, sizes them, and repeats them on the top and right edges it draws."""

    # The choices this function made before, kept with the axes' text sizes
    state: dict[Any, Any] = vars(ax).setdefault(_TEXT_STATE, {})
    framed = ax.get_frame_on() and ax.axison

    # The major tick marks' length, a share of the axes' longer side in points
    # DIV: 1e831d4f695b161e9fb8ab
    width, height = ax.get_position().size * ax.get_figure(root=True).get_size_inches() * 72.0
    length = _TICK_LENGTH_SHARE * float(max(width, height))
    for axis in (ax.xaxis, ax.yaxis):
        name = axis.axis_name
        params = axis.get_tick_params(which='major')
        _keep_chosen(
            state,
            ('length', name),
            params.get('length', mpl.rcParams[f'{name}tick.major.size']),
            length,
            functools.partial(_set_tick_length, axis),
        )

        # The tick marks point into the box, unless the caller pointed them
        # DIV: 1e831d4f695b161e9fb8ab
        _keep_chosen(
            state,
            ('direction', name),
            params.get('direction', mpl.rcParams[f'{name}tick.direction']),
            _TICK_DIRECTION,
            functools.partial(_set_tick_direction, axis),
        )

        # The tick marks are repeated on the opposite edge wherever that edge is drawn, unless the caller chose
        # DIV: 5f8384c80aa06d24cfd083
        edge = _MIRROR_EDGES[name]
        _keep_chosen(
            state,
            ('mirror', name),
            bool(params.get(edge, mpl.rcParams[f'{name}tick.{edge}'])),
            bool(framed and ax.spines[edge].get_visible()),
            functools.partial(_set_mirror_ticks, axis, edge),
        )


def _colourbar_tick_marks(ax: Axes, colourbar: Any) -> None:
    """Points a colour bar's tick marks inward, unless the caller pointed them."""

    # The choice this function made before, kept on the colour bar's axes
    # DIV: 1e831d4f695b161e9fb8ab
    state: dict[Any, Any] = vars(ax).setdefault(_TEXT_STATE, {})
    long_axis = colourbar.long_axis
    name = long_axis.axis_name
    _keep_chosen(
        state,
        ('direction', name),
        long_axis.get_tick_params(which='major').get('direction', mpl.rcParams[f'{name}tick.direction']),
        _TICK_DIRECTION,
        functools.partial(_set_tick_direction, long_axis),
    )


def _set_tick_direction(axis: Any, direction: str) -> None:
    """Points an axis' major and minor tick marks."""

    # Both kinds of tick mark
    axis.set_tick_params(which='both', direction=direction)


def _set_tick_length(axis: Any, length: float) -> None:
    """Sets the length of an axis' major tick marks, in points."""

    # The major tick marks only
    axis.set_tick_params(which='major', length=length)


def _set_mirror_ticks(axis: Any, edge: str, shown: bool) -> None:
    """Shows or hides an axis' major and minor tick marks on the edge opposite its tick labels."""

    # Both kinds of tick mark, and no labels with them
    axis.set_tick_params(which='both', **{edge: shown})


def _keep_chosen(state: dict[Any, Any], key: Any, current: Any, wanted: Any, setter: Callable[[Any], Any]) -> None:
    """Sets a choice where it is still the one this function made, and leaves it to the caller otherwise."""

    # A choice of the caller's stays the caller's
    if key in state:
        last = state[key]
        if (last is None) or (current != last):
            state[key] = None
            return

    # This function's choice, and a note of it
    setter(wanted)
    state[key] = wanted


def _auto_font_size(ax: Axes) -> float:
    """MATLAB's automatic font size of an axes: 10 pt, or less on a subplot whose grid cell is small."""

    # An axes on no grid keeps the default size
    # DIV: cbc45f9b6391b8fbd3b475
    spec = ax.get_subplotspec()
    if spec is None:
        return _FONT_SIZE

    # The smaller share of the default figure that the axes' cell of its grid takes
    top = spec.get_topmost_subplotspec()
    n_rows, n_cols = top.get_gridspec().get_geometry()
    width, height = ax.get_figure(root=True).get_size_inches()
    share = min(
        len(top.colspan) / n_cols * width / _DEFAULT_FIGURE_INCHES[0],
        len(top.rowspan) / n_rows * height / _DEFAULT_FIGURE_INCHES[1],
    )

    # The size of the largest threshold the share reaches
    for threshold, size in _SHRUNK_FONT_SIZES:
        if share >= threshold - _SAME_VALUE:
            return size
    return _SHRUNK_FONT_SIZES[-1][1]


def _text_defaults(ax: Axes) -> None:
    """Sizes the axes' texts as MATLAB's automatic font size does, wherever the caller has not set them."""

    # The sizes this function set before, or none on an axes it has not seen
    state: dict[Any, float | None] = vars(ax).setdefault(_TEXT_STATE, {})
    size = _auto_font_size(ax)

    # Each axis' tick labels and exponent at the font size, and its label at 1.1 times its tick labels
    # DIV: 2dfff949fa91ca3bce96af
    for axis in _axes_axes(ax):
        name = axis.axis_name
        _keep_automatic(
            state,
            ('ticks', name),
            _tick_label_size(axis),
            size,
            functools.partial(_set_tick_label_size, axis),
        )
        tick_size = _tick_label_size(axis)
        _keep_automatic(
            state, ('offset', name), axis.offsetText.get_fontsize(), tick_size, axis.offsetText.set_fontsize
        )
        _keep_automatic(
            state,
            ('label', name),
            axis.label.get_fontsize(),
            _LABEL_FONT_SIZE_MULTIPLIER * tick_size,
            axis.label.set_fontsize,
        )

    # The title at 1.1 times the x axis' tick labels, bold when it is first given its size
    title_size = _TITLE_FONT_SIZE_MULTIPLIER * _tick_label_size(ax.xaxis)
    if ('title',) not in state:
        ax.title.set_fontweight('bold')
    _keep_automatic(state, ('title',), ax.title.get_fontsize(), title_size, ax.title.set_fontsize)

    # A title set later takes MATLAB's size and weight unless its caller passes them
    _wrap(ax, 'set_title', functools.partial(_title_defaults, ax))


def _set_tick_label_size(axis: Any, size: float) -> None:
    """Sets the size of an axis' major and minor tick labels, in points."""

    # Both kinds of tick label at the size
    axis.set_tick_params(which='both', labelsize=size)


def _keep_automatic(
    state: dict[Any, float | None], key: Any, current: float, wanted: float, setter: Callable[[float], Any]
) -> None:
    """Sets a text's size where it is still the one this function set, and leaves it to the caller otherwise."""

    # A size of the caller's stays the caller's
    if key in state:
        last = state[key]
        if (last is None) or (not math.isclose(float(current), last, rel_tol=1e-6)):
            state[key] = None
            return

    # The automatic size, and a note of it
    setter(wanted)
    state[key] = float(wanted)


def _tick_label_size(axis: Any) -> float:
    """The size of an axis' tick labels, in points."""

    # The size the axis holds, or rcParams' where it holds none
    default = mpl.rcParams['xtick.labelsize' if axis.axis_name == 'x' else 'ytick.labelsize']
    return FontProperties(size=axis.get_tick_params(which='major').get('labelsize', default)).get_size_in_points()


def _title_defaults(ax: Axes, method: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
    """Calls set_title with MATLAB's size and weight wherever its caller passes neither."""

    # What the caller passed for the title's font, in its keyword arguments or in a font dictionary
    fontdict = kwargs.get('fontdict', args[1] if (len(args) > 1 and isinstance(args[1], dict)) else None) or {}
    given = set(kwargs) | set(fontdict)
    whole_font = bool(given & {'fontproperties', 'font_properties', 'font'})
    size_given = whole_font or bool(given & {'fontsize', 'size'})
    weight_given = whole_font or bool(given & {'fontweight', 'weight'})

    # MATLAB's title, 1.1 times the x tick labels and bold
    # DIV: 2dfff949fa91ca3bce96af
    kwargs = dict(kwargs)
    if not size_given:
        kwargs['fontsize'] = _TITLE_FONT_SIZE_MULTIPLIER * _tick_label_size(ax.xaxis)
    if not weight_given:
        kwargs['fontweight'] = 'bold'
    title = method(*args, **kwargs)

    # The size is this function's to keep up to date only where the caller did not give it
    state = vars(ax).setdefault(_TEXT_STATE, {})
    state[('title',)] = None if size_given else float(kwargs['fontsize'])
    return title


def _grumble(ax: Any) -> None:
    """Input validation for axes_defaults."""

    if not isinstance(ax, Axes):
        raise ValueError('ax must be a matplotlib Axes object.')
