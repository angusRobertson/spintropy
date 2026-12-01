"""Contract tests for src/spintropy/kernel/plotting/kgrid.py.

kgrid.m turns on the box and the grid of the current axes (`box on; grid on`),
colours the grid light grey, and puts it under the data (`'Layer','bottom'`).
`grid on` sets the axes' XGrid, YGrid and ZGrid, which draw grid lines at the
major ticks. kgrid.m does not turn on minor ticks, and MATLAB draws none on a
linear axis by default, so a MATLAB figure that calls kgrid has grid lines at
the labelled ticks only: on a 2-D axes, and on the back planes of a 3-D box.

A log axis is where MATLAB's grid reaches the minor ticks. MATLAB draws minor
ticks on a log axis by default, and a MATLAB figure with the grid on shows a
grid line at each of them (2, 3, ..., 9 times a power of ten), whether the
scale was set before the grid or after it. The port gives the minor ticks a
grid without creating any minor ticks, so minor grid lines appear exactly where
the axis scale makes minor ticks. The tests check both orders.

kgrid.m sets the colour, alpha and style of the major grid only, so the minor
grid keeps MATLAB's own minor grid properties. Read from MATLAB R2025b's axes
after kgrid.m's calls on a log axis, they are MinorGridLineStyle ':',
MinorGridColor [0.129412 0.129412 0.129412], MinorGridAlpha 0.15 and
MinorGridLineWidth 0.5: a faint dark grey dotted line, half a point wide.
kgrid.m sets no width for the major grid either, so it keeps MATLAB's
GridLineWidth, which reads 0.5 after the same calls.

`'Layer','bottom'` draws the grid lines, the tick marks and the box under the
data. A curve that lies on an axis limit is therefore drawn over the edge of
the box, and a bar that reaches a limit covers it; the box itself still covers
a grid line at a limit. The tests record the order in which a draw reaches
these artists.

Every test reads the axes kgrid leaves, after a draw: which ticks exist, which
grid lines are visible, how many grid lines a 3-D axis draws, the box, the
layer, and the drawing order.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from spintropy import kgrid  # noqa: E402

# The grid colour kgrid.m sets, as an RGB triplet
GRID_COLOUR = (0.85, 0.85, 0.85)

# MATLAB R2025b's GridLineWidth in points, which kgrid.m does not set, read from the axes after kgrid.m's calls
GRID_WIDTH = 0.5

# The minor grid MATLAB R2025b draws after kgrid.m on a log axis, which kgrid.m leaves at MATLAB's defaults:
# MinorGridColor, MinorGridAlpha and MinorGridLineWidth in points, read from the axes after kgrid.m's calls
MINOR_GRID_COLOUR = (0.129412, 0.129412, 0.129412)
MINOR_GRID_ALPHA = 0.15
MINOR_GRID_WIDTH = 0.5


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def _line_axes(y_values=None):
    """A 2-D axes holding one line, as an example draws before kgrid."""
    figure = plt.figure()
    axes = figure.add_subplot()
    x_values = np.linspace(1.0, 100.0, 50)
    if y_values is None:
        y_values = np.linspace(0.0, 1.0, 50)
    axes.plot(x_values, y_values)
    return figure, axes


def _ticks_in_view(axis, locations):
    """The tick locations a drawn axis keeps, its view interval's ends included."""
    low, high = sorted(axis.get_view_interval())
    tolerance = 1e-10 * (high - low)
    return [loc for loc in locations if low - tolerance <= loc <= high + tolerance]


def _draw_order(figure, artists):
    """The given artists in the order a draw of the figure reaches them."""
    drawn = []
    for artist in artists:
        original_draw = artist.draw

        # Record the artist, then draw it as before
        def recording_draw(renderer, artist=artist, original_draw=original_draw):
            drawn.append(artist)
            original_draw(renderer)

        artist.draw = recording_draw
    figure.canvas.draw()
    assert len(drawn) == len(artists)
    return drawn


def test_a_line_on_an_axis_limit_is_drawn_over_the_box():
    """`'Layer','bottom'`: a curve at y = 1 under ylim([0 1]) is drawn after every edge of the box."""
    figure, axes = _line_axes(np.ones(50))
    axes.set_ylim(0.0, 1.0)
    kgrid(axes)
    curve = axes.get_lines()[0]
    spines = list(axes.spines.values())
    order = _draw_order(figure, [curve, *spines])
    assert order.index(curve) > max(order.index(spine) for spine in spines)


def test_bars_reaching_an_axis_limit_are_drawn_over_the_box():
    """`bar(...); kgrid`: the bars stand on the bottom edge and cover it, as patches above the box."""
    figure = plt.figure()
    axes = figure.add_subplot()
    bars = axes.bar([1.0, 2.0, 3.0], [0.9, 0.95, 0.8])
    axes.set_ylim(0.0, 1.0)
    kgrid(axes)
    spines = list(axes.spines.values())
    order = _draw_order(figure, [*bars.patches, *spines])
    last_spine = max(order.index(spine) for spine in spines)
    assert all(order.index(bar) > last_spine for bar in bars.patches)


def test_the_box_is_drawn_over_the_grid_lines_and_the_ticks():
    """A grid line at a tick-aligned limit stays under the box: both axes are drawn before every spine."""
    figure, axes = _line_axes()
    kgrid(axes)
    spines = list(axes.spines.values())
    order = _draw_order(figure, [axes.xaxis, axes.yaxis, *spines])
    assert max(order.index(axes.xaxis), order.index(axes.yaxis)) < min(order.index(spine) for spine in spines)


def test_a_linear_axes_has_no_minor_ticks_after_kgrid():
    """kgrid.m turns on no minor ticks; a linear MATLAB axis has none by default."""
    figure, axes = _line_axes()
    kgrid(axes)
    figure.canvas.draw()
    assert len(axes.xaxis.get_minorticklocs()) == 0
    assert len(axes.yaxis.get_minorticklocs()) == 0


def test_the_major_grid_is_on_for_both_axes_in_the_kgrid_colour():
    """`grid on` with GridColor [0.85 0.85 0.85], GridAlpha 1 and solid lines."""
    figure, axes = _line_axes()
    kgrid(axes)
    figure.canvas.draw()
    for axis in (axes.xaxis, axes.yaxis):
        ticks = axis.get_major_ticks()
        assert len(ticks) > 0
        for tick in ticks:
            assert tick.gridline.get_visible()
            assert tick.gridline.get_linestyle() == '-'
            assert tick.gridline.get_alpha() == 1.0
            assert matplotlib.colors.to_rgb(tick.gridline.get_color()) == pytest.approx(GRID_COLOUR)


@pytest.mark.parametrize('scale', ['linear', 'log'])
def test_the_major_grid_is_drawn_at_matlabs_default_grid_line_width(scale):
    """kgrid.m sets no GridLineWidth, so MATLAB's major grid keeps its default of 0.5 pt, linear or log axis."""
    figure, axes = _line_axes(np.logspace(-3.0, 0.0, 50))
    axes.set_yscale(scale)
    kgrid(axes)
    figure.canvas.draw()
    for axis in (axes.xaxis, axes.yaxis):
        ticks = axis.get_major_ticks()
        assert len(ticks) > 0
        for tick in ticks:
            assert tick.gridline.get_linewidth() == pytest.approx(GRID_WIDTH)


def test_a_3d_axes_draws_its_grid_at_the_major_ticks_only():
    """A MATLAB 3-D box with the grid on has one grid line per labelled tick."""
    figure = plt.figure()
    axes = figure.add_subplot(projection='3d')
    axes.plot([-10.0, 10.0], [-10.0, 10.0], [-10.0, 10.0])
    axes.set_xlim(-10.0, 10.0)
    axes.set_ylim(-10.0, 10.0)
    axes.set_zlim(-10.0, 10.0)
    kgrid(axes)
    figure.canvas.draw()
    for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
        assert len(axis.get_minorticklocs()) == 0
        major_in_view = _ticks_in_view(axis, axis.get_majorticklocs())
        assert len(major_in_view) > 0
        assert len(axis.gridlines.get_segments()) == len(major_in_view)


def test_a_log_axis_set_after_kgrid_has_grid_lines_at_its_minor_ticks():
    """kgrid before set(gca,'YScale','log'): the log axis gets its minor grid, the linear one none."""
    figure, axes = _line_axes(np.logspace(-7.0, 0.0, 50))
    kgrid(axes)
    axes.set_yscale('log')
    figure.canvas.draw()
    assert len(axes.yaxis.get_minorticklocs()) > 0
    assert all(tick.gridline.get_visible() for tick in axes.yaxis.get_minor_ticks())
    assert len(axes.xaxis.get_minorticklocs()) == 0


def test_a_log_axis_set_before_kgrid_has_grid_lines_at_its_minor_ticks():
    """set(gca,'XScale','log') before kgrid: the log axis gets its minor grid, the linear one none."""
    figure, axes = _line_axes()
    axes.set_xscale('log')
    kgrid(axes)
    figure.canvas.draw()
    assert len(axes.xaxis.get_minorticklocs()) > 0
    assert all(tick.gridline.get_visible() for tick in axes.xaxis.get_minor_ticks())
    assert len(axes.yaxis.get_minorticklocs()) == 0


@pytest.mark.parametrize('scale_first', [True, False])
def test_the_minor_grid_of_a_log_axis_keeps_matlabs_own_minor_grid_style(scale_first):
    """kgrid.m sets the major grid only; MATLAB draws the minor grid of a log axis dotted, dark grey, faint, 0.5 pt."""
    figure, axes = _line_axes(np.logspace(-3.0, 0.0, 50))
    if scale_first:
        axes.set_yscale('log')
    kgrid(axes)
    if not scale_first:
        axes.set_yscale('log')
    figure.canvas.draw()
    gridlines = [tick.gridline for tick in axes.yaxis.get_minor_ticks()]
    assert len(gridlines) > 0
    for gridline in gridlines:
        assert gridline.get_visible()
        assert gridline.get_linestyle() == ':'
        assert matplotlib.colors.to_rgb(gridline.get_color()) == pytest.approx(MINOR_GRID_COLOUR)
        assert gridline.get_alpha() == pytest.approx(MINOR_GRID_ALPHA)
        assert gridline.get_linewidth() == pytest.approx(MINOR_GRID_WIDTH)


def test_the_box_is_drawn_and_the_grid_sits_under_the_data():
    """`box on` shows all four edges; `'Layer','bottom'` puts grid and ticks below the lines."""
    figure, axes = _line_axes()
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_axisbelow(False)
    kgrid(axes)
    figure.canvas.draw()
    assert all(spine.get_visible() for spine in axes.spines.values())
    assert axes.get_axisbelow() is True


def test_kgrid_acts_on_the_current_axes_when_none_is_given():
    """kgrid.m acts on gca; the port's default is plt.gca()."""
    figure = plt.figure()
    first_axes = figure.add_subplot(1, 2, 1)
    second_axes = figure.add_subplot(1, 2, 2)
    kgrid()
    figure.canvas.draw()
    assert second_axes.xaxis.get_major_ticks()[0].gridline.get_visible()
    assert not first_axes.xaxis.get_major_ticks()[0].gridline.get_visible()
