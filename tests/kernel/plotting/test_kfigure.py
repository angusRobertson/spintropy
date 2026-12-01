"""Contract tests for src/spintropy/kernel/plotting/kfigure.py.

Spinach's examples open their figures with `kfigure()`, and so do the Python
examples, so this function is on the path of their plots.

A MATLAB figure keeps each subplot's title, axis labels and tick labels inside
that subplot's own tile: it keeps its default margins and gaps where the labels
fit, and widens them where they do not. A matplotlib figure keeps the default
margins and gaps whatever the labels need, so a title drawn above one subplot
lands on the tick labels of the subplot above it. `kfigure()` gives a figure it
creates a layout that follows the MATLAB rule. The tests below read the axes it
drew: that stacked subplots do not overlap, that labels stay inside the figure,
and that the default margins stand where the labels fit.

The defaults are MATLAB's own. MathWorks' Axes Properties page gives the default
axes Position, [0.13 0.11 0.775 0.815] of the figure, and the gaps of a subplot
grid were measured off MATLAB's saved figures: about 0.31 of a box's width
between columns and 0.385 of its height between rows, where the labels fit. The
proportion tests compare the boxes drawn here with boxes measured on those
figures, which this module's code cannot share.

A layout engine moves every subplot of a grid at once, so it cannot also honour
a placement the caller made by hand. A caller who sets the subplot parameters,
gives a grid parameters of its own, moves an axes off its grid cell or adds an
axes on no grid keeps that placement, and the figure is then drawn as it would be
with no engine, without a warning. The tests of that read the parameters and the
positions after a draw.

MATLAB's automatic axis limits are tick-aligned (MathWorks' Axes Properties page,
XLimitMethod and YLimitMethod), and measuring MATLAB R2025b on synthetic data
showed what that means in practice. A linear axis ends on the outermost ticks
around the data however little the data pass a tick, unless the axis has no room
for the ticks that would take, and then it ends at the data, the side that would
reach further first. A logarithmic axis rounds an end out to its tick only where
that adds at most a quarter of the data's span in decades. Bars end the axis they
stand along 0.8 of their spacing beyond the outer bars. `axis equal` starts from
the data's own limits. A three-dimensional axes rounds out like a linear one.
matplotlib adds 5% of the data range instead. Every axes of a figure `kfigure()`
creates takes MATLAB's rule, on the port's own ticks, wherever the caller has left
the limits to the data. The tests of that read the limits and the drawn ticks after
a draw, beside the limits MATLAB drew for the same data where the two libraries'
ticks coincide; they check that every end the rule rounds is a tick the axis draws,
and that an axis too short for more than one coarse interval ends at the data
rather than on ticks that leave none within it; they check that ticks the caller
fixes or removes do not decide where a linear axis ends; and they check that the
limits, a margin or a tightness the caller sets, an image's extent, an axis no
locator rounds out, a histogram's bars, and every figure `kfigure()` did not
create are left as matplotlib has them.

MATLAB lays a grid of subplots out at the pitch of its default grid: every box has
one size, and each keeps its default inset inside its own cell, or what its labels
need where that is more. A legend inside its axes is not counted. The tests of that
read the boxes after a draw.

MATLAB draws the image of a three-dimensional axes' box in its Position, the box's
centre at the Position's centre. It stretches a box whose aspect no caller set: the
image is a cube's, stretched across and down until its height fills the axes and
its width is what an orthographic image of the cube would fill. A box of the
caller's keeps its proportions at the largest size that fits. The title sits just
above the box, and the z axis is drawn on the vertical edge furthest left on the
screen. All of it was measured in MATLAB R2025b, the box by a marker at each of its
corners located in the figure's image, the title by its ink in the saved figure,
the z axis by where its label sits; the tests compare the corners, the title and
the z axis drawn here with those measurements. A zoom the caller sets keeps
matplotlib's square view, and so does every figure `kfigure()` did not create.

`test_successive_calls_are_distinct_figures` guards against an example that
leaves the figure call out because matplotlib opens one on demand. That works
for the first plot and silently draws the second example into the first
example's figure.

`test_rcparams_are_not_mutated` guards a divergence. The MATLAB body is four
`set(groot,...)` calls restoring pre-R2025a figure defaults, the default size
among them. The size, the layout and the limits are set on each new figure,
never through rcParams.

`test_a_new_figure_is_matlabs_default_size` holds that size. kfigure.m's
default figure is 560 by 420 pixels, and MATLAB R2025b, measured on the virtual
display the captures run on, reports 99 pixels per inch and gives that figure
as 5.6566 by 4.2424 inches; its export at 150 dots per inch, padded to the
whole figure, is 849 by 637 pixels. matplotlib's default figure, 6.4 by 4.8
inches, has the same proportions but is 1.131 times as large, so its text and
lines were drawn smaller against the figure than MATLAB's.
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.layout_engine import ConstrainedLayoutEngine, TightLayoutEngine  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from mpl_toolkits.mplot3d import Axes3D, proj3d  # noqa: E402

from spintropy import kfigure, kgrid, scale_figure  # noqa: E402

# Default subplot parameters of a matplotlib figure, in subplots_adjust's order
PAR_NAMES = ('left', 'bottom', 'right', 'top', 'wspace', 'hspace')

# kfigure.m's default figure in pixels, and the pixels per inch MATLAB R2025b reports on the captures' display
MATLAB_FIGURE_PIXELS = (560.0, 420.0)
MATLAB_PIXELS_PER_INCH = 99.0

# MATLAB R2025b's export of that figure at 150 dots per inch, padded to the whole figure, in pixels
MATLAB_EXPORT_PIXELS_150_DPI = (849, 637)

# MATLAB's default axes Position, [left bottom width height] (MathWorks, Axes Properties)
MATLAB_BOX = (0.13, 0.11, 0.775, 0.815)


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def _stacked_panels() -> tuple[Figure, list]:
    """Three subplots stacked in a column, each with a title and both axis labels."""
    fig = kfigure()
    scale_figure(np.array([1.0, 1.5]))
    axes = []
    for row in range(3):
        ax = plt.subplot(3, 1, row + 1)
        ax.plot([0.0, 380.0], [-1.0, 1.0])
        ax.set_xlabel('time, ns')
        ax.set_ylabel('a.u.')
        ax.set_title(f'panel {row + 1}')
        axes.append(ax)
    fig.canvas.draw()
    return fig, axes


def _box_inches(fig: Figure, ax) -> tuple[float, float]:
    """Width and height of an axes' box, in inches."""
    box = ax.get_position()
    fig_width, fig_height = fig.get_size_inches()
    return box.width * fig_width, box.height * fig_height


def test_returns_a_figure():
    """MATLAB's handle=kfigure() is fig = kfigure() here."""
    assert isinstance(kfigure(), Figure)


def test_successive_calls_are_distinct_figures():
    """Each call opens its own figure rather than reusing the current one."""
    first, second = kfigure(), kfigure()
    assert first is not second
    assert first.number != second.number


def test_the_new_figure_is_current():
    """plot_1d() and friends draw into gcf(), so kfigure() must set it."""
    kfigure()
    latest = kfigure()
    assert plt.gcf() is latest


def test_arguments_pass_through():
    """varargin{:} reaches figure() in MATLAB; *args/**kwargs must here."""
    fig = kfigure(figsize=(3.0, 7.0))
    assert tuple(fig.get_size_inches()) == (3.0, 7.0)


def test_a_new_figure_is_matlabs_default_size():
    """A new figure is kfigure.m's 560 by 420 pixels at MATLAB's 99 pixels per inch, and exports as MATLAB's does."""
    fig = kfigure()
    expected_inches = np.array(MATLAB_FIGURE_PIXELS) / MATLAB_PIXELS_PER_INCH
    np.testing.assert_allclose(fig.get_size_inches(), expected_inches, rtol=1e-12, atol=0.0)

    # Its image at 150 dots per inch is within a pixel of MATLAB's export, each way
    fig.set_dpi(150)
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    assert abs(width - MATLAB_EXPORT_PIXELS_150_DPI[0]) <= 1
    assert abs(height - MATLAB_EXPORT_PIXELS_150_DPI[1]) <= 1


def test_rcparams_do_not_set_the_size():
    """kfigure.m sets the default figure size whatever the session's default was, so rcParams' size is not used."""
    with matplotlib.rc_context({'figure.figsize': (10.0, 2.0)}):
        fig = kfigure()
    np.testing.assert_allclose(
        fig.get_size_inches(), np.array(MATLAB_FIGURE_PIXELS) / MATLAB_PIXELS_PER_INCH, rtol=1e-12, atol=0.0
    )


def test_a_size_the_caller_gives_is_kept():
    """A figsize given by keyword or in figure()'s second place is the figure's size."""
    assert tuple(kfigure(figsize=(3.0, 7.0)).get_size_inches()) == (3.0, 7.0)
    assert tuple(kfigure(7, (2.0, 5.0)).get_size_inches()) == (2.0, 5.0)


def test_an_open_figure_keeps_its_size():
    """kfigure(n) of an open figure selects it and leaves its size as it is."""
    kfigure(5, figsize=(3.0, 3.0))
    scale_figure(np.array([2.0, 1.0]))
    size = tuple(plt.figure(5).get_size_inches())
    assert tuple(kfigure(5).get_size_inches()) == size


def test_positional_number_passes_through():
    """figure(n) selects or creates figure n; kfigure(n) must do the same."""
    assert kfigure(42).number == 42
    assert kfigure(42) is plt.figure(42)


def test_rcparams_are_not_mutated():
    """The four set(groot,...) lines have no Python counterpart, on purpose; a drawn figure changes none either."""
    before = dict(plt.rcParams)
    fig = kfigure()
    plt.subplot(1, 1, 1).plot([0.0, 2.0], [-2.0, 2.0])
    fig.canvas.draw()
    assert dict(plt.rcParams) == before


def test_a_new_figure_has_a_layout():
    """A figure kfigure() creates lays its subplots out when it is drawn."""
    assert isinstance(kfigure().get_layout_engine(), TightLayoutEngine)


def test_stacked_subplots_do_not_overlap():
    """Each subplot's labelled box ends above the title of the subplot below it."""
    fig, axes = _stacked_panels()
    renderer = fig.canvas.get_renderer()
    for upper, lower in zip(axes[:-1], axes[1:]):
        upper_box = upper.get_tightbbox(renderer)
        lower_box = lower.get_tightbbox(renderer)
        assert upper_box.y0 > lower_box.y1
        assert upper.xaxis.label.get_window_extent(renderer).y0 > lower.title.get_window_extent(renderer).y1


def test_stacked_subplots_keep_the_default_side_margins():
    """Widening the gaps between rows leaves MATLAB's left and right margins as they are."""
    _, axes = _stacked_panels()
    for ax in axes:
        box = ax.get_position()
        assert box.x0 == pytest.approx(MATLAB_BOX[0], abs=1e-12)
        assert box.x1 == pytest.approx(MATLAB_BOX[0] + MATLAB_BOX[2], abs=1e-12)


def test_labels_stay_inside_a_short_figure():
    """Titles and axis labels too tall for the default margins are kept inside the figure."""
    fig = kfigure()
    scale_figure(np.array([2.0, 0.5]))
    for column in range(2):
        ax = plt.subplot(1, 2, column + 1)
        ax.plot([0.0, 100.0], [0.0, 1.0])
        ax.set_xlabel('time, ns', fontsize=14)
        ax.set_ylabel('populations', fontsize=14)
        ax.set_title('decay', fontsize=14)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        box = ax.get_tightbbox(renderer)
        assert box.y0 >= -0.5
        assert box.y1 <= fig.bbox.y1 + 0.5
        assert box.x0 >= -0.5
        assert box.x1 <= fig.bbox.x1 + 0.5


def test_a_single_axes_fills_matlabs_default_box():
    """A plain plot's box is MATLAB's default axes Position, where matplotlib's default box is shorter."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.plot([0.0, 1.0], [0.0, 1.0])
    ax.set_xlabel('time, ns')
    ax.set_ylabel('a.u.')
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_position().bounds, MATLAB_BOX, rtol=0.0, atol=1e-12)


def test_a_single_axes_has_the_proportions_of_matlabs_box():
    """Width over height of a default figure's box is 1.263 to 1.283 in five MATLAB figures; matplotlib's is 1.34."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.plot([-5.0, 5.0], [-5.0, 5.0])
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    fig.canvas.draw()
    width, height = _box_inches(fig, ax)
    assert width / height == pytest.approx(1.273, rel=0.015)


def test_two_panels_side_by_side_have_matlabs_proportions():
    """subplot(1,2,k) in a default figure: MATLAB's boxes are 0.554 as wide as high, 0.311 of a width apart."""
    fig = kfigure()
    axes = [plt.subplot(1, 2, column + 1) for column in range(2)]
    for ax in axes:
        ax.plot([0.0, 1.0], [0.0, 1.0])
        ax.set_xlabel('B, T')
    fig.canvas.draw()
    width, height = _box_inches(fig, axes[0])
    gap = (axes[1].get_position().x0 - axes[0].get_position().x1) * fig.get_size_inches()[0]
    assert width / height == pytest.approx(0.554, rel=0.02)
    assert gap / width == pytest.approx(0.311, rel=0.03)


def test_a_two_by_two_grid_has_matlabs_gaps():
    """subplot(2,2,k) scaled [2.0 1.5]: MATLAB's boxes are 1.743 as wide as high, 0.312 and 0.385 apart."""
    fig = kfigure()
    scale_figure(np.array([2.0, 1.5]))
    axes = [plt.subplot(2, 2, tile + 1) for tile in range(4)]
    for ax in axes:
        ax.plot([0.0, 1.0], [0.0, 1.0])
        ax.set_xlabel('frequency, GHz')
        ax.set_title('first pulse')
    fig.canvas.draw()
    fig_width, fig_height = fig.get_size_inches()
    width, height = _box_inches(fig, axes[0])
    gap_across = (axes[1].get_position().x0 - axes[0].get_position().x1) * fig_width
    gap_down = (axes[0].get_position().y0 - axes[2].get_position().y1) * fig_height
    assert width / height == pytest.approx(1.743, rel=0.02)
    assert gap_across / width == pytest.approx(0.312, rel=0.03)
    assert gap_down / height == pytest.approx(0.385, rel=0.03)


def test_labels_too_big_for_the_figure_leave_the_defaults_quietly():
    """Where no margin can hold the labels, MATLAB's default axes box stands and nothing is warned."""
    fig = kfigure(figsize=(1.0, 1.0))
    ax = plt.subplot(1, 1, 1)
    ax.set_ylabel('populations', fontsize=72)
    ax.set_xlabel('time', fontsize=72)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig.canvas.draw()
    np.testing.assert_allclose(ax.get_position().bounds, MATLAB_BOX, rtol=0.0, atol=1e-12)


def test_the_layout_holds_across_draws():
    """A second draw places every subplot where the first did."""
    fig, axes = _stacked_panels()
    first = [ax.get_position().bounds for ax in axes]
    fig.canvas.draw()
    second = [ax.get_position().bounds for ax in axes]
    np.testing.assert_allclose(second, first, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize('shape', [(1, 2), (3, 1), (1, 1)])
def test_the_subplot_parameters_hold_across_draws(shape):
    """Repeated draws leave all six parameters as the first left them, the gap of a single row or column too."""
    fig = kfigure()
    scale_figure(np.array([2.0, 0.75]))
    for tile in range(shape[0] * shape[1]):
        ax = plt.subplot(shape[0], shape[1], tile + 1)
        ax.set_xlabel('time, ns', fontsize=14)
        ax.set_title('decay', fontsize=14)
    fig.canvas.draw()
    first = [getattr(fig.subplotpars, name) for name in PAR_NAMES]
    for _ in range(3):
        fig.canvas.draw()
    np.testing.assert_allclose([getattr(fig.subplotpars, name) for name in PAR_NAMES], first, rtol=0.0, atol=1e-12)


def test_a_nested_grid_holds_across_draws():
    """Axes on a grid nested in one cell of a single-row grid keep their place from draw to draw."""
    fig = kfigure(figsize=(10.0, 4.0))
    outer = fig.add_gridspec(1, 2)
    nested = outer[0].subgridspec(2, 1)
    axes = [fig.add_subplot(nested[0]), fig.add_subplot(nested[1]), fig.add_subplot(outer[1])]
    for ax in axes:
        ax.set_xlabel('time, ns')
        ax.set_title('panel')
    fig.canvas.draw()
    first = [ax.get_position().bounds for ax in axes]
    for _ in range(3):
        fig.canvas.draw()
    np.testing.assert_allclose([ax.get_position().bounds for ax in axes], first, rtol=0.0, atol=1e-12)


def test_an_explicit_tight_layout_is_quiet_and_unchanged():
    """plt.tight_layout() on a kfigure() figure warns nothing and places the subplots as on a plain figure.

    The texts are given their sizes and weights, the tick marks their direction, length and edges, and the plain
    figure kfigure()'s size, so that the two figures differ by their layout alone and not by the MATLAB defaults of
    kfigure()'s figure and axes.
    """
    placements = []
    matlab_inches = np.array(MATLAB_FIGURE_PIXELS) / MATLAB_PIXELS_PER_INCH
    tick_style = {'labelsize': 10, 'direction': 'out', 'length': 3.5, 'top': False, 'right': False}
    for make_figure in (kfigure, lambda: plt.figure(figsize=matlab_inches)):
        make_figure()
        upper = plt.subplot(2, 1, 1)
        upper.set_title('upper', fontsize=12, fontweight='normal')
        upper.set_xlabel('time, ns', fontsize=10)
        upper.tick_params(**tick_style)
        lower = plt.subplot(2, 1, 2)
        lower.set_title('lower', fontsize=12, fontweight='normal')
        lower.tick_params(**tick_style)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            plt.tight_layout()
        placements.append([upper.get_position().bounds, lower.get_position().bounds])
    np.testing.assert_allclose(placements[0], placements[1], rtol=0.0, atol=1e-12)


def test_hand_placed_axes_keep_their_place_quietly():
    """Axes placed by position, with no grid on the figure, are neither moved nor warned about."""
    fig = kfigure()
    ax = fig.add_axes((0.10, 0.40, 0.70, 0.54))
    ax.set_title('placed by hand')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig.canvas.draw()
    np.testing.assert_allclose(ax.get_position().bounds, (0.10, 0.40, 0.70, 0.54), rtol=0.0, atol=1e-12)


def test_subplot_parameters_the_caller_sets_are_kept():
    """fig.subplots_adjust() after kfigure() places the grid by hand, and the draw keeps it."""
    fig = kfigure()
    scale_figure(np.array([1.5, 1.3]))
    for tile in range(6):
        fig.add_subplot(2, 3, tile + 1, projection='3d').set_title('grid')
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig.canvas.draw()
    assert fig.subplotpars.wspace == pytest.approx(0.05, abs=1e-12)
    assert fig.subplotpars.hspace == pytest.approx(0.05, abs=1e-12)


def test_subplot_parameters_set_after_a_draw_are_kept():
    """Subplot parameters the caller sets once the engine has laid the grid out are kept at the next draw."""
    fig, _ = _stacked_panels()
    fig.subplots_adjust(hspace=0.9)
    fig.canvas.draw()
    assert fig.subplotpars.hspace == pytest.approx(0.9, abs=1e-12)


def test_an_axes_moved_off_its_cell_keeps_its_place():
    """An axes the caller moves with set_position stays there, and the rest of the grid stays where it was."""
    fig, axes = _stacked_panels()
    grid_bounds = [ax.get_position().bounds for ax in axes]
    axes[0].set_position((0.30, 0.70, 0.40, 0.20))
    fig.canvas.draw()
    np.testing.assert_allclose(axes[0].get_position().bounds, (0.30, 0.70, 0.40, 0.20), rtol=0.0, atol=1e-12)
    for ax, bounds in zip(axes[1:], grid_bounds[1:]):
        np.testing.assert_allclose(ax.get_position().bounds, bounds, rtol=0.0, atol=1e-12)


def test_hand_placed_axes_beside_a_subplot_leave_the_figure_quietly():
    """An axes placed by position beside a subplot leaves both where they were, with no warning."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.set_title('on the grid')
    ax.set_xlabel('time, ns')
    inset = fig.add_axes((0.60, 0.60, 0.25, 0.25))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig.canvas.draw()
    np.testing.assert_allclose(ax.get_position().bounds, MATLAB_BOX, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(inset.get_position().bounds, (0.60, 0.60, 0.25, 0.25), rtol=0.0, atol=1e-12)


@pytest.mark.parametrize('hspace', [0.5, 0.0])
def test_a_grid_with_its_own_parameters_is_kept_quietly(hspace):
    """A grid the caller gave its own spacing, zero included, keeps it and every margin, with no warning."""
    fig = kfigure(figsize=(6.4, 1.6))
    margins = [getattr(fig.subplotpars, name) for name in PAR_NAMES[:4]]
    upper, lower = fig.subplots(2, 1, gridspec_kw={'hspace': hspace})
    upper.set_title('upper')
    lower.set_xlabel('time, ns')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig.canvas.draw()
    np.testing.assert_allclose([getattr(fig.subplotpars, name) for name in PAR_NAMES[:4]], margins, atol=1e-12)
    cell_height = upper.get_position().height
    assert upper.get_position().y0 - lower.get_position().y1 == pytest.approx(hspace * cell_height, abs=1e-12)


def test_a_cleared_figure_is_laid_out_again():
    """fig.clf() restores rcParams' parameters, which is not a hand placement: new subplots are fitted."""
    fig, _ = _stacked_panels()
    fig.clf()
    axes = []
    for row in range(3):
        ax = plt.subplot(3, 1, row + 1)
        ax.set_xlabel('time, ns')
        ax.set_title(f'panel {row + 1}')
        axes.append(ax)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for upper, lower in zip(axes[:-1], axes[1:]):
        assert upper.xaxis.label.get_window_extent(renderer).y0 > lower.title.get_window_extent(renderer).y1
    for ax in axes:
        assert ax.get_position().x0 == pytest.approx(MATLAB_BOX[0], abs=1e-12)


def test_hand_placed_axes_removed_give_the_figure_back():
    """Once the axes placed by hand is gone, the subplots are fitted again."""
    fig, axes = _stacked_panels()
    inset = fig.add_axes((0.60, 0.60, 0.25, 0.25))
    fig.canvas.draw()
    inset.remove()
    axes[1].set_title('panel 2', fontsize=40)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert axes[0].xaxis.label.get_window_extent(renderer).y0 > axes[1].title.get_window_extent(renderer).y1


def test_the_layout_follows_labels_that_grow_between_draws():
    """The engine's own placement is not taken for the caller's: a title grown after a draw widens its gap."""
    fig, axes = _stacked_panels()
    gap_before = axes[0].get_position().y0 - axes[1].get_position().y1
    axes[1].set_title('panel 2', fontsize=40)
    fig.canvas.draw()
    gap_after = axes[0].get_position().y0 - axes[1].get_position().y1
    renderer = fig.canvas.get_renderer()
    assert gap_after > gap_before
    assert axes[0].xaxis.label.get_window_extent(renderer).y0 > axes[1].title.get_window_extent(renderer).y1


def test_colourbars_on_the_grid_keep_the_layout():
    """Colourbars placed on the grid are not a hand placement: stacked panels with colourbars do not overlap."""
    fig = kfigure()
    scale_figure(np.array([1.0, 1.5]))
    axes = []
    for row in range(3):
        ax = plt.subplot(3, 1, row + 1)
        mesh = ax.pcolormesh(np.arange(12.0).reshape(3, 4))
        plt.colorbar(mesh, ax=ax)
        ax.set_xlabel('time, ns')
        ax.set_title(f'panel {row + 1}')
        axes.append(ax)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for upper, lower in zip(axes[:-1], axes[1:]):
        assert upper.xaxis.label.get_window_extent(renderer).y0 > lower.title.get_window_extent(renderer).y1


def test_three_dimensional_subplots_draw_quietly():
    """Side-by-side 3D subplots with titles are laid out without a warning."""
    fig = kfigure()
    scale_figure(np.array([1.875, 1.125]))
    for column in range(2):
        ax = plt.subplot(1, 2, column + 1, projection='3d')
        ax.plot([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
        ax.set_title('ellipsoids')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig.canvas.draw()


def test_a_colourbar_is_placed_on_the_grid():
    """A colourbar beside a subplot takes a grid slot of its own, as on a figure with no layout."""
    kfigure()
    ax = plt.subplot(1, 1, 1)
    image = ax.imshow(np.arange(12.0).reshape(3, 4))
    colourbar = plt.colorbar(image, ax=ax)
    assert colourbar.ax.get_subplotspec() is not None


def test_a_named_layout_is_kept():
    """A caller who names a layout gets that layout."""
    assert isinstance(kfigure(layout='constrained').get_layout_engine(), ConstrainedLayoutEngine)
    assert kfigure(layout='none').get_layout_engine() is None


def test_an_open_figure_is_selected_as_it_is():
    """Selecting a figure that is already open neither warns nor changes its layout or its limits."""
    plain = plt.figure(7)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        selected = kfigure(7)
        kfigure(42)
        kfigure(42)
    assert selected is plain
    assert plain.get_layout_engine() is None
    ax = plain.add_subplot(1, 1, 1)
    ax.plot([0.0, 2.0], [-2.0, 2.0])
    np.testing.assert_allclose(ax.get_xlim(), (-0.1, 2.1), rtol=0.0, atol=1e-12)


def test_automatic_limits_end_on_the_ticks_around_the_data():
    """A trace over 0..2 s and -2..2: MATLAB's limits are 0..2 and -2..2, where matplotlib's add 5%."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    time_axis = np.linspace(0.0, 2.0, 401)
    ax.plot(time_axis, 2.0 * np.cos(np.pi * time_axis))
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_xlim(), (0.0, 2.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(ax.get_ylim(), (-2.0, 2.0), rtol=0.0, atol=1e-12)


def test_rounding_reaches_the_next_tick_and_no_further():
    """Data inside two ticks: each limit is a drawn tick, beyond the data, with no tick between it and the data."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.plot([0.0, 500.0], [-2190.0, 2550.0])
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_xlim(), (0.0, 500.0), rtol=0.0, atol=1e-9)
    low, high = ax.get_ylim()
    ticks = ax.get_yticks()
    assert (low < -2190.0) and (high > 2550.0)
    assert np.any(np.isclose(ticks, low)) and np.any(np.isclose(ticks, high))
    assert not np.any((ticks > low + 1e-9) & (ticks <= -2190.0))
    assert not np.any((ticks < high - 1e-9) & (ticks >= 2550.0))


def test_a_later_line_refits_the_limits():
    """Autoscaling stays on: a second line widens the limits to the ticks around both."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.plot([0.0, 1.0], [0.0, 1.0])
    np.testing.assert_allclose(ax.get_ylim(), (0.0, 1.0), rtol=0.0, atol=1e-12)
    ax.plot([0.0, 1.0], [0.0, 3.7])
    fig.canvas.draw()
    assert ax.get_autoscaley_on()
    assert np.any(np.isclose(ax.get_yticks(), ax.get_ylim()[1], rtol=1e-12, atol=0.0))
    assert 3.7 < ax.get_ylim()[1] <= 4.0


def test_a_reversed_axis_keeps_its_direction():
    """An inverted axis rounds out to the ticks and stays inverted."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.xaxis.set_inverted(True)
    ax.plot([0.0, 2.0], [-2.0, 2.0])
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_xlim(), (2.0, 0.0), rtol=0.0, atol=1e-12)


def test_a_log_axis_ends_on_decades():
    """A logarithmic axis rounds out to the decades around the data."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.set_yscale('log')
    ax.plot([0.0, 1.0], [3.0, 700.0])
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_ylim(), (1.0, 1000.0), rtol=1e-12)


def test_limits_the_caller_sets_are_kept():
    """xlim([a b]) fixes the axis; later data does not move it, and the other axis is still tick-aligned."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.set_xlim(-0.3, 2.3)
    ax.plot([0.0, 2.0], [-2.0, 2.0])
    ax.plot([5.0, 6.0], [-2.0, 2.0])
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_xlim(), (-0.3, 2.3), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(ax.get_ylim(), (-2.0, 2.0), rtol=0.0, atol=1e-12)


def test_a_margin_the_caller_sets_is_kept_on_that_axis_only():
    """xlim tight and ylim padded, written as margins, are the caller's; the axis left alone is tick-aligned."""
    fig = kfigure()
    tight_x = plt.subplot(1, 2, 1)
    tight_x.plot([1.0, 100.0], [0.0, 2.01e-5])
    tight_x.set_xmargin(0.0)
    padded_y = plt.subplot(1, 2, 2)
    padded_y.plot([0.0, 2.0], [0.0, 1.0])
    padded_y.set_ymargin(0.07)
    fig.canvas.draw()
    np.testing.assert_allclose(tight_x.get_xlim(), (1.0, 100.0), rtol=0.0, atol=1e-12)
    assert tight_x.get_ylim()[0] == pytest.approx(0.0, abs=1e-20)
    assert np.any(np.isclose(tight_x.get_yticks(), tight_x.get_ylim()[1], rtol=1e-12, atol=0.0))
    np.testing.assert_allclose(padded_y.get_ylim(), (-0.07, 1.07), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(padded_y.get_xlim(), (0.0, 2.0), rtol=0.0, atol=1e-12)


def test_a_tightness_the_caller_chose_is_kept():
    """autoscale(tight=False) is the caller's choice of matplotlib's padding, and keeps it."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.plot([0.0, 2.0], [-2.0, 2.0])
    ax.autoscale(enable=True, axis='y', tight=False)
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_ylim(), (-2.2, 2.2), rtol=0.0, atol=1e-12)


def test_an_image_and_a_mesh_keep_their_edges():
    """imagesc and a spectrogram's cells fill their axes in MATLAB: the pinned edges are not rounded past."""
    fig = kfigure()
    image_axes = plt.subplot(1, 2, 1)
    image_axes.imshow(np.arange(120.0).reshape(10, 12), aspect='auto')
    mesh_axes = plt.subplot(1, 2, 2)
    mesh_axes.pcolormesh(np.linspace(0.04, 1.96, 25), np.linspace(0.0, 500.0, 51), np.ones((51, 25)), shading='nearest')
    fig.canvas.draw()
    np.testing.assert_allclose(image_axes.get_xlim(), (-0.5, 11.5), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(image_axes.get_ylim(), (9.5, -0.5), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(mesh_axes.get_xlim(), (0.0, 2.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(mesh_axes.get_ylim(), (-5.0, 505.0), rtol=0.0, atol=1e-9)


def test_shared_axes_take_the_ticks_around_all_their_data():
    """Subplots that share x end it on the ticks around the data of both."""
    fig = kfigure()
    upper, lower = fig.subplots(2, 1, sharex=True)
    upper.plot([0.0, 1.0], [0.0, 1.0])
    lower.plot([0.5, 2.0], [0.0, 1.0])
    fig.canvas.draw()
    np.testing.assert_allclose(upper.get_xlim(), (0.0, 2.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(lower.get_xlim(), (0.0, 2.0), rtol=0.0, atol=1e-12)


def test_a_cleared_axes_and_a_cleared_figure_take_them_again():
    """cla() drops the caller's margin, as a MATLAB plot without hold resets the axes; clf()'s new axes take them."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.set_xmargin(0.0)
    ax.plot([0.1, 1.9], [-2.0, 2.0])
    ax.cla()
    ax.plot([0.1, 1.9], [-2.0, 2.0])
    np.testing.assert_allclose(ax.get_xlim(), (0.0, 2.0), rtol=0.0, atol=1e-12)
    fig.clf()
    ax = plt.subplot(1, 1, 1)
    ax.plot([0.1, 1.9], [-2.0, 2.0])
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_xlim(), (0.0, 2.0), rtol=0.0, atol=1e-12)


def test_figures_not_made_here_keep_matplotlibs_limits():
    """A figure opened with plt.figure() beside a kfigure() figure keeps matplotlib's 5% margin."""
    matlab_like = kfigure()
    plt.subplot(1, 1, 1).plot([0.0, 2.0], [-2.0, 2.0])
    matlab_like.canvas.draw()
    plain = plt.figure()
    ax = plain.add_subplot(1, 1, 1)
    ax.plot([0.0, 2.0], [-2.0, 2.0])
    plain.canvas.draw()
    np.testing.assert_allclose(ax.get_xlim(), (-0.1, 2.1), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(ax.get_ylim(), (-2.2, 2.2), rtol=0.0, atol=1e-12)


def test_three_dimensional_axes_end_on_their_ticks():
    """surf of a 200x100 array peaking at 0.74: MATLAB's box runs 0..100, 0..200 and 0..0.8, with no view margin."""
    columns, rows = np.meshgrid(np.arange(1.0, 101.0), np.arange(1.0, 201.0))
    heights = 0.74 * np.exp(-((columns - 50.0) ** 2 / 400.0 + (rows - 100.0) ** 2 / 1600.0))
    fig = kfigure()
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    ax.plot_surface(columns, rows, heights)
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_xlim(), (0.0, 100.0), rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(ax.get_ylim(), (0.0, 200.0), rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(ax.get_zlim(), (0.0, 0.8), rtol=0.0, atol=1e-12)


def test_a_three_dimensional_axes_with_an_equal_aspect_keeps_matplotlibs_limits():
    """MATLAB's limits under an equal 3D aspect were not measured, so such an axes autoscales as matplotlib does."""
    limits = []
    for make_figure in (kfigure, plt.figure):
        fig = make_figure()
        ax = fig.add_subplot(1, 1, 1, projection='3d')
        ax.set_aspect('equal')
        ax.plot([0.0, 2.0], [0.0, 1.3], [0.0, 0.74])
        fig.canvas.draw()
        limits.append(ax.get_w_lims())
    np.testing.assert_allclose(limits[0], limits[1], rtol=0.0, atol=1e-12)


# MATLAB R2025b's 3-D axes at its default Position, with a marker at each corner of the box located in the figure's
# image: the view as view(az, el), the projection, the limits, whether axis equal was set, the figure's size and the
# axes' pixel position [left bottom width height] in pixels, both as MATLAB counts them from one, and each corner's
# marker as (column, row) of the image, row 1 at the top, the corners in the order of ndgrid over x, y and z
# fmt: off
MATLAB_BOXES = {
    'default view': (
        (-37.5, 30), 'ortho', (0, 1, 0, 1, 0, 1), False, (560, 420), (73.8, 47.2, 434.0, 342.3),
        ((262.000, 374.000), (507.258, 307.935), (73.643, 288.036), (319.000, 221.000),
         (262.000, 185.000), (507.000, 118.000), (74.000, 98.000), (319.000, 32.000))),
    'default view in perspective': (
        (-37.5, 30), 'persp', (0, 1, 0, 1, 0, 1), False, (560, 420), (73.8, 47.2, 434.0, 342.3),
        ((262.000, 374.000), (495.274, 301.903), (89.755, 281.170), (315.000, 219.000),
         (260.000, 184.000), (507.000, 119.000), (78.167, 100.061), (317.000, 45.000))),
    'portrait': (
        (-37.5, 30), 'ortho', (0, 1, 0, 1, 0, 1), False, (420, 560), (55.6, 62.6, 325.5, 456.4),
        ((197.000, 498.000), (380.226, 409.887), (55.789, 383.000), (239.000, 295.000),
         (197.000, 246.000), (380.000, 158.000), (56.000, 131.000), (239.000, 43.000))),
    'portrait in perspective': (
        (-37.5, 30), 'persp', (0, 1, 0, 1, 0, 1), False, (420, 560), (55.6, 62.6, 325.5, 456.4),
        ((197.000, 498.000), (371.262, 401.852), (67.741, 373.981), (237.000, 291.000),
         (195.000, 245.000), (380.000, 158.000), (59.000, 134.000), (238.000, 61.000))),
    'axis equal': (
        (-37.5, 30), 'ortho', (0, 30, 0, 10, 0, 5), True, (560, 420), (73.8, 47.2, 434.0, 342.3),
        ((162.000, 330.000), (507.279, 196.902), (73.655, 271.945), (419.000, 139.000),
         (162.000, 267.000), (507.000, 134.000), (74.000, 209.000), (419.000, 76.000))),
    'axis equal in perspective': (
        (-37.5, 30), 'persp', (0, 30, 0, 10, 0, 5), True, (560, 420), (73.8, 47.2, 434.0, 342.3),
        ((158.000, 333.000), (493.333, 196.867), (76.741, 271.093), (405.000, 146.000),
         (156.000, 270.000), (496.000, 138.000), (74.000, 209.000), (407.000, 88.000))),
    'axis equal in a portrait figure': (
        (-37.5, 30), 'ortho', (0, 30, 0, 10, 0, 5), True, (420, 560), (55.6, 62.6, 325.5, 456.4),
        ((122.000, 365.000), (380.279, 265.902), (55.655, 321.945), (314.000, 223.000),
         (122.000, 318.000), (380.000, 219.000), (56.000, 275.000), (314.000, 176.000))),
}
# fmt: on


def _three_dimensional_axes(view, projection, limits, equal=False, figsize=(6.4, 4.8), box_aspect=None):
    """A drawn 3-D axes at MATLAB's default Position, as a port writes MATLAB's view, projection, limits and box."""
    fig = kfigure(figsize=figsize)
    ax = fig.add_axes(MATLAB_BOX, projection='3d')
    assert isinstance(ax, Axes3D)
    x0, x1, y0, y1, z0, z1 = limits
    corners = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], dtype=float)
    ax.plot(corners[:, 0], corners[:, 1], corners[:, 2], 'o')
    ax.set_xlim(x0, x1, view_margin=0.0)
    ax.set_ylim(y0, y1, view_margin=0.0)
    ax.set_zlim(z0, z1, view_margin=0.0)
    if equal:
        ax.set_aspect('equal')
    if box_aspect is not None:
        ax.set_box_aspect(box_aspect)
    ax.view_init(elev=view[1], azim=view[0] - 90.0)
    if projection == 'ortho':
        ax.set_proj_type('ortho')
    else:
        ax.set_proj_type('persp', focal_length=np.linalg.norm(ax.get_box_aspect()) / 2)
    fig.canvas.draw()
    return fig, ax, corners


def _drawn_in_the_axes_box(fig, ax, points):
    """Where points fall in an axes' box, as fractions of its width and its height from its lower left corner."""
    screen_x, screen_y, _ = proj3d.proj_transform(points[:, 0], points[:, 1], points[:, 2], ax.M)
    display = ax.transData.transform(np.column_stack([screen_x, screen_y]))
    box = ax.get_position(original=True).transformed(fig.transFigure)
    return (display - [box.x0, box.y0]) / [box.width, box.height]


@pytest.mark.parametrize('case', list(MATLAB_BOXES))
def test_a_three_dimensional_box_is_drawn_where_matlab_draws_it(case):
    """The box's corners land in the axes' box where MATLAB's do, to within a hundredth of its width and height.

    MATLAB stretches a box whose aspect no caller set: its image is a cube's,
    stretched across and down until its height fills the axes and its width
    is what an orthographic image of the cube would fill. A box under axis
    equal keeps its proportions, at the largest size that fits the axes. In
    both the box's centre is the axes' centre. matplotlib draws a 4:4:3 box at
    one size, in a square in the middle of the axes.
    """
    view, projection, limits, equal, figure_size, pixel_position, marks = MATLAB_BOXES[case]
    figsize = (6.4, 4.8) if figure_size[0] > figure_size[1] else (4.8, 6.4)
    fig, ax, corners = _three_dimensional_axes(view, projection, limits, equal, figsize)

    left, bottom, width, height = pixel_position
    columns, rows = np.array(marks).T
    matlab = np.column_stack([(columns + 0.5 - left) / width, (figure_size[1] - rows + 1.5 - bottom) / height])
    np.testing.assert_allclose(_drawn_in_the_axes_box(fig, ax, corners), matlab, rtol=0.0, atol=0.01)


# The vertical edge MATLAB R2025b draws the z axis on, for views given as view(az, el), named by the signs of its x
# and y from the box's centre: the edge the z label sits by, on a unit cube with every aspect automatic
# fmt: off
MATLAB_Z_EDGES = {
    ((-150, 30), 'ortho'): '++', ((-60, 30), 'ortho'): '-+', ((30, 30), 'ortho'): '--', ((120, 30), 'ortho'): '+-',
    ((80, 15), 'ortho'): '--', ((230, 15), 'ortho'): '++', ((-150, -30), 'ortho'): '++', ((30, -30), 'ortho'): '--',
    ((120, 60), 'ortho'): '+-', ((-80, 10), 'ortho'): '-+', ((-120, 15), 'persp'): '++', ((-60, 15), 'persp'): '-+',
    ((60, 15), 'persp'): '--', ((150, 15), 'persp'): '+-',
}
# fmt: on


def _z_axis_edge(ax, corners):
    """The vertical edge of the box the z axis is drawn on, named by the signs of its x and y from the centre."""
    centre = corners.mean(axis=0)
    line_x, line_y = ax.zaxis.line.get_data()
    drawn = np.column_stack([line_x, line_y])
    for corner in corners[:4]:
        ends = np.array([[corner[0], corner[1], corners[:, 2].min()], [corner[0], corner[1], corners[:, 2].max()]])
        screen_x, screen_y, _ = proj3d.proj_transform(ends[:, 0], ends[:, 1], ends[:, 2], ax.M)
        edge = np.column_stack([screen_x, screen_y])
        if any(np.allclose(ends_in_order, drawn, rtol=0.0, atol=1e-9) for ends_in_order in (edge, edge[::-1])):
            return ''.join('+' if corner[k] > centre[k] else '-' for k in (0, 1))
    return None


@pytest.mark.parametrize('view, projection', list(MATLAB_Z_EDGES))
def test_the_z_axis_is_drawn_on_matlabs_edge(view, projection):
    """MATLAB draws z on the vertical edge furthest left on the screen, from above and from below.

    matplotlib draws it on the edge at the near x and the far y, which is on
    the right of the box for half of all azimuths.
    """
    fig, ax, corners = _three_dimensional_axes(view, projection, (0, 1, 0, 1, 0, 1))
    assert _z_axis_edge(ax, corners) == MATLAB_Z_EDGES[(view, projection)]


# The same, for a box of the caller's, pbaspect([1 5 1]), orthographic
# fmt: off
MATLAB_Z_EDGES_LONG_BOX = {(-130, 15): '++', (-50, 15): '-+', (30, 15): '--', (130, 15): '+-'}
# fmt: on


@pytest.mark.parametrize('view', list(MATLAB_Z_EDGES_LONG_BOX))
def test_the_z_axis_of_a_box_of_the_callers_is_drawn_on_matlabs_edge(view):
    """A box five times as long in y as in x and z takes the same rule: z on its vertical edge furthest left."""
    fig, ax, corners = _three_dimensional_axes(view, 'ortho', (0, 1, 0, 1, 0, 1), box_aspect=(1.0, 5.0, 1.0))
    assert _z_axis_edge(ax, corners) == MATLAB_Z_EDGES_LONG_BOX[view]


def test_a_box_aspect_given_when_the_axes_is_made_is_kept():
    """add_subplot(..., box_aspect=...) is the caller's box, as a later set_box_aspect is: it is not stretched."""
    fig = kfigure()
    ax = fig.add_subplot(1, 1, 1, projection='3d', box_aspect=(2.0, 1.0, 1.0))
    ax.plot([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    fig.canvas.draw()
    box = np.asarray(ax.get_box_aspect())
    np.testing.assert_allclose(box / box[1], [2.0, 1.0, 1.0], rtol=1e-12)


def test_a_z_axis_position_the_caller_sets_is_kept():
    """zaxis.set_ticks_position and set_label_position are the caller's, and the rule leaves them as set."""
    fig = kfigure()
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    ax.plot([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    ax.zaxis.set_ticks_position('both')
    ax.zaxis.set_label_position('none')
    fig.canvas.draw()
    assert ax.zaxis.get_ticks_position() == 'both'
    assert ax.zaxis.get_label_position() == 'none'


def test_a_zoom_the_caller_sets_keeps_matplotlibs_square_view():
    """set_box_aspect with a zoom is the caller's choice of size: the axes is drawn square in its box, at that zoom.

    Without one, MATLAB's default view of a cube fills the whole of MATLAB's
    default axes box, 434 by 342.3 of its pixels, and the axes is drawn there.
    """
    sizes = []
    for zoom in (1.0, 0.8):
        fig = kfigure()
        ax = fig.add_axes(MATLAB_BOX, projection='3d')
        assert isinstance(ax, Axes3D)
        ax.plot([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
        ax.view_init(elev=30, azim=-127.5)
        ax.set_proj_type('ortho')
        ax.set_box_aspect(None, zoom=zoom)
        fig.canvas.draw()
        active = ax.get_position().transformed(fig.transFigure)
        sizes.append((active.width, active.height))
    assert sizes[0][0] == pytest.approx(434.0 / 342.3 * sizes[0][1], rel=1e-9)
    assert sizes[1][0] == pytest.approx(sizes[1][1], rel=1e-9)


def test_a_title_sits_on_the_box_as_matlabs_does():
    """Three boxes under axis equal, each wider than tall, in a row of subplots, as cst_peptide_bond draws them.

    MATLAB R2025b draws each title's lowest ink 3.8 to 4.3 points above the
    box's topmost corner, in such a row and over a single box, wherever the box
    sits in its axes. Here each title's extent must start within 8 points
    above that corner. A title at the top of the axes' box would be over an
    inch above it.
    """
    fig = kfigure()
    scale_figure(np.array([2.0, 1.0]))
    gaps = []
    for column in range(3):
        ax = plt.subplot(1, 3, column + 1, projection='3d')
        assert isinstance(ax, Axes3D)
        corners = np.array([[x, y, z] for z in (0.0, 5.0) for y in (0.0, 10.0) for x in (0.0, 30.0)])
        ax.plot(corners[:, 0], corners[:, 1], corners[:, 2], 'o')
        ax.set_xlim(0.0, 30.0, view_margin=0.0)
        ax.set_ylim(0.0, 10.0, view_margin=0.0)
        ax.set_zlim(0.0, 5.0, view_margin=0.0)
        ax.set_aspect('equal')
        ax.view_init(elev=30, azim=-127.5)
        ax.set_proj_type('ortho')
        ax.set_title('Title')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        screen_x, screen_y, _ = proj3d.proj_transform(corners[:, 0], corners[:, 1], corners[:, 2], ax.M)
        box_top = ax.transData.transform(np.column_stack([screen_x, screen_y]))[:, 1].max()
        gaps.append((ax.title.get_window_extent(renderer).y0 - box_top) * 72.0 / fig.dpi)
    assert all(0.0 <= gap <= 8.0 for gap in gaps), gaps


def test_figures_not_made_here_keep_matplotlibs_three_dimensional_view():
    """A 3D axes on a figure opened with plt.figure() is drawn square in its box, as matplotlib draws it."""
    fig = plt.figure()
    ax = fig.add_axes(MATLAB_BOX, projection='3d')
    ax.plot([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    fig.canvas.draw()
    active = ax.get_position().transformed(fig.transFigure)
    assert active.width == pytest.approx(active.height, rel=1e-9)
    assert np.allclose(ax.get_box_aspect() / ax.get_box_aspect()[0], [1.0, 1.0, 0.75], rtol=1e-12, atol=0.0)


def test_a_colourbar_keeps_its_range():
    """A colourbar's axis spans its colour range, as on a figure with no rule."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    mesh = ax.pcolormesh(np.linspace(0.13, 0.87, 12).reshape(3, 4))
    colourbar = plt.colorbar(mesh, ax=ax)
    fig.canvas.draw()
    np.testing.assert_allclose(colourbar.ax.get_ylim(), (0.13, 0.87), rtol=0.0, atol=1e-12)


def test_data_a_hair_past_a_tick_round_out_to_the_next():
    """crosspol_powder_static_1's FID starts 1.6e-6 below zero on a 1e-3 step, and MATLAB's axis runs -1e-3..7e-3."""
    fid = np.r_[-1.63288585e-06, np.linspace(1.27735585e-04, 6.46201e-3, 100)]
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.plot(np.linspace(0.0, 1e-3, 101), fid)
    ax.set_xmargin(0.0)
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_ylim(), (-1e-3, 7e-3), rtol=0.0, atol=1e-15)


def _ends_are_data_or_drawn_ticks(ax, name: str) -> bool:
    """Whether each limit of an axis is an end of its data or a tick the axis draws."""
    low, high = sorted(ax.get_xlim() if name == 'x' else ax.get_ylim())
    ticks = ax.get_xticks() if name == 'x' else ax.get_yticks()
    data = ax.dataLim.intervalx if name == 'x' else ax.dataLim.intervaly
    tolerance = 1e-9 * (high - low)
    for end in (low, high):
        at_data = np.any(np.abs(np.asarray(data) - end) <= tolerance)
        on_tick = np.any(np.abs(ticks - end) <= tolerance)
        if not (at_data or on_tick):
            return False
    return True


def test_rounded_limits_are_ticks_the_axis_draws():
    """triple_dy_levels' levels run -614.6..-597.6: neither limit may fall between the ticks the axis labels."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    field = np.linspace(0.0, 1.0, 50)
    ax.plot(field, np.c_[np.linspace(-606.0, -597.6, 50), np.linspace(-606.0, -614.6, 50)])
    ax.tick_params(labelsize=12)
    fig.canvas.draw()
    assert _ends_are_data_or_drawn_ticks(ax, 'y')
    assert _ends_are_data_or_drawn_ticks(ax, 'x')


def test_an_axis_without_room_for_the_ticks_ends_at_its_data():
    """Data the axis' ticks would cover only with one interval more than it has room for end it at the data."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.plot([0.0, 1.0], [-0.1, 17.9])
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_ylim(), (-0.1, 17.9), rtol=0.0, atol=1e-12)
    assert _ends_are_data_or_drawn_ticks(ax, 'y')


def test_the_side_reaching_further_ends_at_the_data_first():
    """frydman_pump_b's second panel on an axis with room for six intervals: at the data below, on 1.5e-5 above."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    time_points = np.arange(1.0, 641.0)
    ax.plot(time_points, np.c_[np.linspace(-1.01735335e-08, 0.0, 640), np.linspace(0.0, 1.277862494e-05, 640)])
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_ylim(), (-1.01735335e-08, 1.5e-5), rtol=0.0, atol=1e-15)
    assert _ends_are_data_or_drawn_ticks(ax, 'y')


def test_ticks_too_coarse_to_fall_within_the_data_do_not_end_the_axis():
    """cavity_binomial_safe's first panel, 20..80 MHz on an axis with room for one interval: MATLAB's x runs 20..80."""
    fig = kfigure()
    ax = plt.subplot(1, 3, 1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=1, steps=[1, 2, 2.5, 5, 10]))
    ax.semilogy(np.linspace(20.0, 80.0, 61), np.logspace(-9.0, -4.8, 61))
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_xlim(), (20.0, 80.0), rtol=0.0, atol=1e-12)
    assert np.sum((ax.get_xticks() >= 20.0) & (ax.get_xticks() <= 80.0)) >= 2


def test_a_log_axis_rounds_out_by_at_most_a_quarter_of_the_span():
    """MATLAB, measured: data 10^-0.1..10^3 end at the data, 10^-0.2..10^3 on 0.1, and 0.0033..0.33 run 0.0033..1."""
    cases = [((-0.1, 3.0), (10.0**-0.1, 1000.0)), ((-0.2, 3.0), (0.1, 1000.0)), ((-0.15, 3.2), (10.0**-0.15, 1e4))]
    for (low, high), matlab in cases:
        fig = kfigure()
        ax = plt.subplot(1, 1, 1)
        ax.semilogy(np.arange(200.0), np.logspace(low, high, 200))
        fig.canvas.draw()
        np.testing.assert_allclose(ax.get_ylim(), matlab, rtol=1e-12)
        plt.close(fig)
    fig = kfigure()
    scale_figure(np.array([1.75, 0.75]))
    ax = plt.subplot(1, 2, 2)
    ax.semilogx(3.3e-9 * np.array([1e6, 3e6, 1e7, 3e7, 1e8]), [2e-4, 1e-4, 5e-5, 2e-5, 1e-6], '-o')
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_xlim(), (0.0033, 1.0), rtol=1e-12)


@pytest.mark.parametrize(
    ('centres', 'width', 'matlab'),
    [
        ([1.0, 2.0, 3.0], 0.8, (-0.2, 4.2)),
        ([1.0, 2.0, 3.0], 0.5, (-0.05, 4.05)),
        ([5.0], 0.8, (3.8, 6.2)),
        (list(np.linspace(200.0, 800.0, 20)), 0.8 * 600.0 / 19.0, (162.10526315789474, 837.8947368421053)),
    ],
)
def test_bars_end_their_axis_beyond_the_outer_bars(centres, width, matlab):
    """MATLAB's bar ends the axis its bars stand along 0.8 of their spacing past the outer bar edges."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.bar(centres, np.linspace(0.9, 0.3, len(centres)), width=width)
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_xlim(), matlab, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(ax.get_ylim(), (0.0, 0.9), rtol=0.0, atol=1e-12)


def test_bars_and_a_line_take_the_hull_of_both():
    """A line past the bars' own limits ends the axis at the line's data, as MATLAB's does (-0.2..5)."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.bar([1.0, 2.0, 3.0], [0.3, 0.6, 0.9])
    ax.plot([0.0, 5.0], [0.5, 0.5])
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_xlim(), (-0.2, 5.0), rtol=0.0, atol=1e-12)


def test_a_histogram_keeps_matplotlibs_limits_along_its_bars():
    """Bars that touch, as plt.hist draws them, keep matplotlib's limits there: MATLAB's histogram was not measured."""
    samples = np.linspace(-1.0, 1.0, 101) ** 3
    limits = []
    for make_figure in (kfigure, plt.figure):
        fig = make_figure()
        ax = fig.add_subplot(1, 1, 1)
        ax.hist(samples, bins=12)
        fig.canvas.draw()
        limits.append(ax.get_xlim())
    np.testing.assert_allclose(limits[0], limits[1], rtol=0.0, atol=1e-12)


def test_axis_equal_starts_from_the_data():
    """plot; axis equal on a spiral with y data -41.745..42.270: MATLAB's y is the data, and x widens about it."""
    fraction = np.linspace(0.0, 1.0, 4000)
    radius, angle = 42.0 * np.sqrt(fraction), 32.0 * np.pi * np.sqrt(fraction)
    across, down = radius * np.cos(angle), radius * np.sin(angle)
    down = -41.745 + (down - down.min()) * (42.270 + 41.745) / (down.max() - down.min())
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.plot(across, down, 'b-')
    plt.axis('equal')
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_ylim(), (-41.745, 42.270), rtol=0.0, atol=1e-9)
    low, high = ax.get_xlim()
    assert (low < across.min()) and (high > across.max())
    assert 0.5 * (low + high) == pytest.approx(0.5 * (across.min() + across.max()), abs=1e-9)


def test_a_legend_inside_its_axes_does_not_move_the_boxes():
    """Long legends inside two side-by-side panels, as transmon_grape_leakage has, leave the boxes where they were."""
    positions = []
    for with_legends in (False, True):
        fig = kfigure()
        axes = [plt.subplot(1, 2, column + 1) for column in range(2)]
        for ax, corner in zip(axes, ('lower right', 'upper left')):
            for curve in range(4):
                ax.plot([0.25, 6.0], [0.1 * curve, 1.0], label=f'time-averaged fidelity, leakage penalty {curve}')
            ax.set_xlabel('time, ns')
            if with_legends:
                ax.legend(loc=corner)
        fig.canvas.draw()
        positions.append([ax.get_position().bounds for ax in axes])
        plt.close(fig)
    np.testing.assert_allclose(positions[1], positions[0], rtol=0.0, atol=1e-12)


def test_a_legend_outside_its_axes_is_given_room():
    """A legend anchored outside the box, as MATLAB's 'northeastoutside', still narrows the box to fit."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.plot([0.0, 1.0], [0.0, 1.0], label='a rather long legend entry')
    legend = ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert legend.get_window_extent(renderer).x1 <= fig.bbox.x1 + 0.5
    assert ax.get_position().x1 < MATLAB_BOX[0] + MATLAB_BOX[2]


def test_a_grid_keeps_matlabs_pitch_when_labels_need_more_room():
    """Two stacked panels with big x labels: MATLAB keeps its default pitch and one box size, and shortens the boxes."""
    fig = kfigure()
    axes = [plt.subplot(2, 1, row + 1) for row in range(2)]
    for ax in axes:
        ax.plot([0.0, 1.0], [0.0, 1.0])
        ax.set_xlabel('chemical shift, ppm', fontsize=24)
    fig.canvas.draw()
    upper, lower = (ax.get_position() for ax in axes)
    default_height = MATLAB_BOX[3] / (2.0 + 0.385)
    assert upper.y0 - lower.y0 == pytest.approx(1.385 * default_height, abs=1e-9)
    assert upper.height == pytest.approx(lower.height, abs=1e-12)
    assert upper.height < default_height
    assert upper.y1 == pytest.approx(MATLAB_BOX[1] + MATLAB_BOX[3], abs=1e-9)
    renderer = fig.canvas.get_renderer()
    assert axes[0].get_tightbbox(renderer).y0 > lower.y1 * fig.bbox.height


def test_limits_stay_on_drawn_ticks_when_the_layout_shrinks_the_axes():
    """Big titles shrink four stacked panels at the draw; each axis still ends on a drawn tick or at its data."""
    fig = kfigure()
    scale_figure(np.array([1.0, 2.0]))
    axes = [plt.subplot(4, 1, row + 1) for row in range(4)]
    for row, ax in enumerate(axes):
        ax.plot([0.0, 8.0], [0.4289823591 + 0.01 * row, 0.6172133998])
        ax.set_title('trace', fontsize=26)
        ax.set_xlabel('time, seconds', fontsize=20)
    fig.canvas.draw()
    for ax in axes:
        assert _ends_are_data_or_drawn_ticks(ax, 'y')


def test_an_axis_with_its_ticks_removed_ends_on_the_automatic_ticks():
    """Spectra stacked one by one under set(gca,'YTick',{}): MATLAB's axis runs -3..1 around data of -2.67..0.67."""
    fig = kfigure()
    scale_figure(np.array([1.0, 2.0]))
    ax = plt.subplot(1, 1, 1)
    frequencies = np.linspace(2303.0, 2322.0, 381)
    for n in range(8):
        ax.plot(frequencies, np.exp(-((frequencies - 2312.5) ** 2)) - (n + 1) / 3)
        ax.set_xlim(2303.0, 2322.0)
        ax.set_yticks([])
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_ylim(), (-3.0, 1.0), rtol=0.0, atol=1e-12)
    assert len(ax.get_yticks()) == 0


def test_ticks_the_caller_places_do_not_move_the_limits():
    """Ticks placed before the data are drawn where placed; the limits are the automatic ticks around the data."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.set_xticks([0.5, 1.5])
    ax.plot([0.1, 1.9], [-1.0, 1.0])
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_xlim(), (0.0, 2.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(ax.get_xticks(), (0.5, 1.5), rtol=0.0, atol=1e-12)


def test_an_axis_no_locator_rounds_keeps_matplotlibs_limits():
    """A category axis, and a log axis whose ticks the caller fixed, have no ticks to round to: matplotlib's stand."""
    limits = []
    for make_figure in (kfigure, plt.figure):
        fig = make_figure()
        categories = fig.add_subplot(1, 2, 1)
        categories.plot(['first', 'second', 'third'], [1.0, 2.0, 3.0])
        fixed_log = fig.add_subplot(1, 2, 2)
        fixed_log.set_yscale('log')
        fixed_log.set_yticks([10.0, 100.0])
        fixed_log.plot([0.0, 1.0], [3.0, 700.0])
        fig.canvas.draw()
        limits.append((categories.get_xlim(), fixed_log.get_ylim()))
    np.testing.assert_allclose(limits[0][0], limits[1][0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(limits[0][1], limits[1][1], rtol=1e-12, atol=0.0)


# The line width of every plot, xline, yline, stairs, errorbar, contour and mesh line in MATLAB R2025b, in points
MATLAB_LINE_WIDTH = 0.5

# The minus sign matplotlib writes, U+2212
MINUS = chr(8722)


def _factor(exponent: int) -> str:
    """The offset text of a common exponent, as matplotlib's mathtext writes it with its minus sign."""
    return r'$\times\mathdefault{10^{%s}}$' % str(exponent).replace('-', MINUS)


def _tick_label_boxes(fig, axis) -> list:
    """The drawn boxes of an axis' visible tick labels, left to right or bottom to top."""
    renderer = fig.canvas.get_renderer()
    low, high = sorted(axis.get_view_interval())
    labels = [
        tick.label1 for tick in axis.get_major_ticks() if low <= tick.get_loc() <= high and tick.label1.get_text()
    ]
    boxes = [label.get_window_extent(renderer) for label in labels]
    return sorted(boxes, key=lambda box: box.x0 if axis.axis_name == 'x' else box.y0)


def test_lines_default_to_matlabs_half_point():
    """plot, step, axhline, axvline, errorbar (lines, caps), contour and 3-D lines: 0.5 pt; a caller's width stands."""
    with matplotlib.rc_context({'lines.linewidth': 1.5}):
        fig = kfigure()
        ax = fig.add_subplot(1, 2, 1)
        plain = ax.plot([0.0, 1.0], [0.0, 1.0])[0]
        stepped = ax.step([0.0, 1.0], [1.0, 0.0])[0]
        horizontal = ax.axhline(0.5)
        vertical = ax.axvline(0.5)
        bars = ax.errorbar([0.2, 0.4], [0.3, 0.6], yerr=0.1, capsize=3)
        contours = ax.contour(np.arange(16.0).reshape(4, 4))
        given = ax.plot([0.0, 1.0], [1.0, 0.0], lw=2.0)[0]
        later = ax.plot([0.0, 1.0], [0.2, 0.8])[0]
        later.set_linewidth(3.0)
        solid = fig.add_subplot(1, 2, 2, projection='3d')
        spatial = solid.plot([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])[0]
        fig.canvas.draw()
    for line in (plain, stepped, horizontal, vertical, bars.lines[0], spatial):
        assert line.get_linewidth() == pytest.approx(MATLAB_LINE_WIDTH)
    for collection in bars.lines[2]:
        assert collection.get_linewidths()[0] == pytest.approx(MATLAB_LINE_WIDTH)
    for cap in bars.lines[1]:
        assert cap.get_markeredgewidth() == pytest.approx(MATLAB_LINE_WIDTH)
    np.testing.assert_allclose(contours.get_linewidths(), MATLAB_LINE_WIDTH)
    assert given.get_linewidth() == pytest.approx(2.0)
    assert later.get_linewidth() == pytest.approx(3.0)


def test_markers_are_hollow_unless_a_face_is_given():
    """MATLAB's markers are hollow, edged in the line's colour as wide as the line; '.' and a given face stay filled."""
    with matplotlib.rc_context({'lines.markeredgewidth': 1.0}):
        fig = kfigure()
        ax = fig.add_subplot(1, 1, 1)
        circles = ax.plot([0.0, 1.0], [0.0, 1.0], 'ro')[0]
        squares = ax.plot([0.0, 1.0], [1.0, 0.0], 's-', mfc='g')[0]
        dots = ax.plot([0.0, 1.0], [0.5, 0.5], '.')[0]
        fig.canvas.draw()
    assert circles.get_markerfacecolor() == 'none'
    assert matplotlib.colors.same_color(circles.get_markeredgecolor(), 'r')
    assert circles.get_markeredgewidth() == pytest.approx(MATLAB_LINE_WIDTH)
    assert matplotlib.colors.same_color(squares.get_markerfacecolor(), 'g')
    assert dots.get_markerfacecolor() != 'none'


@pytest.mark.parametrize(
    'limits, offset, labels',
    [
        ((0.0, 2.5e-5), _factor(-5), ['0.0', '0.5', '1.0', '1.5', '2.0', '2.5']),
        ((0.0, 0.015), '', ['0.000', '0.005', '0.010', '0.015']),
        ((0.0, 3e4), _factor(4), ['0.0', '0.5', '1.0', '1.5', '2.0', '2.5', '3.0']),
        ((1000.1, 1000.5), '', ['1000.1', '1000.2', '1000.3', '1000.4', '1000.5']),
    ],
)
def test_a_common_exponent_is_written_as_matlab_writes_it(limits, offset, labels):
    """MATLAB's x10^n for these limits (measured in R2025b), in mathtext, with matplotlib's ticks and decimals."""
    fig = kfigure()
    ax = fig.add_subplot(1, 1, 1)
    ax.plot([0.0, 1.0], limits)
    ax.set_ylim(*limits)
    ax.set_yticks(np.linspace(limits[0], limits[1], len(labels)))
    fig.canvas.draw()
    assert ax.yaxis.get_offset_text().get_text() == offset
    assert [label.get_text().replace(MINUS, '-') for label in ax.get_yticklabels()] == labels


def test_the_exponent_follows_the_limits_and_a_formatter_of_the_callers_stands():
    """frydman_pump_a's second panel takes MATLAB's x10^-6; a caller's formatter, or settings, stand as matplotlib's."""
    fig = kfigure()
    panel = fig.add_subplot(1, 3, 1)
    panel.plot([0.0, 1.0], [-2.04e-9, 2e-5])
    panel.set_ylim(-2.04e-9, 2e-5)
    fixed = fig.add_subplot(1, 3, 2)
    fixed.plot([0.0, 1.0], [0.0, 2.5e-5])
    fixed.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.1e'))
    pinned = fig.add_subplot(1, 3, 3)
    pinned.plot([0.0, 1.0], [0.0, 0.015])
    pinned.yaxis.get_major_formatter().set_powerlimits((-3, -3))
    fig.canvas.draw()
    assert panel.yaxis.get_offset_text().get_text() == _factor(-6)
    assert fixed.yaxis.get_offset_text().get_text() == ''
    assert pinned.yaxis.get_offset_text().get_text() == '1e' + MINUS + '3'


def test_ticks_thin_only_where_their_labels_would_overlap():
    """cpmg_echo_train's x axis at 12 pt loses ticks until its labels clear; a clear axis keeps matplotlib's ticks."""
    fig = kfigure()
    crowded = fig.add_subplot(1, 1, 1)
    crowded.plot([0.0, 0.0225], [0.0, 1.0])
    crowded.set_xlim(0.0, 0.0225)
    crowded.tick_params(labelsize=12)
    fig.canvas.draw()
    boxes = _tick_label_boxes(fig, crowded.xaxis)
    assert len(boxes) >= 3
    assert all(later.x0 >= earlier.x1 for earlier, later in zip(boxes, boxes[1:]))

    ticks = []
    for make_figure in (kfigure, plt.figure):
        other = make_figure()
        clear = other.add_subplot(1, 1, 1)
        clear.plot([0.0, 1.0], [0.0, 1.0])
        clear.set_xlim(0.0, 1.0)
        other.canvas.draw()
        ticks.append(clear.get_xticks())
    np.testing.assert_allclose(ticks[0], ticks[1], rtol=0.0, atol=1e-12)


def test_texts_take_matlabs_sizes_and_a_bold_title():
    """Labels 1.1 times the 10 pt tick labels, a bold title 1.1 times them, however set; a caller's size stands."""
    fig = kfigure()
    ax = fig.add_subplot(1, 1, 1)
    ax.set_xlabel('time, s')
    plt.ylabel('signal')
    plt.title('plain title')
    fig.canvas.draw()
    assert ax.xaxis.get_ticklabels()[0].get_fontsize() == pytest.approx(10.0)
    assert ax.xaxis.label.get_fontsize() == pytest.approx(11.0)
    assert ax.yaxis.label.get_fontsize() == pytest.approx(11.0)
    assert ax.title.get_fontsize() == pytest.approx(11.0)
    assert ax.title.get_fontweight() == 'bold'
    ax.set_title('given', fontsize=14, fontweight='normal')
    ax.set_xlabel('given', fontsize=8)
    fig.canvas.draw()
    assert (ax.title.get_fontsize(), ax.title.get_fontweight()) == (pytest.approx(14.0), 'normal')
    assert ax.xaxis.label.get_fontsize() == pytest.approx(8.0)


@pytest.mark.parametrize('rows, scale, size', [(2, 1.0, 9.0), (3, 1.0, 8.5), (4, 1.0, 8.0), (2, 2.0, 10.0)])
def test_small_subplots_shrink_their_text_as_matlabs_do(rows, scale, size):
    """MATLAB R2025b's subplot(rows,1,k) font sizes, measured: 9, 8.5 and 8 pt, and 10 in a figure twice as tall."""
    fig = kfigure()
    scale_figure(np.array([1.0, scale]))
    axes = [plt.subplot(rows, 1, k) for k in range(1, rows + 1)]
    for ax in axes:
        ax.plot([0.0, 1.0], [0.0, 1.0])
        ax.set_title('panel')
    fig.canvas.draw()
    for ax in axes:
        assert ax.xaxis.get_ticklabels()[0].get_fontsize() == pytest.approx(size)
        assert ax.xaxis.label.get_fontsize() == pytest.approx(1.1 * size)
    assert axes[-1].title.get_fontsize() == pytest.approx(1.1 * size)


# The views, as view(az, el), that face the box square-on, where two vertical edges coincide on the screen
AXIS_ALIGNED_VIEWS = [(az, el) for az in (0, 90, 180, 270) for el in (30, -30)]


@pytest.mark.parametrize('view', AXIS_ALIGNED_VIEWS)
def test_the_z_axis_is_drawn_on_the_left_where_two_edges_coincide(view):
    """Seen square-on, MATLAB draws z on the left of the box, its tick labels further left.

    Two vertical edges then coincide on the screen, and matplotlib's choice of
    the edge at a ruler position follows the rounding of the two planes' depths:
    the position that names the left edge in exact arithmetic can draw z on the
    right of the box.
    """
    fig, ax, corners = _three_dimensional_axes(view, 'ortho', (0, 1, 0, 1, 0, 1))
    screen_x, screen_y, _ = proj3d.proj_transform(corners[:, 0], corners[:, 1], corners[:, 2], ax.M)
    left_of_box = ax.transData.transform(np.column_stack([screen_x, screen_y]))[:, 0].min()
    line_x, line_y = ax.zaxis.line.get_data()
    drawn = ax.transData.transform(np.column_stack([line_x, line_y]))[:, 0]
    np.testing.assert_allclose(drawn, left_of_box, rtol=0.0, atol=1e-6)
    low, high = ax.get_zlim()
    labels = [tick.label1 for tick in ax.zaxis.get_major_ticks() if low <= tick.get_loc() <= high]
    assert labels
    anchors = ax.transData.transform([label.get_position() for label in labels])[:, 0]
    assert np.all(anchors < left_of_box), (anchors, left_of_box)


# The edges MATLAB R2025b draws the x and y rulers on, for views given as view(az, el), named by the signs from the
# box's centre of the x ruler's y and z and of the y ruler's x and z: the edges their labels sit by, on a unit cube
# fmt: off
MATLAB_XY_EDGES = {
    (-150, -30): ('--', '+-'), (-60, -30): ('+-', '+-'), (30, -30): ('+-', '--'), (120, -30): ('--', '--'),
    (-150, 30): ('+-', '--'), (-60, 30): ('--', '--'), (30, 30): ('--', '+-'), (120, 30): ('+-', '+-'),
}
# fmt: on


def _ruler_edge(ax, name, corners):
    """The edge of the box a ruler is drawn on, named by the signs of its other two coordinates from the centre."""
    index = 'xyz'.index(name)
    others = [k for k in range(3) if k != index]
    centre = corners.mean(axis=0)
    line_x, line_y = getattr(ax, f'{name}axis').line.get_data()
    drawn = np.column_stack([line_x, line_y])
    for first in (corners[:, others[0]].min(), corners[:, others[0]].max()):
        for second in (corners[:, others[1]].min(), corners[:, others[1]].max()):
            ends = np.zeros((2, 3))
            ends[:, index] = (corners[:, index].min(), corners[:, index].max())
            ends[:, others[0]], ends[:, others[1]] = first, second
            screen_x, screen_y, _ = proj3d.proj_transform(ends[:, 0], ends[:, 1], ends[:, 2], ax.M)
            edge = np.column_stack([screen_x, screen_y])
            if any(np.allclose(ends_in_order, drawn, rtol=0.0, atol=1e-9) for ends_in_order in (edge, edge[::-1])):
                return ''.join('+' if value > centre[k] else '-' for value, k in zip((first, second), others))
    return None


@pytest.mark.parametrize('view', list(MATLAB_XY_EDGES))
def test_the_x_and_y_axes_are_drawn_on_matlabs_bottom_edges(view):
    """MATLAB draws x and y on the box's bottom face, from above and from below.

    From above that is where matplotlib draws them too. From below matplotlib
    moves both rulers to the top face; MATLAB keeps each on the bottom face's
    edge that is lower on the screen.
    """
    fig, ax, corners = _three_dimensional_axes(view, 'ortho', (0, 1, 0, 1, 0, 1))
    assert (_ruler_edge(ax, 'x', corners), _ruler_edge(ax, 'y', corners)) == MATLAB_XY_EDGES[view]


def test_x_and_y_axis_positions_the_caller_sets_are_kept():
    """xaxis and yaxis set_ticks_position and set_label_position are the caller's, and the rule leaves them as set."""
    fig = kfigure()
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    ax.plot([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    ax.view_init(elev=-30, azim=-127.5)
    ax.xaxis.set_ticks_position('upper')
    ax.yaxis.set_label_position('both')
    fig.canvas.draw()
    assert ax.xaxis.get_ticks_position() == 'upper'
    assert ax.yaxis.get_label_position() == 'both'


@pytest.mark.parametrize('view', [(-37.5, 30), (45, 30), (-37.5, -30)])
def test_the_x_and_y_axes_stay_at_the_bottom_of_the_screen_where_z_runs_downwards(view):
    """With z reversed, MATLAB still draws x and y on the edges at the bottom of the screen.

    Those edges then belong to the face at the top of the z limits, which
    matplotlib calls the upper position: the lower one would put both rulers,
    their tick labels and their axis labels on top of the box.
    """
    fig = kfigure()
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    ax.plot([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    ax.zaxis.set_inverted(True)
    ax.view_init(elev=view[1], azim=view[0] - 90.0)
    ax.set_proj_type('ortho')
    fig.canvas.draw()
    limits = [ax.get_xlim(), ax.get_ylim(), ax.get_zlim()]
    corners = np.array([[x, y, z] for x in limits[0] for y in limits[1] for z in limits[2]], dtype=float)
    _, corner_y, _ = proj3d.proj_transform(corners[:, 0], corners[:, 1], corners[:, 2], ax.M)
    middle = 0.5 * (corner_y.min() + corner_y.max())
    for axis in (ax.xaxis, ax.yaxis):
        _, line_y = axis.line.get_data()
        assert np.mean(line_y) < middle, (axis.axis_name, np.mean(line_y), middle)


def _pixel_on_edge(fig, ax, ends, share=0.5):
    """The darkest grey level drawn within a pixel of a point a share of the way along a box edge."""
    point = ends[0] + share * (ends[1] - ends[0])
    screen_x, screen_y, _ = proj3d.proj_transform(point[:1], point[1:2], point[2:], ax.M)
    column, row_from_bottom = ax.transData.transform([[screen_x[0], screen_y[0]]])[0]
    image = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].astype(float).mean(axis=2)
    row = image.shape[0] - row_from_bottom
    return float(image[int(row) - 1 : int(row) + 2, int(column) - 1 : int(column) + 2].min())


def _box_figure(box_on, limits=(0.0, 1.07)):
    """A drawn unit-ish cube seen from MATLAB's default view, with the grid on, and kgrid's box where asked."""
    fig = kfigure()
    ax = fig.add_axes(MATLAB_BOX, projection='3d')
    assert isinstance(ax, Axes3D)
    ax.plot([0.1, 0.9], [0.1, 0.9], [0.1, 0.9], linestyle='none', marker='.')
    ax.set_xlim(*limits, view_margin=0.0)
    ax.set_ylim(*limits, view_margin=0.0)
    ax.set_zlim(*limits, view_margin=0.0)
    ax.view_init(elev=30, azim=-127.5)
    ax.set_proj_type('ortho')
    if box_on:
        kgrid(ax)
    else:
        ax.grid(True)
    fig.canvas.draw()
    return fig, ax


def test_three_dimensional_panes_are_the_axes_colour():
    """MATLAB fills the three back planes with the axes' colour, white, and draws no edge of a pane's own.

    matplotlib shades them in three greys at half opacity, which darkens a
    translucent surface drawn over them.
    """
    fig, ax = _box_figure(box_on=False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        np.testing.assert_allclose(axis.pane.get_facecolor(), (1.0, 1.0, 1.0, 1.0), rtol=0.0, atol=1e-12)
        assert axis.pane.get_edgecolor()[3] == 0.0


def test_a_box_that_is_on_draws_the_back_planes_edges_over_the_grid():
    """box on (kgrid) draws the edges of the three back planes in the rulers' colour; with the box off none is drawn.

    From MATLAB's default view the back planes meet at the corner of the
    largest x and y. The vertical edge there is also an x and a y grid line
    where the limit is a tick (0..1), and MATLAB draws the box over the grid.
    Off the ticks (0..1.07) the top edge of the back plane of y is no grid line,
    and without the box nothing is drawn there.
    """
    on_ticks = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    for box_on, darkest in ((True, 80.0), (False, None)):
        fig, ax = _box_figure(box_on, limits=(0.0, 1.0))
        level = _pixel_on_edge(fig, ax, on_ticks)
        if darkest is not None:
            assert level < darkest, level
        else:
            assert level > 120.0, level
    off_ticks = np.array([[0.0, 1.07, 1.07], [1.07, 1.07, 1.07]])
    fig, ax = _box_figure(box_on=True)
    assert _pixel_on_edge(fig, ax, off_ticks) < 80.0
    fig, ax = _box_figure(box_on=False)
    assert _pixel_on_edge(fig, ax, off_ticks) > 240.0


# The curve of four MATLAB R2025b probes: xs=linspace(0,0.5,11); ys=(xs/0.5).^4
_PROBE_X = np.linspace(0.0, 0.5, 11)


@pytest.mark.parametrize(
    ('curve', 'y_limits', 'log_y', 'matlab_x_limits'),
    [
        ((_PROBE_X / 0.5) ** 4, (0.2, 1.0), False, (0.331855, 0.5)),
        ((_PROBE_X / 0.5) ** 4, (1e-3, 1.0), True, (0.08, 0.5)),
        ((_PROBE_X / 0.4) ** 4, (1e-3, 1.0), True, (0.06032, 0.4)),
        (np.concatenate([[0.0], np.linspace(2e-3, 0.9, 10)]), (1e-3, 1.0), True, (0.025, 0.5)),
    ],
)
def test_tight_x_limits_end_where_the_line_crosses_hand_set_y_limits(curve, y_limits, log_y, matlab_x_limits):
    """R2025b, `plot(xs,ys); ylim(...); xlim tight`: XLim runs over the parts of the line that the y limits show.

    Each end is a point inside the y limits or the straight-line crossing of a
    limit, on a linear and on a logarithmic y axis alike. The four XLim values
    are MATLAB's own, read from `get(gca,'XLim')`.
    """
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.plot(_PROBE_X, curve)
    ax.set_ylim(*y_limits)
    if log_y:
        ax.set_yscale('log')
    ax.autoscale(enable=True, axis='x', tight=True)
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_xlim(), matlab_x_limits, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(ax.get_ylim(), y_limits, rtol=0.0, atol=1e-12)


def _two_region_spectrum():
    """A line whose points between x=2255 and x=2355 run from -0.002273 to 0.071036, and to 0.633 elsewhere."""
    x_values = np.array([600.0, 650.0, 700.0, 2250.0, 2260.0, 2300.0, 2350.0, 2360.0])
    y_values = np.array([0.0, 0.633068, 0.0, 0.0, -0.002273, 0.071036, 0.01, 0.0])
    return x_values, y_values


def test_automatic_y_limits_fit_the_data_inside_hand_set_x_limits():
    """R2025b on anti_difluorobutane's data: `ylim` is [-0.1 0.7] before `xlim([2255 2355])` and [-0.01 0.08] after.

    The points inside the window run from -0.002273 to 0.071036, and the
    largest point outside it is 0.633068; `YLimMode` stays `auto`.
    """
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.plot(*_two_region_spectrum(), 'o')
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_ylim(), (-0.1, 0.7), rtol=0.0, atol=1e-12)
    ax.set_xlim(2255, 2355)
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_ylim(), (-0.01, 0.08), rtol=0.0, atol=1e-12)
    assert ax.get_autoscaley_on()


def test_x_limits_set_before_the_plot_fit_y_to_the_window_too():
    """The order of `xlim` and `plot` does not matter: the y axis is fitted when it is next drawn."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.set_xlim(2255, 2355)
    ax.plot(*_two_region_spectrum(), 'o')
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_ylim(), (-0.01, 0.08), rtol=0.0, atol=1e-12)


def test_markers_alone_count_only_the_points_inside_the_window():
    """A line with no line style has no segments to cross the window, so the points outside add nothing."""
    x_values = np.array([0.0, 1.0, 2.0, 3.0])
    y_values = np.array([100.0, 1.0, 2.0, 100.0])
    readings = {}
    for style in ('o', '-'):
        fig = kfigure()
        ax = plt.subplot(1, 1, 1)
        ax.plot(x_values, y_values, style)
        ax.set_xlim(0.5, 2.5)
        ax.autoscale(enable=True, axis='y', tight=True)
        fig.canvas.draw()
        readings[style] = ax.get_ylim()
    np.testing.assert_allclose(readings['o'], (1.0, 2.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(readings['-'], (1.0, 51.0), rtol=0.0, atol=1e-12)


def test_a_margin_of_the_callers_pads_the_data_in_view():
    """plot_1d's 7% margin, with x limits set after it, is taken around the points the limits show."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.plot(*_two_region_spectrum(), 'o')
    ax.set_ymargin(0.07)
    ax.set_xlim(2255, 2355)
    fig.canvas.draw()
    span = 0.071036 - (-0.002273)
    np.testing.assert_allclose(ax.get_ylim(), (-0.002273 - 0.07 * span, 0.071036 + 0.07 * span), rtol=0.0, atol=1e-12)


def test_an_axes_with_an_image_keeps_the_whole_of_its_data():
    """Data that is not a line still counts whole: hand-set x limits leave the y limits where they were."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.imshow(np.arange(12.0).reshape(3, 4), aspect='auto')
    fig.canvas.draw()
    before = ax.get_ylim()
    ax.set_xlim(0.0, 1.0)
    fig.canvas.draw()
    assert ax.get_ylim() == before


def test_hand_set_limits_on_both_axes_are_kept():
    """Nothing is fitted where the caller set both: the limits stay as given."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.plot(*_two_region_spectrum())
    ax.set_xlim(2255, 2355)
    ax.set_ylim(-1.0, 1.0)
    fig.canvas.draw()
    assert ax.get_xlim() == (2255.0, 2355.0)
    assert ax.get_ylim() == (-1.0, 1.0)


def test_a_window_that_shows_no_data_keeps_the_whole_of_it():
    """Limits that show no part of any line leave the other axis fitted to all the data."""
    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.plot(*_two_region_spectrum(), 'o')
    ax.set_xlim(1000, 1100)
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_ylim(), (-0.1, 0.7), rtol=0.0, atol=1e-12)


def test_a_figure_whose_limits_were_set_by_hand_still_pickles():
    """The wrapper on set_xlim holds a name, not a bound method, so the figure survives a round trip."""
    import pickle

    fig = kfigure()
    ax = plt.subplot(1, 1, 1)
    ax.plot(*_two_region_spectrum(), 'o')
    ax.set_xlim(2255, 2355)
    fig.canvas.draw()
    restored = pickle.loads(pickle.dumps(fig))
    np.testing.assert_allclose(restored.axes[0].get_ylim(), (-0.01, 0.08), rtol=0.0, atol=1e-12)
