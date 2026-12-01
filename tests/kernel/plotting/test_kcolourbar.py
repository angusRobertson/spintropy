"""Tests for src/spintropy/kernel/plotting/kcolourbar.py: which mappable feeds the bar, where the bar is drawn, and
what a second call on the same axes does.

kcolourbar.m calls colorbar() on the current axes, which shows the current colour map over the axes' colour limits
whether or not the axes holds an image, a surface or a contour. matplotlib's plt.colorbar() raises when pyplot has no
current mappable, so a bar built on it would raise on an axes holding only lines, and on an image drawn with
ax.imshow, which pyplot does not make current. The port's bar shows the colour map and the colour limits of the
mappable it finds, and that mappable names the bar as its colorbar, as one drawn from it would.

Ground truth measured in MATLAB R2025b, with no display and so with no figure drawn:
get(groot,'factoryAxesCLim') is [0 1], the colour limits of a new axes.

colorbar() with no Location puts the bar east of the axes, outside them. Read off MATLAB's saved figures at 150 dpi,
single plot boxes 572 to 589 px wide and 308 to 517 px tall: the bar is as tall as the box and 33 px thick between
its edges whatever the box's height; it stands 15 to 16 px clear of the box when no x tick label passes the box's
right edge, and 17 to 19 px clear of the label's ink when one does; and the box, the gap and the bar together are
639 to 644 px wide however wide the gap is, so the box gives up what the gap takes. The port draws the bar 33 px
thick and 18 px right of the box or of the x axis' labels, whichever reaches further, both at 150 dpi.

A second call on axes that already have such a bar leaves one bar, in the same place, and the axes where the first
call left them. Measured in MATLAB R2025b with kcolourbar.m's own calls, under a virtual display: called two and five
times on one axes, the figure held one ColorBar after every call, at one position, and the axes' Position after the
first call did not change again; five passes of contourf, or of imagesc, each followed by the call, left one bar
after each pass, at one position, its limits following that pass's data, beside axes in one place; two panels with a
bar each kept two, and a second call on one of them left the other alone; a bar deleted gave the axes their room
back, and the next call took it again; and a southoutside bar was kept, the call's eastoutside bar drawn beside it.
MATLAB deletes the old bar and makes a new one in its place; the port keeps its bar and gives it the new colour map,
limits, label and font sizes, which looks the same.

Coverage: SCOPE31-PARTIAL -- this pins which mappable's colours the bar shows, the label, the bar's place and
thickness, and the bar a second call leaves. The tick label font size is not checked.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy import kcolourbar, kfigure

# MATLAB's bar thickness and its distance right of the box or the x axis' labels, in points: 33 and 18 px at 150 dpi
BAR_THICKNESS_POINTS = 33 * 72 / 150
BAR_SPACING_POINTS = 18 * 72 / 150


def points(pixels, fig):
    """Display pixels of a figure in points."""
    return pixels / fig.dpi * 72


def drawn_geometry(fig, ax, bar):
    """The plot box, the bar and the x axis' labels as drawn, in display pixels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    return ax.get_window_extent(renderer), bar.ax.get_window_extent(renderer), ax.xaxis.get_tightbbox(renderer)


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def test_an_axes_of_lines_gets_the_colour_map_over_the_default_colour_limits():
    """plot([0 1],[0 1]) then kcolourbar('intensity'): a bar from 0 to 1 with the label, as CLim [0 1] gives."""
    plt.figure()
    plt.plot([0, 1], [0, 1])
    bar = kcolourbar('intensity')

    assert bar.mappable.get_clim() == (0, 1)
    assert bar.ax.get_ylim() == (0, 1)
    assert bar.ax.get_ylabel() == 'intensity'
    assert bar.cmap.name == plt.get_cmap().name


def test_an_empty_axes_given_by_keyword_gets_its_own_bar():
    """The axes passed in, not the current one, loses room to the bar."""
    _, (left, right) = plt.subplots(1, 2)
    width_left = left.get_position().width
    width_right = right.get_position().width
    kcolourbar('', ax=left)

    assert left.get_position().width < width_left
    assert right.get_position().width == width_right


def shows_the_colours_of(bar, mappable):
    """Whether the bar shows the mappable's own colour map and colour limits, and the mappable names the bar."""
    return (bar.cmap is mappable.get_cmap()) and (bar.norm is mappable.norm) and (mappable.colorbar is bar)


def test_an_image_drawn_on_the_axes_itself_feeds_the_bar():
    """ax.imshow does not make the image current in pyplot, and the bar takes it from the axes."""
    _, axes = plt.subplots()
    image = axes.imshow(np.array([[8.0, 1.0], [3.0, 5.0]]))
    bar = kcolourbar('intensity', ax=axes)

    assert shows_the_colours_of(bar, image)
    assert bar.mappable.get_clim() == (1.0, 8.0)


def test_the_last_mappable_drawn_on_the_axes_feeds_the_bar():
    """Of an image and a coloured scatter drawn after it, the scatter sets the limits."""
    _, axes = plt.subplots()
    axes.imshow(np.array([[8.0, 1.0], [3.0, 5.0]]))
    points = axes.scatter([0, 1], [0, 1], c=[2.0, 4.0])
    bar = kcolourbar('', ax=axes)

    assert shows_the_colours_of(bar, points)
    assert bar.mappable.get_clim() == (2.0, 4.0)


def test_a_scatter_with_no_colour_data_is_no_mappable():
    """A scatter of one colour has no array to map, so the bar is the bare colour map."""
    _, axes = plt.subplots()
    axes.scatter([0, 1], [0, 1])
    bar = kcolourbar('', ax=axes)

    assert bar.mappable.get_clim() == (0, 1)


def test_a_current_image_feeds_the_bar_as_it_always_has():
    """The case that always worked: the image pyplot made current, here with its own colour limits."""
    plt.figure()
    image = plt.imshow(np.array([[8.0, 1.0, 6.0], [3.0, 5.0, 7.0], [4.0, 9.0, 2.0]]))
    bar = kcolourbar('intensity')

    assert shows_the_colours_of(bar, image)
    assert bar.ax.get_ylim() == (1.0, 9.0)
    assert bar.ax.get_ylabel() == 'intensity'


def test_a_current_image_on_another_axes_still_feeds_the_bar():
    """plt.gci() searches the whole figure, a recorded divergence from colorbar(), which reads the axes' own limits."""
    _, (left, right) = plt.subplots(1, 2)
    plt.sca(left)
    image = plt.imshow(np.array([[0.0, 7.0], [14.0, 21.0]]))
    plt.sca(right)
    plt.plot([0, 1], [0, 1])
    width_left = left.get_position().width
    bar = kcolourbar('')

    assert shows_the_colours_of(bar, image)
    assert left.get_position().width == width_left


def test_removing_a_bar_fed_from_another_axes_gives_the_room_back_to_its_own_axes():
    """The bar was drawn for the right-hand axes, so its removal gives the room back to those, not to the image's."""
    _, (left, right) = plt.subplots(1, 2)
    plt.sca(left)
    plt.imshow(np.array([[0.0, 7.0], [14.0, 21.0]]))
    plt.sca(right)
    plt.plot([0, 1], [0, 1])
    cells = (left.get_position().bounds, right.get_position().bounds)
    kcolourbar('').remove()

    assert (left.get_position().bounds, right.get_position().bounds) == cells


def test_a_later_change_of_the_mappables_colour_limits_reaches_the_bar():
    """The bar follows the limits of the mappable it shows, as MATLAB's follows the axes' CLim."""
    plt.figure()
    image = plt.imshow(np.array([[8.0, 1.0], [3.0, 5.0]]))
    bar = kcolourbar('intensity')
    image.set_clim(0.0, 20.0)

    assert bar.ax.get_ylim() == (0.0, 20.0)


def test_a_label_that_is_not_a_string_is_refused():
    """The grumble of kcolourbar.m requires a character string."""
    plt.figure()
    with pytest.raises(ValueError, match='x must be a character string'):
        kcolourbar(1)


@pytest.mark.parametrize('figsize', [(6.4, 4.8), (6.4, 3.12)], ids=['default figure', 'short wide figure'])
def test_the_bar_is_as_tall_as_the_box_and_as_thick_as_matlabs_at_any_height(figsize):
    """kfigure(); imagesc; kcolourbar: a bar of 33 px at 150 dpi beside the whole box, ending at the box's slot."""
    fig = kfigure(figsize=figsize)
    ax = plt.gca()
    plt.imshow(np.arange(12.0).reshape(3, 4), aspect='auto', extent=[0.0, 0.95, 1.0, 0.0])
    bar = kcolourbar('intensity')
    box, strip, _ = drawn_geometry(fig, ax, bar)
    slot = ax.get_subplotspec().get_topmost_subplotspec().get_position(fig)

    assert points(strip.width, fig) == pytest.approx(BAR_THICKNESS_POINTS, abs=0.01)
    assert strip.y0 == pytest.approx(box.y0, abs=0.01)
    assert strip.y1 == pytest.approx(box.y1, abs=0.01)
    assert bar.ax.get_position().x1 == pytest.approx(slot.x1, abs=1e-9)


def test_with_no_x_tick_label_past_the_box_the_bar_stands_its_spacing_clear_of_the_box():
    """The last x tick, 0.8 of an axis to 0.95, is inside the box, so the gap is the spacing alone."""
    fig = kfigure()
    ax = plt.gca()
    plt.imshow(np.arange(12.0).reshape(3, 4), aspect='auto', extent=[0.0, 0.95, 1.0, 0.0])
    bar = kcolourbar('intensity')
    box, strip, labels = drawn_geometry(fig, ax, bar)

    assert labels.x1 <= box.x1
    assert points(strip.x0 - box.x1, fig) == pytest.approx(BAR_SPACING_POINTS, abs=0.01)


def test_an_x_tick_label_past_the_box_moves_the_bar_out_and_the_box_gives_up_the_room():
    """A tick label centred on the box's right edge: the bar stands the spacing clear of it, and box plus gap plus bar
    keep the width they have when no label passes the edge, as MATLAB's do."""
    widths = {}
    for right_end in (0.95, 1.0):
        fig = kfigure()
        ax = plt.gca()
        plt.imshow(np.arange(12.0).reshape(3, 4), aspect='auto', extent=[0.0, right_end, 1.0, 0.0])
        bar = kcolourbar('intensity')
        box, strip, labels = drawn_geometry(fig, ax, bar)
        widths[right_end] = points(strip.x1 - box.x0, fig)

    assert labels.x1 > box.x1
    assert points(strip.x0 - labels.x1, fig) == pytest.approx(BAR_SPACING_POINTS, abs=0.01)
    assert widths[1.0] == pytest.approx(widths[0.95], abs=0.5)


def test_an_image_of_fixed_aspect_gets_a_bar_as_tall_as_the_drawn_box_beside_it():
    """imshow's equal aspect leaves a short box in a tall slot; the bar follows the box as drawn, not the slot."""
    fig = kfigure()
    ax = plt.gca()
    plt.imshow(np.arange(16.0).reshape(2, 8))
    bar = kcolourbar('')
    box, strip, labels = drawn_geometry(fig, ax, bar)

    assert box.height < 0.5 * ax.get_subplotspec().get_position(fig).height * fig.bbox.height
    assert strip.y0 == pytest.approx(box.y0, abs=0.01)
    assert strip.y1 == pytest.approx(box.y1, abs=0.01)
    assert points(strip.x0 - max(box.x1, labels.x1), fig) == pytest.approx(BAR_SPACING_POINTS, abs=0.01)


def test_under_constrained_layout_the_bar_is_right_of_the_labels_near_matlabs_spacing_and_thickness():
    """Constrained layout places the bar itself, from shares of the box taken before it runs: near, not at, both."""
    fig = kfigure(layout='constrained')
    ax = plt.gca()
    plt.imshow(np.arange(12.0).reshape(3, 4), aspect='auto', extent=[0.0, 1.0, 1.0, 0.0])
    bar = kcolourbar('intensity')
    box, strip, labels = drawn_geometry(fig, ax, bar)

    assert strip.x0 > max(box.x1, labels.x1)
    assert points(strip.width, fig) == pytest.approx(BAR_THICKNESS_POINTS, rel=0.25)
    assert points(strip.x0 - max(box.x1, labels.x1), fig) == pytest.approx(BAR_SPACING_POINTS, rel=0.25)


def test_a_hand_placed_axes_gives_the_bar_room_at_its_right_end():
    """An axes on no grid: the bar is MATLAB's thickness and ends where the axes ended before it."""
    fig = plt.figure()
    ax = plt.axes([0.1, 0.1, 0.6, 0.8])
    plt.imshow(np.arange(12.0).reshape(3, 4), aspect='auto', extent=[0.0, 0.95, 1.0, 0.0])
    bar = kcolourbar('')
    box, strip, _ = drawn_geometry(fig, ax, bar)

    assert points(strip.width, fig) == pytest.approx(BAR_THICKNESS_POINTS, abs=0.01)
    assert points(strip.x0 - box.x1, fig) == pytest.approx(BAR_SPACING_POINTS, abs=0.01)
    assert bar.ax.get_position().x1 == pytest.approx(0.7, abs=1e-9)


def test_a_slot_too_narrow_for_the_bar_keeps_matplotlibs_default_bar():
    """Four panels in a figure 1.5 inches wide: the panel keeps 0.8 of its cell, matplotlib's default share."""
    fig, panels = plt.subplots(1, 4, figsize=(1.5, 1.0))
    plt.sca(panels[0])
    plt.imshow(np.arange(4.0).reshape(2, 2), aspect='auto')
    cell_width = panels[0].get_subplotspec().get_position(fig).width
    kcolourbar('')

    assert panels[0].get_position(original=True).width == pytest.approx(0.8 * cell_width, rel=1e-9)


# --- a second call on the same axes ---------------------------------------------------------------------------------


def bars_of(fig):
    """The colour bars' own axes in a figure."""
    return [axes for axes in fig.axes if hasattr(axes, '_colorbar')]


# How far a layout engine moves a box between one drawing and the next while it settles, in figure fractions; the
# room a second bar would take, its spacing and its thickness, is 0.05 of a figure 6.4 inches wide
SETTLING = 1e-3


def places(fig, ax, bar):
    """The plot box and the bar as drawn, in figure fractions, one after the other."""
    fig.canvas.draw()
    return ax.get_position().bounds + bar.ax.get_position().bounds


def share_of_cell(fig, ax):
    """The width of the plot box as drawn, as a share of the width of the grid cell the axes were made in."""
    fig.canvas.draw()
    cell = ax.get_subplotspec().get_topmost_subplotspec().get_position(fig)
    return ax.get_position().width / cell.width


@pytest.mark.parametrize('calls', [2, 5])
def test_repeated_calls_leave_one_bar_and_the_box_where_the_first_call_left_it(calls):
    """kcolourbar.m's call made two and five times on one axes: one bar, unmoved, and the last call's label."""
    fig = kfigure()
    ax = plt.gca()
    plt.imshow(np.arange(12.0).reshape(3, 4), aspect='auto')
    bar = kcolourbar('label 1')
    after_first_call = (share_of_cell(fig, ax),) + places(fig, ax, bar)
    for call in range(2, calls + 1):
        bar = kcolourbar(f'label {call}')

    assert bars_of(fig) == [bar.ax]
    assert share_of_cell(fig, ax) == pytest.approx(after_first_call[0], rel=1e-12)
    assert places(fig, ax, bar) == pytest.approx(after_first_call[1:], abs=SETTLING)
    assert bar.ax.get_ylabel() == f'label {calls}'
    assert bar.ax.yaxis.label.get_fontsize() == 13


def test_a_redrawn_axes_keeps_one_bar_showing_the_last_drawing():
    """top_parameter_scan's loop, five passes of clearing, contourf and kcolourbar: one bar over the last pass's
    colour limits, and the box keeps the share of its cell that the first pass left it."""
    fig = kfigure()
    ax = fig.add_subplot()
    offsets, nutations = np.meshgrid(np.linspace(-100.0, 100.0, 120), np.linspace(10.0, 50.0, 30))
    surface = np.sin(offsets / 30.0) * np.cos(nutations / 8.0)
    for scale in range(1, 6):
        ax.clear()
        contours = ax.contourf(offsets, nutations, scale * surface, 100, cmap='jet')
        bar = kcolourbar(r'$I_{\rm{z}}$ expectation value on $^{1}$H', ax=ax)
        if scale == 1:
            after_first_pass = share_of_cell(fig, ax)

    assert bars_of(fig) == [bar.ax]
    assert share_of_cell(fig, ax) == pytest.approx(after_first_pass, rel=1e-12)
    assert shows_the_colours_of(bar, contours)
    assert bar.ax.get_ylim() == pytest.approx(contours.get_clim(), rel=1e-12)
    assert bar.cmap.name == 'jet'


def test_two_panels_keep_a_bar_each_and_a_second_call_on_one_moves_neither():
    """subplot(1,2,k) with a bar each, then kcolourbar on the first again: two bars, both boxes where they were."""
    fig = kfigure()
    left = plt.subplot(1, 2, 1)
    plt.imshow(np.arange(64.0).reshape(8, 8), aspect='auto')
    left_bar = kcolourbar('left')
    right = plt.subplot(1, 2, 2)
    plt.imshow(np.arange(36.0).reshape(6, 6), aspect='auto')
    right_bar = kcolourbar('right')
    shares = (share_of_cell(fig, left), share_of_cell(fig, right))
    before = places(fig, left, left_bar) + places(fig, right, right_bar)
    plt.sca(left)
    left_bar = kcolourbar('left again')

    assert sorted(map(id, bars_of(fig))) == sorted(map(id, [left_bar.ax, right_bar.ax]))
    assert (share_of_cell(fig, left), share_of_cell(fig, right)) == pytest.approx(shares, rel=1e-12)
    assert places(fig, left, left_bar) + places(fig, right, right_bar) == pytest.approx(before, abs=SETTLING)
    assert (left_bar.ax.get_ylabel(), right_bar.ax.get_ylabel()) == ('left again', 'right')


@pytest.mark.parametrize('layout', ['hand-placed', 'constrained'])
def test_a_second_call_takes_no_more_room_on_axes_off_the_grid_or_under_constrained_layout(layout):
    """Where the bar's room is not a grid cell's, the second call leaves one bar and the box where the first left it:
    exactly with no layout engine, and within what constrained layout moves a box between two drawings."""
    if layout == 'hand-placed':
        fig = plt.figure()
        ax = plt.axes([0.1, 0.1, 0.6, 0.8])
    else:
        fig = kfigure(layout='constrained')
        ax = plt.gca()
    plt.imshow(np.arange(12.0).reshape(3, 4), aspect='auto')
    bar = kcolourbar('first')
    after_first_call = places(fig, ax, bar)
    bar = kcolourbar('second')

    assert bars_of(fig) == [bar.ax]
    assert places(fig, ax, bar) == pytest.approx(after_first_call, abs=1e-12 if layout == 'hand-placed' else SETTLING)


def test_a_call_after_the_bar_was_removed_draws_it_again_where_it_was():
    """delete(cb) gives the axes their room back, and the next call takes it again, as MATLAB's does."""
    fig = kfigure()
    ax = plt.gca()
    plt.imshow(np.arange(12.0).reshape(3, 4), aspect='auto')
    bar = kcolourbar('first')
    with_bar = (share_of_cell(fig, ax),) + places(fig, ax, bar)
    bar.remove()
    room_given_back = share_of_cell(fig, ax)
    bar = kcolourbar('second')

    assert room_given_back == pytest.approx(1.0, rel=1e-12)
    assert bars_of(fig) == [bar.ax]
    assert share_of_cell(fig, ax) == pytest.approx(with_bar[0], rel=1e-12)
    assert places(fig, ax, bar) == pytest.approx(with_bar[1:], abs=SETTLING)
    assert bar.ax.get_ylabel() == 'second'


def test_a_bar_below_the_axes_is_kept_and_the_call_draws_its_own_beside_them():
    """A southoutside bar, as plot_2d draws, then kcolourbar: MATLAB keeps that bar and adds the eastoutside one."""
    fig = plt.figure()
    plt.imshow(np.arange(12.0).reshape(3, 4), aspect='auto')
    below = plt.colorbar(location='bottom')
    beside = kcolourbar('beside')

    assert sorted(map(id, bars_of(fig))) == sorted(map(id, [below.ax, beside.ax]))
    assert below.orientation == 'horizontal'
    assert beside.orientation == 'vertical'
