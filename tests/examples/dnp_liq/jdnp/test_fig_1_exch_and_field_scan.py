"""Tests for examples/dnp_liq/jdnp/fig_1_exch_and_field_scan.py.

The example takes hours: 256 magnet fields, and at each one a parfor over 256
exchange couplings, then one redraw of the matching-condition map. The parfor
body is exchange_dnp_point, which has tests of its own, so here the parfor is
replaced by a stand-in that returns a known row at once, and the run is
stopped inside the second pass's plt.pause(), which the example calls once at
the end of every pass. What is left is the plot loop. Its plt.draw() is
replaced too, so that what is compared is where the example's own calls put
the map and the bar: the layout that kfigure()'s figure gives them when it is
drawn is kfigure()'s, not the example's.

MATLAB's colorbar documentation says that an updated colour bar replaces one
already in the same location, and kcolourbar() names no Location, so every call
takes the default one and the figure of the .m holds one bar after every pass.
A bar added on every pass would take a slice of the map's width each time.

The load-bearing claims:

- after each of two passes, the figure holds two axes, the map and one bar;
- the map keeps its position from the first pass to the second;
- the one bar is the current image's, and it carries the label of the .m;
- the parfor is called once per pass, with exchange_dnp_point as its body,
  over the whole exchange grid, at the field the pass has set;
- each pass's row lands in the row of its field, and the rows not yet
  reached are still zero;
- over four passes, the map and the bar are placed after every pass exactly
  where a new figure of the same size, opened by kfigure() as the example opens
  its own, places the same map and one kcolourbar() bar drawn once, which is
  the state colorbar()'s replacement leaves, whatever the loop did before;
- the bar of every pass spans the data range of that pass, as imagesc's
  automatic colour limits are the minimum and maximum of dnp.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.examples.dnp_liq.jdnp import fig_1_exch_and_field_scan as module
from spintropy.examples.dnp_liq.jdnp.exchange_dnp_point import exchange_dnp_point

# The grids of the .m
FIELD_GRID = np.linspace(0.25, 3.0, 256)
EXCH_GRID = np.linspace(-100e9, 100e9, 256)

# The colour bar label of the .m
LABEL = r'$^{1}$H DNP @ 20 ms'

# The axis labels of the .m
X_LABEL = r'$\omega_{ex}$ / GHz'
Y_LABEL = r'$B_0$, Tesla'


class _SecondPassDrawn(Exception):
    """Raised from plt.pause() to stop the example after two passes."""


def _fake_row(pass_number, n_items):
    """The row the stand-in parfor returns on a given pass."""
    return [pass_number + k / n_items for k in range(n_items)]


@pytest.fixture(scope='module', autouse=True)
def headless_backend():
    """Draw into a buffer, and put the backend back afterwards."""
    import matplotlib

    previous = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)
    yield
    matplotlib.use(previous, force=True)


@pytest.fixture(scope='module')
def two_passes():
    """Two passes of the field loop, with the parfor and plt.draw() replaced.

    Records the parfor calls, and the figure at every plt.pause(); stops the
    run inside the second pause and closes the figure afterwards.
    """
    import matplotlib.pyplot as plt

    seen: dict = {'parfor': [], 'passes': []}

    def fake_parfor(body, items, broadcast=(), **options):
        items = list(items)
        inter, exch_grid, sys, bas, parameters = broadcast
        seen['parfor'].append(
            {
                'body': body,
                'items': items,
                'exch_grid': np.array(exch_grid),
                'magnet': float(sys['magnet']),
                'options': options,
            }
        )
        return _fake_row(len(seen['parfor']), len(items))

    def fake_pause(interval):
        figure = plt.gcf()
        maps = [axes for axes in figure.axes if axes.images]
        image = maps[0].images[0]
        seen['passes'].append(
            {
                'n_axes': len(figure.axes),
                'n_maps': len(maps),
                'position': maps[0].get_position().bounds,
                'bar_in_figure': image.colorbar is not None and image.colorbar.ax in figure.axes,
                'label': image.colorbar.ax.get_ylabel() if image.colorbar is not None else None,
                'data': np.array(image.get_array()),
            }
        )
        if len(seen['passes']) == 2:
            raise _SecondPassDrawn

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(module, 'parfor', fake_parfor)
        mp.setattr(plt, 'draw', lambda: None)
        mp.setattr(plt, 'pause', fake_pause)
        try:
            with pytest.raises(_SecondPassDrawn):
                module.fig_1_exch_and_field_scan()
        finally:
            plt.close('all')
    return seen


def test_the_figure_holds_one_colour_bar_after_every_pass(two_passes):
    """The map and one bar, twice; a bar per pass would make three axes."""
    assert [record['n_axes'] for record in two_passes['passes']] == [2, 2]
    assert [record['n_maps'] for record in two_passes['passes']] == [1, 1]


def test_the_map_keeps_its_position_from_one_pass_to_the_next(two_passes):
    """A second bar would take a slice of the map's width."""
    first, second = (record['position'] for record in two_passes['passes'])
    assert second == pytest.approx(first)


def test_the_bar_left_is_the_current_images_and_carries_the_label(two_passes):
    """The bar describes the image of the pass that drew it."""
    for record in two_passes['passes']:
        assert record['bar_in_figure']
        assert record['label'] == LABEL


def test_the_parfor_runs_once_per_pass_over_the_exchange_grid(two_passes):
    """One parfor per field, body exchange_dnp_point, all 256 couplings."""
    calls = two_passes['parfor']
    assert len(calls) == 2
    for call in calls:
        assert call['body'] is exchange_dnp_point
        assert call['items'] == list(range(len(EXCH_GRID)))
        assert call['exch_grid'] == pytest.approx(EXCH_GRID)
        assert call['options'] == {}
    assert [call['magnet'] for call in calls] == pytest.approx(FIELD_GRID[:2])


def test_each_row_lands_in_the_row_of_its_field(two_passes):
    """dnp(n,:) is the n-th field's row; the rows not yet reached are zero."""
    data = two_passes['passes'][1]['data']
    assert data.shape == (len(FIELD_GRID), len(EXCH_GRID))
    assert data[0] == pytest.approx(_fake_row(1, len(EXCH_GRID)))
    assert data[1] == pytest.approx(_fake_row(2, len(EXCH_GRID)))
    assert not np.any(data[2:])


# The number of passes over which the layout of one bar is checked
N_PASSES = 4


class _LastPassDrawn(Exception):
    """Raised from plt.pause() to stop the example after N_PASSES passes."""


def _ramp_row(pass_number, n_items):
    """A row that rises along the exchange grid, scaled by the pass number."""
    return [pass_number * (1.0 + k) for k in range(n_items)]


def _layout_of_one_bar_drawn_once(size_inches, data):
    """The map's and the bar's positions after one colour bar on a new figure.

    An updated colour bar replaces one already in the same location, as
    MATLAB's colorbar documentation says, so after every pass the figure of
    the .m is in the state that one bar drawn once leaves. MATLAB R2025b, run
    on this loop with stand-in data, held one bar after each of four passes,
    with the axes' and the bar's positions the same every time, and colour
    limits at the data's minimum and maximum. This builds that state directly,
    on a new figure of the same size and without the example's loop: a figure
    opened by kfigure(), as the example opens its own, the pass's map on the
    grids of the .m, labelled as the example labels it, and one bar, drawn by
    kcolourbar() as the example draws it.
    """
    import matplotlib.pyplot as plt

    from spintropy import kcolourbar, kfigure, kxlabel, kylabel

    # A figure opened as the example opens its own
    figure = kfigure(figsize=size_inches)
    try:
        # The pass's map on the grids of the .m, its two axis labels, and one bar, drawn once
        axes = plt.gca()
        axes.imshow(
            data,
            aspect='auto',
            extent=[EXCH_GRID[0] / 1e9, EXCH_GRID[-1] / 1e9, FIELD_GRID[-1], FIELD_GRID[0]],
            origin='upper',
        )
        kxlabel(X_LABEL, ax=axes)
        kylabel(Y_LABEL, ax=axes)
        bar = kcolourbar(LABEL, ax=axes)

        # The boxes the map and the bar are placed in
        return axes.get_position(original=True).bounds, bar.ax.get_position(original=True).bounds
    finally:
        plt.close(figure)


@pytest.fixture(scope='module')
def several_passes():
    """N_PASSES passes of the field loop, with the parfor replaced by a ramp and plt.draw() replaced.

    Records the figure's layout, the map's data and the current bar at every
    plt.pause(); stops the run inside the last pause and closes the figure
    afterwards.
    """
    import matplotlib.pyplot as plt

    records: list = []

    def ramp_parfor(body, items, broadcast=(), **options):
        return _ramp_row(len(records) + 1, len(list(items)))

    def recording_pause(interval):
        figure = plt.gcf()
        maps = [axes for axes in figure.axes if axes.images]
        bar = maps[0].images[0].colorbar
        other_axes = [axes for axes in figure.axes if axes is not maps[0]]
        records.append(
            {
                'size_inches': tuple(figure.get_size_inches()),
                'n_maps': len(maps),
                'only_other_axes_is_the_bar': bar is not None and len(other_axes) == 1 and other_axes[0] is bar.ax,
                'map_position': maps[0].get_position(original=True).bounds,
                'bar_position': bar.ax.get_position(original=True).bounds if bar is not None else None,
                'colour_limits': (bar.norm.vmin, bar.norm.vmax) if bar is not None else None,
                'data': np.array(maps[0].images[0].get_array()),
            }
        )
        if len(records) == N_PASSES:
            raise _LastPassDrawn

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(module, 'parfor', ramp_parfor)
        mp.setattr(plt, 'draw', lambda: None)
        mp.setattr(plt, 'pause', recording_pause)
        try:
            with pytest.raises(_LastPassDrawn):
                module.fig_1_exch_and_field_scan()
        finally:
            plt.close('all')
    return records


def test_every_pass_leaves_the_layout_of_one_bar_drawn_once(several_passes):
    """The map and one bar, placed where one bar drawn once places them.

    The expected positions come from a new figure, not from the example. The
    first pass draws the bar and each later pass updates it, so four passes
    check the layout after three updates, not only after the first.
    """
    assert len(several_passes) == N_PASSES
    for record in several_passes:
        expected_map, expected_bar = _layout_of_one_bar_drawn_once(record['size_inches'], record['data'])
        assert record['n_maps'] == 1
        assert record['only_other_axes_is_the_bar']
        assert record['map_position'] == pytest.approx(expected_map)
        assert record['bar_position'] == pytest.approx(expected_bar)


def test_every_bar_spans_the_data_range_of_its_pass(several_passes):
    """After pass k the rows not yet reached are zero and row k peaks at 256 k."""
    for pass_number, record in enumerate(several_passes, start=1):
        assert record['colour_limits'] == pytest.approx((0.0, pass_number * len(EXCH_GRID)))
