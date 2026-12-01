"""Tests for examples/dnp_sol/beam_dnp/beam_parameter_scan.py.

The example takes hours: 120 microwave offsets, and at each one 30 electron
nutation frequencies, each a powder() call over an 800-point grid, then one
redraw of the contour map. Here the spin system's construction and powder()
are replaced by stand-ins, parfor() runs its body in turn in this process,
and the run is stopped inside the second pass's
plt.pause(), which the example calls once at the end of every pass. What is
left is the loop structure and the plot loop.

MATLAB's colorbar documentation says that an updated colour bar replaces one
already in the same location, and kcolourbar() names no Location, so every call
takes the default one and the figure of the .m holds one bar after every pass.
A bar added on every pass would take a slice of the map's width each time.

The load-bearing claims:

- after each of two passes, the figure holds two axes, the map and one bar;
- the map keeps its position from the first pass to the second;
- the one bar is the current contour set's, so it spans that contour set's
  colour limits and not the first pass's, and it carries the label;
- the loop over nutation frequencies is one parfor() per offset, whose body
  is the companion module's beam_scan_point, as the .m's parfor is;
- powder() is called once per offset and nutation frequency, offsets outer
  and frequencies inner, with the .m's offset and nutation frequency, the
  beamdnp sequence and the 'esr' assumptions, and with a parameter
  dictionary of its own each time, as the .m's localpar is;
- the real part of the last point of each contact curve lands in
  dnp_surf(n,m), and the columns not yet reached are still zero;
- over four passes, the figure is laid out after every pass exactly as a new
  figure of the same size, opened by kfigure() as the example opens its own,
  is laid out by one kcolourbar() bar drawn once on the same map, which is the
  state colorbar()'s replacement leaves, whatever the loop did before.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import beamdnp
from spintropy.examples.dnp_sol.beam_dnp import beam_parameter_scan as module
from spintropy.examples.dnp_sol.beam_dnp import beam_scan_point as body_module
from spintropy.examples.dnp_sol.beam_dnp.beam_scan_point import beam_scan_point

# The grids of the .m
OFFSETS = np.linspace(-60e6, 60e6, 120)
REFERENCE_POINT = -3.3e6
NUTFRQS = np.linspace(20e6, 40e6, 30)

# The colour bar label the example draws
LABEL = r'$I_{\rm{z}}$ expectation value on $^{1}$H'


class _SecondPassDrawn(Exception):
    """Raised from plt.pause() to stop the example after two passes."""


def _fake_last_point(irr_power, offset):
    """The last point of the stand-in contact curve."""
    return (irr_power / 1e6) * (1.0 + offset / 1e8) + 0.5j


def _serial_parfor(records):
    """A stand-in for parfor() that runs the body in turn, in this process.

    Records the body, the items and, at the time of the call, the offset the
    broadcast parameters carry, which the enclosing loop then overwrites.
    """

    def serial_parfor(body, items, broadcast=()):
        items = list(items)
        records.append(
            {
                'body': body,
                'items': items,
                'broadcast': broadcast,
                'offset': [float(value) for value in broadcast[0]['offset']],
                'irr_powers_in_broadcast': 'irr_powers' in broadcast[0],
            }
        )
        return [body(item, *broadcast) for item in items]

    return serial_parfor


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
    """Two passes of the offset loop, with the spin dynamics replaced.

    Records every powder() call, the data of every contourf() and the figure
    at every plt.pause(); stops the run inside the second pause and closes the
    figure afterwards.
    """
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.contour import ContourSet

    seen: dict = {'powder': [], 'parfor': [], 'contourf': [], 'passes': []}
    original_contourf = Axes.contourf

    def fake_create(sys, inter):
        return {'sys': sys, 'inter': inter}

    def fake_basis(spin_system, bas):
        return spin_system

    def fake_state(spin_system, operator, spins):
        return (operator, spins)

    def fake_powder(spin_system, pulse_sequence, parameters, assumptions):
        seen['powder'].append(
            {
                'parameters': parameters,
                'irr_powers': float(parameters['irr_powers']),
                'offset': [float(value) for value in parameters['offset']],
                'pulse_sequence': pulse_sequence,
                'assumptions': assumptions,
            }
        )
        last_point = _fake_last_point(parameters['irr_powers'], parameters['offset'][0])
        return np.array([0.0, last_point])

    def recording_contourf(self, *args, **kwargs):
        seen['contourf'].append([np.array(arg) for arg in args])
        return original_contourf(self, *args, **kwargs)

    def fake_pause(interval):
        figure = plt.gcf()
        maps = [axes for axes in figure.axes if any(isinstance(item, ContourSet) for item in axes.collections)]
        contour_set = maps[0].collections[0]
        bar = contour_set.colorbar
        seen['passes'].append(
            {
                'n_axes': len(figure.axes),
                'n_maps': len(maps),
                'position': maps[0].get_position().bounds,
                'bar_in_figure': bar is not None and bar.ax in figure.axes,
                'bar_span': bar.ax.get_ylim() if bar is not None else None,
                'colour_limits': contour_set.get_clim(),
                'label': bar.ax.get_ylabel() if bar is not None else None,
            }
        )
        if len(seen['passes']) == 2:
            raise _SecondPassDrawn

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(module, 'create', fake_create)
        mp.setattr(module, 'basis', fake_basis)
        mp.setattr(module, 'state', fake_state)
        mp.setattr(body_module, 'powder', fake_powder)
        mp.setattr(module, 'powder', fake_powder, raising=False)
        mp.setattr(module, 'parfor', _serial_parfor(seen['parfor']), raising=False)
        mp.setattr(Axes, 'contourf', recording_contourf)
        mp.setattr(plt, 'pause', fake_pause)
        try:
            with pytest.raises(_SecondPassDrawn):
                module.beam_parameter_scan()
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


def test_the_bar_left_is_the_current_contour_sets(two_passes):
    """Its long axis spans this pass's colour limits, which differ between passes."""
    first, second = two_passes['passes']
    for record in (first, second):
        assert record['bar_in_figure']
        assert record['bar_span'] == pytest.approx(record['colour_limits'])
        assert record['label'] == LABEL
    assert not np.allclose(first['colour_limits'], second['colour_limits'])


def test_powder_is_called_per_offset_then_per_nutation_frequency(two_passes):
    """Offsets outer, nutation frequencies inner, 30 calls per pass."""
    calls = two_passes['powder']
    assert len(calls) == 2 * len(NUTFRQS)
    for index, call in enumerate(calls):
        m, n = divmod(index, len(NUTFRQS))
        assert call['offset'] == pytest.approx([OFFSETS[m] + REFERENCE_POINT, 0.0])
        assert call['irr_powers'] == pytest.approx(NUTFRQS[n])
        assert call['pulse_sequence'] is beamdnp
        assert call['assumptions'] == 'esr'


def test_the_loop_over_nutation_frequencies_is_one_parfor_per_offset(two_passes):
    """The .m's parfor n=1:numel(nutfrqs), with its body in a companion module.

    One parfor() per offset, over every nutation frequency, whose body is
    beam_scan_point and whose broadcast is the parameters with this pass's
    offset set, the frequencies, the spin system and the beamdnp sequence.
    """
    calls = two_passes['parfor']
    assert len(calls) == 2
    for m, call in enumerate(calls):
        assert call['body'] is beam_scan_point
        assert call['items'] == list(range(len(NUTFRQS)))
        parameters, nutfrqs, spin_system, sequence = call['broadcast']
        assert call['offset'] == pytest.approx([OFFSETS[m] + REFERENCE_POINT, 0.0])
        assert not call['irr_powers_in_broadcast']
        assert nutfrqs == pytest.approx(NUTFRQS)
        assert sequence is beamdnp
        assert isinstance(spin_system, dict)


def test_every_powder_call_gets_a_parameter_dictionary_of_its_own(two_passes):
    """The .m's localpar is a copy, so no call sees another's irr_powers."""
    dictionaries = [call['parameters'] for call in two_passes['powder']]
    assert len({id(dictionary) for dictionary in dictionaries}) == len(dictionaries)


def test_each_last_point_lands_in_its_cell_of_the_map(two_passes):
    """dnp_surf(n,m) is the real part of the last point; the rest is zero."""
    x_grid, y_grid, dnp_surf, n_levels = two_passes['contourf'][1]
    expected_x, expected_y = np.meshgrid(OFFSETS / 1e6, NUTFRQS / 1e6)
    assert x_grid == pytest.approx(expected_x)
    assert y_grid == pytest.approx(expected_y)
    assert n_levels == 100
    for m in range(2):
        for n in range(len(NUTFRQS)):
            expected = _fake_last_point(NUTFRQS[n], OFFSETS[m] + REFERENCE_POINT).real
            assert dnp_surf[n, m] == pytest.approx(expected)
    assert not np.any(dnp_surf[:, 2:])


# The number of passes over which the layout of one bar is checked
N_PASSES = 4


class _LastPassDrawn(Exception):
    """Raised from plt.pause() to stop the example after N_PASSES passes."""


def _layout_of_one_bar_drawn_once(size_inches):
    """The map's and the bar's positions after one colour bar on a new figure.

    An updated colour bar replaces one already in the same location, as
    MATLAB's colorbar documentation says, so after every pass the figure of
    the .m is in the state that one bar drawn once leaves. MATLAB R2025b, run
    on this loop with stand-in data, held one bar after each of four passes,
    with the axes' and the bar's positions the same every time. This builds
    that state directly, on a new figure of the same size and without the
    example's loop: a figure opened by kfigure(), as the example opens its
    own, one map on the grids of the .m, labelled as the example labels it,
    and one bar, drawn by kcolourbar() as the example draws it.
    """
    import matplotlib.pyplot as plt

    from spintropy import kcolourbar, kfigure, kxlabel, kylabel

    # A figure opened as the example opens its own
    figure = kfigure(figsize=size_inches)
    try:
        # One contour map on the grids of the .m, its two axis labels, and one bar, drawn once
        axes = figure.add_subplot()
        x_grid, y_grid = np.meshgrid(OFFSETS / 1e6, NUTFRQS / 1e6)
        axes.contourf(x_grid, y_grid, x_grid * y_grid, 100, cmap='jet')
        kylabel('Electron nutation frequency, MHz', ax=axes)
        kxlabel('Microwave resonance offset, MHz', ax=axes)
        bar = kcolourbar(LABEL, ax=axes)

        # The layout boxes, which follow from the grids and the labels, not from the values mapped
        return axes.get_position(original=True).bounds, bar.ax.get_position(original=True).bounds
    finally:
        plt.close(figure)


@pytest.fixture(scope='module')
def several_passes():
    """N_PASSES passes of the offset loop, with the spin dynamics replaced.

    Records the figure's layout and the current bar at every plt.pause();
    stops the run inside the last pause and closes the figure afterwards.
    """
    import matplotlib.pyplot as plt
    from matplotlib.contour import ContourSet

    records: list = []

    def fake_create(sys, inter):
        return {'sys': sys, 'inter': inter}

    def fake_basis(spin_system, bas):
        return spin_system

    def fake_state(spin_system, operator, spins):
        return (operator, spins)

    def fake_powder(spin_system, pulse_sequence, parameters, assumptions):
        return np.array([0.0, _fake_last_point(parameters['irr_powers'], parameters['offset'][0])])

    def recording_pause(interval):
        figure = plt.gcf()
        maps = [axes for axes in figure.axes if any(isinstance(item, ContourSet) for item in axes.collections)]
        bar = maps[0].collections[0].colorbar
        other_axes = [axes for axes in figure.axes if axes is not maps[0]]
        records.append(
            {
                'size_inches': tuple(figure.get_size_inches()),
                'n_maps': len(maps),
                'only_other_axes_is_the_bar': bar is not None and len(other_axes) == 1 and other_axes[0] is bar.ax,
                'map_position': maps[0].get_position(original=True).bounds,
                'bar_position': bar.ax.get_position(original=True).bounds if bar is not None else None,
            }
        )
        if len(records) == N_PASSES:
            raise _LastPassDrawn

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(module, 'create', fake_create)
        mp.setattr(module, 'basis', fake_basis)
        mp.setattr(module, 'state', fake_state)
        mp.setattr(body_module, 'powder', fake_powder)
        mp.setattr(module, 'powder', fake_powder, raising=False)
        mp.setattr(module, 'parfor', _serial_parfor([]), raising=False)
        mp.setattr(plt, 'pause', recording_pause)
        try:
            with pytest.raises(_LastPassDrawn):
                module.beam_parameter_scan()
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
        expected_map, expected_bar = _layout_of_one_bar_drawn_once(record['size_inches'])
        assert record['n_maps'] == 1
        assert record['only_other_axes_is_the_bar']
        assert record['map_position'] == pytest.approx(expected_map)
        assert record['bar_position'] == pytest.approx(expected_bar)


# The number of passes run through the real parfor()
N_REAL_PASSES = 3


class _RealParforPassesDrawn(Exception):
    """Raised from plt.pause() to stop the example after N_REAL_PASSES passes."""


@pytest.fixture
def real_parfor_passes(monkeypatch):
    """N_REAL_PASSES passes through the real parfor(), on its serial path.

    Only the spin dynamics are replaced; parfor() itself is the library's,
    forced onto its serial path so that the stand-in powder() is the one the
    body calls. A pass-through records what each parfor() call is handed and
    what it returns, every contourf() call records the map it draws, and the
    run is stopped inside the last pass's plt.pause().
    """
    import matplotlib.pyplot as plt

    from spintropy.kernel.utilities.parallel import parfor as library_parfor

    seen: dict = {'parfor': [], 'passes': 0}

    def fake_create(sys, inter):
        return {'sys': sys, 'inter': inter}

    def fake_basis(spin_system, bas):
        return spin_system

    def fake_state(spin_system, operator, spins):
        return (operator, spins)

    def fake_powder(spin_system, pulse_sequence, parameters, assumptions):
        return np.array([0.0, _fake_last_point(parameters['irr_powers'], parameters['offset'][0])])

    def passing_parfor(body, items, broadcast=(), **options):
        results = library_parfor(body, items, broadcast, **options)
        seen['parfor'].append({'body': body, 'options': options, 'results': list(results)})
        return results

    def counting_pause(interval):
        seen['passes'] += 1
        if seen['passes'] == N_REAL_PASSES:
            raise _RealParforPassesDrawn

    monkeypatch.setenv('SPINTROPY_SERIAL', '1')
    monkeypatch.setattr(module, 'create', fake_create)
    monkeypatch.setattr(module, 'basis', fake_basis)
    monkeypatch.setattr(module, 'state', fake_state)
    monkeypatch.setattr(body_module, 'powder', fake_powder)
    monkeypatch.setattr(module, 'powder', fake_powder, raising=False)
    monkeypatch.setattr(module, 'parfor', passing_parfor, raising=False)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None)
    monkeypatch.setattr(plt, 'pause', counting_pause)

    # Keep the map the example fills, by recording every contourf() call
    from matplotlib.axes import Axes

    original_contourf = Axes.contourf
    surfaces: list = []

    def recording_contourf(self, *args, **kwargs):
        surfaces.append(np.array(args[2]))
        return original_contourf(self, *args, **kwargs)

    monkeypatch.setattr(Axes, 'contourf', recording_contourf)
    try:
        with pytest.raises(_RealParforPassesDrawn):
            module.beam_parameter_scan()
    finally:
        plt.close('all')
    seen['surfaces'] = surfaces
    return seen


def test_the_real_parfor_fills_each_column_with_the_serial_loops_values(real_parfor_passes):
    """Old equals new: column m of the map is the .m's loop, dnp_surf(n,m)=real(...).

    The expected values come from the stand-in contact curve evaluated at the
    .m's grids, not from the example: the cell in row n and column m holds the
    real part of the last point at nutation frequency n and offset m. The
    columns not yet reached are still zero, and each pass is one parfor() call
    over the 30 frequencies, with no site condition passed, as the .m has none.
    """
    calls = real_parfor_passes['parfor']
    assert len(calls) == N_REAL_PASSES
    for call in calls:
        assert call['body'] is beam_scan_point
        assert call['options'] == {}
        assert len(call['results']) == len(NUTFRQS)
    expected = np.zeros((len(NUTFRQS), len(OFFSETS)))
    for m in range(N_REAL_PASSES):
        for n in range(len(NUTFRQS)):
            expected[n, m] = _fake_last_point(NUTFRQS[n], OFFSETS[m] + REFERENCE_POINT).real
    final_surface = real_parfor_passes['surfaces'][-1]
    assert final_surface.shape == (len(NUTFRQS), len(OFFSETS))
    np.testing.assert_array_equal(final_surface, expected)
    for m, call in enumerate(calls):
        np.testing.assert_array_equal(np.array(call['results']), expected[:, m])
