"""Tests for examples/optimal_control/case_studies/Kobzar_JMR_2004/bebop_bibop_profiles.py.

The function runs the BEBOP and BIBOP waveforms deposited with Kobzar et al.,
J. Magn. Reson. 170, 236-243 (2004), over a grid of resonance offsets and RF
scalings. It runs here on a 3 by 2 grid, with parfor() replaced by a stand-in
that calls the same loop body in this process and records each call. The spin
system, the waveform files and the propagation are real.

The expected efficiencies are MATLAB's: Spinach's bebop_bibop_profiles.m, run
by MATLAB R2025b on 2026-11-27 on the grid linspace(-10e3,10e3,7) by
linspace(0.8,1.2,3), of which the six points used here are a part (each grid
point is computed on its own). The port agreed with all 21 points of each map
to 1e-14; the tolerance here is 1e-10.

What each check fails on:

- **The two maps are MATLAB's numbers**, offset by RF scale. A transposed map,
  a wrong target, a wrong header count in the file reader, or a waveform read
  in the wrong column order gives other numbers.
- **The deposited files are what the paper's shapes are**: 675 and 615 slices
  of three columns after five header lines, 0.5 microsecond slices, RF never
  above 10 kHz.
- **Each pulse is one parfor() of the companion body over the offsets**, with
  its own waveform and its own target index.
- **The figure is returned, not shown**: four panels and two colour bars, the
  maps' colour scale ending at one.
- **Both arguments are required**, and the file has no script entry point,
  because the function cannot be called without them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import ast
import inspect

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from spintropy.demodata import demodata_path
from spintropy.examples.optimal_control.case_studies.Kobzar_JMR_2004 import bebop_bibop_profiles as module
from spintropy.examples.optimal_control.case_studies.Kobzar_JMR_2004.bebop_bibop_offset_row import (
    bebop_bibop_offset_row,
)

# The grid of the test: the two ends and the middle of the 20 kHz span, and the two ends of the RF range
OFFSET_HZ = np.array([-10e3, 0.0, 10e3])
RF_SCALES = np.array([0.8, 1.2])

# MATLAB's transfer efficiencies at those points, offsets down and RF scales across
# fmt: off
MATLAB_BEBOP = np.array([[0.9559822368782379, 0.9944627785286292],
                         [0.9974062469588808, 0.9990850751926570],
                         [0.9765973241422862, 0.9841204540742838]])
MATLAB_BIBOP = np.array([[0.9880118099309920, 0.9989394554694362],
                         [0.9951935576227370, 0.9998529125451026],
                         [0.9772915350982365, 0.9986717702440304]])
# fmt: on


@pytest.fixture(scope='module')
def run():
    """One run on the small grid, with every parfor() call recorded and plt.show() counted."""
    record: dict = {'parfor': [], 'shown': 0}

    def serial_parfor(body, items, broadcast=()):
        items = list(items)
        record['parfor'].append({'body': body, 'items': items, 'broadcast': broadcast})
        return [body(item, *broadcast) for item in items]

    def counting_show(*args, **kwargs):
        record['shown'] += 1

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'parfor', serial_parfor)
        patcher.setattr(plt, 'show', counting_show)
        record['profiles'], record['fig'] = module.bebop_bibop_profiles(OFFSET_HZ, RF_SCALES)
    yield record
    plt.close('all')


def test_the_profiles_hold_the_grid_and_the_two_maps(run):
    """The four fields the .m's struct has, the maps offsets down and RF scales across."""
    profiles = run['profiles']
    assert set(profiles) == {'offset_hz', 'rf_scales', 'bebop', 'bibop'}
    np.testing.assert_array_equal(profiles['offset_hz'], OFFSET_HZ)
    np.testing.assert_array_equal(profiles['rf_scales'], RF_SCALES)
    assert profiles['bebop'].shape == (OFFSET_HZ.size, RF_SCALES.size)
    assert profiles['bibop'].shape == (OFFSET_HZ.size, RF_SCALES.size)


def test_the_excitation_map_is_matlabs(run):
    """BEBOP, Lz to Lx, against MATLAB's numbers."""
    np.testing.assert_allclose(run['profiles']['bebop'], MATLAB_BEBOP, rtol=0, atol=1e-10)


def test_the_inversion_map_is_matlabs(run):
    """BIBOP, Lz to -Lz, against MATLAB's numbers."""
    np.testing.assert_allclose(run['profiles']['bibop'], MATLAB_BIBOP, rtol=0, atol=1e-10)


def test_the_two_maps_are_two_different_arrays(run):
    """Each pulse fills an array of its own; a shared one would leave both maps holding the second pulse."""
    assert run['profiles']['bebop'] is not run['profiles']['bibop']
    assert not np.allclose(run['profiles']['bebop'], run['profiles']['bibop'], rtol=0, atol=1e-6)


def test_each_pulse_is_one_parfor_of_the_companion_body_over_the_offsets(run):
    """Two loops, BEBOP then BIBOP, each over every offset index."""
    loops = run['parfor']
    assert len(loops) == 2
    for pulse_index, loop in enumerate(loops):
        assert loop['body'] is bebop_bibop_offset_row
        assert loop['items'] == list(range(OFFSET_HZ.size))

        # The waveform is the fifth broadcast element, the slice durations the ninth, the pulse index the last
        xy_rad, pulse_dt = loop['broadcast'][4], loop['broadcast'][8]
        slices = (675, 615)[pulse_index]
        assert xy_rad.shape == (2, slices)
        assert pulse_dt.shape == (slices,)
        assert loop['broadcast'][-1] == pulse_index


def test_the_waveform_reaches_the_body_in_radians_per_second(run):
    """The files hold Hz; the body is handed 2*pi times that, x in the first row."""
    deposited = np.loadtxt(demodata_path('txt', 'Kobzar_JMR_2004', 'bebop_20khz_20pct.dat'), skiprows=5)
    xy_rad = run['parfor'][0]['broadcast'][4]
    np.testing.assert_allclose(xy_rad[0, :], 2 * np.pi * deposited[:, 0], rtol=1e-15, atol=0)
    np.testing.assert_allclose(xy_rad[1, :], 2 * np.pi * deposited[:, 1], rtol=1e-15, atol=0)


@pytest.mark.parametrize(('name', 'slices'), [('bebop_20khz_20pct.dat', 675), ('bibop_20khz_20pct.dat', 615)])
def test_the_deposited_file_is_the_papers_shape(name, slices):
    """Five header lines, then one row for each slice: x and y in Hz and a 0.5 microsecond duration."""
    path = demodata_path('txt', 'Kobzar_JMR_2004', name)
    with open(path, encoding='ascii') as handle:
        header = [next(handle) for _ in range(5)]
    assert all(line.startswith('#') for line in header)

    waveform = np.loadtxt(path, skiprows=5)
    assert waveform.shape == (slices, 3)
    np.testing.assert_allclose(waveform[:, 2], 0.5e-6, rtol=1e-8, atol=0)

    # The shapes were optimised under a 10 kHz RF limit
    assert np.max(np.hypot(waveform[:, 0], waveform[:, 1])) == pytest.approx(10e3, rel=1e-8)


def test_the_figure_is_returned_and_not_shown(run):
    """The caller gets the figure, as the .m returns its handle, and decides when to show it."""
    assert isinstance(run['fig'], Figure)
    assert run['shown'] == 0


def test_the_figure_has_a_waveform_and_a_map_for_each_pulse(run):
    """Four panels in the .m's order, and a colour bar beside each map."""
    titles = [axes.get_title() for axes in run['fig'].axes if axes.get_title()]
    assert titles == ['BEBOP excitation', 'transfer efficiency', 'BIBOP inversion', 'transfer efficiency']
    assert len(run['fig'].axes) == 6

    # Each waveform panel draws the x and the y quadrature
    waveform_panels = [axes for axes in run['fig'].axes if axes.get_title() in ('BEBOP excitation', 'BIBOP inversion')]
    assert [len(axes.get_lines()) for axes in waveform_panels] == [2, 2]


def test_each_map_is_drawn_rf_scales_up_and_its_colours_end_at_one(run):
    """The map is the transposed array on (offset in kHz, RF scale), coloured from its minimum to one."""
    maps = [axes for axes in run['fig'].axes if axes.get_title() == 'transfer efficiency']
    for axes, fidelity in zip(maps, (run['profiles']['bebop'], run['profiles']['bibop'])):
        mesh = axes.collections[0]
        np.testing.assert_allclose(np.asarray(mesh.get_array()).reshape(RF_SCALES.size, OFFSET_HZ.size), fidelity.T)
        assert mesh.get_clim() == pytest.approx((np.min(fidelity), 1.0))

        # Cells are centred on the grid values, so the axes reach half a cell beyond each end
        assert axes.get_xlim() == pytest.approx((-15.0, 15.0))
        assert axes.get_ylim() == pytest.approx((0.6, 1.4))


def test_both_arguments_are_required():
    """A bare call is refused before anything runs, as MATLAB refuses it for want of input arguments."""
    signature = inspect.signature(module.bebop_bibop_profiles)
    assert list(signature.parameters) == ['offset_hz', 'rf_scales']
    assert all(parameter.default is inspect.Parameter.empty for parameter in signature.parameters.values())
    bare_call: Callable[..., Any] = module.bebop_bibop_profiles
    with pytest.raises(TypeError, match='offset_hz'):
        bare_call()


def test_the_file_has_no_script_entry_point():
    """A function that needs arguments cannot be run as a script, so the file does not offer to."""
    tree = ast.parse(inspect.getsource(module))
    assert not [node for node in tree.body if isinstance(node, ast.If)]


def test_the_function_cites_the_source_paper():
    """One reference, the paper the header names: J. Magn. Reson. 170, 236-243 (2004)."""
    assert [key for key, _ in module.bebop_bibop_profiles.citation] == ['Kobzar2004']
