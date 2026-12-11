"""Tests for examples/optimal_control/case_studies/Kobzar_JMR_2012/ur180_profiles.py.

The function runs the universal 180 degree pulse deposited with Kobzar et al.,
J. Magn. Reson. 225, 142-160 (2012), over a grid of resonance offsets and RF
scalings. It runs here on a 3 by 2 grid, with parfor() replaced by a stand-in
that calls the same loop body in this process and records the call. The spin
system, the waveform file and the propagation are real.

The expected scores are MATLAB's: Spinach's ur180_profiles.m, run by MATLAB
R2025b on 2026-11-27 on the grid linspace(-10e3,10e3,7) by
linspace(0.6,1.4,3), of which the six points used here are a part (each grid
point is computed on its own). The port agreed with all 21 points to 2e-14;
the tolerance here is 1e-10.

What each check fails on:

- **fidelity and quality are MATLAB's numbers**, offset by RF scale.
- **quality is sqrt(max(0, (1 + 3*fidelity)/4))** of the fidelity returned
  beside it, and the clamp at zero is there: the identity is checked on the
  run's own arrays, and on a stand-in body that returns the score of a pulse
  that does nothing, -1/3, and one below it. MATLAB's two-argument max drops
  a NaN, so max(0,NaN) is 0, and a stand-in body that returns a NaN score
  gets an overlap of zero for it, as MATLAB R2025b gave on 2026-11-27.
- **The deposited file is the shape the source describes**: 1460 slices of
  0.5 microseconds, 730 microseconds in all, RF never above 10 kHz.
- **The three Cartesian states go through one parfor() of the companion body**
  as the columns of one matrix, each beside its target.
- **The figure is returned, not shown**: four panels and one colour bar, with
  one profile line for each RF scale.
- **Both arguments are required**, and the file has no script entry point.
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
from spintropy.examples.optimal_control.case_studies.Kobzar_JMR_2012 import ur180_profiles as module
from spintropy.examples.optimal_control.case_studies.Kobzar_JMR_2012.ur180_offset_row import ur180_offset_row

# The grid of the test: the two ends and the middle of the 20 kHz span, and the two ends of the RF range
OFFSET_HZ = np.array([-10e3, 0.0, 10e3])
RF_SCALES = np.array([0.6, 1.4])

# MATLAB's scores at those points, offsets down and RF scales across
# fmt: off
MATLAB_FIDELITY = np.array([[0.9268352317490960, 0.9910578927760510],
                            [0.9472586391230333, 0.9977154347805867],
                            [0.9243407018619907, 0.9630652847589193]])
MATLAB_QUALITY = np.array([[0.9721761279787845, 0.9966410685808800],
                           [0.9800224381830627, 0.9991429207502999],
                           [0.9712134298888648, 0.9860522113809134]])
# fmt: on


def run_with(parfor_stand_in):
    """One run on the small grid with the given parfor() stand-in, counting plt.show() calls."""
    shown = []
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'parfor', parfor_stand_in)
        patcher.setattr(plt, 'show', lambda *args, **kwargs: shown.append(1))
        profiles, fig = module.ur180_profiles(OFFSET_HZ, RF_SCALES)
    return profiles, fig, len(shown)


@pytest.fixture(scope='module')
def run():
    """One real run on the small grid, with the parfor() call recorded."""
    record: dict = {'parfor': []}

    def serial_parfor(body, items, broadcast=()):
        items = list(items)
        record['parfor'].append({'body': body, 'items': items, 'broadcast': broadcast})
        return [body(item, *broadcast) for item in items]

    record['profiles'], record['fig'], record['shown'] = run_with(serial_parfor)
    yield record
    plt.close('all')


def test_the_profiles_hold_the_grid_and_the_two_scores(run):
    """The four fields the .m's struct has, the scores offsets down and RF scales across."""
    profiles = run['profiles']
    assert set(profiles) == {'offset_hz', 'rf_scales', 'fidelity', 'quality'}
    np.testing.assert_array_equal(profiles['offset_hz'], OFFSET_HZ)
    np.testing.assert_array_equal(profiles['rf_scales'], RF_SCALES)
    assert profiles['fidelity'].shape == (OFFSET_HZ.size, RF_SCALES.size)
    assert profiles['quality'].shape == (OFFSET_HZ.size, RF_SCALES.size)


def test_the_three_state_score_is_matlabs(run):
    """fidelity against MATLAB's numbers."""
    np.testing.assert_allclose(run['profiles']['fidelity'], MATLAB_FIDELITY, rtol=0, atol=1e-10)


def test_the_propagator_overlap_is_matlabs(run):
    """quality against MATLAB's numbers."""
    np.testing.assert_allclose(run['profiles']['quality'], MATLAB_QUALITY, rtol=0, atol=1e-10)


def test_quality_is_the_su2_overlap_of_the_fidelity_beside_it(run):
    """sqrt((1 + 3*fidelity)/4), the conversion the .m writes."""
    profiles = run['profiles']
    np.testing.assert_allclose(profiles['quality'], np.sqrt((1 + 3 * profiles['fidelity']) / 4), rtol=1e-15, atol=0)


def test_quality_is_clamped_at_zero():
    """A pulse that does nothing scores -1/3 and an overlap of zero; a score below that still gives zero, not a NaN."""
    scores = np.array([-1 / 3, -0.5])

    def fixed_rows(body, items, broadcast=()):
        return [scores for _ in items]

    profiles, fig, _ = run_with(fixed_rows)
    plt.close(fig)
    np.testing.assert_array_equal(profiles['fidelity'], np.tile(scores, (OFFSET_HZ.size, 1)))
    np.testing.assert_allclose(profiles['quality'], 0.0, rtol=0, atol=1e-8)
    assert not np.any(np.isnan(profiles['quality']))


def test_a_nan_score_gives_an_overlap_of_zero():
    """max(0,NaN) is 0 in MATLAB, so a score that is not a number gives zero, and a perfect score beside it one."""
    scores = np.array([np.nan, 1.0])

    def fixed_rows(body, items, broadcast=()):
        return [scores for _ in items]

    profiles, fig, _ = run_with(fixed_rows)
    plt.close(fig)
    assert np.all(np.isnan(profiles['fidelity'][:, 0]))
    np.testing.assert_array_equal(profiles['quality'], np.tile([0.0, 1.0], (OFFSET_HZ.size, 1)))


def test_the_clamp_omits_a_nan_and_keeps_both_infinities_as_max_does():
    """max(0,NaN) is 0, max(0,-Inf) is 0 and max(0,Inf) is Inf, so the overlaps are 0, 0, Inf and 0 for -1/3."""
    scores = np.array([np.nan, -np.inf, np.inf, -1 / 3])

    def fixed_rows(body, items, broadcast=()):
        return [scores for _ in items]

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'parfor', fixed_rows)
        patcher.setattr(plt, 'show', lambda *args, **kwargs: None)
        profiles, fig = module.ur180_profiles(OFFSET_HZ, np.array([0.6, 0.8, 1.2, 1.4]))
    plt.close(fig)
    np.testing.assert_array_equal(profiles['quality'], np.tile([0.0, 0.0, np.inf, 0.0], (OFFSET_HZ.size, 1)))


def test_the_three_states_go_through_one_parfor_of_the_companion_body(run):
    """One loop over every offset index, the states and their targets as three columns each."""
    assert len(run['parfor']) == 1
    loop = run['parfor'][0]
    assert loop['body'] is ur180_offset_row
    assert loop['items'] == list(range(OFFSET_HZ.size))

    # The last two broadcast elements are the initial and the target states
    initial, target = loop['broadcast'][-2].toarray(), loop['broadcast'][-1].toarray()
    assert initial.shape[1] == 3 and target.shape == initial.shape

    # Each state has unit norm, and the target is the half turn about y: -x, y, -z
    np.testing.assert_allclose(np.linalg.norm(initial, axis=0), 1.0, rtol=1e-14)
    np.testing.assert_allclose(target, initial * np.array([-1.0, 1.0, -1.0]), rtol=0, atol=0)

    # The three states are mutually orthogonal, so they are three different states
    np.testing.assert_allclose(initial.conj().T @ initial, np.eye(3), rtol=0, atol=1e-14)


def test_the_deposited_file_is_the_shape_the_source_describes():
    """No header; 1460 slices of 0.5 microseconds, 730 microseconds, RF at most 10 kHz."""
    waveform = np.loadtxt(demodata_path('txt', 'Kobzar_JMR_2012', 'ur180_20khz_40pct.dat'))
    assert waveform.shape == (1460, 3)
    np.testing.assert_array_equal(waveform[:, 2], 0.5e-6)
    assert np.sum(waveform[:, 2]) == pytest.approx(730e-6, rel=1e-12)
    assert np.max(np.hypot(waveform[:, 0], waveform[:, 1])) == pytest.approx(10e3, rel=1e-6)


def test_the_waveform_reaches_the_body_in_radians_per_second(run):
    """The file holds Hz; the body is handed 2*pi times that, x in the first row, and the durations as they are."""
    deposited = np.loadtxt(demodata_path('txt', 'Kobzar_JMR_2012', 'ur180_20khz_40pct.dat'))
    xy_rad, pulse_dt = run['parfor'][0]['broadcast'][4], run['parfor'][0]['broadcast'][8]
    assert xy_rad.shape == (2, 1460)
    np.testing.assert_allclose(xy_rad[0, :], 2 * np.pi * deposited[:, 0], rtol=1e-15, atol=0)
    np.testing.assert_allclose(xy_rad[1, :], 2 * np.pi * deposited[:, 1], rtol=1e-15, atol=0)
    np.testing.assert_array_equal(pulse_dt, deposited[:, 2])


def test_the_figure_is_returned_and_not_shown(run):
    """The caller gets the figure, as the .m returns its handle, and decides when to show it."""
    assert isinstance(run['fig'], Figure)
    assert run['shown'] == 0


def test_the_figure_has_the_four_panels_in_the_ms_order(run):
    """Waveform, amplitude, map and profiles, and a colour bar beside the map."""
    titles = [axes.get_title() for axes in run['fig'].axes if axes.get_title()]
    assert titles == [
        'deposited UR180 pulse',
        'RF at nominal power',
        'y-axis 180 degree overlap',
        'profiles by RF scale',
    ]
    assert len(run['fig'].axes) == 5
    panels = {axes.get_title(): axes for axes in run['fig'].axes if axes.get_title()}

    # Two quadratures, one amplitude, and one profile for each RF scale
    assert len(panels['deposited UR180 pulse'].get_lines()) == 2
    assert len(panels['RF at nominal power'].get_lines()) == 1
    assert len(panels['profiles by RF scale'].get_lines()) == RF_SCALES.size

    # The amplitude panel shows the 10 kHz ceiling of the source
    amplitude = panels['RF at nominal power'].get_lines()[0].get_ydata()
    assert np.max(amplitude) == pytest.approx(10.0, rel=1e-6)


def test_the_map_and_the_profiles_show_quality(run):
    """The map is quality transposed, coloured from its minimum to one; each profile is one column of quality."""
    panels = {axes.get_title(): axes for axes in run['fig'].axes if axes.get_title()}
    quality = run['profiles']['quality']
    mesh = panels['y-axis 180 degree overlap'].collections[0]
    np.testing.assert_allclose(np.asarray(mesh.get_array()).reshape(RF_SCALES.size, OFFSET_HZ.size), quality.T)
    assert mesh.get_clim() == pytest.approx((np.min(quality), 1.0))
    for column, line in enumerate(panels['profiles by RF scale'].get_lines()):
        np.testing.assert_array_equal(line.get_xdata(), OFFSET_HZ / 1e3)
        np.testing.assert_array_equal(line.get_ydata(), quality[:, column])


def test_both_arguments_are_required():
    """A bare call is refused before anything runs, as MATLAB refuses it for want of input arguments."""
    signature = inspect.signature(module.ur180_profiles)
    assert list(signature.parameters) == ['offset_hz', 'rf_scales']
    assert all(parameter.default is inspect.Parameter.empty for parameter in signature.parameters.values())
    bare_call: Callable[..., Any] = module.ur180_profiles
    with pytest.raises(TypeError, match='offset_hz'):
        bare_call()


def test_the_file_has_no_script_entry_point():
    """A function that needs arguments cannot be run as a script, so the file does not offer to."""
    tree = ast.parse(inspect.getsource(module))
    assert not [node for node in tree.body if isinstance(node, ast.If)]


def test_the_function_cites_the_source_paper():
    """One reference, the paper the header names: J. Magn. Reson. 225, 142-160 (2012)."""
    assert [key for key, _ in module.ur180_profiles.citation] == ['Kobzar2012']
